# SPDX-License-Identifier: GPL-3.0-only
"""Beatrice hosted through ordinary VST3 APIs, for the GPL helper process only.

This module does not call Beatrice's private inference exports. The user obtains
the original plugin and model separately under their respective terms.
"""
from __future__ import annotations

import gc
import math
from pathlib import Path
import struct
import threading
import tomllib

import numpy as np

WEIGHT_FILES = (
    "phone_extractor.bin", "pitch_estimator.bin", "waveform_generator.bin",
    "embedding_setter.bin", "speaker_embeddings.bin",
)


def component_preset(template: bytes, model_toml: Path, voice_id: int,
                     pitch_shift: float, formant_shift: float) -> bytes:
    """Make a standard .vstpreset using Beatrice's public component-state format.

    Format sources: prj-beatrice/beatrice-vst src/vst/processor.cc and
    src/common/parameter_state.cc; Steinberg VST3 PresetFile. No neural
    parameter file is read or modified here.
    """
    if len(template) < 48 or template[:4] != b"VST3":
        raise ValueError("VST3のプリセット形式を読み込めません。")
    path_bytes = str(model_toml.resolve()).encode("utf-8")
    records = struct.pack("<hii", 1, 2, len(path_bytes)) + path_bytes
    records += struct.pack("<hii", 2, 0, voice_id)
    records += struct.pack("<hid", 3, 1, formant_shift)
    records += struct.pack("<hid", 4, 1, pitch_shift)
    # Responsive mode: do not remove plugin latency from each live chunk.
    records += struct.pack("<hii", 43, 0, 0)
    component = struct.pack("<i", len(records)) + records
    header = b"VST3" + struct.pack("<i", 1) + template[8:40]
    header += struct.pack("<q", 48 + len(component))
    chunks = b"List" + struct.pack("<i", 1) + b"Comp"
    chunks += struct.pack("<qq", 48, len(component))
    return header + component + chunks


def plugin_binary(path) -> Path:
    """Pedalboard on Windows accepts the binary inside the normal VST3 bundle."""
    path = Path(path).resolve()
    if path.is_dir():
        candidate = path / "Contents" / "x86_64-win" / path.name
        if not candidate.is_file():
            raise FileNotFoundError(f"Windows 64bit用VST3がありません: {candidate}")
        path = candidate
    if not path.is_file() or path.suffix.lower() != ".vst3":
        raise FileNotFoundError(f"BeatriceのVST3がありません: {path}")
    return path


class SilenceTailProtection:
    """Advance delayed VST audio through exact-zero blocks without a noise gate.

    The official VST skips its core on an all-zero block, including pending
    model/resampler output. An inaudible alternating carrier avoids that fast
    path. Only output following exact digital silence is faded to exact zero;
    nonzero quiet phonemes are never thresholded or attenuated here.
    """
    def __init__(self, sample_rate=48000, enabled=True, tail_ms=250, fade_ms=50):
        self.enabled = enabled
        self.tail_samples = round(sample_rate*tail_ms/1000)
        self.fade_samples = max(1, round(sample_rate*fade_ms/1000))
        self.reset()

    def reset(self):
        self.silent_samples = self.tail_samples

    def prepare(self, audio):
        if not self.enabled:
            return audio, None
        if np.any(audio):
            self.silent_samples = 0
            return audio, None
        positions = self.silent_samples + np.arange(len(audio), dtype=np.float64)
        envelope = np.clip((self.tail_samples-positions)/self.fade_samples, 0., 1.).astype(np.float32)
        self.silent_samples = min(self.tail_samples, self.silent_samples+len(audio))
        carrier = np.full_like(audio, 1e-12)
        carrier[1::2] *= -1
        return carrier, envelope


class BeatriceVSTEngine:
    sample_rate = 48000
    engine_name = "Beatrice 2 VST3 (CPU)"
    optimization = "native VST3 CPU"
    # Source formula starts with 37.5 ms and adds resampler latency. This is a
    # lower-bound design value, not a microphone-to-headphone measurement.
    algorithmic_latency_base_ms = 37.5

    def __init__(self, plugin_path, model_toml, voice_id=1, pitch_shift=7.0,
                 formant_shift=0.0, chunk_size=1248, vq_neighbors=0,
                 tail_protection=True, intonation_intensity=1.0):
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("VSTホストは専用プロセスのメインスレッドで起動してください。")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or not 64 <= chunk_size <= 8192:
            raise ValueError("VSTの処理単位は64〜8192サンプルで指定してください。")
        if isinstance(voice_id, bool) or not isinstance(voice_id, int):
            raise ValueError("話者IDは整数で指定してください。")
        if isinstance(vq_neighbors, bool) or not isinstance(vq_neighbors, int) or not 0 <= vq_neighbors <= 8:
            raise ValueError("AI声質補正は0〜8の整数で指定してください。")
        if not isinstance(tail_protection, bool):
            raise ValueError("語尾保護はONまたはOFFで指定してください。")
        pitch_shift, formant_shift = float(pitch_shift), float(formant_shift)
        if not math.isfinite(pitch_shift) or not -24 <= pitch_shift <= 24:
            raise ValueError("声の高さは-24〜24半音で指定してください。")
        if not math.isfinite(formant_shift) or not -2 <= formant_shift <= 2:
            raise ValueError("声質の調整は-2〜2で指定してください。")
        try:
            if isinstance(intonation_intensity, bool):
                raise ValueError
            intonation_intensity = float(intonation_intensity)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("抑揚の強さは0.5〜1.25で指定してください。") from None
        if not 0.5 <= intonation_intensity <= 1.25:
            raise ValueError("抑揚の強さは0.5〜1.25で指定してください。")
        self.plugin_path = plugin_binary(plugin_path)
        self.model_toml = Path(model_toml).resolve()
        if not self.model_toml.is_file() or self.model_toml.stat().st_size > 1024*1024:
            raise FileNotFoundError("モデルのTOMLファイルが見つからないか、大きすぎます。")
        with self.model_toml.open("rb") as handle:
            config = tomllib.load(handle)
        if config.get("model", {}).get("version") != "2.0.0-rc.0":
            raise ValueError("このホストはBeatrice 2.0.0-rc.0形式のモデルに対応しています。")
        voices = config.get("voice", {})
        if str(voice_id) not in voices or not isinstance(voices[str(voice_id)], dict):
            raise ValueError(f"モデルに話者ID {voice_id} がありません。")
        self.voice_name = str(voices[str(voice_id)].get("name", f"ID {voice_id}"))
        for name in WEIGHT_FILES:
            weight = self.model_toml.parent / name
            if not weight.is_file() or weight.stat().st_size < 32:
                raise FileNotFoundError(f"モデルに必要なファイルがありません: {weight}")
        self.chunk_size = chunk_size
        self.vq_neighbors = vq_neighbors
        self.tail_protection = tail_protection
        self._tail = SilenceTailProtection(self.sample_rate, tail_protection)
        self._closed = False
        self._plugin = None
        from pedalboard import load_plugin
        plugin = load_plugin(str(self.plugin_path))
        self._plugin = plugin
        if not plugin.is_effect or not plugin.name.lower().startswith("beatrice"):
            raise ValueError("BeatriceのVST3プラグインを指定してください。")
        plugin.preset_data = component_preset(plugin.preset_data, self.model_toml,
                                               voice_id, pitch_shift, formant_shift)
        # Public VST3 automation parameters. Model loading can change pitch and
        # voice defaults, so apply the requested controls after the preset.
        plugin.voice = f"ID {voice_id}"
        plugin.formant_shift_st = formant_shift
        plugin.pitch_shift_st = pitch_shift
        plugin.vq_neighbor_count = vq_neighbors
        plugin.pitch_correction = 0.
        if intonation_intensity != 1.0:
            try:
                if "intonation_intensity" not in plugin.parameters:
                    raise RuntimeError("このBeatrice VST3は抑揚の強さの調整に対応していません。")
                plugin.intonation_intensity = intonation_intensity
            except Exception:
                self.close()
                raise
        plugin.parameters["latency_reporting"].raw_value = 0.
        # Beatrice setState can report success when a malformed model failed to
        # load. Verify neural output using a synthetic vowel-like test signal.
        # No user microphone is opened or saved by this helper.
        t = np.arange(chunk_size, dtype=np.float32) / self.sample_rate
        probe = (.06*np.sin(2*np.pi*150*t) + .025*np.sin(2*np.pi*300*t)
                 + .012*np.sin(2*np.pi*450*t)).astype(np.float32)
        maximum = 0.
        for _ in range(max(5, math.ceil(.18*self.sample_rate/chunk_size))):
            converted = self.process(probe)
            maximum = max(maximum, float(np.max(np.abs(converted))))
        if maximum < 1e-8:
            raise RuntimeError("AIモデルの変換を確認できません。TOMLと5個のbinファイルを確認してください。")
        self.reported_latency_samples = int(plugin.reported_latency_samples)
        self.reset()

    def process(self, audio: np.ndarray) -> np.ndarray:
        if self._closed or self._plugin is None:
            raise RuntimeError("VST変換エンジンは終了しています。")
        if not isinstance(audio, np.ndarray) or audio.dtype != np.float32:
            raise ValueError("VST入力はfloat32のNumPy配列で指定してください。")
        if audio.ndim != 1 or len(audio) != self.chunk_size or not np.isfinite(audio).all():
            raise ValueError(f"VST入力は有効なモノラル{self.chunk_size}サンプルで指定してください。")
        plugin_input, tail_envelope = self._tail.prepare(audio)
        converted = np.asarray(self._plugin.process(plugin_input, self.sample_rate,
                                                    buffer_size=self.chunk_size,
                                                    reset=False), dtype=np.float32)
        if converted.ndim == 2 and converted.shape[0] == 1:
            converted = converted[0]
        if converted.shape != audio.shape or not np.isfinite(converted).all():
            raise RuntimeError("VSTが不正な音声を返しました。地声は送信しません。")
        if tail_envelope is not None:
            converted = converted*tail_envelope
        return converted.copy()

    def reset(self):
        if self._closed or self._plugin is None:
            raise RuntimeError("VST変換エンジンは終了しています。")
        self._plugin.reset()
        self._tail.reset()
        # Re-prepare on this helper's main thread, never on the GUI/audio thread.
        self.process(np.zeros(self.chunk_size, dtype=np.float32))

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._plugin = None
        gc.collect()

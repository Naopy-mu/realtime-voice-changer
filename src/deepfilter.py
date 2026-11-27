"""Stateful CPU inference of the official DeepFilterNet3 low-latency model.

STFT, ERB features, normalization and complex filtering follow upstream libDF:
Copyright (c) 2021 Hendrik Schröter, MIT OR Apache-2.0. See licenses/deepfilter.
The ONNX graphs expose six GRU states and nine causal convolution caches.
Every frame advances all states; no VAD, local-SNR gate or microphone fallback.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from settings import app_dir

MODEL_SHA256 = {
    "enc.onnx": "a9f2d3c56d92487e8f0e662ac0111e5c139f49573c4516836f6a3f4c1c06e8d1",
    "erb_dec.onnx": "0506a62e7d63363056e9b6e34383e72f1f7279afc15b7636ea16a3102c75187d",
    "df_dec.onnx": "78574b8bdd814b36d5b4e1acc0d163132dcdcc24438d61b0111d3979896e46f4",
    "state.json": "742981b6b555a7367f7bfe1d14692b4f7c7e6df62380af6c753bd454ce080155",
}
SOURCE_ARCHIVE_SHA256 = "5998e58e8ba0e09bb76986ef97b84afa065a571ef282d4a1222f341e3251cf3a"
SOURCE_COMMIT = "7b14b895fe7fc42cab72b4a4c1e49c982bd6404b"


def _session_options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.log_severity_level = 3
    return options


class _StatefulSession:
    def __init__(self, model_bytes, states, expected_inputs, expected_outputs):
        self.states = states
        self.session = ort.InferenceSession(model_bytes, sess_options=_session_options(),
                                            providers=["CPUExecutionProvider"])
        self.output_names = [item.name for item in self.session.get_outputs()]
        inputs = self.session.get_inputs()
        state_inputs = {s["input"] for s in states}
        state_outputs = {s["output"] for s in states}
        if ({item.name for item in inputs} != set(expected_inputs) | state_inputs
                or set(self.output_names) != set(expected_outputs) | state_outputs
                or any(item.type != "tensor(float)" for item in inputs)
                or any(item.type != "tensor(float)" for item in self.session.get_outputs())):
            raise RuntimeError("ノイズ抑制モデルの入出力形式が一致しません。")
        for state in states:
            actual = next(item for item in inputs if item.name == state["input"])
            if actual.shape != state["shape"]:
                raise RuntimeError("ノイズ抑制モデルの状態サイズが一致しません。")
        self.expected_outputs = expected_outputs
        self.reset()

    def reset(self):
        self.state = {s["input"]: np.zeros(s["shape"], np.float32) for s in self.states}

    def process(self, inputs):
        values = self.session.run(None, dict(inputs, **self.state))
        result = dict(zip(self.output_names, values))
        for name, shape in self.expected_outputs.items():
            value = result[name]
            if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
                raise RuntimeError("ノイズ抑制モデルが不正な推論結果を返しました。")
        for state in self.states:
            value = result[state["output"]]
            if (value.dtype != np.float32 or value.shape != tuple(state["shape"])
                    or not np.isfinite(value).all()):
                raise RuntimeError("ノイズ抑制モデルが不正な内部状態を返しました。")
        self.state = {s["input"]: result[s["output"]] for s in self.states}
        return result

    def close(self):
        self.state.clear()
        self.session = None


def _erb_widths():
    erb_high = np.float32(9.265)*np.log1p(np.float32(24000)/(np.float32(24.7)*np.float32(9.265)))
    step = erb_high/np.float32(32)
    previous, over, widths = 0, 0, []
    for i in range(1, 33):
        f = np.float32(24.7)*np.float32(9.265)*(np.exp(np.float32(i)*step/np.float32(9.265))-np.float32(1))
        index = int(np.floor(float(f/np.float32(50))+.5))
        count = index-previous-over
        if count < 2:
            over, count = 2-count, 2
        else:
            over = 0
        widths.append(count)
        previous = index
    widths[-1] += 1
    widths[-1] -= sum(widths)-481
    if sum(widths) != 481 or min(widths) < 2:
        raise RuntimeError("ノイズ抑制フィルターの初期化に失敗しました。")
    return np.array(widths)


class DeepFilter:
    """480-sample filter with 480 samples of intrinsic delay."""
    sample_rate = 48000
    frame_size = 480
    delay_samples = 480
    name = "DeepFilterNet3_ll / CPU"

    def __init__(self, model_dir=None, *, gain=4.):
        if not np.isfinite(gain) or gain <= 0.:
            raise ValueError("ノイズ抑制の入力ゲインは正の有限値で指定してください。")
        self.gain = float(gain)
        folder = Path(model_dir) if model_dir is not None else app_dir()/"models/enhancement/DeepFilterNet3_ll"
        self.closed = False
        self._sessions = []
        try:
            manifest = json.loads((folder/"MODEL.json").read_text(encoding="utf-8"))
            if (manifest.get("source_commit") != SOURCE_COMMIT
                    or manifest.get("archive_sha256") != SOURCE_ARCHIVE_SHA256
                    or manifest.get("files") != MODEL_SHA256):
                raise RuntimeError("ノイズ抑制モデルのバージョンが一致しません。")
            blobs = {}
            for filename, expected in MODEL_SHA256.items():
                data = (folder/filename).read_bytes()
                if hashlib.sha256(data).hexdigest() != expected:
                    raise RuntimeError(f"ノイズ抑制モデルが破損しています: {filename}")
                blobs[filename] = data
            states = json.loads(blobs.pop("state.json"))
            self.encoder = _StatefulSession(blobs["enc.onnx"], states["enc.onnx"],
                                           ("feat_erb", "feat_spec"),
                                           {"e0": (1, 64, 1, 32), "e1": (1, 64, 1, 16),
                                            "e2": (1, 64, 1, 8), "e3": (1, 64, 1, 8),
                                            "emb": (1, 1, 512), "c0": (1, 64, 1, 96), "lsnr": (1, 1, 1)})
            self._sessions.append(self.encoder)
            self.erb_decoder = _StatefulSession(blobs["erb_dec.onnx"], states["erb_dec.onnx"],
                                               ("emb", "e3", "e2", "e1", "e0"), {"m": (1, 1, 1, 32)})
            self._sessions.append(self.erb_decoder)
            self.df_decoder = _StatefulSession(blobs["df_dec.onnx"], states["df_dec.onnx"],
                                              ("emb", "c0"), {"coefs": (1, 1, 96, 10), "302": (1, 1, 1)})
            self._sessions.append(self.df_decoder)
            self.widths = _erb_widths()
            self.borders = np.r_[0, np.cumsum(self.widths)]
            self.window = np.sin(.5*np.pi*np.sin(np.pi*(np.arange(960)+.5)/960.)**2).astype(np.float32)
            self.reset()
        except FileNotFoundError as exc:
            self.close()
            raise FileNotFoundError(f"ノイズ抑制モデルがありません。配布フォルダー全体を展開してください: {folder}") from exc
        except BaseException:
            self.close()
            raise

    def reset(self):
        if self.closed:
            raise RuntimeError("ノイズ抑制エンジンは終了しています。")
        for session in self._sessions:
            session.reset()
        self.analysis = np.zeros(480, np.float32)
        self.synthesis = np.zeros(480, np.float32)
        self.mean = np.linspace(-60., -90., 32, dtype=np.float32)
        self.unit = np.linspace(.001, .0001, 96, dtype=np.float32)
        self.spectra = np.zeros((5, 481), np.complex64)

    def process(self, audio):
        if self.closed:
            raise RuntimeError("ノイズ抑制エンジンは終了しています。")
        if (not isinstance(audio, np.ndarray) or audio.dtype != np.float32
                or audio.shape != (480,) or not np.isfinite(audio).all()):
            raise ValueError("ノイズ抑制には有効な480サンプルのfloat32音声が必要です。")
        scaled = audio*self.gain
        if not np.isfinite(scaled).all():
            raise ValueError("ノイズ抑制の入力音量が大きすぎます。")
        frame = np.r_[self.analysis, scaled]*self.window
        self.analysis = scaled.copy()
        spec = (np.fft.rfft(frame)/960.).astype(np.complex64)
        power = np.abs(spec)**2
        features = np.array([np.mean(power[a:b]) for a, b in zip(self.borders[:-1], self.borders[1:])], np.float32)
        features = 10.*np.log10(features+1e-10)
        self.mean = features*.01+self.mean*.99
        features = (features-self.mean)/40.
        self.unit = np.abs(spec[:96])*.01+self.unit*.99
        normalized = spec[:96]/np.sqrt(np.maximum(self.unit, np.finfo(np.float32).tiny))
        complex_features = np.stack((normalized.real, normalized.imag))[None, :, None].astype(np.float32)
        erb_features = features[None, None, None]
        if not np.isfinite(complex_features).all() or not np.isfinite(erb_features).all():
            raise RuntimeError("ノイズ抑制の特徴量が不正です。")
        enc = self.encoder.process(dict(feat_erb=erb_features, feat_spec=complex_features))
        mask = self.erb_decoder.process({name: enc[name] for name in ("emb", "e3", "e2", "e1", "e0")})["m"].reshape(32)
        coefs = self.df_decoder.process({name: enc[name] for name in ("emb", "c0")})["coefs"].reshape(96, 5, 2)
        self.spectra[:-1] = self.spectra[1:]
        self.spectra[-1] = spec
        enhanced = spec*np.repeat(mask, self.widths)
        cplx_coefs = coefs[:, :, 0]+1j*coefs[:, :, 1]
        enhanced[:96] = np.sum(self.spectra[:, :96].T*cplx_coefs, axis=1)
        wave = (np.fft.irfft(enhanced, n=960)*960.).astype(np.float32)*self.window
        output = ((wave[:480]+self.synthesis)/self.gain).astype(np.float32)
        self.synthesis = wave[480:].copy()
        if not np.isfinite(output).all():
            raise RuntimeError("ノイズ抑制モデルが不正な音声を返しました。")
        return output

    def close(self):
        if not self.closed:
            self.closed = True
            for session in self._sessions:
                session.close()
            self._sessions.clear()
            for name in ("analysis", "synthesis", "mean", "unit", "spectra"):
                setattr(self, name, np.empty(0, np.float32))

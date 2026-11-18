"""Local neural post-filter with a bounded, fixed-delay streaming adapter.

The converter remains responsible for voice conversion. This filter never
receives the unconverted microphone and never chooses a raw-microphone fallback.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import time

import numpy as np

from settings import app_dir

FRAME = 480
RATE = 48000


class RNNoise:
    """Own one official RNNoise state. C floats use signed 16-bit PCM units."""
    frame_size = FRAME
    delay_samples = FRAME
    def __init__(self, dll_path=None):
        path = Path(dll_path) if dll_path else app_dir()/"native"/"rnnoise.dll"
        if not path.is_file():
            raise FileNotFoundError(f"ノイズ抑制のrnnoise.dllがありません: {path}")
        self.library = ctypes.CDLL(str(path.resolve()))
        float_pointer = ctypes.POINTER(ctypes.c_float)
        self.library.rnnoise_create.argtypes = [ctypes.c_void_p]
        self.library.rnnoise_create.restype = ctypes.c_void_p
        self.library.rnnoise_destroy.argtypes = [ctypes.c_void_p]
        self.library.rnnoise_destroy.restype = None
        self.library.rnnoise_process_frame.argtypes = [ctypes.c_void_p, float_pointer, float_pointer]
        self.library.rnnoise_process_frame.restype = ctypes.c_float
        self.state = None
        self.reset()

    def reset(self):
        if self.state:
            self.library.rnnoise_destroy(self.state)
            self.state = None
        self.state = self.library.rnnoise_create(None)
        if not self.state:
            raise RuntimeError("ノイズ抑制モデルの初期化に失敗しました。")

    def process(self, frame):
        if not self.state:
            raise RuntimeError("ノイズ抑制エンジンは終了しています。")
        if frame.shape != (FRAME,) or frame.dtype != np.float32 or not np.isfinite(frame).all():
            raise ValueError("RNNoiseには有効な480サンプルのfloat32音声が必要です。")
        source = np.ascontiguousarray(frame*32768., dtype=np.float32)
        result = np.empty(FRAME, np.float32)
        pointer = ctypes.POINTER(ctypes.c_float)
        self.library.rnnoise_process_frame(self.state, result.ctypes.data_as(pointer),
                                          source.ctypes.data_as(pointer))
        result /= 32768.
        if not np.isfinite(result).all():
            raise RuntimeError("ノイズ抑制が不正な音声を返しました。")
        return result

    def close(self):
        if self.state:
            self.library.rnnoise_destroy(self.state)
            self.state = None


class StreamingNoiseSuppressor:
    """Fixed-frame neural filter adapted to 13/26/52 ms converter blocks.

    One 10 ms priming frame avoids periodic underflows when 624 and 480 do
    not divide each other. DeepFilterNet's overlap adds another 10 ms. Dry audio
    is delayed by the same 20 ms before mixing; no comb-filtered wet/dry mix.
    There is no speech-probability threshold, hard gate or unbounded FIFO.
    """
    delay_samples = FRAME*2
    delay_ms = delay_samples/RATE*1000

    def __init__(self, mode="balanced", denoiser=None):
        if mode not in ("balanced", "strong"):
            raise ValueError("サー音の抑制は標準または強を指定してください。")
        self.wet = .9 if mode == "balanced" else 1.
        if denoiser is None:
            from deepfilter import DeepFilter
            denoiser = DeepFilter()
        self.denoiser = denoiser
        self.frame_size = int(getattr(self.denoiser, 'frame_size', FRAME))
        self.delay_samples = self.frame_size+int(getattr(self.denoiser, 'delay_samples', FRAME))
        self.delay_ms = self.delay_samples/RATE*1000
        self.closed = False
        self._clear_buffers()

    def _clear_buffers(self):
        self.pending = np.empty(0, np.float32)
        self.ready = np.zeros(self.frame_size, np.float32)
        self.dry = np.zeros(self.delay_samples, np.float32)

    def reset(self):
        if self.closed:
            raise RuntimeError("ノイズ抑制エンジンは終了しています。")
        self.denoiser.reset()
        self._clear_buffers()

    def process(self, audio):
        if self.closed:
            raise RuntimeError("ノイズ抑制エンジンは終了しています。")
        if (not isinstance(audio, np.ndarray) or audio.dtype != np.float32
                or audio.ndim != 1 or not np.isfinite(audio).all()):
            raise ValueError("ノイズ抑制には有効なモノラルfloat32音声が必要です。")
        if not len(audio):
            return audio.copy()
        pending = np.concatenate((self.pending, audio))
        completed = []
        offset = 0
        while offset+self.frame_size <= len(pending):
            filtered = self.denoiser.process(pending[offset:offset+self.frame_size])
            if filtered.shape != (self.frame_size,) or not np.isfinite(filtered).all():
                raise RuntimeError("ノイズ抑制が不正な音声を返しました。")
            completed.append(filtered)
            offset += self.frame_size
        self.pending = pending[offset:].copy()
        self.ready = np.concatenate((self.ready, *completed))
        if len(self.ready) < len(audio):
            raise RuntimeError("ノイズ抑制の音声バッファーが不足しました。")
        wet = self.ready[:len(audio)]
        self.ready = self.ready[len(audio):].copy()
        dry_buffer = np.concatenate((self.dry, audio))
        dry = dry_buffer[:len(audio)]
        self.dry = dry_buffer[len(audio):].copy()
        return np.asarray(wet*self.wet+dry*(1.-self.wet), np.float32)

    def close(self):
        if not self.closed:
            self.closed = True
            self.denoiser.close()
            self._clear_buffers()


class EnhancedEngine:
    """Add post-conversion suppression, keeping timings separate from the VST."""
    def __init__(self, engine, mode="balanced", suppressor=None):
        self.engine = engine
        try:
            if engine.sample_rate != RATE:
                raise ValueError("ノイズ抑制は48kHzのBeatrice変換に対応しています。")
            self.suppressor = suppressor if suppressor is not None else StreamingNoiseSuppressor(mode)
        except BaseException:
            engine.close()
            raise
        self.enhancement_delay_ms = self.suppressor.delay_ms
        self.last_denoise_ms = 0.
        self.closed = False

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def process(self, audio):
        if self.closed:
            raise RuntimeError("変換エンジンは終了しています。")
        converted = self.engine.process(audio)
        begin = time.perf_counter()
        result = self.suppressor.process(converted)
        self.last_denoise_ms = (time.perf_counter()-begin)*1000
        return result

    def reset(self):
        self.engine.reset()
        self.suppressor.reset()
        self.last_denoise_ms = 0.

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                self.suppressor.close()
            finally:
                self.engine.close()

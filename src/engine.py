"""Stateful CPU LLVC voice conversion.

Only converted neural output is returned. Invalid input, bad weights, or failed
inference raises an exception; callers must mute outputs on such failures.
Instances belong to one audio-processing worker and are not thread-safe.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
import warnings

import numpy as np


class LLVCEngine:
    sample_rate = 16000

    def __init__(self, model_dir, chunk_factor: int = 2, threads: int = 1, enable_trace: bool = True):
        if isinstance(chunk_factor, bool) or not isinstance(chunk_factor, int) or not 1 <= chunk_factor <= 16:
            raise ValueError("処理単位は1〜16の整数で指定してください。")
        if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 32:
            raise ValueError("CPUスレッド数は1〜32の整数で指定してください。")
        # Importing here keeps model setup separate from GUI startup.
        import torch
        from llvc.model import Net

        self._torch = torch
        self._closed = False
        model_dir = Path(model_dir)
        checkpoint_path = model_dir / "G_500000.pth"
        config_path = model_dir / "config.json"
        if not checkpoint_path.is_file() or not config_path.is_file():
            raise FileNotFoundError(
                f"モデルがありません。{model_dir} に G_500000.pth と config.json を配置してください。"
            )
        with config_path.open("r", encoding="utf-8") as stream:
            config = json.load(stream)
        if config.get("data", {}).get("sr") != self.sample_rate:
            raise ValueError("このアプリは16kHzのLLVCモデルに対応しています。")
        torch.set_num_threads(threads)
        self._device = torch.device("cpu")
        self._model = Net(**config["model_params"]).to(self._device).eval()
        # Published checkpoint contains tensors and basic containers only. Never
        # allow arbitrary pickle object construction when loading model files.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or "model" not in checkpoint:
            raise ValueError("LLVCの学習済み重みを読み込めませんでした。")
        self._model.load_state_dict(checkpoint["model"], strict=True)
        del checkpoint
        self.chunk_size = self._model.L * self._model.dec_chunk_size * chunk_factor
        self.lookahead_samples = 2 * self._model.L if self._model.lookahead else 0
        self.chunk_factor = chunk_factor
        self.threads = threads
        self.reset()

        class StreamingStep(torch.nn.Module):
            # Every cache is an explicit argument/result. The graph contains no
            # hidden voice history, so reset() discards all previous audio.
            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, value, enc, dec, out, pre):
                return self.model(value, enc, dec, out, pre, pad=not self.model.lookahead)

        self._runner = StreamingStep(self._model).eval()
        self.optimization = "eager"
        self.optimization_error = ""
        if enable_trace:
            try:
                with torch.inference_mode(), warnings.catch_warnings():
                    # Shapes and branches are intentionally fixed per instance.
                    # Separate cache copies prevent tracing from changing live state.
                    warnings.simplefilter("ignore", torch.jit.TracerWarning)
                    example = (
                        torch.zeros(1, 1, self.chunk_size + self.lookahead_samples),
                        self._enc.clone(), self._dec.clone(), self._out.clone(),
                        self._pre.clone() if self._pre is not None else None,
                    )
                    self._runner = torch.jit.trace(self._runner, example, check_trace=False)
                self.optimization = "torchscript"
            except Exception as exc:
                # The neural model remains usable if this Torch build cannot trace.
                self.optimization_error = str(exc)
                logging.getLogger(__name__).warning("TorchScript optimization unavailable; using eager CPU: %s", exc)
            self.reset()
        # Warm up convolution/attention kernels before opening audio devices.
        # Context is discarded afterwards, so silence warm-up is never audible.
        for _ in range(3):
            self.process(np.zeros(self.chunk_size, dtype=np.float32))
        self.reset()

    def reset(self):
        """Discard all voice history after a discontinuity, restart, or overrun."""
        if self._closed:
            raise RuntimeError("変換エンジンは終了しています。")
        with self._torch.inference_mode():
            self._enc, self._dec, self._out = self._model.init_buffers(1, self._device)
            self._pre = (
                self._model.convnet_pre.init_ctx_buf(1, self._device)
                if hasattr(self._model, "convnet_pre") else None
            )
        self._history = np.zeros(self.lookahead_samples, dtype=np.float32)

    def process(self, audio: np.ndarray) -> np.ndarray:
        """Convert exactly one native-rate, mono float32 chunk."""
        if self._closed:
            raise RuntimeError("変換エンジンは終了しています。")
        if not isinstance(audio, np.ndarray) or audio.dtype != np.float32:
            raise ValueError("入力音声はfloat32のNumPy配列で指定してください。")
        if audio.ndim != 1 or len(audio) != self.chunk_size:
            raise ValueError(f"入力音声はモノラル{self.chunk_size}サンプルで指定してください。")
        if not np.isfinite(audio).all():
            raise ValueError("入力音声に無効な数値があります。")
        if self.lookahead_samples:
            window = np.concatenate((self._history, audio))
        else:
            window = np.ascontiguousarray(audio)
        with self._torch.inference_mode():
            value = self._torch.from_numpy(window).reshape(1, 1, -1)
            output, enc, dec, out, pre = self._runner(
                value, self._enc, self._dec, self._out, self._pre)
            result = output.reshape(-1).numpy().copy()
        if result.shape != (self.chunk_size,) or not np.isfinite(result).all():
            raise RuntimeError("AI変換が不正な音声を返しました。通話音声を停止します。")
        self._enc, self._dec, self._out, self._pre = enc, dec, out, pre
        if self.lookahead_samples:
            self._history = audio[-self.lookahead_samples:].copy()
        return result.astype(np.float32, copy=False)

    def close(self):
        """Release model and cached state; safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        self._runner = None
        self._model = None
        self._enc = self._dec = self._out = self._pre = self._history = None

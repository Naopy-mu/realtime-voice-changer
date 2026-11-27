"""Save a private matched take from the real-time conversion worker."""
from __future__ import annotations

from contextlib import suppress
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import uuid

import numpy as np

if __package__:
    from .core import ID_RE, MAX_SECONDS, RATE, SILENT_TAKE_MESSAGE, json_bytes, safe_session, wav_bytes
else:
    from core import ID_RE, MAX_SECONDS, RATE, SILENT_TAKE_MESSAGE, json_bytes, safe_session, wav_bytes


class ConvertedTake:
    """Collect same-block input and converted PCM, then save after capture stops."""

    def __init__(self, seconds: float):
        if not math.isfinite(seconds) or not .25 <= seconds <= MAX_SECONDS:
            raise ValueError('録音は0.25秒以上30秒以内にしてください。')
        self._goal = round(seconds * RATE)
        self._frames = 0
        self._error = ''
        self._source = np.empty(self._goal, dtype=np.float32)
        self._converted = np.empty(self._goal, dtype=np.float32)

    @property
    def done(self) -> bool:
        return self._frames == self._goal or bool(self._error)

    @property
    def seconds(self) -> float:
        return self._frames / RATE

    def offer(self, source: np.ndarray, converted: np.ndarray) -> None:
        """Copy this pair without blocking on disk or keeping the worker's buffers."""
        if self.done:
            return
        if (source.ndim != 1 or not source.size or source.shape != converted.shape
                or not np.isfinite(source).all() or not np.isfinite(converted).all()):
            self._error = '変換前後の音声データが不正です。もう一度録音してください。'
            return
        count = min(len(source), self._goal - self._frames)
        end = self._frames + count
        self._source[self._frames:end] = source[:count]
        self._converted[self._frames:end] = converted[:count]
        self._frames = end

    def save(self, root: Path, *, prompt: dict, microphone: dict, settings: dict, stats: dict) -> Path:
        if self._error:
            raise ValueError(self._error)
        if stats.get('dropped_input', 0) or stats.get('rejected_late_blocks', 0):
            raise ValueError('録音中に音声の欠落がありました。もう一度録音してください。')
        if not self.done:
            raise ValueError('予定の長さまで録音できませんでした。もう一度録音してください。')
        if (not ID_RE.fullmatch(str(prompt.get('id', ''))) or prompt.get('split') not in ('train', 'heldout')
                or not isinstance(prompt.get('text'), str) or not prompt['text'].strip()):
            raise ValueError('読み上げ文のID、本文、または学習・評価の区分が正しくありません。')

        source_wav, audio_format, source_levels = wav_bytes(self._source)
        if source_levels['clipping_count']:
            raise ValueError('マイク音声に音割れがあります。入力音量を下げて録り直してください。')
        try:
            converted_wav, _, converted_levels = wav_bytes(self._converted)
        except ValueError as exc:
            if str(exc) == SILENT_TAKE_MESSAGE:
                raise ValueError('変換後の音声が無音です。変換設定を確認して録り直してください。') from exc
            raise
        source_name = 'microphone-input.wav'
        converted_name = 'microphone-converted.wav'
        captured = datetime.now(timezone.utc)
        manifest = dict(
            schema_version=1, task='live-conversion-comparison', created_utc=captured.isoformat(),
            prompt=prompt, microphone=microphone, settings=settings, stats=stats,
            audio_format=audio_format, duration_seconds=self.seconds,
            capture_point='same realtime processing blocks before output routing and gain',
            sample_aligned=False,
            source=dict(source_levels, path=source_name, sha256=hashlib.sha256(source_wav).hexdigest()),
            converted=dict(converted_levels, path=converted_name,
                           sha256=hashlib.sha256(converted_wav).hexdigest()),
        )
        files = {
            source_name: source_wav,
            converted_name: converted_wav,
            'manifest.json': json_bytes(manifest),
        }
        name = f'converted-{captured:%Y%m%d-%H%M%SZ}-{uuid.uuid4().hex[:12]}'
        root = Path(root)
        folder = safe_session(root / name, root)
        stage = safe_session(root / f'.{name}.partial', root)
        root.mkdir(parents=True, exist_ok=True)
        stage.mkdir()
        try:
            for filename, payload in files.items():
                with (stage / filename).open('xb') as handle:
                    handle.write(payload)
            if folder.exists():
                raise FileExistsError('録音の保存先が既に存在します。もう一度保存してください。')
            stage.rename(folder)
        except BaseException:
            for filename in files:
                with suppress(OSError):
                    (stage / filename).unlink(missing_ok=True)
            with suppress(OSError):
                stage.rmdir()
            raise
        return folder

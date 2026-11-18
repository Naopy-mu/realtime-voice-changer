"""Private, unprocessed source-voice collection with target-matched holdouts."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import uuid
import wave

import numpy as np

RATE = 48000
MAX_SECONDS = 30
MAX_FRAMES = RATE * MAX_SECONDS
ID_RE = re.compile(r'(EMOTION100|RECITATION324)_\d{3}$')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def selected_rows(plan, extended=False):
    rows = plan['utterances']
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate prompt IDs')
    for row in rows:
        if not ID_RE.fullmatch(row['id']) or row['split'] not in ('train', 'heldout'):
            raise ValueError('Invalid prompt ID/split')
    selected = {row['id'] for row in rows if row['id'] in plan['pilot_ids']}
    if extended:
        for split, total in (('train', 60), ('heldout', 10)):
            have = sum(row['split'] == split and row['id'] in selected for row in rows)
            candidates = [row for row in rows if row['split'] == split and row['id'] not in selected]
            candidates.sort(key=lambda row: hashlib.sha256(
                ('source-recording-extended-v1:' + row['id']).encode()).hexdigest())
            selected.update(row['id'] for row in candidates[:max(0, total - have)])
    return [dict(row) for row in rows if row['id'] in selected]


class CaptureBuffer:
    def __init__(self, max_frames=MAX_FRAMES):
        if not 0 < max_frames <= MAX_FRAMES:
            raise ValueError('Invalid capture bound')
        self.maximum = max_frames
        self.frames = 0
        self.blocks = []

    def feed(self, block):
        samples = np.asarray(block, dtype=np.float32).reshape(-1)
        if not np.isfinite(samples).all():
            raise ValueError('入力に無効な音声データがありました。録り直してください。')
        remaining = self.maximum - self.frames
        if remaining:
            accepted = samples[:remaining].copy()
            self.blocks.append(accepted)
            self.frames += len(accepted)
        return self.frames < self.maximum

    def finish(self):
        return np.concatenate(self.blocks) if self.blocks else np.empty(0, dtype=np.float32)


def wav_bytes(samples):
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1 or not RATE * .25 <= len(samples) <= MAX_FRAMES:
        raise ValueError('録音は0.25秒以上30秒以内にしてください。')
    if not np.isfinite(samples).all():
        raise ValueError('Non-finite audio is refused')
    pcm = np.clip(np.rint(samples.astype(np.float64) * 32768), -32768, 32767).astype('<i2')
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes(pcm.tobytes())
    metrics = dict(duration_seconds=len(samples) / RATE,
                   rms=float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))),
                   peak=float(np.max(np.abs(samples))),
                   clipping_count=int(np.count_nonzero((samples >= 32767 / 32768) | (samples <= -1))),
                   nonfinite_count=0)
    return buffer.getvalue(), dict(sample_rate=RATE, channels=1, sample_width_bytes=2,
                                  frames=len(samples)), metrics


def safe_session(path, recordings_root):
    root_path = Path(recordings_root)
    if root_path.is_symlink() or (root_path.exists() and getattr(root_path.lstat(), 'st_file_attributes', 0) & 0x400):
        raise ValueError('リンクされた録音保存先は使えません。')
    root = root_path.resolve()
    path = Path(path)
    if not path.resolve().is_relative_to(root) or path.resolve() == root:
        raise ValueError('録音フォルダーの外は開けません。')
    for part in (path, *path.parents):
        if part.is_symlink() or (part.exists() and getattr(part.lstat(), 'st_file_attributes', 0) & 0x400):
            raise ValueError('リンクされた録音フォルダーは使えません。')
        if part.resolve() == root:
            break
    return path.resolve()


class RecordingSession:
    def __init__(self, root, folder, plan, manifest):
        self.root = Path(root).resolve()
        self.folder = safe_session(folder, self.root)
        self.plan = plan
        self.manifest = manifest

    @classmethod
    def create(cls, recordings_root, plan, extended=False):
        root = Path(recordings_root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        folder = root / ('source-' + datetime.now().strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6])
        folder.mkdir()
        (folder / 'audio').mkdir()
        rows = [dict(row, status='pending') for row in selected_rows(plan, extended)]
        manifest = dict(schema_version=1, task='source-speaker-adaptation',
                        created_utc=utc_now(), updated_utc=utc_now(),
                        target_corpus_id=plan['target_corpus_id'],
                        target_archive_sha256=plan['target_archive_sha256'],
                        text_source=plan['source'], text_revision=plan['revision'],
                        no_auto_upload=True, recording_rate=RATE,
                        preprocessing='PCM16 quantization only; no denoising, normalization, gating or trimming',
                        purpose='私本人の声から選択した女声への変換を改善するための私用録音',
                        extended=extended, utterances=rows)
        session = cls(root, folder, plan, manifest)
        session._write()
        return session

    @classmethod
    def resume(cls, folder, recordings_root, plan):
        folder = safe_session(folder, recordings_root)
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        if manifest.get('schema_version') != 1 or manifest.get('task') != 'source-speaker-adaptation':
            raise ValueError('この録音ツールの保存データではありません。')
        expected = {row['id']: row for row in plan['utterances']}
        seen = set()
        for row in manifest['utterances']:
            if row['id'] in seen or row['id'] not in expected or row['split'] != expected[row['id']]['split']:
                raise ValueError('録音のIDまたは学習・評価の区分が一致しません。')
            if (row['text'] != expected[row['id']]['text']
                    or row['target_sha256'] != expected[row['id']]['target_sha256']
                    or row['status'] not in ('pending', 'accepted', 'skipped')):
                raise ValueError('録音の読み上げ文または参照情報が一致しません。')
            seen.add(row['id'])
            if row['status'] == 'accepted':
                source = row['source']
                relative = Path(source['path'])
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError('Unsafe source audio path')
                audio = safe_session(folder / relative, recordings_root)
                if not audio.is_relative_to(folder) or hashlib.sha256(audio.read_bytes()).hexdigest() != source['sha256']:
                    raise ValueError('保存音声のハッシュが一致しません。')
        return cls(recordings_root, folder, plan, manifest)

    def _write(self):
        self.manifest['updated_utc'] = utc_now()
        temporary = self.folder / ('manifest-' + uuid.uuid4().hex + '.partial')
        with temporary.open('xb') as handle:
            handle.write(json_bytes(self.manifest))
        temporary.replace(self.folder / 'manifest.json')

    def next_prompt(self):
        return next((row for row in self.manifest['utterances'] if row['status'] == 'pending'), None)

    def save_take(self, clip_id, samples, device):
        row = next(row for row in self.manifest['utterances'] if row['id'] == clip_id)
        if row['status'] != 'pending':
            raise ValueError('保存済みの文は上書きできません。')
        payload, fmt, metrics = wav_bytes(samples)
        relative = 'audio/' + clip_id + '-' + uuid.uuid4().hex[:8] + '.wav'
        target = safe_session(self.folder / relative, self.root)
        with target.open('xb') as handle:
            handle.write(payload)
        row.update(status='accepted', source=dict(path=relative,
                   sha256=hashlib.sha256(payload).hexdigest(), format=fmt, metrics=metrics,
                   device=dict(device), accepted_utc=utc_now()))
        self._write()
        return row

    def skip(self, clip_id):
        row = next(row for row in self.manifest['utterances'] if row['id'] == clip_id)
        if row['status'] != 'pending':
            raise ValueError('Only pending prompts may be skipped')
        row['status'] = 'skipped'
        self._write()

    def extend(self):
        existing = {row['id'] for row in self.manifest['utterances']}
        for row in selected_rows(self.plan, True):
            if row['id'] not in existing:
                self.manifest['utterances'].append(dict(row, status='pending'))
        self.manifest['extended'] = True
        self._write()

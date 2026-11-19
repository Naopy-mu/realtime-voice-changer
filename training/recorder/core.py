"""Private, unprocessed source-voice collection with target-matched holdouts."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import uuid
import wave

import numpy as np

RATE = 48000
MAX_SECONDS = 30
MAX_FRAMES = RATE * MAX_SECONDS
MAX_WAV_BYTES = MAX_FRAMES * 2 + 4096
ADDITIONAL_COUNTS = (('train', 30), ('heldout', 5))
ID_RE = re.compile(r'(EMOTION100|RECITATION324)_\d{3}$')
SILENT_TAKE_MESSAGE = '入力が無音です。マイク本体のミュートとWindowsの入力音量を確認して、録り直してください。'


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def prompt_text_for_display(text):
    # ITA rows contain the original sentence followed by its katakana reading.
    # Keep the complete transcript in saved manifests for compatibility.
    return text.split(',', 1)[0].strip()


def nonzero_pcm_samples(samples):
    # np.rint rounds a half-step to zero, matching wav_bytes' quantization.
    return int(np.count_nonzero(np.abs(samples) > 0.5 / 32768))


def validated_prompt_rows(plan):
    rows = plan['utterances']
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate prompt IDs')
    for row in rows:
        if not ID_RE.fullmatch(row['id']) or row['split'] not in ('train', 'heldout'):
            raise ValueError('Invalid prompt ID/split')
    return rows


def selected_rows(plan, extended=False):
    rows = validated_prompt_rows(plan)
    selected = {row['id'] for row in rows if row['id'] in plan['pilot_ids']}
    if extended:
        for split, total in (('train', 60), ('heldout', 10)):
            have = sum(row['split'] == split and row['id'] in selected for row in rows)
            candidates = [row for row in rows if row['split'] == split and row['id'] not in selected]
            candidates.sort(key=lambda row: hashlib.sha256(
                ('source-recording-extended-v1:' + row['id']).encode()).hexdigest())
            selected.update(row['id'] for row in candidates[:max(0, total - have)])
    return [dict(row) for row in rows if row['id'] in selected]


def additional_rows(plan, existing):
    """Select an additional batch from IDs not present in the parent plan."""
    rows = validated_prompt_rows(plan)
    selected = set()
    for split, limit in ADDITIONAL_COUNTS:
        candidates = [row for row in rows if row['split'] == split and row['id'] not in existing]
        candidates.sort(key=lambda row: hashlib.sha256(
            ('source-recording-additional-v1:' + row['id']).encode()).hexdigest())
        selected.update(row['id'] for row in candidates[:limit])
    return [dict(row, status='pending') for row in rows if row['id'] in selected]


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
    if not np.any(pcm):
        raise ValueError(SILENT_TAKE_MESSAGE)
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


def session_name():
    return 'source-' + datetime.now().strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6]


def verified_recording_bytes(folder, root, source):
    relative = source['path']
    if (not isinstance(relative, str) or not relative or '\\' in relative
            or PurePosixPath(relative).is_absolute() or PureWindowsPath(relative).drive
            or any(part in ('', '.', '..') or ':' in part for part in relative.split('/'))):
        raise ValueError('保存音声のファイル名が正しくありません。')
    audio = safe_session(folder.joinpath(*PurePosixPath(relative).parts), root)
    if not audio.is_relative_to(folder) or not audio.is_file():
        raise ValueError('保存音声が録音フォルダーにありません。')
    with audio.open('rb') as handle:
        payload = handle.read(MAX_WAV_BYTES + 1)
    if len(payload) > MAX_WAV_BYTES or hashlib.sha256(payload).hexdigest() != source['sha256']:
        raise ValueError('保存音声のサイズまたはハッシュが一致しません。')
    try:
        with wave.open(io.BytesIO(payload), 'rb') as wav:
            frames = wav.getnframes()
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
                raise ValueError('保存音声の形式が正しくありません。')
            if not RATE // 4 <= frames <= MAX_FRAMES or len(wav.readframes(frames)) != frames * 2:
                raise ValueError('保存音声の長さが正しくありません。')
    except (EOFError, wave.Error) as error:
        raise ValueError('保存音声をWAVとして読み込めません。') from error
    return payload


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
        folder = root / session_name()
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
        manifest_path = safe_session(folder / 'manifest.json', recordings_root)
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('schema_version') != 1 or manifest.get('task') != 'source-speaker-adaptation':
            raise ValueError('この録音ツールの保存データではありません。')
        expected = {row['id']: row for row in plan['utterances']}
        seen = set()
        for row in manifest['utterances']:
            if row['id'] in seen or row['id'] not in expected or row['split'] != expected[row['id']]['split']:
                raise ValueError('録音のIDまたは学習・評価の区分が一致しません。')
            if (row['text'] != expected[row['id']]['text']
                    or row['target_path'] != expected[row['id']]['target_path']
                    or row['target_sha256'] != expected[row['id']]['target_sha256']
                    or row['status'] not in ('pending', 'accepted', 'skipped')):
                raise ValueError('録音の読み上げ文または参照情報が一致しません。')
            seen.add(row['id'])
            if row['status'] == 'accepted':
                verified_recording_bytes(folder, recordings_root, row['source'])
        return cls(recordings_root, folder, plan, manifest)

    def create_additional(self):
        """Copy a validated snapshot to a new, independent recording session."""
        source_manifest = safe_session(self.folder / 'manifest.json', self.root)
        original = source_manifest.read_bytes()
        # Reload the disk state so recordings saved since the window opened
        # are taken into account and in-memory edits cannot change the parent.
        parent = type(self).resume(self.folder, self.root, self.plan)
        rows = parent.manifest['utterances']
        accepted = [row for row in rows if row['status'] == 'accepted']
        if not accepted:
            raise ValueError('保存済みの録音があるセッションを選んでください。')
        batch = additional_rows(self.plan, {row['id'] for row in rows})
        if not batch:
            raise ValueError('このセッションには、追加できる未収録の文がありません。')

        name = session_name()
        folder = safe_session(self.root / name, self.root)
        staging = safe_session(self.root / ('.' + name + '.partial'), self.root)
        if folder.exists():
            raise FileExistsError('追加録音の保存先が既に存在します。')
        manifest = dict(parent.manifest, created_utc=utc_now(), utterances=rows + batch,
                        additional_batch=dict(parent_session=parent.folder.name,
                                              parent_manifest_sha256=hashlib.sha256(original).hexdigest(),
                                              inherited_count=len(accepted),
                                              new_ids=[row['id'] for row in batch],
                                              new_train=sum(row['split'] == 'train' for row in batch),
                                              new_heldout=sum(row['split'] == 'heldout' for row in batch)))
        stage = type(self)(self.root, staging, self.plan, manifest)
        audio_folder = staging / 'audio'
        staging.mkdir()
        audio_created = False
        created_files = []
        try:
            audio_folder.mkdir()
            audio_created = True
            for row in accepted:
                source = row['source']
                payload = verified_recording_bytes(parent.folder, self.root, source)
                relative = 'audio/' + row['id'] + '.wav'
                target = staging / relative
                with target.open('xb') as handle:
                    created_files.append(target)
                    handle.write(payload)
                row['source'] = dict(source, path=relative)
            stage._write()
            created_files.append(staging / 'manifest.json')
            if source_manifest.read_bytes() != original:
                raise RuntimeError('元のセッションが更新されました。録音を保存してから追加収録をやり直してください。')
            if folder.exists():
                raise FileExistsError('追加録音の保存先が既に存在します。')
            safe_session(staging, self.root).rename(safe_session(folder, self.root))
        except Exception:
            # Only remove files and empty directories created by this attempt.
            for file in created_files:
                file.unlink(missing_ok=True)
            if audio_created:
                audio_folder.rmdir()
            staging.rmdir()
            raise
        return type(self)(self.root, folder, self.plan, manifest)

    def _write(self):
        self.manifest['updated_utc'] = utc_now()
        temporary = self.folder / ('manifest-' + uuid.uuid4().hex + '.partial')
        handle = temporary.open('xb')
        try:
            with handle:
                handle.write(json_bytes(self.manifest))
            temporary.replace(self.folder / 'manifest.json')
        finally:
            temporary.unlink(missing_ok=True)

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

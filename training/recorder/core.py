"""Private source recordings and matched converted takes."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import threading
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


def recording_mode(manifest):
    """Identify legacy sessions by their accepted takes and verify explicit modes."""
    saved = [row for row in manifest['utterances'] if row.get('status') == 'accepted']
    paired = sum('converted' in row for row in saved)
    inferred = 'mixed' if 0 < paired < len(saved) else 'paired' if paired else 'source'
    declared = manifest.get('recording_mode')
    if declared is None:
        return inferred
    if declared not in ('source', 'paired') or (saved and declared != inferred):
        raise ValueError('録音の種類と保存済み音声が一致しません。')
    return declared


def session_name(mode='source'):
    return mode + '-' + datetime.now().strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6]


def _verified_recording(folder, root, source):
    relative = source.get('path') if isinstance(source, dict) else None
    if (not isinstance(relative, str) or not relative or '\\' in relative
            or PurePosixPath(relative).is_absolute() or PureWindowsPath(relative).drive
            or any(part in ('', '.', '..') or ':' in part for part in relative.split('/'))):
        raise ValueError('保存音声のファイル名が正しくありません。')
    audio = safe_session(folder.joinpath(*PurePosixPath(relative).parts), root)
    if not audio.is_relative_to(folder) or not audio.is_file():
        raise ValueError('保存音声が録音フォルダーにありません。')
    with audio.open('rb') as handle:
        payload = handle.read(MAX_WAV_BYTES + 1)
    if len(payload) > MAX_WAV_BYTES or hashlib.sha256(payload).hexdigest() != source.get('sha256'):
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
    return payload, dict(sample_rate=RATE, channels=1, sample_width_bytes=2, frames=frames)


def verified_recording_bytes(folder, root, source):
    return _verified_recording(folder, root, source)[0]


def _conversion_metadata(value):
    if not isinstance(value, dict):
        raise ValueError('変換設定の保存情報が正しくありません。')
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError('変換設定の保存情報が正しくありません。') from error


@contextmanager
def _manifest_lock(path):
    # An OS lock is released even if another recorder process exits unexpectedly.
    with path.open('a+b') as handle:
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError('別の録音画面が保存中です。もう一度試してください。') from error
        yield


class RecordingSession:
    def __init__(self, root, folder, plan, manifest, *, manifest_revision=None):
        self.root = Path(root).resolve()
        self.folder = safe_session(folder, self.root)
        self.plan = plan
        self.manifest = manifest
        self._manifest_revision = manifest_revision
        self._edit_lock = threading.Lock()

    @property
    def recording_mode(self):
        return recording_mode(self.manifest)

    def _require_writable_mode(self):
        mode = self.recording_mode
        if mode == 'mixed':
            raise ValueError('地声のみと変換前後が混在した旧セッションです。新しい録音フォルダーを選んでください。')
        return mode

    @classmethod
    def create(cls, recordings_root, plan, extended=False, *, recording_mode='source'):
        if recording_mode not in ('source', 'paired'):
            raise ValueError('録音の種類を選択してください。')
        root = Path(recordings_root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        folder = root / session_name(recording_mode)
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
                        recording_mode=recording_mode, extended=extended, utterances=rows)
        session = cls(root, folder, plan, manifest)
        session._write()
        return session

    @classmethod
    def resume(cls, folder, recordings_root, plan):
        folder = safe_session(folder, recordings_root)
        manifest_path = safe_session(folder / 'manifest.json', recordings_root)
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes.decode('utf-8'))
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
            converted = row.get('converted')
            if row['status'] == 'accepted':
                _, source_format = _verified_recording(folder, recordings_root, row['source'])
                if 'converted' in row:
                    if not isinstance(converted, dict):
                        raise ValueError('変換後の保存音声が正しくありません。')
                    _, converted_format = _verified_recording(folder, recordings_root, converted)
                    if Path(converted['path']) == Path(row['source']['path']):
                        raise ValueError('変換前後の保存音声には別々のファイルが必要です。')
                    if converted_format != source_format or converted.get('format') != converted_format:
                        raise ValueError('変換前後の保存音声の形式または長さが一致しません。')
                    _conversion_metadata(converted.get('conversion'))
            elif 'converted' in row:
                raise ValueError('保存済みの文だけに変換後の音声を登録できます。')
        recording_mode(manifest)
        return cls(recordings_root, folder, plan, manifest,
                   manifest_revision=hashlib.sha256(manifest_bytes).digest())

    def create_additional(self):
        """Copy a validated snapshot to a new, independent recording session."""
        source_manifest = safe_session(self.folder / 'manifest.json', self.root)
        original = source_manifest.read_bytes()
        # Reload the disk state so recordings saved since the window opened
        # are taken into account and in-memory edits cannot change the parent.
        parent = type(self).resume(self.folder, self.root, self.plan)
        mode = parent._require_writable_mode()
        rows = parent.manifest['utterances']
        accepted = [row for row in rows if row['status'] == 'accepted']
        if not accepted:
            raise ValueError('保存済みの録音があるセッションを選んでください。')
        batch = additional_rows(self.plan, {row['id'] for row in rows})
        if not batch:
            raise ValueError('このセッションには、追加できる未収録の文がありません。')

        name = session_name(mode)
        folder = safe_session(self.root / name, self.root)
        staging = safe_session(self.root / ('.' + name + '.partial'), self.root)
        if folder.exists():
            raise FileExistsError('追加録音の保存先が既に存在します。')
        manifest = dict(parent.manifest, created_utc=utc_now(), recording_mode=mode, utterances=rows + batch,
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
                for track, suffix in (('source', '.wav'), ('converted', '-converted.wav')):
                    if track not in row:
                        continue
                    recorded = row[track]
                    payload = verified_recording_bytes(parent.folder, self.root, recorded)
                    relative = 'audio/' + row['id'] + suffix
                    target = staging / relative
                    with target.open('xb') as handle:
                        created_files.append(target)
                        handle.write(payload)
                    row[track] = dict(recorded, path=relative)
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
        return type(self)(self.root, folder, self.plan, manifest, manifest_revision=stage._manifest_revision)

    def _write(self):
        updated = utc_now()
        payload = json_bytes(dict(self.manifest, updated_utc=updated))
        manifest_path = safe_session(self.folder / 'manifest.json', self.root)
        temporary = self.folder / ('manifest-' + uuid.uuid4().hex + '.partial')
        lock = (_manifest_lock(safe_session(self.folder / '.manifest.lock', self.root))
                if self._manifest_revision is not None else nullcontext())
        with lock:
            if (self._manifest_revision is not None
                    and hashlib.sha256(manifest_path.read_bytes()).digest() != self._manifest_revision):
                raise RuntimeError('別の録音画面でセッションが更新されました。録音フォルダーを開き直してください。')
            handle = temporary.open('xb')
            try:
                with handle:
                    handle.write(payload)
                temporary.replace(manifest_path)
            finally:
                temporary.unlink(missing_ok=True)
            self.manifest['updated_utc'] = updated
            self._manifest_revision = hashlib.sha256(payload).digest()

    def next_prompt(self):
        return next((row for row in self.manifest['utterances'] if row['status'] == 'pending'), None)

    def save_take(self, clip_id, samples, device, *, converted_samples=None, conversion=None):
        """Publish the raw WAV and optional matching converted WAV in one manifest update."""
        with self._edit_lock:
            return self._save_take(clip_id, samples, device, converted_samples, conversion)

    def _save_take(self, clip_id, samples, device, converted_samples, conversion):
        mode = self._require_writable_mode()
        expected = 'paired' if converted_samples is not None else 'source'
        if mode != expected:
            raise ValueError('録音の種類が保存先と一致しません。地声のみと変換前後は別の録音フォルダーに保存してください。')
        row = next(row for row in self.manifest['utterances'] if row['id'] == clip_id)
        if row['status'] != 'pending':
            raise ValueError('保存済みの文は上書きできません。')
        payload, fmt, metrics = wav_bytes(samples)
        stem = 'audio/' + clip_id + '-' + uuid.uuid4().hex[:8]
        relative = stem + '.wav'
        accepted = dict(status='accepted', source=dict(path=relative,
                   sha256=hashlib.sha256(payload).hexdigest(), format=fmt, metrics=metrics,
                   device=dict(device), accepted_utc=utc_now()))
        files = {relative: payload}
        if converted_samples is not None:
            try:
                payload, output_format, metrics = wav_bytes(converted_samples)
            except ValueError as error:
                if str(error) == SILENT_TAKE_MESSAGE:
                    raise ValueError('変換後の音声が無音です。録り直してください。') from error
                raise
            if output_format != fmt:
                raise ValueError('変換前と変換後の録音の長さが一致しません。録り直してください。')
            relative = stem + '-converted.wav'
            files[relative] = payload
            accepted['converted'] = dict(path=relative, sha256=hashlib.sha256(payload).hexdigest(),
                                         format=output_format, metrics=metrics,
                                         sample_aligned=False,
                                         conversion=_conversion_metadata({} if conversion is None else conversion))
        elif conversion is not None:
            raise ValueError('変換後の音声と設定を一緒に保存してください。')

        previous = dict(row)
        created_files = []
        try:
            for relative, payload in files.items():
                target = safe_session(self.folder / relative, self.root)
                with target.open('xb') as handle:
                    created_files.append(target)
                    handle.write(payload)
            row.update(accepted)
            self._write()
        except BaseException:
            row.clear()
            row.update(previous)
            for target in created_files:
                target.unlink(missing_ok=True)
            raise
        return row

    def skip(self, clip_id):
        with self._edit_lock:
            self._require_writable_mode()
            row = next(row for row in self.manifest['utterances'] if row['id'] == clip_id)
            if row['status'] != 'pending':
                raise ValueError('Only pending prompts may be skipped')
            row['status'] = 'skipped'
            try:
                self._write()
            except BaseException:
                row['status'] = 'pending'
                raise

    def extend(self):
        with self._edit_lock:
            self._require_writable_mode()
            rows = self.manifest['utterances']
            existing = {row['id'] for row in rows}
            additional = [dict(row, status='pending') for row in selected_rows(self.plan, True)
                          if row['id'] not in existing]
            previous = self.manifest
            self.manifest = dict(previous, utterances=rows + additional, extended=True)
            try:
                self._write()
            except BaseException:
                self.manifest = previous
                raise

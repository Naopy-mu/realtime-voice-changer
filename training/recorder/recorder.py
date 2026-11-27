"""Japanese microphone recorder for private, paired source-speaker adaptation."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import sounddevice as sd

from core import (CaptureBuffer, MAX_SECONDS, RATE, RecordingSession, utc_now,
                  SILENT_TAKE_MESSAGE, nonzero_pcm_samples, prompt_text_for_display,
                  recording_mode as session_recording_mode)
from converted_capture import (capture_converted, conversion_summary, default_conversion_profile,
                               load_conversion_settings)
from ruby_data import load_ruby_prompts
from ruby_view import RubyPromptView


@contextmanager
def windows_audio_com():
    """Initialize COM on this audio worker and release only our own reference."""
    if os.name != 'nt':
        yield
        return
    ole32 = ctypes.WinDLL('ole32', use_last_error=True)
    ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    ole32.CoInitializeEx.restype = ctypes.c_long
    ole32.CoUninitialize.argtypes = []
    ole32.CoUninitialize.restype = None
    result = int(ole32.CoInitializeEx(None, 0)) & 0xffffffff
    # S_OK and S_FALSE each acquire a COM reference and require balancing.
    # RPC_E_CHANGED_MODE means this thread already has another valid apartment;
    # its owner, rather than this context, remains responsible for cleanup.
    acquired = result in (0, 1)
    if not acquired and result != 0x80010106:
        raise RuntimeError(f'音声処理スレッドのCOM初期化に失敗しました: 0x{result:08X}')
    try:
        yield
    finally:
        if acquired:
            ole32.CoUninitialize()


def asset_root():
    if getattr(sys, 'frozen', False):
        return Path(sys._MEIPASS) / 'recorder'
    return Path(__file__).resolve().parent


def default_recordings_root(executable=None, frozen=None):
    """Keep workspace builds on the shared training recordings directory."""
    frozen = getattr(sys, 'frozen', False) if frozen is None else frozen
    if not frozen:
        return Path(__file__).resolve().parents[1] / 'recordings'
    program = Path(executable or sys.executable).resolve()
    for ancestor in program.parents:
        if (ancestor.name.lower() == 'recorder' and ancestor.parent.name.lower() == 'training'
                and (ancestor / 'core.py').is_file() and (ancestor / 'prompts.json').is_file()
                and (ancestor.parent / 'toolkit/start_source_recorder.ps1').is_file()
                and (ancestor.parent.parent / 'src/main.py').is_file()):
            return ancestor.parent / 'recordings'
    return program.parent / 'recordings'


def latest_recording_session(recordings_root, plan, recording_mode='source'):
    """Find the most complete recent saved session; validate before returning.

    Empty launches never hide existing recordings. A new additional session
    includes its validated inherited takes and therefore remains resumable.
    This function reads only; it does not rewrite manifests or record audio.
    """
    root = Path(recordings_root)
    if (not root.is_dir() or root.is_symlink()
            or getattr(root.lstat(), 'st_file_attributes', 0) & 0x400):
        return None
    candidates = []
    if recording_mode not in ('source', 'paired'):
        raise ValueError('録音モードを確認してください。')
    prefix = 'paired-*' if recording_mode == 'paired' else 'source-*'
    for folder in root.glob(prefix):
        manifest = folder / 'manifest.json'
        try:
            if (folder.is_symlink() or manifest.is_symlink()
                    or getattr(folder.lstat(), 'st_file_attributes', 0) & 0x400
                    or getattr(manifest.lstat(), 'st_file_attributes', 0) & 0x400
                    or manifest.stat().st_size > 4 * 1024 * 1024):
                continue
            value = json.loads(manifest.read_text(encoding='utf-8'))
            if value.get('task') != 'source-speaker-adaptation':
                continue
            if session_recording_mode(value) != recording_mode:
                continue
            accepted = sum(row.get('status') == 'accepted' for row in value['utterances'])
            if accepted:
                updated = value.get('updated_utc', value.get('created_utc', ''))
                updated = updated if isinstance(updated, str) else ''
                candidates.append(((accepted, updated,
                                    manifest.stat().st_mtime_ns), folder))
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
    for score, folder in sorted(candidates, reverse=True):
        try:
            return RecordingSession.resume(folder, root, plan)
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return None


def session_progress(session):
    rows = session.manifest['utterances']
    result = dict(saved=sum(row['status'] == 'accepted' for row in rows), total=len(rows))
    batch = session.manifest.get('additional_batch')
    if batch:
        new_ids = set(batch['new_ids'])
        result.update(inherited=batch['inherited_count'], new_total=len(new_ids),
                      new_saved=sum(row['status'] == 'accepted' and row['id'] in new_ids for row in rows))
    return result


def eligible_devices():
    hosts = sd.query_hostapis()
    inputs, outputs = [], []
    for index, device in enumerate(sd.query_devices()):
        host = hosts[device['hostapi']]['name']
        # WDM-KS failed on the user's HyperX; avoid selecting those endpoints.
        if 'WDM-KS' in host:
            continue
        row = dict(index=index, name=device['name'], hostapi=host,
                   label=f"{device['name']} / {host}")
        if device['max_input_channels'] >= 1:
            inputs.append(row)
        if device['max_output_channels'] >= 1:
            outputs.append(row)
    inputs.sort(key=lambda row: ('WASAPI' not in row['hostapi'], 'hyperx' not in row['name'].lower(), row['name']))
    outputs.sort(key=lambda row: ('WASAPI' not in row['hostapi'], row['name']))
    return inputs, outputs


def resolve_input_device(selected):
    """Resolve the exact selected endpoint afresh, never another microphone."""
    if 'WDM-KS' in selected.get('hostapi', '').upper():
        raise RuntimeError('WDM-KSは使用できません。Windows WASAPIの同じマイクを選択してください。')
    hosts = sd.query_hostapis()
    matches = []
    for index, device in enumerate(sd.query_devices()):
        host = hosts[device['hostapi']]['name']
        if (device['max_input_channels'] >= 1 and device['name'] == selected.get('name')
                and host == selected.get('hostapi') and 'WDM-KS' not in host.upper()):
            matches.append(dict(index=index, name=device['name'], hostapi=host,
                                label=f"{device['name']} / {host}"))
    if len(matches) != 1:
        raise RuntimeError('選択したマイクを一意に確認できません。録音ツールを開き直し、同じマイクを再選択してください。')
    return matches[0]


def input_stream_arguments(device):
    """Use the shared WASAPI settings already verified by the voice changer."""
    if 'WDM-KS' in device['hostapi'].upper():
        raise RuntimeError('WDM-KS入力は拒否しました。Windows WASAPIを選択してください。')
    return dict(device=int(device['index']), channels=1, samplerate=RATE,
                blocksize=0, dtype='float32', latency=.04,
                extra_settings=sd.WasapiSettings(auto_convert=True)
                if 'WASAPI' in device['hostapi'].upper() else None)


def resolve_output_device(selected):
    """Resolve only the explicitly selected playback endpoint and its format."""
    if 'WDM-KS' in selected.get('hostapi', '').upper():
        raise RuntimeError('試聴にはWDM-KS以外のヘッドホンを選択してください。')
    hosts = sd.query_hostapis()
    matches = []
    for index, device in enumerate(sd.query_devices()):
        host = hosts[device['hostapi']]['name']
        if (device['max_output_channels'] >= 1 and device['name'] == selected.get('name')
                and host == selected.get('hostapi') and 'WDM-KS' not in host.upper()):
            rate = float(device['default_samplerate'])
            if not math.isfinite(rate) or not 8000 <= rate <= 384000 or rate != round(rate):
                raise RuntimeError('選択した出力機器の標準サンプルレートを確認できません。')
            matches.append(dict(index=index, name=device['name'], hostapi=host,
                                default_samplerate=int(rate),
                                max_output_channels=int(device['max_output_channels'])))
    if len(matches) != 1:
        raise RuntimeError('選択したヘッドホンを一意に確認できません。出力先を選び直してください。')
    return matches[0]


def preview_stream_data(samples, device):
    """Adapt a playback copy to the endpoint without modifying the raw take."""
    original = np.asarray(samples)
    if original.ndim != 1 or not len(original) or not np.isfinite(original).all():
        raise ValueError('試聴用の録音データが無効です。')
    rate = int(device['default_samplerate'])
    channels = min(2, int(device['max_output_channels']))
    if channels < 1:
        raise ValueError('選択した機器は音声出力に対応していません。')
    copied = original.astype(np.float32, copy=True)
    if rate != RATE:
        # Import the resampler only for devices that require another rate.
        from scipy.signal import resample_poly
        divisor = math.gcd(rate, RATE)
        copied = resample_poly(copied, rate // divisor, RATE // divisor).astype(np.float32, copy=False)
    data = np.repeat(copied[:, None], channels, axis=1)
    arguments = dict(device=int(device['index']), samplerate=rate,
                     blocksize=0, latency=.04,
                     extra_settings=sd.WasapiSettings(auto_convert=True)
                     if 'WASAPI' in device['hostapi'].upper() else None)
    return data, arguments


def play_preview(samples, selected, cancel=None, timeout_seconds=None):
    """Play one owned stream with a bounded wait and cooperative cancellation.

    Native device calls can themselves hang. The GUI separately bounds its
    wait and quarantines a still-running worker without calling the driver.
    """
    cancel = cancel if cancel is not None else threading.Event()
    duration = len(samples) / RATE
    timeout = float(timeout_seconds) if timeout_seconds is not None else duration + 4.
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Invalid preview timeout')
    deadline = time.monotonic() + timeout
    if cancel.is_set():
        return dict(cancelled=True)
    device = resolve_output_device(selected)
    data, arguments = preview_stream_data(samples, device)
    sd.check_output_settings(device=device['index'], samplerate=arguments['samplerate'],
                             channels=data.shape[1], dtype='float32',
                             extra_settings=arguments['extra_settings'])
    finished = threading.Event()
    offset = 0

    def callback(outdata, frames, timing, status):
        nonlocal offset
        outdata.fill(0)
        if cancel.is_set() or time.monotonic() >= deadline:
            raise sd.CallbackAbort
        count = min(frames, len(data) - offset)
        if count:
            outdata[:count] = data[offset:offset + count]
            offset += count
        if offset >= len(data):
            raise sd.CallbackStop

    stream = None
    try:
        if cancel.is_set():
            return dict(device, cancelled=True)
        stream = sd.OutputStream(channels=data.shape[1], dtype='float32',
                                 callback=callback, finished_callback=finished.set,
                                 **arguments)
        if not cancel.is_set():
            stream.start()
        while not finished.is_set() and not cancel.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('試聴の応答が制限時間内に返りませんでした。')
            finished.wait(min(.05, remaining))
        if not cancel.is_set() and offset < len(data):
            raise TimeoutError('試聴が録音の終わりに達する前に停止しました。')
    finally:
        if stream is not None:
            # Only this worker owns this stream. Never call global sd.stop().
            try:
                stream.abort()
            finally:
                stream.close()
    return device


class RecorderWindow:
    def __init__(self, root, recordings_root, plan, conversion_profile=None, *, recording_mode=None):
        self.root, self.recordings_root, self.plan = root, Path(recordings_root), plan
        self.recording_roots = {'source': self.recordings_root, 'paired': self.recordings_root / 'paired'}
        self.ruby_prompts = load_ruby_prompts(asset_root())
        self.session = None
        self.prompt = None
        self.preview = None
        self.converted_preview = None
        self.conversion_metadata = None
        self.conversion_profile = conversion_profile
        self.capture_profile = None
        self.capture_cancel = threading.Event()
        paired = recording_mode == 'paired' or (recording_mode is None and conversion_profile is not None)
        self.record_converted = tk.BooleanVar(value=paired)
        self.recordings_root = self.recording_roots['paired' if paired else 'source']
        self.conversion_label = tk.StringVar()
        self.device_used = None
        self.state = 'ready'
        self.events = queue.Queue(maxsize=16)
        self.stop = threading.Event()
        self.closed = False
        self.level = 0.0
        self.elapsed = 0.0
        self.countdown_until = None
        self.playing = False
        self.playback_job = None
        self.playback_generation = 0
        self.inputs, self.outputs = eligible_devices()
        self.input_label = tk.StringVar(value=self.inputs[0]['label'] if self.inputs else '')
        self.output_label = tk.StringVar(value='')
        self.status = tk.StringVar(value='マイクを確認し、「録音を開始」を押してください。まだ録音していません。')
        self.progress = tk.StringVar()
        self.prompt_text = tk.StringVar()
        self.metrics = tk.StringVar(value='録音中は入力レベルを表示します。')
        self.folder_text = tk.StringVar(value='保存先: ' + str(self.recordings_root))
        self._build()
        self._update_conversion_summary()
        self._show_next()
        root.bind('<space>', self._space)
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(50, self._poll)
        self._auto_resume()

    def _build(self):
        root = self.root
        root.title('こえスイッチ — 自分の声の学習用録音 0.1.8')
        root.geometry('940x760')
        root.minsize(900, 680)
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('TLabel', font=('Yu Gothic UI', 11))
        style.configure('TButton', font=('Yu Gothic UI', 11), padding=8)
        style.configure('Record.TButton', font=('Yu Gothic UI', 17, 'bold'), padding=14)
        canvas = tk.Canvas(root, highlightthickness=0)
        scrollbar = ttk.Scrollbar(root, orient='vertical', command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        canvas.pack(side='left', fill='both', expand=True)
        frame = ttk.Frame(canvas, padding=18)
        window_id = canvas.create_window((0, 0), window=frame, anchor='nw')
        frame.bind('<Configure>', lambda event: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>', lambda event: canvas.itemconfigure(window_id, width=event.width))
        frame.columnconfigure(1, weight=1)
        ttk.Label(frame, text='あなたの普段の声を録音します', font=('Yu Gothic UI', 19, 'bold')).grid(
            row=0, column=0, columnspan=3, sticky='w')
        ttk.Label(frame, text='木陰モノの原音と同じ文を表示します。いつもの高さ・話し方で読んでください。\n'
                  '「この録音を保存して次へ」で音声をPC内に保存します。',
                  foreground='#40546b').grid(row=1, column=0, columnspan=3, sticky='w', pady=(6, 12))
        ttk.Label(frame, text='入力マイク').grid(row=2, column=0, sticky='w', padx=(0, 12))
        self.input_combo = ttk.Combobox(frame, textvariable=self.input_label,
                                       values=[row['label'] for row in self.inputs], state='readonly')
        self.input_combo.grid(row=2, column=1, columnspan=2, sticky='ew', pady=5)
        ttk.Label(frame, text='試聴用ヘッドホン').grid(row=3, column=0, sticky='w', padx=(0, 12))
        self.output_combo = ttk.Combobox(frame, textvariable=self.output_label,
                                        values=[row['label'] for row in self.outputs], state='readonly')
        self.output_combo.grid(row=3, column=1, columnspan=2, sticky='ew', pady=5)
        ttk.Label(frame, text='試聴するときだけ選択。スピーカーからの回り込みを避け、ヘッドホンを使ってください。',
                  font=('Yu Gothic UI', 9)).grid(row=4, column=0, columnspan=3, sticky='w')
        conversion = ttk.Frame(frame)
        conversion.grid(row=5, column=0, columnspan=3, sticky='ew', pady=(9, 0))
        self.conversion_check = ttk.Checkbutton(conversion, text='変換後の声も録音する（専用フォルダー）',
            variable=self.record_converted, command=self._switch_recording_mode)
        self.conversion_check.grid(row=0, column=0, sticky='w')
        self.conversion_button = ttk.Button(conversion, text='変換設定を選ぶ', command=self.select_conversion_profile)
        self.conversion_button.grid(row=0, column=1, sticky='w', padx=(12, 0))
        ttk.Label(conversion, textvariable=self.conversion_label, font=('Yu Gothic UI', 9),
                  wraplength=830).grid(row=1, column=0, columnspan=2, sticky='w')
        ttk.Label(frame, textvariable=self.progress, font=('Yu Gothic UI', 12, 'bold'), wraplength=780).grid(
            row=6, column=0, columnspan=3, sticky='w', pady=(17, 6))
        prompt_frame = ttk.LabelFrame(frame, text='読み上げ文', padding=14)
        prompt_frame.grid(row=7, column=0, columnspan=3, sticky='nsew')
        frame.rowconfigure(7, weight=1)
        self.prompt_view = RubyPromptView(prompt_frame)
        self.prompt_view.pack(fill='both', expand=True)
        self.record_button = ttk.Button(frame, text='録音を開始（Space）', style='Record.TButton', command=self.toggle_record)
        self.record_button.grid(row=8, column=0, columnspan=3, sticky='ew', pady=(13, 8))
        actions = ttk.Frame(frame)
        actions.grid(row=9, column=0, columnspan=3, sticky='ew')
        for i in range(5):
            actions.columnconfigure(i, weight=1)
        self.keep_button = ttk.Button(actions, text='この録音を保存して次へ', command=self.keep)
        self.keep_button.grid(row=0, column=0, sticky='ew', padx=(0, 5))
        self.retry_button = ttk.Button(actions, text='録り直す', command=self.retry)
        self.retry_button.grid(row=0, column=1, sticky='ew', padx=5)
        self.play_button = ttk.Button(actions, text='地声を試聴', command=self.play)
        self.play_button.grid(row=0, column=2, sticky='ew', padx=5)
        self.play_converted_button = ttk.Button(actions, text='変換後を試聴', command=lambda: self.play(converted=True))
        self.play_converted_button.grid(row=0, column=3, sticky='ew', padx=5)
        self.skip_button = ttk.Button(actions, text='この文を後回しにする', command=self.skip)
        self.skip_button.grid(row=0, column=4, sticky='ew', padx=(5, 0))
        self.meter = ttk.Progressbar(frame, maximum=1)
        self.meter.grid(row=10, column=0, columnspan=3, sticky='ew', pady=(12, 4))
        ttk.Label(frame, textvariable=self.metrics, font=('Yu Gothic UI', 10)).grid(row=11, column=0, columnspan=3, sticky='w')
        ttk.Label(frame, textvariable=self.status, wraplength=880, foreground='#285c87').grid(
            row=12, column=0, columnspan=3, sticky='w', pady=(8, 5))
        bottom = ttk.Frame(frame)
        bottom.grid(row=13, column=0, columnspan=3, sticky='ew', pady=8)
        bottom.columnconfigure(0, weight=1)
        bottom.columnconfigure(1, weight=1)
        self.resume_button = ttk.Button(bottom, text='保存した録音を再開', command=self.resume)
        self.resume_button.grid(row=0, column=0, sticky='ew')
        self.extend_button = ttk.Button(bottom, text='追加収録へ（学習60文＋評価10文）', command=self.extend)
        self.extend_button.grid(row=0, column=1, sticky='ew', padx=(8, 0))
        self.additional_button = ttk.Button(bottom, text='別セッションで追加収録', command=self.create_additional)
        self.additional_button.grid(row=1, column=0, columnspan=2, sticky='ew', pady=(6, 0))
        ttk.Label(frame, textvariable=self.folder_text, font=('Yu Gothic UI', 9), wraplength=880).grid(
            row=14, column=0, columnspan=3, sticky='w')

    def select_conversion_profile(self):
        selected = filedialog.askopenfilename(parent=self.root, title='こえスイッチのsettings.jsonを選択',
            initialdir=self.conversion_profile.parent if self.conversion_profile else None,
            filetypes=(('こえスイッチの設定', '*.json'),))
        if selected:
            try:
                load_conversion_settings(Path(selected))
            except Exception as exc:
                self.status.set('変換設定を選べません: ' + str(exc))
                return
            self.conversion_profile = Path(selected)
            self._update_conversion_summary()
            if not self.record_converted.get():
                self.record_converted.set(True)
                self._switch_recording_mode()

    def _update_conversion_summary(self):
        if self.conversion_profile is None:
            self.conversion_label.set('こえスイッチの設定を選択してください。')
            return
        try:
            settings = load_conversion_settings(self.conversion_profile)
            summary = conversion_summary(settings)
            self.conversion_label.set(summary + '\n' + str(self.conversion_profile))
        except Exception as exc:
            self.conversion_label.set('変換設定を確認してください。' + str(exc))

    def _selected_recording_mode(self):
        return 'paired' if self.record_converted.get() else 'source'

    def _switch_recording_mode(self):
        if self.state != 'ready' or self.playing:
            return
        self.session = None
        self._clear_preview()
        self.recordings_root = self.recording_roots[self._selected_recording_mode()]
        self.folder_text.set('保存先: ' + str(self.recordings_root))
        self._show_next()
        self._auto_resume()

    def _ensure_session(self):
        if self.session is None:
            self.session = RecordingSession.create(self.recordings_root, self.plan,
                                                  recording_mode=self._selected_recording_mode())
            self.folder_text.set('保存先: ' + str(self.session.folder))
        if self.session.recording_mode != self._selected_recording_mode():
            raise ValueError('録音モードと保存先が一致しません。録音モードを選び直してください。')
        self.prompt = self.session.next_prompt()

    def _show_next(self):
        if self.session:
            self.prompt = self.session.next_prompt()
            rows = self.session.manifest['utterances']
        else:
            from core import selected_rows
            rows = [dict(row, status='pending') for row in selected_rows(self.plan)]
            self.prompt = rows[0]
        accepted = sum(row['status'] == 'accepted' for row in rows)
        batch = self.session.manifest.get('additional_batch') if self.session else None
        if batch:
            progress = session_progress(self.session)
            progress_text = f"これまで {progress['inherited']}文 ＋ 追加 {progress['new_saved']} / {progress['new_total']}文（全体 {accepted} / {len(rows)}文）"
        else:
            progress_text = f'保存済み {accepted} / {len(rows)}文'
        mode_text = '変換前後の収録' if self.record_converted.get() else '地声のみの収録'
        progress_text = mode_text + '　' + progress_text
        if self.prompt:
            label = '評価用（学習に入れません）' if self.prompt['split'] == 'heldout' else '学習用'
            self.progress.set(f"{progress_text}　{self.prompt['id']}　{label}")
            sentence = prompt_text_for_display(self.prompt['text'])
            self.prompt_text.set(sentence)
            self.prompt_view.set_spans(self.ruby_prompts.get(self.prompt['id'], [(sentence, None)]))
        else:
            self.progress.set('収録終了　' + progress_text)
            self.prompt_text.set('収録ありがとうございます。画面を閉じても保存した録音は残ります。')
            self.prompt_view.set_spans([(self.prompt_text.get(), None)])
            self.status.set('収録が終わりました。「後回し」の文は再開時に続けて録音できます。')
        self._controls()

    def _controls(self):
        idle = self.state in ('ready', 'review') and not self.playing
        review = self.state == 'review' and self.preview is not None
        ready = self.state == 'ready' and not self.playing
        self.input_combo.configure(state='readonly' if ready else 'disabled')
        self.conversion_check.configure(state='normal' if ready else 'disabled')
        self.conversion_button.configure(state='normal' if ready else 'disabled')
        self.output_combo.configure(state='readonly' if idle else 'disabled')
        record_available = self.prompt and self.state in ('ready', 'countdown', 'preparing', 'recording') and not self.playing
        self.record_button.configure(state='normal' if record_available else 'disabled')
        for button in (self.keep_button, self.retry_button):
            button.configure(state='normal' if review else 'disabled')
        if self.playing:
            self.play_button.configure(text='試聴を停止', state='normal')
        elif self._preview_worker_active():
            self.play_button.configure(text='試聴の停止待ち', state='disabled')
        else:
            self.play_button.configure(text='地声を試聴', state='normal' if review else 'disabled')
        paired_preview = review and self.converted_preview is not None and not self._preview_worker_active()
        self.play_converted_button.configure(state='normal' if paired_preview and not self.playing else 'disabled')
        for button in (self.skip_button, self.resume_button, self.extend_button):
            button.configure(state='normal' if idle else 'disabled')
        session = getattr(self, 'session', None)
        if session is not None and (session.manifest.get('extended') or len(session.manifest['utterances']) >= 70):
            self.extend_button.configure(state='disabled')
        additional = getattr(self, 'additional_button', None)
        if additional is not None:
            available = session is not None and any(row['status'] == 'accepted' for row in session.manifest['utterances'])
            additional.configure(state='normal' if idle and available else 'disabled')

    def _space(self, event):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox)):
            return
        self.toggle_record()
        return 'break'

    def _clear_preview(self):
        self.preview = None
        self.converted_preview = None
        self.conversion_metadata = None

    def toggle_record(self):
        if self.playing or not self.prompt:
            return
        if self.state == 'ready':
            self.capture_profile = self.conversion_profile if self.record_converted.get() else None
            if self.record_converted.get() and self.capture_profile is None:
                self.status.set('「変換設定を選ぶ」から、こえスイッチのsettings.jsonを選んでください。')
                return
            try:
                self._ensure_session()
                self.device_used = next(row for row in self.inputs if row['label'] == self.input_label.get())
            except Exception as exc:
                self.status.set('録音を準備できません: ' + str(exc))
                return
            self.state = 'countdown'
            self.countdown_until = time.monotonic() + 3
            self.record_button.configure(text='カウントダウンを取り消す（Space）')
            self.status.set('3秒後に録音します。まだ話さず、文を確認してください。')
        elif self.state == 'countdown':
            self.state = 'ready'
            self.countdown_until = None
            self.record_button.configure(text='録音を開始（Space）')
            self.status.set('録音開始を取り消しました。')
        elif self.state == 'preparing':
            self._cancel_conversion_capture()
        elif self.state == 'recording':
            self.stop.set()
            self.state = 'finishing'
            self.record_button.configure(text='語尾を保存中…')
            self.status.set('語尾を切らないよう、あと0.5秒録音しています。')
        self._controls()

    def _cancel_conversion_capture(self):
        self.capture_cancel.set()
        self.state = 'cancelling'
        self.record_button.configure(text='録音の準備を取り消し中…')
        self.status.set('録音の準備を取り消しています。')

    def _capture(self):
        try:
            with windows_audio_com():
                if getattr(self, 'capture_profile', None) is not None:
                    settings = load_conversion_settings(self.capture_profile)
                    self.device_used = resolve_input_device(self.device_used)
                    take = capture_converted(settings, self.device_used, self.stop, cancel=self.capture_cancel,
                        on_ready=lambda: self.events.put(('capture_ready', None)),
                        on_progress=self._capture_progress)
                    self.events.put(('captured_pair', take) if take is not None else ('capture_cancelled', None))
                else:
                    self._capture_audio()
        except Exception as exc:
            cancel = getattr(self, 'capture_cancel', None)
            self.events.put(('capture_cancelled', None) if cancel and cancel.is_set() else ('error', str(exc)))

    def _capture_progress(self, elapsed, peak):
        self.elapsed = elapsed
        self.level = min(1., peak)
        self.capture_peak = max(getattr(self, 'capture_peak', 0.), self.level)

    def _show_review(self, samples):
        self.preview = samples
        self.state = 'review'
        peak = float(np.max(np.abs(samples)))
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
        clipped = int(np.count_nonzero((samples >= 32767 / 32768) | (samples <= -1)))
        length = f'長さ {len(samples) / RATE:.1f}秒'
        warning = ' 地声に音割れがあります。マイクのゲインを下げて録り直してください。' if clipped else ''
        if self.converted_preview is None:
            self.metrics.set(f'{length}　入力ピーク {peak * 100:.1f}%　RMS {rms * 100:.1f}%　クリップ {clipped}サンプル')
            detail = '試聴して内容を確認できます。'
        else:
            converted_peak = float(np.max(np.abs(self.converted_preview)))
            self.metrics.set(f'{length}　地声ピーク {peak * 100:.1f}%　変換後ピーク {converted_peak * 100:.1f}%')
            detail = '地声と変換後を聴き比べられます。'
            if np.any((self.converted_preview >= 32767 / 32768) | (self.converted_preview <= -1)):
                warning += ' 変換後の音声に音割れがあります。'
        self.status.set(detail + ' 保存または録り直しを選んでください。' + warning)
        self.record_button.configure(text='内容を確認してください')

    def _recording_started(self):
        self.state = 'recording'
        self.record_button.configure(text='読み終えたら停止（Space）')
        self.status.set('録音中です。普段の声で読み、読み終わったら停止してください。最大30秒です。')

    def _capture_audio(self):
        blocks = queue.Queue(maxsize=8)
        overflow = threading.Event()
        buffer = CaptureBuffer()
        started = time.monotonic()
        stop_deadline = None

        def callback(indata, frames, timing, status):
            if status:
                overflow.set()
            try:
                blocks.put_nowait(indata[:, 0].copy())
            except queue.Full:
                overflow.set()

        diagnostic = dict(started_utc=utc_now(), selected=dict(self.device_used),
                          status='resolving', microphone_frames=0,
                          audio_saved=False, blocksize=0, latency_seconds=.04,
                          sample_rate=RATE, channels=1, dtype='float32')

        def report(stage, error=None):
            diagnostic.update(status=stage, updated_utc=utc_now(), microphone_frames=buffer.frames)
            if error is not None:
                diagnostic['error'] = str(error)
            session = getattr(self, 'session', None)
            if session is not None:
                try:
                    temporary = session.folder / 'capture-diagnostic.partial'
                    temporary.write_text(json.dumps(diagnostic, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                    temporary.replace(session.folder / 'capture-diagnostic.json')
                except OSError:
                    pass

        try:
            self.device_used = resolve_input_device(self.device_used)
            diagnostic['resolved'] = dict(self.device_used)
            diagnostic['wasapi_auto_convert'] = 'WASAPI' in self.device_used['hostapi'].upper()
            report('opening')
            arguments = input_stream_arguments(self.device_used)
            with sd.InputStream(**arguments, callback=callback) as stream:
                diagnostic['actual_stream_latency_seconds'] = getattr(stream, 'latency', None)
                report('recording')
                while True:
                    if self.stop.is_set() and stop_deadline is None:
                        stop_deadline = time.monotonic() + .5
                    if stop_deadline and time.monotonic() >= stop_deadline:
                        break
                    if time.monotonic() - started > MAX_SECONDS + 2:
                        raise RuntimeError('音声入力が進みませんでした。マイクを確認してください。')
                    try:
                        block = blocks.get(timeout=.05)
                    except queue.Empty:
                        continue
                    self._capture_progress(buffer.frames / RATE, float(np.max(np.abs(block))))
                    if not buffer.feed(block):
                        break
            if overflow.is_set():
                raise RuntimeError('録音中に音声の欠落がありました。ほかの音声アプリを停止して録り直してください。')
            samples = buffer.finish()
            if len(samples) < RATE * .25:
                raise RuntimeError('録音が短すぎます。もう一度録音してください。')
            diagnostic.update(peak=float(np.max(np.abs(samples))),
                              rms=float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))),
                              float_nonzero_count=int(np.count_nonzero(samples)),
                              pcm_nonzero_count=nonzero_pcm_samples(samples))
            if diagnostic['pcm_nonzero_count'] == 0:
                raise RuntimeError(SILENT_TAKE_MESSAGE)
            report('captured_in_memory')
            self.events.put(('captured', samples))
        except Exception as exc:
            report('failed', exc)
            identity = self.device_used
            self.events.put(('error', f"{identity.get('name', 'マイク')} / {identity.get('hostapi', 'API不明')}: {exc}"))

    def _poll(self):
        if self.closed:
            return
        if self.state == 'countdown' and self.countdown_until:
            remaining = self.countdown_until - time.monotonic()
            if remaining <= 0:
                self.countdown_until = None
                self.stop.clear()
                self.capture_cancel.clear()
                self.elapsed, self.level, self.capture_peak = 0., 0., 0.
                if self.capture_profile is None:
                    self._recording_started()
                else:
                    self.state = 'preparing'
                    self.record_button.configure(text='録音の準備を取り消す（Space）')
                    self.status.set('モデルとマイクを準備しています。「録音中」と表示されるまでお待ちください。')
                threading.Thread(target=self._capture, daemon=True, name='SourceRecorderAudio').start()
                self._controls()
            else:
                self.status.set(f'{int(np.ceil(remaining))}秒後に録音します。')
        if self.state in ('recording', 'finishing'):
            self.meter['value'] = self.level
            self.metrics.set(f'録音 {self.elapsed:.1f} / {MAX_SECONDS}秒　入力ピーク {self.level * 100:.0f}%')
            if self.state == 'recording' and self.elapsed >= 4 and getattr(self, 'capture_peak', 0.) <= .5 / 32768:
                self.status.set('まだ音声入力を検出していません。マイクのミュート・入力音量を確認し、停止して録り直せます。')
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == 'capture_ready' and self.state == 'preparing':
                    self._recording_started()
                elif kind in ('captured', 'captured_pair'):
                    if kind == 'captured_pair' and value is not None and not self.capture_cancel.is_set():
                        self.converted_preview = value.converted
                        self.conversion_metadata = value.metadata
                        self._show_review(value.raw)
                    elif kind == 'captured':
                        self._clear_preview()
                        self._show_review(value)
                    else:
                        self.state = 'ready'
                        self.record_button.configure(text='録音を開始（Space）')
                        self.status.set('録音の準備を取り消しました。')
                elif kind == 'capture_cancelled':
                    self.state = 'ready'
                    self.record_button.configure(text='録音を開始（Space）')
                    self.status.set('録音の準備を取り消しました。')
                elif kind == 'saved':
                    self._clear_preview()
                    self.state = 'ready'
                    self.record_button.configure(text='録音を開始（Space）')
                    self.status.set('PC内に保存しました。次の文を録音できます。')
                    self._show_next()
                elif kind == 'preview_finished':
                    self._finish_preview(value)
                elif kind == 'session_loaded':
                    self.session = value['session']
                    self._clear_preview()
                    self.state = 'ready'
                    self.record_button.configure(text='録音を開始（Space）')
                    if self.session is not None:
                        mode = self.session.recording_mode
                        self.record_converted.set(mode == 'paired')
                        self.recordings_root = self.session.root
                        self.recording_roots[mode] = self.recordings_root
                        self.folder_text.set('保存先: ' + str(self.session.folder))
                    self._show_next()
                    if self.session is not None:
                        saved = session_progress(self.session)['saved']
                        label = '変換前後' if self.session.recording_mode == 'paired' else '地声のみ'
                        self.status.set(value.get('message') or f'{label}の保存済み{saved}文を復元しました。続きの録音、または追加収録を選べます。')
                    else:
                        label = '変換前後の専用セッション' if self.record_converted.get() else '地声のみのセッション'
                        self.status.set(f'{label}を新しく始めます。マイクを確認し、「録音を開始」を押してください。')
                elif kind == 'session_error':
                    self.state = 'review' if self.preview is not None else 'ready'
                    self.status.set('録音フォルダーを開けません: ' + value)
                elif kind == 'error':
                    self.playing = False
                    self.state = 'review' if self.preview is not None else 'ready'
                    self.record_button.configure(text='録音を開始（Space）')
                    self.status.set('エラー: ' + value)
                self._controls()
        except queue.Empty:
            pass
        self._preview_watchdog()
        self.root.after(50, self._poll)

    def keep(self):
        if self.state != 'review' or self.preview is None:
            return
        self.stop_preview()
        self.state = 'saving'
        self._controls()
        device = {key: self.device_used[key] for key in ('name', 'hostapi')}
        paired = self.converted_preview is not None
        options = (dict(converted_samples=self.converted_preview, conversion=self.conversion_metadata) if paired else {})
        def work():
            try:
                self.session.save_take(self.prompt['id'], self.preview, device, **options)
                self.events.put(('saved', None))
            except Exception as exc:
                self.events.put(('error', str(exc)))
        threading.Thread(target=work, daemon=True, name='SourceRecorderSave').start()

    def retry(self):
        if self.state == 'review':
            self.stop_preview()
            self._clear_preview()
            self.state = 'ready'
            self.record_button.configure(text='録音を開始（Space）')
            self.status.set('保存せずに録音を破棄しました。同じ文を録り直せます。')
            self._controls()

    def play(self, *, converted=False):
        if self.playing:
            self.stop_preview()
            return
        samples = getattr(self, 'converted_preview', None) if converted else self.preview
        if self.state != 'review' or samples is None:
            return
        if self._preview_worker_active():
            self.status.set('出力機器の処理が終了していません。録音の保存・録り直しは可能です。試聴を再開するには録音ツールを開き直してください。')
            return
        device = next((row for row in self.outputs if row['label'] == self.output_label.get()), None)
        if not device:
            self.status.set('試聴用のヘッドホンを選んでください。')
            return
        samples = samples.copy()
        generation = getattr(self, 'playback_generation', 0) + 1
        self.playback_generation = generation
        job = dict(generation=generation, cancel=threading.Event(), ui_finished=False,
                   started=time.monotonic(),
                   deadline=time.monotonic() + len(samples) / RATE + 5., thread=None)
        self.playback_job = job
        self.playing = True
        def work():
            result = dict(generation=generation, error=None)
            try:
                with windows_audio_com():
                    play_preview(samples, device, cancel=job['cancel'],
                                 timeout_seconds=len(samples) / RATE + 4.)
            except Exception as exc:
                result['error'] = str(exc)
            result['cancelled'] = job['cancel'].is_set()
            self.events.put(('preview_finished', result))
        job['thread'] = threading.Thread(target=work, daemon=True, name='SourceRecorderPlayback')
        self._controls()
        self.status.set('試聴中です（この録音はPCに未保存）。「試聴を停止」で止められます。保存・録り直しも選べます。')
        job['thread'].start()

    def _preview_worker_active(self):
        job = getattr(self, 'playback_job', None)
        return bool(job and job.get('thread') is not None and job['thread'].is_alive())

    def stop_preview(self):
        job = getattr(self, 'playback_job', None)
        if job is not None:
            job['cancel'].set()
            job['ui_finished'] = True
        was_playing = self.playing
        self.playing = False
        if was_playing:
            self.status.set('試聴の停止を指示しました。録音は保持しています。保存または録り直しを選べます。')
        self._controls()

    def _finish_preview(self, result):
        job = getattr(self, 'playback_job', None)
        if not job or result['generation'] != job['generation'] or job['ui_finished']:
            return
        job['ui_finished'] = True
        self.playing = False
        if result.get('error'):
            self.status.set('試聴できません: ' + result['error'] + ' 録音は保持しています。保存・録り直しを選べます。')
        elif result.get('cancelled'):
            self.status.set('試聴を停止しました。録音は保持しています。')
        else:
            self.status.set('試聴が終わりました。保存または録り直しを選んでください。')

    def _preview_watchdog(self, now=None):
        job = getattr(self, 'playback_job', None)
        if not job:
            return
        if self.playing and (now if now is not None else time.monotonic()) >= job['deadline']:
            job['cancel'].set()
            job['ui_finished'] = True
            self.playing = False
            self.status.set('試聴の応答待ちを打ち切りました。録音は保持しています。保存・録り直しを選べます。出力処理が戻らない場合、試聴は再起動後に再開してください。')
            self._controls()
        elif not self.playing and not self._preview_worker_active():
            self.playback_job = None
            self._controls()
        elif self.playing:
            elapsed = max(0., (now if now is not None else time.monotonic()) - job['started'])
            self.status.set(f'試聴中 {elapsed:.1f}秒（この録音はPCに未保存）。「試聴を停止」で止められます。保存・録り直しも選べます。')

    def skip(self):
        if self.state not in ('ready', 'review') or not self.prompt:
            return
        try:
            self._ensure_session()
            self.session.skip(self.prompt['id'])
        except Exception as exc:
            self.status.set('この文を後回しにできません: ' + str(exc))
            return
        self.stop_preview()
        self._clear_preview()
        self.state = 'ready'
        self.record_button.configure(text='録音を開始（Space）')
        self._show_next()

    def resume(self):
        if self.state not in ('ready', 'review'):
            return
        folder = filedialog.askdirectory(parent=self.root, title='録音のmanifest.jsonがあるフォルダー',
                                         initialdir=self.recordings_root)
        if folder:
            if self.preview is not None and not messagebox.askyesno('未保存の録音', '未保存の録音を破棄し、選択した録音フォルダーを開きますか。', parent=self.root):
                return
            self.stop_preview()
            self.state = 'loading'
            self._controls()
            self.status.set('選択した録音フォルダーを確認しています。')
            def work():
                try:
                    # An explicit user-selected session may live outside the
                    # current root. Core validates paths and WAV hashes there.
                    selected = Path(folder)
                    session = RecordingSession.resume(selected, selected.parent, self.plan)
                    if session.recording_mode == 'mixed':
                        raise ValueError('地声のみと変換前後の録音が混在した旧セッションです。各モードの専用フォルダーを選んでください。')
                    for row in session.manifest['utterances']:
                        if row['status'] == 'skipped':
                            row['status'] = 'pending'
                    self.events.put(('session_loaded', dict(session=session)))
                except Exception as exc:
                    self.events.put(('session_error', str(exc)))
            threading.Thread(target=work, daemon=True, name='SourceRecorderResume').start()

    def _auto_resume(self):
        self.state = 'loading'
        self.status.set('保存済みの録音を確認しています。音声入力は開始しません。')
        self._controls()
        mode = self._selected_recording_mode()
        root = self.recordings_root
        def work():
            try:
                session = latest_recording_session(root, self.plan, recording_mode=mode)
                self.events.put(('session_loaded', dict(session=session)))
            except Exception as exc:
                self.events.put(('session_error', str(exc)))
        threading.Thread(target=work, daemon=True, name='SourceRecorderRestore').start()

    def create_additional(self):
        if self.state not in ('ready', 'review') or self.playing or self.session is None:
            return
        if self.preview is not None and not messagebox.askyesno('未保存の録音', '未保存の録音を破棄し、別セッションで新しい文を追加しますか。', parent=self.root):
            return
        self.stop_preview()
        parent = self.session
        self.state = 'loading'
        self.status.set('保存済みの録音を保持し、別フォルダーに追加収録を用意しています。')
        self._controls()
        def work():
            try:
                session = parent.create_additional()
                self.events.put(('session_loaded', dict(session=session,
                    message='別セッションに切り替えました。元の録音を保持し、未収録の新しい文から続けられます。')))
            except Exception as exc:
                self.events.put(('session_error', str(exc)))
        threading.Thread(target=work, daemon=True, name='SourceRecorderAdditional').start()

    def extend(self):
        try:
            self._ensure_session()
            self.session.extend()
            self._clear_preview()
            self.state = 'ready'
            self.record_button.configure(text='録音を開始（Space）')
            self.status.set('追加収録を選びました。最初の32文の区分は変更せず、合計70文へ増やします。')
            self._show_next()
        except Exception as exc:
            self.status.set('追加収録を準備できません: ' + str(exc))

    def close(self):
        if self.state == 'saving':
            self.status.set('保存が終わってから閉じてください。')
            return
        if self.state in ('recording', 'finishing'):
            self.stop.set()
            self.status.set('録音を停止しています。停止後に閉じてください。')
            return
        if self.state in ('preparing', 'cancelling'):
            self._cancel_conversion_capture()
            self._controls()
            return
        if self.preview is not None and not messagebox.askyesno('未保存の録音', '未保存の録音を破棄して閉じますか。', parent=self.root):
            return
        self.closed = True
        job = getattr(self, 'playback_job', None)
        if job:
            job['cancel'].set()
        self.root.destroy()


def check_hyperx_wasapi():
    """Explicit hardware probe for the packaged exe; count frames only."""
    result = dict(ok=False, frames=0, callbacks=0, status_callbacks=0,
                  waveform_saved=False)

    def callback(indata, frames, timing, status):
        result['frames'] += frames
        result['callbacks'] += 1
        result['status_callbacks'] += bool(status)

    def worker():
        try:
            with windows_audio_com():
                inputs, _ = eligible_devices()
                hyperx = [device for device in inputs if device['hostapi'] == 'Windows WASAPI'
                          and 'hyperx quadcast 2' in device['name'].lower()]
                if len(hyperx) != 1:
                    raise RuntimeError('Expected one HyperX QuadCast 2 WASAPI endpoint')
                device = resolve_input_device(hyperx[0])
                result['device'] = device
                with sd.InputStream(**input_stream_arguments(device), callback=callback):
                    time.sleep(.5)
            result['ok'] = result['frames'] > 0 and result['status_callbacks'] == 0
        except Exception as exc:
            result['error'] = str(exc)

    thread = threading.Thread(target=worker, daemon=True, name='SourceRecorderHardwareCheck')
    thread.start()
    thread.join(timeout=6)
    if thread.is_alive():
        return dict(ok=False, error='Audio worker timed out', waveform_saved=False)
    return result


def check_preview_silence(index):
    """Exercise the normal preview path on one explicit device with silence."""
    result = dict(ok=False, source_rate=RATE, source='generated silence', microphone_opened=False)

    def worker():
        try:
            with windows_audio_com():
                _, outputs = eligible_devices()
                device = next((row for row in outputs if row['index'] == index), None)
                if device is None:
                    raise ValueError('The requested playback device is unavailable')
                result['device'] = play_preview(np.zeros(RATE // 5, dtype=np.float32), device)
            result['ok'] = True
        except Exception as exc:
            result['error'] = str(exc)

    thread = threading.Thread(target=worker, daemon=True, name='SourceRecorderPreviewCheck')
    thread.start()
    thread.join(timeout=8)
    if thread.is_alive():
        return dict(ok=False, error='Playback worker timed out', microphone_opened=False)
    return result


def check_conversion(profile):
    """Verify the complete converter with generated samples and no devices."""
    result = dict(ok=False, microphone_opened=False, output_opened=False, source='generated harmonics')
    engine = None
    try:
        from engine_factory import create_engine
        settings = load_conversion_settings(profile)
        engine = create_engine(settings, int(settings['block_factor']))
        frames = engine.chunk_size
        time_axis = np.arange(frames * 80, dtype=np.float32) / RATE
        generated = (.08 * np.sin(2 * np.pi * 150 * time_axis)
                     + .025 * np.sin(2 * np.pi * 300 * time_axis)).astype(np.float32)
        output_peak = 0.
        for start in range(0, len(generated), frames):
            converted = engine.process(generated[start:start + frames])
            if converted.shape != (frames,) or not np.isfinite(converted).all():
                raise RuntimeError('変換音声の形式が正しくありません。')
            output_peak = max(output_peak, float(np.max(np.abs(converted))))
        if output_peak <= 1e-6:
            raise RuntimeError('生成したテスト音声の変換結果が無音です。')
        result.update(ok=True, sample_rate=engine.sample_rate, output_peak=output_peak,
                      profile=str(Path(profile).resolve()), settings=settings)
    except Exception as exc:
        result['error'] = str(exc)
    finally:
        if engine is not None:
            engine.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings-root', type=Path)
    parser.add_argument('--settings', type=Path, help='use this KoeSwitch settings.json for converted recordings')
    parser.add_argument('--recording-mode', choices=('source', 'paired'),
                        help='select the source collection or a separate paired collection')
    parser.add_argument('--check-conversion', type=Path, metavar='REPORT',
                        help='verify the selected conversion profile using generated samples without audio devices')
    parser.add_argument('--check-sessions', action='store_true',
                        help='also validate and report the selected saved session without opening audio devices')
    parser.add_argument('--self-check', action='store_true', help='validate packaged resources without opening a microphone')
    parser.add_argument('--self-check-report', type=Path, help='write the no-audio self-check result to this new JSON file')
    parser.add_argument('--check-hyperx-wasapi', type=Path,
                        help='explicitly open HyperX for 0.5 seconds, count frames and save only a JSON report')
    parser.add_argument('--check-preview-silence', nargs=2, metavar=('OUTPUT_INDEX', 'REPORT'),
                        help='play 0.2 seconds of generated silence on the given device and report its format')
    args = parser.parse_args()
    if args.check_conversion:
        if args.settings is None:
            parser.error('--check-conversion requires --settings')
        with args.check_conversion.open('x', encoding='utf-8') as report:
            result = check_conversion(args.settings)
            json.dump(result, report, ensure_ascii=False, indent=2)
        return 0 if result['ok'] else 1
    if args.check_preview_silence:
        index, path = args.check_preview_silence
        with Path(path).open('x', encoding='utf-8') as report:
            result = check_preview_silence(int(index))
            json.dump(result, report, ensure_ascii=False, indent=2)
        return 0 if result['ok'] else 1
    if args.check_hyperx_wasapi:
        with args.check_hyperx_wasapi.open('x', encoding='utf-8') as report:
            result = check_hyperx_wasapi()
            json.dump(result, report, ensure_ascii=False, indent=2)
        return 0 if result['ok'] else 1
    plan = json.loads((asset_root() / 'prompts.json').read_text(encoding='utf-8'))
    recordings = args.recordings_root or default_recordings_root()
    profile = args.settings
    mode = args.recording_mode or ('paired' if profile is not None else 'source')
    if args.self_check or args.self_check_report or args.check_sessions:
        from core import selected_rows
        selected = selected_rows(plan)
        result = dict(ok=True, prompts=len(plan['utterances']), pilot=len(selected),
                      train=sum(row['split'] == 'train' for row in selected),
                      heldout=sum(row['split'] == 'heldout' for row in selected), microphone_opened=False)
        ruby_prompts = load_ruby_prompts(asset_root())
        result['ruby_prompts'] = len(ruby_prompts)
        result['ruby_spans'] = sum(bool(reading) for spans in ruby_prompts.values()
                                   for base, reading in spans)
        mode_root = recordings / 'paired' if mode == 'paired' else recordings
        result['recording_mode'] = mode
        result['recordings_root'] = str(mode_root)
        if args.check_sessions:
            session = latest_recording_session(mode_root, plan, recording_mode=mode)
            result['selected_session'] = (dict(folder=str(session.folder), **session_progress(session))
                                          if session is not None else None)
        payload = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
        if args.self_check_report:
            with args.self_check_report.open('x', encoding='utf-8') as report:
                report.write(payload)
        if sys.stdout is not None:
            print(payload, end='')
        return 0
    root = tk.Tk()
    RecorderWindow(root, recordings, plan, args.settings or default_conversion_profile(),
                   recording_mode=args.recording_mode)
    root.mainloop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

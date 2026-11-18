"""Japanese microphone recorder for private, paired source-speaker adaptation."""
from __future__ import annotations

import argparse
import json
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

from core import CaptureBuffer, MAX_SECONDS, RATE, RecordingSession, utc_now


def asset_root():
    if getattr(sys, 'frozen', False):
        return Path(sys._MEIPASS) / 'recorder'
    return Path(__file__).resolve().parent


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


class RecorderWindow:
    def __init__(self, root, recordings_root, plan):
        self.root, self.recordings_root, self.plan = root, Path(recordings_root), plan
        self.session = None
        self.prompt = None
        self.preview = None
        self.device_used = None
        self.state = 'ready'
        self.events = queue.Queue(maxsize=16)
        self.stop = threading.Event()
        self.closed = False
        self.level = 0.0
        self.elapsed = 0.0
        self.countdown_until = None
        self.playing = False
        self.inputs, self.outputs = eligible_devices()
        self.input_label = tk.StringVar(value=self.inputs[0]['label'] if self.inputs else '')
        self.output_label = tk.StringVar(value='')
        self.status = tk.StringVar(value='マイクを確認し、「録音を開始」を押してください。まだ録音していません。')
        self.progress = tk.StringVar()
        self.prompt_text = tk.StringVar()
        self.metrics = tk.StringVar(value='録音中は入力レベルを表示します。')
        self.folder_text = tk.StringVar(value='保存先: ' + str(self.recordings_root))
        self._build()
        self._show_next()
        root.bind('<space>', self._space)
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(50, self._poll)

    def _build(self):
        root = self.root
        root.title('こえスイッチ — 自分の声の学習用録音 0.1.1')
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
        ttk.Label(frame, text='女声をまねず、いつもの高さ・話し方で読んでください。\n'
                  '録音は「この録音を保存」でPC内に保存します。自動アップロードはしません。',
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
        ttk.Label(frame, textvariable=self.progress, font=('Yu Gothic UI', 12, 'bold')).grid(
            row=5, column=0, columnspan=3, sticky='w', pady=(17, 6))
        prompt_frame = ttk.LabelFrame(frame, text='読み上げ文', padding=14)
        prompt_frame.grid(row=6, column=0, columnspan=3, sticky='nsew')
        frame.rowconfigure(6, weight=1)
        ttk.Label(prompt_frame, textvariable=self.prompt_text, font=('Yu Gothic UI', 18),
                  wraplength=820, justify='left').pack(fill='both', expand=True)
        self.record_button = ttk.Button(frame, text='録音を開始（Space）', style='Record.TButton', command=self.toggle_record)
        self.record_button.grid(row=7, column=0, columnspan=3, sticky='ew', pady=(13, 8))
        actions = ttk.Frame(frame)
        actions.grid(row=8, column=0, columnspan=3, sticky='ew')
        for i in range(4):
            actions.columnconfigure(i, weight=1)
        self.keep_button = ttk.Button(actions, text='この録音を保存して次へ', command=self.keep)
        self.keep_button.grid(row=0, column=0, sticky='ew', padx=(0, 5))
        self.retry_button = ttk.Button(actions, text='録り直す', command=self.retry)
        self.retry_button.grid(row=0, column=1, sticky='ew', padx=5)
        self.play_button = ttk.Button(actions, text='録音を試聴', command=self.play)
        self.play_button.grid(row=0, column=2, sticky='ew', padx=5)
        self.skip_button = ttk.Button(actions, text='この文を後回しにする', command=self.skip)
        self.skip_button.grid(row=0, column=3, sticky='ew', padx=(5, 0))
        self.meter = ttk.Progressbar(frame, maximum=1)
        self.meter.grid(row=9, column=0, columnspan=3, sticky='ew', pady=(12, 4))
        ttk.Label(frame, textvariable=self.metrics, font=('Yu Gothic UI', 10)).grid(row=10, column=0, columnspan=3, sticky='w')
        ttk.Label(frame, textvariable=self.status, wraplength=880, foreground='#285c87').grid(
            row=11, column=0, columnspan=3, sticky='w', pady=(8, 5))
        bottom = ttk.Frame(frame)
        bottom.grid(row=12, column=0, columnspan=3, sticky='ew', pady=8)
        self.resume_button = ttk.Button(bottom, text='保存した録音を再開', command=self.resume)
        self.resume_button.pack(side='left')
        self.extend_button = ttk.Button(bottom, text='追加収録へ（学習60文＋評価10文）', command=self.extend)
        self.extend_button.pack(side='left', padx=10)
        ttk.Label(frame, textvariable=self.folder_text, font=('Yu Gothic UI', 9), wraplength=880).grid(
            row=13, column=0, columnspan=3, sticky='w')

    def _ensure_session(self):
        if self.session is None:
            self.session = RecordingSession.create(self.recordings_root, self.plan)
            self.folder_text.set('保存先: ' + str(self.session.folder))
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
        if self.prompt:
            label = '評価用（学習に入れません）' if self.prompt['split'] == 'heldout' else '学習用'
            self.progress.set(f"保存済み {accepted} / {len(rows)}文　{self.prompt['id']}　{label}")
            self.prompt_text.set(self.prompt['text'])
        else:
            self.progress.set(f'収録終了　保存済み {accepted} / {len(rows)}文')
            self.prompt_text.set('収録ありがとうございます。画面を閉じても保存した録音は残ります。')
            self.status.set('収録が終わりました。「後回し」の文は再開時に続けて録音できます。')
        self._controls()

    def _controls(self):
        idle = self.state in ('ready', 'review') and not self.playing
        review = self.state == 'review' and self.preview is not None and not self.playing
        self.input_combo.configure(state='readonly' if self.state == 'ready' and not self.playing else 'disabled')
        self.output_combo.configure(state='readonly' if idle else 'disabled')
        self.record_button.configure(state='normal' if self.prompt and self.state in ('ready', 'countdown', 'recording') and not self.playing else 'disabled')
        for button in (self.keep_button, self.retry_button, self.play_button):
            button.configure(state='normal' if review else 'disabled')
        for button in (self.skip_button, self.resume_button, self.extend_button):
            button.configure(state='normal' if idle else 'disabled')

    def _space(self, event):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox)):
            return
        self.toggle_record()
        return 'break'

    def toggle_record(self):
        if self.playing or not self.prompt:
            return
        if self.state == 'ready':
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
        elif self.state == 'recording':
            self.stop.set()
            self.state = 'finishing'
            self.record_button.configure(text='語尾を保存中…')
            self.status.set('語尾を切らないよう、あと0.5秒録音しています。')
        self._controls()

    def _capture(self):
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
                    self.level = min(1., float(np.max(np.abs(block))))
                    self.elapsed = buffer.frames / RATE
                    if not buffer.feed(block):
                        break
            if overflow.is_set():
                raise RuntimeError('録音中に音声の欠落がありました。ほかの音声アプリを停止して録り直してください。')
            samples = buffer.finish()
            if len(samples) < RATE * .25:
                raise RuntimeError('録音が短すぎます。もう一度録音してください。')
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
                self.state = 'recording'
                self.stop.clear()
                self.elapsed, self.level = 0., 0.
                self.record_button.configure(text='読み終えたら停止（Space）')
                self.status.set('録音中です。普段の声で読み、読み終わったら停止してください。最大30秒です。')
                threading.Thread(target=self._capture, daemon=True, name='SourceRecorderAudio').start()
                self._controls()
            else:
                self.status.set(f'{int(np.ceil(remaining))}秒後に録音します。')
        if self.state in ('recording', 'finishing'):
            self.meter['value'] = self.level
            self.metrics.set(f'録音 {self.elapsed:.1f} / {MAX_SECONDS}秒　入力ピーク {self.level * 100:.0f}%')
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == 'captured':
                    self.preview = value
                    self.state = 'review'
                    peak = float(np.max(np.abs(value)))
                    rms = float(np.sqrt(np.mean(value.astype(np.float64) ** 2)))
                    clipped = int(np.count_nonzero((value >= 32767 / 32768) | (value <= -1)))
                    self.metrics.set(f'長さ {len(value) / RATE:.1f}秒　ピーク {peak * 100:.1f}%　RMS {rms * 100:.1f}%　クリップ {clipped}サンプル')
                    warning = ' 音割れがあります。マイクのゲインを下げて録り直すことを勧めます。' if clipped else ''
                    self.status.set('まだファイルには保存していません。内容を確認して保存、または録り直してください。' + warning)
                    self.record_button.configure(text='内容を確認してください')
                elif kind == 'saved':
                    self.preview = None
                    self.state = 'ready'
                    self.record_button.configure(text='録音を開始（Space）')
                    self.status.set('PC内に保存しました。次の文を録音できます。')
                    self._show_next()
                elif kind == 'played':
                    self.playing = False
                    self.status.set('試聴が終わりました。保存または録り直しを選んでください。')
                elif kind == 'error':
                    self.playing = False
                    self.state = 'review' if self.preview is not None else 'ready'
                    self.record_button.configure(text='録音を開始（Space）')
                    self.status.set('エラー: ' + value)
                self._controls()
        except queue.Empty:
            pass
        self.root.after(50, self._poll)

    def keep(self):
        if self.state != 'review' or self.preview is None:
            return
        self.state = 'saving'
        self._controls()
        def work():
            try:
                self.session.save_take(self.prompt['id'], self.preview,
                                       {key: self.device_used[key] for key in ('name', 'hostapi')})
                self.events.put(('saved', None))
            except Exception as exc:
                self.events.put(('error', str(exc)))
        threading.Thread(target=work, daemon=True, name='SourceRecorderSave').start()

    def retry(self):
        if self.state == 'review':
            self.preview = None
            self.state = 'ready'
            self.record_button.configure(text='録音を開始（Space）')
            self.status.set('保存せずに録音を破棄しました。同じ文を録り直せます。')
            self._controls()

    def play(self):
        if self.state != 'review' or self.preview is None or self.playing:
            return
        device = next((row for row in self.outputs if row['label'] == self.output_label.get()), None)
        if not device:
            self.status.set('試聴用のヘッドホンを選んでください。')
            return
        self.playing = True
        self._controls()
        def work():
            try:
                sd.play(self.preview, samplerate=RATE, device=device['index'], blocking=True)
                self.events.put(('played', None))
            except Exception as exc:
                self.events.put(('error', str(exc)))
        threading.Thread(target=work, daemon=True, name='SourceRecorderPlayback').start()

    def skip(self):
        if self.state not in ('ready', 'review') or not self.prompt:
            return
        self._ensure_session()
        self.session.skip(self.prompt['id'])
        self.preview = None
        self.state = 'ready'
        self.record_button.configure(text='録音を開始（Space）')
        self._show_next()

    def resume(self):
        if self.state not in ('ready', 'review'):
            return
        folder = filedialog.askdirectory(parent=self.root, title='録音のmanifest.jsonがあるフォルダー',
                                         initialdir=self.recordings_root)
        if folder:
            try:
                self.session = RecordingSession.resume(folder, self.recordings_root, self.plan)
                # Skipped prompts are explicitly restored on user-requested resume.
                for row in self.session.manifest['utterances']:
                    if row['status'] == 'skipped':
                        row['status'] = 'pending'
                self.preview = None
                self.state = 'ready'
                self.folder_text.set('保存先: ' + str(self.session.folder))
                self.record_button.configure(text='録音を開始（Space）')
                self._show_next()
            except Exception as exc:
                self.status.set('再開できません: ' + str(exc))

    def extend(self):
        try:
            self._ensure_session()
            self.session.extend()
            self.preview = None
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
        if self.preview is not None and not messagebox.askyesno('未保存の録音', '未保存の録音を破棄して閉じますか。', parent=self.root):
            return
        self.closed = True
        sd.stop()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings-root', type=Path)
    parser.add_argument('--self-check', action='store_true', help='validate packaged resources without opening a microphone')
    parser.add_argument('--self-check-report', type=Path, help='write the no-audio self-check result to this new JSON file')
    args = parser.parse_args()
    plan = json.loads((asset_root() / 'prompts.json').read_text(encoding='utf-8'))
    if args.self_check or args.self_check_report:
        from core import selected_rows
        selected = selected_rows(plan)
        result = dict(ok=True, prompts=len(plan['utterances']), pilot=len(selected),
                      train=sum(row['split'] == 'train' for row in selected),
                      heldout=sum(row['split'] == 'heldout' for row in selected), microphone_opened=False)
        payload = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
        if args.self_check_report:
            with args.self_check_report.open('x', encoding='utf-8') as report:
                report.write(payload)
        if sys.stdout is not None:
            print(payload, end='')
        return 0
    recordings = args.recordings_root or (
        Path(sys.executable).resolve().parent / 'recordings' if getattr(sys, 'frozen', False)
        else Path(__file__).resolve().parents[1] / 'recordings')
    root = tk.Tk()
    RecorderWindow(root, recordings, plan)
    root.mainloop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

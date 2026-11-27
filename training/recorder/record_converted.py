"""Record a matched microphone/converted take through the live converter."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from audio import AudioController, enumerate_devices
from settings import find_device
from converted_take import ConvertedTake
from core import prompt_text_for_display, validated_prompt_rows

DEFAULT_PROMPT = 'EMOTION100_024'
CONVERSION_KEYS = (
    'engine_type', 'model_dir', 'beatrice_plugin', 'beatrice_model', 'beatrice_voice',
    'pitch_shift', 'formant_shift', 'intonation_intensity', 'vq_neighbors', 'tail_protection',
    'clarity_mode', 'keyboard_suppression', 'soften_treble', 'block_factor',
    'device_latency_ms', 'input_queue_blocks',
)


def recording_setup(settings_path, prompt_id):
    saved = json.loads(settings_path.read_text(encoding='utf-8'))
    if not isinstance(saved, dict) or saved.get('engine_type') != 'beatrice':
        raise ValueError('木陰モノのBeatrice設定を保存したsettings.jsonを指定してください。')
    settings = {key: saved[key] for key in CONVERSION_KEYS if key in saved}
    for key in ('beatrice_plugin', 'beatrice_model'):
        path = settings_path.parent / settings.get(key, '')
        if not path.is_file():
            raise ValueError(f'Beatriceのファイルが見つかりません。{path}')
        settings[key] = str(path.resolve())

    devices = enumerate_devices()
    index = find_device(devices, saved.get('input_device'))
    if index is None or not devices[index]['max_input_channels']:
        raise ValueError('保存設定の入力マイクが見つかりません。接続を確認してください。')
    microphone = devices[index]
    settings['input_device'] = microphone['id']

    plan = json.loads(Path(__file__).with_name('prompts.json').read_text(encoding='utf-8'))
    prompts = {row['id']: row for row in validated_prompt_rows(plan)}
    if prompt_id not in prompts:
        raise ValueError(f'読み上げ文のIDが見つかりません。{prompt_id}')
    prompt = dict(prompts[prompt_id], target_corpus_id=plan['target_corpus_id'],
                  target_archive_sha256=plan['target_archive_sha256'])
    prompt['text'] = prompt_text_for_display(prompt['text'])
    return settings, microphone, prompt


def record(settings, microphone, prompt, seconds, stop, events):
    controller = AudioController()
    take = ConvertedTake(seconds)
    ready = threading.Event()
    recording = threading.Event()
    previous_sequence = None
    interrupted = False

    def accept(source, converted, sequence):
        nonlocal previous_sequence, interrupted
        ready.set()
        if recording.is_set() and not take.done:
            if previous_sequence is not None and sequence != previous_sequence + 1:
                interrupted = True
            previous_sequence = sequence
            take.offer(source, converted)

    def check_running():
        if not controller.running:
            raise RuntimeError(controller.error or '音声変換が停止しました。')

    try:
        controller.start(settings, record_pair=accept)
        limit = time.monotonic() + 3
        while not stop.is_set() and not ready.wait(.05):
            check_running()
            if time.monotonic() >= limit:
                raise RuntimeError('マイクから変換音声が届きません。')
        for left in range(3, 0, -1):
            if stop.is_set():
                return None
            check_running()
            events.put(('status', f'{left}秒後に録音を開始します。'))
            if stop.wait(1):
                return None

        limit = time.monotonic() + seconds + 3
        events.put(('status', '録音中。表示された文を普段の声で一度読んでください。'))
        recording.set()
        while not take.done:
            if stop.wait(.1):
                return None
            check_running()
            if time.monotonic() >= limit:
                raise RuntimeError('音声が途切れ、録音を完了できませんでした。')
        final = controller.snapshot()
    finally:
        controller.stop()

    if stop.is_set():
        return None
    stats = {'dropped_input': int(interrupted)}
    for key in ('engine_name', 'model_delay_estimate_ms', 'enhancement_delay_ms',
                'keyboard_filter_delay_ms', 'device_input_ms'):
        stats[key] = final[key]
    events.put(('status', '録音を確認して保存しています。'))
    return take.save(ROOT / 'training' / 'recordings', prompt=prompt,
                     microphone=microphone, settings=settings, stats=stats)


class RecordingWindow:
    def __init__(self, root, settings, microphone, prompt, seconds):
        self.root = root
        self.take_args = settings, microphone, prompt, seconds
        self.events = queue.SimpleQueue()
        self.stop = threading.Event()
        self.active = False
        self.closing = False
        root.title('こえスイッチ — 変換音声の録音')
        root.minsize(530, 250)
        root.protocol('WM_DELETE_WINDOW', self.close)
        body = ttk.Frame(root, padding=22)
        body.pack(fill='both', expand=True)
        ttk.Label(body, text=microphone['name'], font=('Yu Gothic UI', 10)).pack(anchor='w')
        ttk.Label(body, text=prompt['text'], font=('Yu Gothic UI', 18, 'bold'),
                  wraplength=560).pack(anchor='w', pady=(12, 9))
        ttk.Label(body, text=f'３秒の合図のあとに読み上げてください。録音は{seconds:g}秒で終了します。',
                  font=('Yu Gothic UI', 10), wraplength=560).pack(anchor='w')
        self.status = tk.StringVar(value='地声と変換後の音声を同時に録音し、このPCに保存します。')
        ttk.Label(body, textvariable=self.status, font=('Yu Gothic UI', 10),
                  wraplength=560).pack(anchor='w', pady=(12, 14))
        self.button = ttk.Button(body, text='録音を開始', command=self.toggle)
        self.button.pack(anchor='w')
        root.after(50, self.poll)

    def toggle(self):
        if self.active:
            self.stop.set()
            self.button.state(['disabled'])
            self.status.set('録音を中止しています。')
            return
        self.active = True
        self.stop.clear()
        self.status.set('モデルとマイクを準備しています。')
        self.button.configure(text='録音を中止')
        threading.Thread(target=self.run_take, name='Converted-take', daemon=True).start()

    def run_take(self):
        try:
            saved = record(*self.take_args, self.stop, self.events)
            if saved:
                print(f'Saved: {saved}', flush=True)
            self.events.put(('done', f'保存しました。{saved.name}' if saved else '録音を中止しました。'))
        except Exception as exc:
            print(f'Recording error: {exc}', file=sys.stderr, flush=True)
            self.events.put(('done', str(exc)))

    def poll(self):
        try:
            while True:
                kind, message = self.events.get_nowait()
                if kind == 'done':
                    self.active = False
                    if self.closing:
                        self.root.destroy()
                        return
                    self.button.configure(text='録音を開始')
                    self.button.state(['!disabled'])
                    self.status.set(message)
                elif not self.stop.is_set():
                    self.status.set(message)
        except queue.Empty:
            pass
        self.root.after(50, self.poll)

    def close(self):
        self.closing = True
        if self.active:
            self.toggle()
        else:
            self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--prompt-id', default=DEFAULT_PROMPT)
    parser.add_argument('--seconds', type=float, default=8)
    args = parser.parse_args()
    if not 3 <= args.seconds <= 30:
        parser.error('--seconds must be between 3 and 30')
    config = recording_setup(args.settings.resolve(), args.prompt_id)
    root = tk.Tk()
    RecordingWindow(root, *config, args.seconds)
    root.update_idletasks()
    x = max(0, (root.winfo_screenwidth() - root.winfo_width()) // 2)
    y = max(0, (root.winfo_screenheight() - root.winfo_height()) // 2)
    root.geometry(f'+{x}+{y}')
    root.attributes('-topmost', True)
    root.after(5000, lambda: root.attributes('-topmost', False))
    print(f'Recording window ready: {config[2]["id"]}', flush=True)
    root.mainloop()


if __name__ == '__main__':
    main()

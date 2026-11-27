"""Japanese Tk desktop interface. Audio and model work never runs on Tk's thread."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import queue
import re
import threading
import time
import tomllib
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

from settings import app_dir, device_identity, find_device, load_settings, save_settings, wasapi_output_aliases


LOGGER = logging.getLogger(__name__)
ENGINE_LABELS = {"beatrice": "Beatrice 日本語向け", "llvc": "LLVC 初期モデル"}
VOICE_OPTIONS = ((1, "ID 1  つくよみちゃん（コーパス）"),
                 (0, "ID 0  つくよみちゃん（UTAU）"),
                 (2, "ID 2  刻鳴時雨"), (3, "ID 3  OLUNE"))
VQ_OPTIONS = ((0, "切"), (2, "弱"), (4, "標準"), (8, "強"))
INTONATION_OPTIONS = tuple(f"{percent}%" for percent in range(50, 121, 10))
CLARITY_OPTIONS = (("off", "切"), ("balanced", "標準"), ("strong", "強"))
BEATRICE_TERMS = "https://prj-beatrice.com/2.0.0-rc.0-official-model-1-terms"
BEATRICE_FILES = ("phone_extractor.bin", "pitch_estimator.bin", "waveform_generator.bin",
                  "embedding_setter.bin", "speaker_embeddings.bin")


def read_beatrice_voices(path):
    """Read bounded model metadata without importing the separate GPL VST host."""
    path = Path(path)
    try:
        with path.open("rb") as stream:
            payload = stream.read(1024 * 1024 + 1)
        if len(payload) > 1024 * 1024:
            raise ValueError("TOMLは1MB以内にしてください。")
        config = tomllib.loads(payload.decode("utf-8"))
        model = config.get("model")
        if not isinstance(model, dict) or model.get("version") != "2.0.0-rc.0":
            raise ValueError("Beatrice 2.0.0-rc.0形式のモデルを選択してください。")
        voices = config.get("voice")
        if not isinstance(voices, dict) or not voices:
            raise ValueError("モデルに変換先の声がありません。")
        names = {}
        for key, voice in voices.items():
            if not re.fullmatch(r"0|[1-9][0-9]{0,9}", key) or not isinstance(voice, dict):
                raise ValueError("モデルの話者IDまたは声の設定が正しくありません。")
            identifier = int(key)
            if identifier > 2147483647:
                raise ValueError("モデルの話者IDがVST3の対応範囲を超えています。")
            name = voice.get("name", "")
            if not isinstance(name, str):
                raise ValueError("モデルの声の名前が正しくありません。")
            names[identifier] = " ".join(name.split())
        # Preserve the established order and Japanese labels for official model 1.
        if names == {0: "つくよみちゃん (UTAU)", 1: "つくよみちゃん (コーパス)",
                     2: "刻鳴時雨", 3: "OLUNE"}:
            return VOICE_OPTIONS
        return tuple((identifier, f"ID {identifier}" + (f"  {name}" if name else ""))
                     for identifier, name in sorted(names.items()))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"モデルのTOMLを読み取れません: {exc}") from exc


def _configure_logging():
    # Frozen main redirects stderr to logs/error.log before the GUI is created.
    # Keep our handler local so importing this module does not configure callers.
    if not LOGGER.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(threadName)s %(message)s"))
        LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False


def _diagnostic_value(value):
    """Keep diagnostics scalar-only: no audio buffers or sample data are saved."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _diagnostic_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        # Configuration uses small collections. Never serialize arbitrary buffers.
        return [_diagnostic_value(item) for item in value] if len(value) <= 32 else f"<{type(value).__name__}: omitted>"
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return _diagnostic_value(value.item())
        except (TypeError, ValueError):
            pass
    return f"<{type(value).__name__}: omitted>"


class GlobalMonitorHotkey:
    """Register a real Windows global shortcut, pumping messages off the GUI thread."""

    def __init__(self, events: queue.Queue):
        self.events = events
        self.thread_id = 0
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self._run, name="MonitorHotkey", daemon=True)
        self.thread.start()

    def _run(self):
        if os.name != "nt":
            self.events.put(("hotkey", False))
            return
        user32 = ctypes.windll.user32
        self.thread_id = ctypes.windll.kernel32.GetCurrentThreadId()
        # Create the message queue before publishing registration status.
        msg = wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)
        registered = bool(user32.RegisterHotKey(None, 1, 0x0001 | 0x0002 | 0x4000, ord("M")))
        self.events.put(("hotkey", registered))
        if not registered:
            return
        try:
            while not self.closed.is_set() and user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == 0x0312:
                    self.events.put(("toggle", None))
        finally:
            user32.UnregisterHotKey(None, 1)

    def close(self):
        self.closed.set()
        if os.name == "nt" and self.thread_id:
            ctypes.windll.user32.PostThreadMessageW(self.thread_id, 0x0012, 0, 0)


class VoiceChangerWindow:
    def __init__(self, root: tk.Tk, controller=None):
        _configure_logging()
        if controller is None:
            from audio import AudioController
            controller = AudioController()
        self.root = root
        self.controller = controller
        self.events: queue.Queue = queue.Queue()
        self.audio_action_lock = threading.Lock()
        self.saved, load_error = load_settings()
        self.devices: list[dict] = []
        self.device_lists: dict[str, list[dict]] = {}
        self.busy = False
        self.running = False
        self.closing = False
        self.last_toggle = 0.0
        self.save_job = None
        self.latest_error = ""
        self._last_snapshot = {}
        self._diagnostics_last_write = 0.0
        self._diagnostics_last_error = ""
        self._snapshot_last_error = ""
        self.setup_active = False
        self._beatrice_metadata_error = ""
        self._installation = self._read_installation()
        engine = self.saved.get("engine_type")
        if engine not in ENGINE_LABELS:
            # Fresh installs show the Japanese engine and its setup controls.
            # Existing pre-0.2 preferences retain their original LLVC behavior.
            engine = "llvc" if self.saved else "beatrice"
        self.engine_type = tk.StringVar(value=engine)
        self.engine_label = tk.StringVar(value=ENGINE_LABELS[engine])
        self.engine_caption = tk.StringVar()
        self.beatrice_plugin = tk.StringVar(value=self._resolve_asset(self.saved.get("beatrice_plugin") or self._installation.get("plugin", "")))
        self.beatrice_model = tk.StringVar(value=self._resolve_asset(self.saved.get("beatrice_model") or self._installation.get("model", "")))
        voice = self.saved.get("beatrice_voice", 1)
        self.beatrice_voice = tk.IntVar(value=voice if isinstance(voice, int) and not isinstance(voice, bool) and voice >= 0 else 1)
        self.voice_options = VOICE_OPTIONS
        self.voice_label = tk.StringVar()
        self.pitch_shift = tk.DoubleVar(value=self._number("pitch_shift", 7, -24, 24))
        self.formant_shift = tk.DoubleVar(value=self._number("formant_shift", 0, -2, 2))
        intonation = round(self._number("intonation_intensity", 1.0, .5, 1.2), 1)
        self.intonation_label = tk.StringVar(value=f"{intonation:.0%}")
        vq_neighbors = self.saved.get("vq_neighbors", 0)
        self.vq_neighbors = tk.IntVar(value=vq_neighbors if vq_neighbors in (0, 2, 4, 8) else 0)
        self.vq_label = tk.StringVar(value=dict(VQ_OPTIONS)[self.vq_neighbors.get()])
        self.tail_protection = tk.BooleanVar(value=bool(self.saved.get("tail_protection", True)))
        clarity_mode = self.saved.get("clarity_mode", "off")
        self.clarity_mode = tk.StringVar(value=clarity_mode if isinstance(clarity_mode, str) and clarity_mode in dict(CLARITY_OPTIONS) else "off")
        self.clarity_label = tk.StringVar(value=dict(CLARITY_OPTIONS)[self.clarity_mode.get()])
        self.keyboard_suppression = tk.BooleanVar(value=self.saved.get("keyboard_suppression") is True)
        self.vocal_fry_suppression = tk.BooleanVar(value=self.saved.get("vocal_fry_suppression") is True)
        self.soften_treble = tk.BooleanVar(value=self.saved.get("soften_treble") is True)
        saved_model = Path(str(self.saved.get("model_dir", "models")))
        if not saved_model.is_absolute():
            saved_model = app_dir() / saved_model
        self.model_path = tk.StringVar(value=str(saved_model))
        self.monitor_enabled = tk.BooleanVar(value=bool(self.saved.get("monitor_enabled", False)))
        self.call_gain = tk.DoubleVar(value=self._number("call_gain", 1, 0, 2))
        self.monitor_gain = tk.DoubleVar(value=self._number("monitor_gain", .65, 0, 2))
        factor = self.saved.get("block_factor", 1 if engine == "beatrice" else 2)
        latency = self.saved.get("device_latency_ms", 20)
        queue_blocks = self.saved.get("input_queue_blocks", 2)
        output_buffer = self.saved.get("output_buffer_ms", 20)
        self.block_factor = tk.StringVar(value=str(factor if factor in (1, 2, 4) else 2))
        self.device_latency = tk.StringVar(value=str(int(latency) if latency in (10, 20, 40, 80) else 20))
        self.queue_blocks = tk.StringVar(value=str(queue_blocks if queue_blocks in (1, 2, 3) else 2))
        self.output_buffer = tk.StringVar(value=str(int(output_buffer) if output_buffer in (0, 10, 20, 40, 80) else 20))
        self.status = tk.StringVar(value="停止中 — 機器を選び「変換を開始」を押してください")
        self.route_note = tk.StringVar(value="通話への女声送信と、自分用モニターを別々に制御します。")
        self.error = tk.StringVar(value=load_error or "")
        self.performance = tk.StringVar(value="AI推論: —    入力待ち: —    ソフト内経過: —")
        self.engine_status = tk.StringVar(value="CPU方式 — モデルの遅延と入出力を含む遅延は別に扱います")
        self.denoise_status = tk.StringVar(value="ノイズ抑制: 計測値なし")
        self.buffers = tk.StringVar(value="出力待ち: —    機器バッファー: —")
        self.loss = tk.StringVar(value="破棄ブロック: 入力 0 / 通話 0 / モニター 0    出力欠落: 0")
        self.hotkey_note = tk.StringVar(value="ショートカットを登録中…")
        self.output_peak_text = tk.StringVar(value="出力ピーク 通話 — / 自分 —")
        self.input_level_text = tk.StringVar(value="入力RMS（現在） — / 今回の入力ピーク —（デジタル値）")
        self.voice_diagnostic_text = tk.StringVar(value="変換を開始してから測定できます。音声は保存しません。")
        self._voice_countdown = None
        self._voice_diagnostic_active = False
        self._voice_diagnostic_saved = None
        self._build()
        self._refresh_beatrice_voices()
        self._update_engine_panel()
        self.refresh_devices(initial=True)
        self._update_monitor_button()
        self.hotkey = GlobalMonitorHotkey(self.events)
        root.bind("<F8>", self._local_toggle)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self._poll)

    def _read_installation(self):
        path = app_dir() / "external" / "beatrice" / "installation.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) and data.get("plugin") and data.get("model") else {}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            LOGGER.exception("Reading Beatrice installation manifest failed")
            return {}

    def _resolve_asset(self, value):
        if not value:
            return ""
        path = Path(str(value))
        return str(path if path.is_absolute() else app_dir() / path)

    def _number(self, key, default, minimum, maximum):
        try:
            value = float(self.saved.get(key, default))
            return min(maximum, max(minimum, value)) if math.isfinite(value) else default
        except (TypeError, ValueError, OverflowError):
            return default

    def _build(self):
        root = self.root
        root.title("こえスイッチ 0.3.9 — リアルタイムAI女声変換")
        # Keep the controls usable on a 1080p screen with Windows display scaling.
        root.geometry("1000x880")
        root.minsize(900, 720)
        root.configure(bg="#f2f5f9")
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f2f5f9")
        style.configure("TLabel", background="#f2f5f9", font=("Yu Gothic UI", 10))
        style.configure("TButton", font=("Yu Gothic UI", 10), padding=7)
        style.configure("TLabelframe", background="#f2f5f9")
        style.configure("TLabelframe.Label", background="#f2f5f9", font=("Yu Gothic UI", 11, "bold"))
        style.configure("TCombobox", padding=5, font=("Yu Gothic UI", 10))
        style.configure("TCheckbutton", background="#f2f5f9")
        style.configure("Horizontal.TProgressbar", troughcolor="#dfe5ed", background="#21a77d")
        canvas = tk.Canvas(root, bg="#f2f5f9", highlightthickness=0)
        scrollbar = ttk.Scrollbar(root, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        outer = ttk.Frame(canvas, padding=(24, 18))
        inner = canvas.create_window((0, 0), window=outer, anchor="nw")
        outer.bind("<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(inner, width=event.width))
        root.bind("<MouseWheel>", lambda event: canvas.yview_scroll(-int(event.delta / 120), "units") if event.widget.winfo_class() not in ("TCombobox", "TScale") else None)
        ttk.Label(outer, text="こえスイッチ", font=("Yu Gothic UI", 24, "bold"), foreground="#172544").pack(anchor="w")
        ttk.Label(outer, textvariable=self.engine_caption, foreground="#586780").pack(anchor="w", pady=(0, 12))

        actions = ttk.Frame(outer)
        actions.pack(fill="x")
        self.start_button = tk.Button(actions, text="▶  変換を開始", font=("Yu Gothic UI", 19, "bold"), height=2,
                                      bg="#295bc4", fg="white", activebackground="#214ba4", activeforeground="white",
                                      relief="flat", bd=0, cursor="hand2", command=self.toggle_start)
        self.start_button.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.monitor_button = tk.Button(actions, font=("Yu Gothic UI", 17, "bold"), height=2, relief="flat", bd=0,
                                        cursor="hand2", command=self.toggle_monitor)
        self.monitor_button.pack(side="left", fill="x", expand=True, padx=(8, 0))
        ttk.Label(outer, textvariable=self.status, font=("Yu Gothic UI", 11, "bold"), foreground="#172544").pack(anchor="w", pady=(10, 0))
        ttk.Label(outer, textvariable=self.route_note, foreground="#586780").pack(anchor="w", pady=(3, 0))
        ttk.Label(outer, textvariable=self.hotkey_note, foreground="#586780").pack(anchor="w", pady=(2, 8))

        devices = ttk.LabelFrame(outer, text="音声の経路", padding=12)
        devices.pack(fill="x", pady=(0, 10))
        devices.columnconfigure(1, weight=1)

        def scroll_device_row(event):
            canvas.yview_scroll(-int(event.delta / 120), "units")
            return "break"

        self.combos = {}
        for row, (key, label) in enumerate((("input", "① 入力マイク"), ("output", "② 通話用の出力先"), ("monitor", "③ 自分用ヘッドホン"))):
            ttk.Label(devices, text=label, width=21).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=3)
            combo = ttk.Combobox(devices, state="readonly")
            combo.grid(row=row, column=1, sticky="ew", pady=3)
            combo.bind("<<ComboboxSelected>>", lambda event: self._schedule_save())
            combo.bind("<MouseWheel>", scroll_device_row)
            self.combos[key] = combo
        self.refresh_button = ttk.Button(devices, text="機器を再検出", command=self.refresh_devices)
        self.refresh_button.grid(row=0, column=2, rowspan=2, padx=(10, 0))
        ttk.Label(devices, text="仮想ケーブル使用時: ② CABLE Input → Discordの入力デバイス: CABLE Output", foreground="#586780").grid(row=3, column=0, columnspan=3, sticky="w", pady=(7, 0))

        levels = ttk.LabelFrame(outer, text="音量", padding=12)
        levels.pack(fill="x", pady=(0, 10))
        levels.columnconfigure(1, weight=1)
        for row, (label, variable) in enumerate((("通話へ送る音量", self.call_gain), ("自分用モニター音量", self.monitor_gain))):
            ttk.Label(levels, text=label, width=21).grid(row=row, column=0, sticky="w")
            ttk.Scale(levels, from_=0, to=2, variable=variable, command=self._gains_changed).grid(row=row, column=1, sticky="ew", padx=(0, 12), pady=4)
            number = ttk.Label(levels, width=6)
            number.grid(row=row, column=2, sticky="e")
            variable.trace_add("write", lambda *args, v=variable, widget=number: widget.configure(text=f"{v.get() * 100:.0f}%"))
            number.configure(text=f"{variable.get() * 100:.0f}%")
        ttk.Label(levels, text="入力音量", width=21).grid(row=2, column=0, sticky="w")
        self.meter = ttk.Progressbar(levels, maximum=1, mode="determinate")
        self.meter.grid(row=2, column=1, sticky="ew", padx=(0, 12), pady=(6, 0))
        self.peak_label = ttk.Label(levels, text="—", width=6)
        self.peak_label.grid(row=2, column=2)
        ttk.Label(levels, textvariable=self.input_level_text, foreground="#586780").grid(row=3, column=0, columnspan=3, sticky="w", pady=(6, 0))
        self.output_peak_label = ttk.Label(levels, textvariable=self.output_peak_text, foreground="#586780")
        self.output_peak_label.grid(row=4, column=0, columnspan=3, sticky="w", pady=(4, 0))
        self.voice_diagnostic_button = ttk.Button(levels, text="声と音量を測る（17秒）",
                                                  command=self.start_voice_diagnostic, state="disabled")
        self.voice_diagnostic_button.grid(row=5, column=0, sticky="w", pady=(9, 0))
        ttk.Label(levels, textvariable=self.voice_diagnostic_text, foreground="#586780",
                  wraplength=640).grid(row=5, column=1, columnspan=2, sticky="w", pady=(9, 0))

        tuning = ttk.LabelFrame(outer, text="モデル・遅延の調整（停止中に変更）", padding=12)
        tuning.pack(fill="x", pady=(0, 10))
        tuning.columnconfigure(1, weight=1)
        ttk.Label(tuning, text="変換エンジン", width=21).grid(row=0, column=0, sticky="w")
        self.engine_combo = ttk.Combobox(tuning, textvariable=self.engine_label,
                                         values=list(ENGINE_LABELS.values()), state="readonly")
        self.engine_combo.grid(row=0, column=1, columnspan=2, sticky="ew")
        self.engine_combo.bind("<<ComboboxSelected>>", self._engine_changed)

        self.llvc_frame = ttk.Frame(tuning)
        self.llvc_frame.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        self.llvc_frame.columnconfigure(1, weight=1)
        ttk.Label(self.llvc_frame, text="LLVCモデルフォルダー", width=21).grid(row=0, column=0, sticky="w")
        self.model_entry = ttk.Entry(self.llvc_frame, textvariable=self.model_path)
        self.model_entry.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        self.model_button = ttk.Button(self.llvc_frame, text="選択", command=self.select_model)
        self.model_button.grid(row=0, column=2)

        self.beatrice_frame = ttk.Frame(tuning)
        self.beatrice_frame.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        self.beatrice_frame.columnconfigure(1, weight=1)
        self.beatrice_file_widgets = []
        for row, (label, variable, key) in enumerate((("Beatrice VST3ファイル", self.beatrice_plugin, "plugin"),
                                                     ("日本語モデルのTOML", self.beatrice_model, "model"))):
            ttk.Label(self.beatrice_frame, text=label, width=21).grid(row=row, column=0, sticky="w", pady=2)
            entry = ttk.Entry(self.beatrice_frame, textvariable=variable)
            entry.grid(row=row, column=1, sticky="ew", padx=(0, 8), pady=2)
            entry.bind("<FocusOut>", self._beatrice_model_changed if key == "model" else lambda event: self._schedule_save())
            button = ttk.Button(self.beatrice_frame, text="選択", command=lambda kind=key: self.select_beatrice_file(kind))
            button.grid(row=row, column=2, pady=2)
            self.beatrice_file_widgets.extend((entry, button))
        ttk.Label(self.beatrice_frame, text="変換先の声", width=21).grid(row=2, column=0, sticky="w", pady=3)
        self.voice_combo = ttk.Combobox(self.beatrice_frame, textvariable=self.voice_label,
                                       values=[label for _, label in self.voice_options], state="readonly")
        self.voice_combo.grid(row=2, column=1, columnspan=2, sticky="ew", pady=3)
        self.voice_combo.bind("<<ComboboxSelected>>", self._voice_changed)
        self.voice_sliders = []
        for row, (label, variable, low, high) in enumerate((("声の高さ（半音）", self.pitch_shift, -24, 24),
                                                          ("声の響き（半音）", self.formant_shift, -2, 2)), start=3):
            ttk.Label(self.beatrice_frame, text=label, width=21).grid(row=row, column=0, sticky="w")
            slider = ttk.Scale(self.beatrice_frame, from_=low, to=high, variable=variable,
                               command=lambda value: self._schedule_save())
            slider.grid(row=row, column=1, sticky="ew", padx=(0, 8), pady=3)
            self.voice_sliders.append(slider)
            value_label = ttk.Label(self.beatrice_frame, width=7)
            value_label.grid(row=row, column=2)
            variable.trace_add("write", lambda *args, var=variable, widget=value_label: widget.configure(text=f"{var.get():+.1f}"))
            value_label.configure(text=f"{variable.get():+.1f}")
        ttk.Label(self.beatrice_frame, text="抑揚の幅", width=21).grid(row=5, column=0, sticky="w", pady=3)
        self.intonation_combo = ttk.Combobox(self.beatrice_frame, textvariable=self.intonation_label,
                                            values=INTONATION_OPTIONS, state="readonly", width=8)
        self.intonation_combo.grid(row=5, column=1, sticky="w", pady=3)
        self.intonation_combo.bind("<<ComboboxSelected>>", lambda event: self._schedule_save())
        ttk.Label(self.beatrice_frame, text="AI声質補正", width=21).grid(row=6, column=0, sticky="w", pady=3)
        self.vq_combo = ttk.Combobox(self.beatrice_frame, textvariable=self.vq_label,
                                    values=[label for _, label in VQ_OPTIONS], state="readonly", width=8)
        self.vq_combo.grid(row=6, column=1, sticky="w", pady=3)
        self.vq_combo.bind("<<ComboboxSelected>>", self._vq_changed)
        self.tail_check = ttk.Checkbutton(self.beatrice_frame, text="語尾を保つ", variable=self.tail_protection,
                                          command=self._schedule_save)
        self.tail_check.grid(row=6, column=2, sticky="w", pady=3)
        ttk.Label(self.beatrice_frame, text="声質補正の効果は声・話者によって異なります。停止中に切り替えて聴き比べてください。",
                  foreground="#586780", wraplength=850).grid(row=7, column=0, columnspan=3, sticky="w", pady=(2, 0))
        ttk.Label(self.beatrice_frame, text="サー音の抑制（試験）", width=21).grid(row=8, column=0, sticky="w", pady=(7, 3))
        self.clarity_combo = ttk.Combobox(self.beatrice_frame, textvariable=self.clarity_label,
                                         values=[label for _, label in CLARITY_OPTIONS], state="readonly", width=8)
        self.clarity_combo.grid(row=8, column=1, sticky="w", pady=(7, 3))
        self.clarity_combo.bind("<<ComboboxSelected>>", self._clarity_changed)
        ttk.Label(self.beatrice_frame,
                  text="本人試聴で機械感が増す場合があり、初期値は切です。標準・強は停止中に選んで比較できます。",
                  foreground="#586780", wraplength=850).grid(row=9, column=0, columnspan=3, sticky="w", pady=(2, 0))
        filters = ttk.Frame(self.beatrice_frame)
        filters.grid(row=10, column=0, columnspan=3, sticky="w", pady=(7, 0))
        self.keyboard_check = ttk.Checkbutton(filters, text="キー音を抑える（マイク入力）",
                                              variable=self.keyboard_suppression, command=self._schedule_save)
        self.keyboard_check.pack(side="left")
        self.vocal_fry_check = ttk.Checkbutton(filters, text="エッジ音を抑える（マイク入力）",
                                               variable=self.vocal_fry_suppression, command=self._schedule_save)
        self.vocal_fry_check.pack(side="left", padx=(16, 0))
        self.treble_check = ttk.Checkbutton(filters, text="高音の刺さりをやわらげる",
                                            variable=self.soften_treble, command=self._schedule_save)
        self.treble_check.pack(side="left", padx=(16, 0))
        ttk.Label(self.beatrice_frame,
                  text="キー音抑制は20 msのバッファーを追加します。話し声に重なったキー音は残る場合があります。",
                  foreground="#586780", wraplength=850).grid(row=11, column=0, columnspan=3, sticky="w", pady=(2, 0))
        preparation = ttk.Frame(self.beatrice_frame)
        preparation.grid(row=12, column=0, columnspan=3, sticky="w", pady=(7, 2))
        self.setup_button = ttk.Button(preparation, text="規約を確認してモデル取得", command=self.prepare_beatrice)
        self.setup_button.pack(side="left")
        ttk.Button(preparation, text="公式利用規約", command=lambda: webbrowser.open(BEATRICE_TERMS)).pack(side="left", padx=(8, 0))
        ttk.Label(self.beatrice_frame,
                  text="公式VST・モデルをこのPCに取得します。モデルの再配布は禁止されています。\nつくよみちゃん音声は、人への批判・攻撃、政治・宗教等への賛否の呼びかけ、刺激の強い表現の無区分公開、再利用素材としての公開に使えません。",
                  foreground="#586780", wraplength=850).grid(row=13, column=0, columnspan=3, sticky="w", pady=(2, 0))
        tuning_row = ttk.Frame(tuning)
        tuning_row.grid(row=2, column=0, columnspan=3, sticky="w", pady=(10, 0))
        self.tuning_widgets = []
        for column, (label, variable, options, width) in enumerate((("音声をまとめる長さ", self.block_factor, ("1", "2", "4"), 4),
                                                                  ("機器バッファー目標 ms", self.device_latency, ("10", "20", "40", "80"), 5),
                                                                  ("入力待ち上限 ブロック", self.queue_blocks, ("1", "2", "3"), 4))):
            ttk.Label(tuning_row, text=label).pack(side="left", padx=(0 if column == 0 else 16, 6))
            combo = ttk.Combobox(tuning_row, textvariable=variable, values=options, width=width, state="readonly")
            combo.pack(side="left")
            combo.bind("<<ComboboxSelected>>", lambda event: self._schedule_save())
            self.tuning_widgets.append(combo)
        playback_row = ttk.Frame(tuning)
        playback_row.grid(row=3, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Label(playback_row, text="再生の余裕 ms").pack(side="left", padx=(0, 6))
        self.output_buffer_combo = ttk.Combobox(playback_row, textvariable=self.output_buffer,
                                                values=("0", "10", "20", "40", "80"), width=5, state="readonly")
        self.output_buffer_combo.pack(side="left")
        self.output_buffer_combo.bind("<<ComboboxSelected>>", lambda event: self._schedule_save())
        self.tuning_widgets.append(self.output_buffer_combo)
        ttk.Label(playback_row, text="大きいほど音切れを抑えやすく、遅れが増えます。", foreground="#586780").pack(side="left", padx=(12, 0))
        ttk.Label(tuning, text="1 = 13 ms / 2 = 26 ms / 4 = 52 ms。音切れ時は長く、遅延を減らすなら短くします。", foreground="#586780").grid(row=4, column=0, columnspan=3, sticky="w", pady=(6, 0))

        stats = ttk.LabelFrame(outer, text="稼働状況と遅延", padding=12)
        stats.pack(fill="x")
        ttk.Label(stats, textvariable=self.performance).pack(anchor="w")
        ttk.Label(stats, textvariable=self.engine_status, foreground="#586780").pack(anchor="w", pady=(3, 0))
        ttk.Label(stats, textvariable=self.denoise_status, foreground="#586780", wraplength=880).pack(anchor="w", pady=(3, 0))
        ttk.Label(stats, textvariable=self.buffers).pack(anchor="w", pady=(3, 0))
        ttk.Label(stats, textvariable=self.loss).pack(anchor="w", pady=(3, 0))
        ttk.Label(stats, text="口元から耳までの全体遅延: 未測定（上の数値は全体遅延ではありません）", foreground="#8c5b17").pack(anchor="w", pady=(5, 0))
        ttk.Label(outer, textvariable=self.error, foreground="#b32634", wraplength=920).pack(anchor="w", fill="x", pady=(8, 0))
        footer = ttk.Frame(outer)
        footer.pack(fill="x", pady=(8, 0))
        ttk.Label(footer, text="変換失敗時は通話出力を停止します。ヘッドホンを使用してください。", foreground="#586780").pack(side="left")
        ttk.Button(footer, text="使い方", command=self.show_help).pack(side="right")

    def refresh_devices(self, initial=False):
        if self.running or self.busy:
            return
        previous = {}
        for key, combo in self.combos.items():
            index = combo.current()
            choices = self.device_lists.get(key, [])
            previous[key] = device_identity(choices[index]) if 0 <= index < len(choices) else self.saved.get(f"{key}_device")
        try:
            self.devices = list(self.controller.enumerate_devices())
        except Exception as exc:
            LOGGER.exception("Audio device enumeration failed")
            self.error.set(f"音声機器を検出できません: {exc}")
            return
        aliases = wasapi_output_aliases(self.devices)
        by_id = {int(d.get("id", d.get("index", -1))): d for d in self.devices}
        missing = []
        for key, combo in self.combos.items():
            channel_key = "max_input_channels" if key == "input" else "max_output_channels"
            choices = [d for d in self.devices if d.get(channel_key, 0) > 0]
            selected = previous[key]
            if key != "input" and aliases:
                original = find_device(choices, selected)
                if original is not None:
                    source = choices[original]
                    alias = aliases.get(int(source.get("id", source.get("index", -1))))
                    if alias is not None:
                        selected = device_identity(by_id[alias])
                choices = [d for d in choices if int(d.get("id", d.get("index", -1))) not in aliases]
            choices.sort(key=lambda d: ("wasapi" not in str(d.get("hostapi_name", d.get("hostapi", ""))).lower(), int(d.get("id", d.get("index", 0)))))
            self.device_lists[key] = choices
            combo["values"] = [f"{d.get('name', '?')}  [{d.get('hostapi_name', d.get('hostapi', '?'))}]" for d in choices]
            index = find_device(choices, selected)
            if index is not None:
                combo.current(index)
            elif selected:
                combo.set("")
                missing.append({"input": "入力マイク", "output": "通話用出力", "monitor": "ヘッドホン"}[key])
            elif key == "output":
                cable = next((i for i, d in enumerate(choices) if "CABLE Input" in d.get("name", "")), None)
                if cable is not None:
                    combo.current(cable)
            else:
                combo.set("")
        if missing:
            self.error.set("保存された機器が見つかりません。再選択してください: " + " / ".join(missing))
        elif not initial:
            self.error.set("機器を再検出しました。使用する機器を確認してください。")

    def select_model(self):
        path = filedialog.askdirectory(parent=self.root, title="G_500000.pth と config.json のあるフォルダー", initialdir=self.model_path.get())
        if path:
            self.model_path.set(path)
            self._schedule_save()

    def _engine_changed(self, event=None):
        if self.running or self.busy:
            self.engine_label.set(ENGINE_LABELS[self.engine_type.get()])
            return
        engine = next((key for key, label in ENGINE_LABELS.items() if label == self.engine_label.get()), "llvc")
        if engine != self.engine_type.get():
            self.engine_type.set(engine)
            self.block_factor.set("1" if engine == "beatrice" else "2")
        self._update_engine_panel()
        self._schedule_save()

    def _update_engine_panel(self):
        if self.engine_type.get() == "beatrice":
            self.llvc_frame.grid_remove()
            self.beatrice_frame.grid()
            self.engine_caption.set("Beatrice 日本語向け / CPU・48kHz / PC内で変換 / CUDA不要")
        else:
            self.beatrice_frame.grid_remove()
            self.llvc_frame.grid()
            self.engine_caption.set("LLVC 初期モデル（英語で学習・16kHz） / CPU / PC内で変換 / CUDA不要")

    def _voice_changed(self, event=None):
        index = self.voice_combo.current()
        if 0 <= index < len(self.voice_options):
            self.beatrice_voice.set(self.voice_options[index][0])
            self._schedule_save()

    def _refresh_beatrice_voices(self, strict=False):
        path = self.beatrice_model.get().strip()
        try:
            # Do not stat configured paths before reading: Windows can raise
            # PermissionError from is_file() itself. The bounded reader turns
            # missing/unreadable TOML files into recoverable GUI errors.
            options = read_beatrice_voices(path) if path or strict else VOICE_OPTIONS
        except ValueError as exc:
            self.voice_options = ()
            self.voice_combo.configure(values=())
            self.voice_label.set("モデルを確認してください")
            self._beatrice_metadata_error = str(exc)
            self.error.set(self._beatrice_metadata_error)
            if strict:
                raise
            return
        if self._beatrice_metadata_error and self.error.get() == self._beatrice_metadata_error:
            self.error.set("")
        self._beatrice_metadata_error = ""
        self.voice_options = options
        identifiers = dict(options)
        selected = self.beatrice_voice.get()
        if selected not in identifiers:
            selected = options[0][0]
            self.beatrice_voice.set(selected)
        self.voice_combo.configure(values=[label for _, label in options])
        self.voice_label.set(identifiers[selected])

    def _beatrice_model_changed(self, event=None):
        if not self.running and not self.busy:
            self._refresh_beatrice_voices()
            self._schedule_save()

    def _vq_changed(self, event=None):
        index = self.vq_combo.current()
        if 0 <= index < len(VQ_OPTIONS):
            self.vq_neighbors.set(VQ_OPTIONS[index][0])
            self._schedule_save()

    def _clarity_changed(self, event=None):
        index = self.clarity_combo.current()
        if 0 <= index < len(CLARITY_OPTIONS):
            self.clarity_mode.set(CLARITY_OPTIONS[index][0])
            self._schedule_save()

    def select_beatrice_file(self, kind):
        variable = self.beatrice_plugin if kind == "plugin" else self.beatrice_model
        types = [("Beatrice VST3", "*.vst3 *.dll"), ("すべてのファイル", "*.*")] if kind == "plugin" else [("モデル設定", "*.toml")]
        current = Path(variable.get()) if variable.get() else app_dir()
        try:
            if current.is_file():
                initial = current.parent
            elif current.is_dir():
                initial = current
            else:
                initial = current.parent if current.parent.is_dir() else app_dir()
        except OSError:
            # An inaccessible previous model must not prevent choosing another.
            initial = app_dir()
        path = filedialog.askopenfilename(parent=self.root,
                title="Beatrice VST3の実体ファイル" if kind == "plugin" else "日本語モデルのTOMLを選択",
                initialdir=str(initial), filetypes=types)
        if path:
            variable.set(path)
            if kind == "model":
                self._refresh_beatrice_voices()
            self._schedule_save()

    def prepare_beatrice(self):
        if self.busy or self.running or self.closing:
            return
        self.setup_active = True
        self.error.set("")
        self.status.set("公式配布元からBeatriceと日本語モデルを取得しています…")
        self._set_busy(True)
        self._write_diagnostics(force=True)
        LOGGER.info("Downloading official Beatrice assets for local use; terms=%s", BEATRICE_TERMS)
        def setup():
            try:
                from setup_beatrice import install
                def progress(*values):
                    if values:
                        self.events.put(("setup_progress", str(values[-1])))
                manifest = install(app_dir(), progress_callback=progress)
                self.events.put(("model_ready", manifest))
            except Exception as exc:
                LOGGER.exception("Preparing Japanese Beatrice model failed")
                self.events.put(("setup_failure", str(exc)))
        # Model acquisition is independent from live audio's lifecycle lock.
        threading.Thread(target=setup, name="Beatrice-Setup", daemon=True).start()

    def _collect_settings(self, validate=False):
        result = {
            "model_dir": self.model_path.get().strip(),
            "engine_type": self.engine_type.get(),
            "beatrice_plugin": self.beatrice_plugin.get().strip(),
            "beatrice_model": self.beatrice_model.get().strip(),
            "beatrice_voice": self.beatrice_voice.get(),
            "pitch_shift": round(self.pitch_shift.get(), 2),
            "formant_shift": round(self.formant_shift.get(), 2),
            "intonation_intensity": int(self.intonation_label.get().removesuffix("%")) / 100,
            "vq_neighbors": self.vq_neighbors.get(),
            "tail_protection": self.tail_protection.get(),
            "clarity_mode": self.clarity_mode.get(),
            "keyboard_suppression": self.keyboard_suppression.get(),
            "vocal_fry_suppression": self.vocal_fry_suppression.get(),
            "soften_treble": self.soften_treble.get(),
            "block_factor": int(self.block_factor.get()),
            "device_latency_ms": float(self.device_latency.get()),
            "input_queue_blocks": int(self.queue_blocks.get()),
            "output_buffer_ms": float(self.output_buffer.get()),
            "call_gain": self.call_gain.get(),
            "monitor_gain": self.monitor_gain.get(),
            "monitor_enabled": self.monitor_enabled.get(),
        }
        for key, combo in self.combos.items():
            index = combo.current()
            choices = self.device_lists.get(key, [])
            if 0 <= index < len(choices):
                device = choices[index]
                result[f"{key}_device"] = int(device.get("id", device.get("index", -1)))
            else:
                result[f"{key}_device"] = None
                if validate:
                    raise ValueError({"input": "入力マイク", "output": "通話用の出力先", "monitor": "自分用ヘッドホン"}[key] + "を選択してください。")
        if validate:
            if result["output_device"] == result["monitor_device"]:
                raise ValueError("通話用の出力先と自分用ヘッドホンは、別の機器を選択してください。")
            if result["engine_type"] == "beatrice":
                if not result["beatrice_plugin"] or not Path(result["beatrice_plugin"]).is_file():
                    raise ValueError("Beatrice VST3が見つかりません。「規約を確認してモデル取得」で準備するか、VST3の実体ファイルを選択してください。")
                model = Path(result["beatrice_model"])
                if not result["beatrice_model"] or model.suffix.lower() != ".toml":
                    raise ValueError("日本語モデルのTOMLが見つかりません。モデルを取得するか、TOMLファイルを選択してください。")
                self._refresh_beatrice_voices(strict=True)
                result["beatrice_voice"] = self.beatrice_voice.get()
                missing = [name for name in BEATRICE_FILES if not (model.parent / name).is_file()]
                if missing:
                    raise ValueError("日本語モデルのファイルが不足しています: " + ", ".join(missing))
            else:
                model_dir = Path(result["model_dir"])
                if not all((model_dir / name).is_file() for name in ("G_500000.pth", "config.json")):
                    raise ValueError("LLVCモデルフォルダーに G_500000.pth と config.json が必要です。使い方のモデル取得手順を確認してください。")
        return result

    def _persist(self):
        if self.save_job:
            self.root.after_cancel(self.save_job)
        self.save_job = None
        try:
            data = self._collect_settings()
            # Models kept beside the EXE remain portable when the folder is moved.
            for key in ("model_dir", "beatrice_plugin", "beatrice_model"):
                if data[key]:
                    try:
                        data[key] = str(Path(data[key]).resolve().relative_to(app_dir()))
                    except ValueError:
                        pass
            for key, combo in self.combos.items():
                index = combo.current()
                choices = self.device_lists.get(key, [])
                data[f"{key}_device"] = device_identity(choices[index]) if 0 <= index < len(choices) else self.saved.get(f"{key}_device")
            save_settings(data)
            self.saved = data
        except (OSError, ValueError, tk.TclError) as exc:
            LOGGER.exception("Saving portable settings failed")
            self.error.set(f"設定を保存できません: {exc}")

    def _schedule_save(self):
        if self.save_job:
            self.root.after_cancel(self.save_job)
        self.save_job = self.root.after(500, self._persist)

    def _gains_changed(self, value=None):
        self.controller.set_gains(self.call_gain.get(), self.monitor_gain.get())
        self._schedule_save()

    def _local_toggle(self, event):
        self.toggle_monitor()
        return "break"

    def toggle_monitor(self):
        if self.busy or self.closing or time.monotonic() - self.last_toggle < .15:
            return
        self.last_toggle = time.monotonic()
        enabled = not self.monitor_enabled.get()
        try:
            self.controller.set_monitor(enabled)
        except Exception as exc:
            LOGGER.exception("Changing monitor to %s failed", enabled)
            self.error.set(f"モニターを切り替えられません: {exc}")
            return
        self.monitor_enabled.set(enabled)
        self._update_monitor_button()
        self._schedule_save()
        self._write_diagnostics(force=True)

    def _update_monitor_button(self):
        enabled = self.monitor_enabled.get()
        self.monitor_button.configure(text="🔊  モニター ON" if enabled else "🔇  モニター OFF",
                                      bg="#168263" if enabled else "#dce3ed", fg="white" if enabled else "#243651",
                                      activebackground="#126a50" if enabled else "#cbd5e2",
                                      activeforeground="white" if enabled else "#243651")
        self.route_note.set("モニターON: 通話先と自分の両方へ、変換した女声を出します。" if enabled else "モニターOFF: 通話先への女声送信は続け、自分用の音だけを止めます。")

    def _set_busy(self, busy):
        self.busy = busy
        self.start_button.configure(state="disabled" if busy else "normal")
        self.monitor_button.configure(state="disabled" if busy else "normal")
        editable = not (busy or self.running)
        for combo in (*self.combos.values(), *self.tuning_widgets, self.engine_combo, self.voice_combo,
                      self.intonation_combo, self.vq_combo, self.clarity_combo):
            combo.configure(state="readonly" if editable else "disabled")
        for widget in (self.refresh_button, self.model_entry, self.model_button, self.setup_button,
                       self.tail_check, self.keyboard_check, self.vocal_fry_check, self.treble_check,
                       *self.beatrice_file_widgets, *self.voice_sliders):
            widget.configure(state="normal" if editable else "disabled")

    def toggle_start(self):
        if self.busy or self.closing:
            return
        if self.running:
            LOGGER.info("Stopping audio conversion")
            self.status.set("停止しています…")
            self._set_busy(True)
            self._write_diagnostics(force=True)
            self._background("stopped", self.controller.stop)
            return
        try:
            settings = self._collect_settings(validate=True)
        except (ValueError, TypeError, OSError) as exc:
            LOGGER.warning("Start selection is invalid: %s; selection=%s", exc, self._diagnostic_selection())
            self.error.set(str(exc))
            self._write_diagnostics(force=True)
            return
        self._persist()
        self.error.set("")
        self.latest_error = ""
        self.status.set("AIモデルと音声機器を準備しています…")
        self._set_busy(True)
        LOGGER.info("Starting audio conversion; selection=%s", self._diagnostic_selection())
        self._write_diagnostics(force=True)
        self._background("started", lambda: self.controller.start(settings))

    def _background(self, event, action):
        def run():
            try:
                with self.audio_action_lock:
                    action()
                self.events.put((event, None))
            except BaseException as exc:
                LOGGER.exception("GUI background action %s failed", event)
                self.events.put(("failure", str(exc)))
        threading.Thread(target=run, name=f"GUI-{event}", daemon=True).start()

    def _poll(self):
        state_changed = False
        try:
            while True:
                event, value = self.events.get_nowait()
                if event == "toggle":
                    self.toggle_monitor()
                elif event == "hotkey":
                    self.hotkey_note.set("モニター切替: Ctrl+Alt+M（他のアプリ操作中も有効） / F8（この画面）" if value else "Ctrl+Alt+Mを登録できませんでした。この画面ではF8で切り替えできます。")
                elif event == "setup_progress":
                    if not self.closing:
                        self.status.set("日本語モデルの準備: " + value[:350])
                elif event == "model_ready":
                    self.setup_active = False
                    if self.closing:
                        continue
                    manifest = value if isinstance(value, dict) else self._read_installation()
                    if manifest.get("plugin") and manifest.get("model"):
                        self._installation = manifest
                        self.beatrice_plugin.set(self._resolve_asset(manifest["plugin"]))
                        self.beatrice_model.set(self._resolve_asset(manifest["model"]))
                        self._refresh_beatrice_voices()
                        self.engine_type.set("beatrice")
                        self.engine_label.set(ENGINE_LABELS["beatrice"])
                        self.block_factor.set("1")
                        self._update_engine_panel()
                        self.error.set("")
                        self.status.set("日本語モデルを準備しました。機器を確認して「変換を開始」を押してください。")
                        self._persist()
                        LOGGER.info("Japanese model preparation completed; selection=%s", self._diagnostic_selection())
                    else:
                        self.error.set("モデル取得後の設定が見つかりません。Beatrice VST3とTOMLを選択してください。")
                        self.status.set("モデルの配置を確認してください")
                    self._set_busy(False)
                    state_changed = True
                elif event == "setup_failure":
                    self.setup_active = False
                    if not self.closing:
                        self.error.set("日本語モデルを準備できません: " + value)
                        self.status.set("モデル取得を停止しました。公式配布元と配置場所を確認してください。")
                        self._set_busy(False)
                    state_changed = True
                elif event == "started":
                    LOGGER.info("Audio conversion started")
                    state_changed = True
                    self.running = True
                    self.start_button.configure(text="■  変換を停止", bg="#ad3546", activebackground="#922c3a")
                    self.status.set("変換中 — 女声を通話用の出力先へ送信しています")
                    self._set_busy(False)
                elif event == "stopped":
                    LOGGER.info("Audio conversion stopped")
                    state_changed = True
                    self.running = False
                    self.start_button.configure(text="▶  変換を開始", bg="#295bc4", activebackground="#214ba4")
                    self.status.set("停止中 — 通話用出力も停止しています")
                    self._set_busy(False)
                elif event == "failure":
                    state_changed = True
                    self.running = False
                    self.error.set("変換を開始・継続できません: " + value)
                    self.status.set("エラー — 音声の出力を停止しました")
                    self.start_button.configure(text="▶  変換を開始", bg="#295bc4", activebackground="#214ba4")
                    self._set_busy(False)
                elif event == "closed":
                    self.running = False
                    self._write_diagnostics(force=True)
                    self.root.destroy()
                    return
        except queue.Empty:
            pass
        if not self.closing:
            try:
                stats = self.controller.snapshot()
                self._last_snapshot = stats
                self._snapshot_last_error = ""
                self._display_stats(stats)
            except Exception as exc:
                if str(exc) != self._snapshot_last_error:
                    LOGGER.exception("Reading or displaying audio status failed")
                    self._snapshot_last_error = str(exc)
                self.error.set(f"稼働状態を取得できません: {exc}")
        try:
            self._update_voice_diagnostic()
        except Exception as exc:
            LOGGER.exception('Voice diagnostic UI failed')
            self._voice_countdown = None
            self._voice_diagnostic_active = False
            self.voice_diagnostic_text.set(f"診断を表示できません。音声変換は継続します: {exc}")
        self._write_diagnostics(force=state_changed, snapshot=self._last_snapshot)
        self.root.after(100, self._poll)

    def start_voice_diagnostic(self):
        if not self.running or self.busy or self.closing:
            self.voice_diagnostic_text.set("先に「変換を開始」を押してください。")
            return
        if self._voice_countdown is not None or self._voice_diagnostic_active:
            return
        self._voice_countdown = time.monotonic()+3.
        self._voice_diagnostic_saved = None
        self._voice_audio_start = self.controller.snapshot()
        self.voice_diagnostic_button.configure(state="disabled")
        self.voice_diagnostic_text.set("3秒後に測定を開始します。最初は黙って待ってください。")
        try:
            folder = app_dir()/'logs'
            folder.mkdir(parents=True, exist_ok=True)
            temporary = folder/'voice-diagnostic.json.tmp'
            temporary.write_text(json.dumps(dict(phase='countdown', result=None), ensure_ascii=False), encoding='utf-8')
            os.replace(temporary, folder/'voice-diagnostic.json')
        except OSError:
            LOGGER.exception('Writing pending diagnostic state failed')

    def _update_voice_diagnostic(self):
        available = self.running and not self.busy and not self.closing
        if not available and self._voice_countdown is not None:
            self._voice_countdown = None
            self.voice_diagnostic_text.set("測定を中止しました。変換を開始して再試行できます。")
        if self._voice_countdown is not None:
            left = math.ceil(self._voice_countdown-time.monotonic())
            if left > 0:
                self.voice_diagnostic_text.set(f"{left}秒後に測定を開始します。最初は黙って待ってください。")
                return
            self._voice_countdown = None
            try:
                self.controller.start_voice_diagnostic()
                self._voice_diagnostic_active = True
            except Exception as exc:
                self.voice_diagnostic_text.set(f"測定を開始できません: {exc}")
        getter = getattr(self.controller, 'voice_diagnostic_snapshot', None)
        snapshot = getter() if getter else None
        if self._voice_diagnostic_active and snapshot:
            phase = snapshot['phase']
            left = snapshot['seconds_remaining']
            if phase == 'quiet':
                self.voice_diagnostic_text.set(f"あと{left}秒、黙って待ってください。次に読み上げの合図が出ます。")
            elif phase == 'speaking':
                self.voice_diagnostic_text.set(f"あと{left}秒、普段の声で繰り返してください:\n「今日は声の変換を試しています。自然に聞こえますか。ありがとうございます。」")
            elif phase == 'done':
                self._voice_diagnostic_active = False
                result = snapshot['result']
                pitch = result.get('pitch_median_hz')
                pitch_text = f"声の高さの目安 {pitch:.0f} Hz" if pitch is not None else "声の高さは判定できませんでした"
                self.voice_diagnostic_text.set(f"測定完了。もう話さなくて大丈夫です。\n{pitch_text}。音声は保存せず、設定も変更していません。")
                if self._voice_diagnostic_saved != result['started_utc']:
                    try:
                        report = dict(phase='done', result=result, selection=self._diagnostic_selection(),
                                      audio_start=self._voice_audio_start, audio_end=self.controller.snapshot())
                        folder = app_dir()/'logs'
                        folder.mkdir(parents=True, exist_ok=True)
                        temporary = folder/'voice-diagnostic.json.tmp'
                        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
                        os.replace(temporary, folder/'voice-diagnostic.json')
                        self._voice_diagnostic_saved = result['started_utc']
                    except OSError:
                        LOGGER.exception('Saving numeric voice diagnostic failed')
            elif phase in ('cancelled', 'error'):
                self._voice_diagnostic_active = False
                self.voice_diagnostic_text.set(snapshot.get('error') or "測定を中止しました。もう一度測定できます。")
        self.voice_diagnostic_button.configure(state='normal' if available and not self._voice_diagnostic_active else 'disabled')

    def _diagnostic_selection(self):
        """Called only on Tk's thread; device IDs accompany their stable identity."""
        result = {"devices": {}}
        try:
            result["settings"] = self._collect_settings()
            for key, combo in self.combos.items():
                index = combo.current()
                choices = self.device_lists.get(key, [])
                if 0 <= index < len(choices):
                    device = choices[index]
                    result["devices"][key] = dict(device_identity(device),
                        id=device.get("id", device.get("index")),
                        max_input_channels=device.get("max_input_channels"),
                        max_output_channels=device.get("max_output_channels"),
                        default_samplerate=device.get("default_samplerate"))
                else:
                    result["devices"][key] = None
        except (tk.TclError, ValueError, TypeError) as exc:
            result["selection_error"] = str(exc)
        return _diagnostic_value(result)

    def _write_diagnostics(self, *, force=False, snapshot=None):
        """Atomically overwrite latest non-audio status, at most once per second."""
        now = time.monotonic()
        if not force and now - self._diagnostics_last_write < 1.0:
            return
        # Throttle failures too, and do not replace an audio error with a log error.
        self._diagnostics_last_write = now
        try:
            if snapshot is None:
                try:
                    snapshot = self.controller.snapshot()
                    self._last_snapshot = snapshot
                except Exception as exc:
                    snapshot = dict(self._last_snapshot, snapshot_error=str(exc))
            data = dict(schema_version=1,
                        timestamp_utc=datetime.now(timezone.utc).isoformat(),
                        process_id=os.getpid(), busy=self.busy,
                        model_setup_active=self.setup_active,
                        running=self.running, closing=self.closing,
                        ui_state="closing" if self.closing else "busy" if self.busy else "running" if self.running else "stopped",
                        status=self.status.get(), error=self.error.get(),
                        latest_audio_error=self.latest_error,
                        monitor_enabled=self.monitor_enabled.get(),
                        selection=self._diagnostic_selection(), controller=snapshot,
                        voice_diagnostic=self.controller.voice_diagnostic_snapshot() if hasattr(self.controller, 'voice_diagnostic_snapshot') else None)
            folder = app_dir() / "logs"
            folder.mkdir(parents=True, exist_ok=True)
            temporary = folder / "status.json.tmp"
            temporary.write_text(json.dumps(_diagnostic_value(data), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            os.replace(temporary, folder / "status.json")
            self._diagnostics_last_error = ""
        except Exception as exc:
            if str(exc) != self._diagnostics_last_error:
                LOGGER.exception("Writing logs/status.json failed")
                self._diagnostics_last_error = str(exc)

    def _display_stats(self, stats):
        peak = float(stats.get("input_peak", 0))
        self.meter["value"] = min(1, max(0, peak))
        self.peak_label.configure(text=f"{min(999, peak * 100):.0f}%", foreground="#b32634" if peak >= .98 else "#172544")
        def amplitude_dbfs(key):
            value = stats.get(key)
            if value is None or not math.isfinite(float(value)):
                return "—"
            return f"{20*math.log10(float(value)):.1f} dBFS" if float(value) > 0 else "−∞ dBFS"
        self.input_level_text.set(f"入力RMS（現在） {amplitude_dbfs('input_rms')} / 今回の入力ピーク {amplitude_dbfs('input_session_peak')}（デジタル値）")
        def output_peak(key):
            value = stats.get(key)
            if value is None or not math.isfinite(float(value)):
                return "—"
            return f"{max(0, float(value))*100:.0f}%"
        call_clips = int(stats.get("call_clipped_samples", 0))
        monitor_clips = int(stats.get("monitor_clipped_samples", 0))
        peak_text = f"出力ピーク 通話 {output_peak('call_output_peak')} / 自分 {output_peak('monitor_output_peak')}"
        if call_clips > 0 or monitor_clips > 0:
            peak_text += f"    音割れ: 通話 {call_clips:,} / 自分 {monitor_clips:,} サンプル"
        self.output_peak_text.set(peak_text)
        self.output_peak_label.configure(foreground="#a35c0b" if call_clips > 0 or monitor_clips > 0 else "#586780")
        processed = int(stats.get("processed_blocks", 0)) > 0
        def ms(key):
            value = stats.get(key)
            if value is None or (not processed and not key.startswith("device_")) or (key.startswith("device_") and not value):
                return "—"
            return f"{float(value):.1f} ms"
        self.performance.set(f"AI推論: {ms('inference_ms')}（p95 {ms('inference_p95_ms')}）    入力待ち: {ms('input_wait_ms')}    ソフト内経過: {ms('software_age_ms')}")
        engine_name = stats.get("engine_name") or ENGINE_LABELS[self.engine_type.get()]
        rate = stats.get("sample_rate")
        rate_label = f"{int(rate):,} Hz" if rate else "—"
        details = f"CPU方式: {engine_name} / {rate_label}"
        if stats.get("host_roundtrip_ms") is not None and processed:
            details += f"    AIホスト往復（実測）: {float(stats['host_roundtrip_ms']):.1f} ms"
        if stats.get("model_delay_estimate_ms") is not None:
            details += f"    モデル固有遅延: 設計推定 {float(stats['model_delay_estimate_ms']):.1f} ms（実測ではありません）"
        self.engine_status.set(details)
        if stats.get("enhancement_delay_ms") == 0:
            filter_details = "ノイズ抑制: 切"
        elif not any(key in stats for key in ("denoise_ms", "denoise_p95_ms", "enhancement_delay_ms")):
            filter_details = "ノイズ抑制: 計測値なし"
        else:
            delay = stats.get("enhancement_delay_ms")
            delay_label = f"設計値 {float(delay):.1f} ms" if delay is not None else "—"
            filter_details = f"ノイズ抑制処理: {ms('denoise_ms')}（p95 {ms('denoise_p95_ms')}）    追加遅延: {delay_label}（入出力を含む全体遅延ではありません）"
        keyboard_delay = stats.get("keyboard_filter_delay_ms")
        if keyboard_delay:
            filter_details += f"\nキー音抑制処理: {ms('keyboard_filter_ms')}    追加バッファー: 設計値 {float(keyboard_delay):.1f} ms"
        if stats.get("treble_softener_ms") is not None:
            filter_details += f"\n高音の調整処理: {ms('treble_softener_ms')}"
        self.denoise_status.set(filter_details)
        self.buffers.set(f"出力待ち 通話 {ms('call_queue_ms')} / 自分 {ms('monitor_queue_ms')}    機器API報告 入力 {ms('device_input_ms')} / 通話 {ms('device_call_ms')} / 自分 {ms('device_monitor_ms')}")
        self.loss.set(f"破棄: 入力 {stats.get('dropped_input', 0)} / 通話 {stats.get('dropped_call', 0)} / 自分 {stats.get('dropped_monitor', 0)} / 遅延 {stats.get('rejected_late_blocks', 0)}    無音補充: {stats.get('underruns', 0)}    変換済み: {stats.get('processed_blocks', 0)}")
        error = str(stats.get("error") or "")
        if error and error != self.latest_error:
            LOGGER.error("Audio runtime failure: %s", error)
            self.latest_error = error
            self.error.set("音声出力を停止しました: " + error)
            if self.running and not self.busy:
                self.running = False
                self.start_button.configure(text="▶  変換を開始", bg="#295bc4", activebackground="#214ba4")
                self.status.set("エラー — 音声の出力を停止しました")
                self._set_busy(True)
                self._background("stopped", self.controller.stop)

    def show_help(self):
        help_window = tk.Toplevel(self.root)
        help_window.title("こえスイッチの使い方")
        help_window.geometry("780x670")
        text = tk.Text(help_window, wrap="word", padx=20, pady=18, font=("Yu Gothic UI", 11), relief="flat")
        text.pack(fill="both", expand=True)
        text.insert("1.0", """初回の設定

1. VB-Audio公式サイトからVB-CABLEを取得し、公式の手順でドライバーをインストールします。必要ならWindowsを再起動してください。
   https://vb-audio.com/Cable/
2. 入力マイクにAG03MK2などの実際のマイクを選びます。
3. 通話用の出力先に「CABLE Input」を選びます。
4. 自分用ヘッドホンに普段使うヘッドホン出力を選びます。
5. Discordの「音声・ビデオ」→「入力デバイス」を「CABLE Output」にします。Discordの出力は普段のヘッドホンにします。
6. 「変換を開始」を押し、相手またはDiscordのマイクテストで声を確認します。

モニターの切替

「モニターON」なら変換後の声が自分にも聞こえます。「OFF」でも通話への送信は続きます。Ctrl+Alt+Mは他のアプリを操作している間も有効です。この画面ではF8も使えます。
通話音量とモニター音量は独立しています。設定は終了時と変更後に保存されます。

AG03MK2を使う場合

本体の直接モニターやLOOPBACKから地声が戻ることがあります。変換後の音だけを聞くときはAG03MK2側のルーティングも確認してください。スピーカーからの回り込みを避けるためヘッドホンを使用してください。

日本語モデルと声の設定

「Beatrice 日本語向け」は公式VST3と日本語モデルを使い、CPUで48kHzの音声を処理します。音声の自然さには個人差があり、実際の声で調整してください。
「公式利用規約」の内容を確認し、「規約を確認してモデル取得」でこのPCへ公式ファイルを取得できます。取得後の音声変換はPC内で完結します。
すでに配置済みなら、VST3の実体ファイルと日本語モデルのTOMLを選択できます。TOMLと同じフォルダーに5つの.binが必要です。
変換先の声は「つくよみちゃん（コーパス）」から試してください。「声の高さ」は初期値+7半音です。高すぎる場合は下げます。「抑揚の幅」は声の高低差を調整し、100%が標準です。声の種類・高さ・響き・抑揚は停止中に変更できます。
「AI声質補正」はモデル内部で変換先の声質へ寄せる設定です。効果や好みは声・話者によって異なるため、「切」から聴き比べてください。
「サー音の抑制（試験）」は変換後の音声をAIでノイズ抑制する手動比較用の機能です。本人試聴で機械感が増す場合があり、初期値は切です。「強」は子音や息づかいも弱くなる場合があります。停止して切り替え、同じ発話で比較してください。明示的に保存した「標準」「強」は次回も復元します。
「キー音を抑える（マイク入力）」はマイクから拾ったキー音を変換前に抑えます。話し声に重なったキー音は残る場合があります。「高音の刺さりをやわらげる」は変換声の高音を穏やかにします。停止中にチェックを切り替えられます。
「語尾を保つ」は、入力が完全な無音へ変わったときも、変換処理中の語尾を最後まで処理するための設定です。
出力ピークは実際に出力した音量です。音割れのサンプル数が記録された場合だけ、オレンジ色で表示します。音量調整の参考にしてください。
入力RMSと今回の入力ピークは、デジタル音声のフルスケールを基準にしたdBFS値です。耳に聞こえる物理的な音量を測った値ではありません。

公式モデルの.binなどの再配布は禁止されています。つくよみちゃんの変換音声は、人への批判・攻撃、政治的立場・宗教・思想への賛否を呼びかける行為、刺激の強い表現のゾーニングなしでの公開、他者の再利用を許可する素材としての公開には使えません。詳細は公式利用規約を確認してください。
https://prj-beatrice.com/2.0.0-rc.0-official-model-1-terms

「LLVC 初期モデル」は英語で学習した16kHzのモデルです。「models」フォルダーに G_500000.pth と config.json を置きます。日本語の発音や音質には制約があります。配布物の説明書にも入手元・利用条件を記載しています。

遅延と品質

音声をまとめる長さを短くすると、収集待ち時間が減ります。音切れが増える場合は長くするか、機器バッファーを増やしてください。待ち行列が満杯のときは古い音声を破棄します。
AI推論時間、入力待ち、出力待ち、機器バッファーを別々に表示します。口元から耳までの全体遅延は別の録音機器などによる測定が必要です。
モデル固有の遅延を表示する場合、その数値は設計上の推定です。口元から耳までの実測値ではありません。
ノイズ抑制の処理時間も別に表示します。追加遅延の設計値と実際の処理時間は異なる項目です。入出力機器を含む全体遅延は未測定です。

エラー時

モデル・音声機器のエラー時は出力を止め、地声を自動で通話へ流しません。機器を抜き差しした場合は停止してから「機器を再検出」で選び直してください。
""")
        text.configure(state="disabled")

    def close(self):
        if self.closing:
            return
        self.closing = True
        self._persist()
        self.hotkey.close()
        self.status.set("終了しています…")
        self._set_busy(True)
        self._write_diagnostics(force=True)
        def cleanup():
            try:
                with self.audio_action_lock:
                    self.controller.stop()
            except Exception:
                LOGGER.exception("Audio shutdown failed")
            finally:
                self.events.put(("closed", None))
        threading.Thread(target=cleanup, name="GUI-Close", daemon=True).start()


def run_gui():
    root = tk.Tk()
    VoiceChangerWindow(root)
    root.mainloop()

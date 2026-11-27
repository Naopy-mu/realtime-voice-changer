"""Collect both sides of the live Beatrice conversion for one read-aloud take."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np

if __package__:
    from .core import MAX_FRAMES, MAX_SECONDS, RATE, SILENT_TAKE_MESSAGE, nonzero_pcm_samples, utc_now
else:
    from core import MAX_FRAMES, MAX_SECONDS, RATE, SILENT_TAKE_MESSAGE, nonzero_pcm_samples, utc_now

FROZEN = getattr(sys, 'frozen', False)
if not FROZEN:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

DEFAULTS = dict(beatrice_voice=1, pitch_shift=7., formant_shift=0., intonation_intensity=1.,
                vq_neighbors=0, tail_protection=True, clarity_mode='off',
                keyboard_suppression=False, soften_treble=False, block_factor=1,
                device_latency_ms=20., input_queue_blocks=2)
VST_HOST = Path('engines') / 'KoeSwitch-VSTHost' / 'KoeSwitch-VSTHost.exe'


def load_conversion_settings(profile: Path) -> dict:
    """Read a KoeSwitch profile and resolve assets against its installation."""
    from setup_beatrice import resolve_installation, validate_files

    profile = Path(profile).resolve()
    saved = json.loads(profile.read_text(encoding='utf-8'))
    if not isinstance(saved, dict) or saved.get('engine_type') != 'beatrice':
        raise ValueError('こえスイッチでBeatriceを選択・保存したsettings.jsonを指定してください。')

    install = profile.parent
    paths = [saved.get('beatrice_plugin'), saved.get('beatrice_model')]
    if not all(paths):
        installed = resolve_installation(install)
        paths = [paths[0] or installed['plugin'], paths[1] or installed['model']]
    if not all(isinstance(path, str) for path in paths):
        raise ValueError('Beatriceのプラグインとモデルのパスを確認してください。')
    plugin, model = [(install / path).resolve() for path in paths]
    metadata = validate_files(plugin, model)
    settings = dict(DEFAULTS, engine_type='beatrice', beatrice_app_dir=str(install),
                    beatrice_plugin=str(plugin), beatrice_model=str(model))
    settings.update({key: saved[key] for key in DEFAULTS if key in saved})
    voice = settings['beatrice_voice']
    voices = metadata.get('voice') or {}
    if str(voice) not in voices:
        if 'beatrice_voice' in saved or not voices:
            raise ValueError('保存された変換先の声がモデルにありません。こえスイッチで声を選んで保存してください。')
        settings['beatrice_voice'] = min(map(int, voices))
    settings['beatrice_model_name'] = metadata.get('model', {}).get('name', model.stem)
    settings['beatrice_voice_name'] = voices[str(settings['beatrice_voice'])].get('name', '')
    if FROZEN and not (install / VST_HOST).is_file():
        raise FileNotFoundError('指定したsettings.jsonのフォルダーに、こえスイッチのVSTホストが見つかりません。')
    return settings


def conversion_summary(settings: dict) -> str:
    """Show the loaded voice and audible processing parameters in the recorder."""
    voice = settings.get('beatrice_voice_name') or f"声ID {settings['beatrice_voice']}"
    voice = {'kokage_mono': '木陰モノ'}.get(voice, voice)
    model = settings.get('beatrice_model_name') or Path(settings['beatrice_model']).stem
    clarity = {'off': 'OFF', 'balanced': '標準', 'strong': '強め'}[settings['clarity_mode']]
    enabled = lambda key: 'ON' if settings[key] else 'OFF'
    return (f"{voice} ／ モデル {model}\n"
            f"高さ {settings['pitch_shift']:+.2f}半音 ／ 響き {settings['formant_shift']:+.1f}半音 ／ "
            f"抑揚 {settings['intonation_intensity']:.0%} ／ 声質補正 {settings['vq_neighbors']}\n"
            f"キーボード抑制 {enabled('keyboard_suppression')} ／ サー音抑制 {clarity} ／ "
            f"高音を和らげる {enabled('soften_treble')} ／ 語尾保護 {enabled('tail_protection')}")


def default_conversion_profile() -> Path | None:
    """Find the current workspace profile or one from a nearby KoeSwitch install."""
    base = Path(sys.executable if FROZEN else __file__).resolve()
    candidates = []
    if FROZEN:
        candidates.extend((base.parent / 'settings.json',
                           base.parent.parent / 'KoeSwitch/settings.json'))
    workspace = next((folder for folder in base.parents if (folder / 'src/main.py').is_file()), None)
    if workspace:
        candidates.append(workspace / 'settings.json')
        versions = [folder for folder in (workspace / 'dist').glob('[0-9]*')
                    if all(part.isdecimal() for part in folder.name.split('.'))]
        versions.sort(key=lambda folder: tuple(map(int, folder.name.split('.'))), reverse=True)
        candidates.extend(folder / 'KoeSwitch/settings.json' for folder in versions)
    for profile in candidates:
        try:
            load_conversion_settings(profile)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
        return profile
    return None


def _model_hashes(settings):
    """Identify the model assets that will be loaded for this particular take."""
    from setup_beatrice import BIN_FILES

    model = Path(settings['beatrice_model'])
    paths = [model, *(model.parent / name for name in BIN_FILES)]
    result = {}
    for path in paths:
        with path.open('rb') as handle:
            result[path.name] = hashlib.file_digest(handle, 'sha256').hexdigest()
    return result


@dataclass(frozen=True)
class PairedTake:
    raw: np.ndarray
    converted: np.ndarray
    metadata: dict


class _PairedCapture:
    def __init__(self, stop):
        self.stop = stop
        self.raw = np.empty(MAX_FRAMES, dtype=np.float32)
        self.converted = np.empty_like(self.raw)
        self.target = MAX_FRAMES
        self.frames = 0
        self.peak = 0.
        self.previous_sequence = None
        self.error = ''
        self.started_utc = None
        self.tail_started = False
        self.ready = threading.Event()
        self.done = threading.Event()

    def offer(self, raw, converted, sequence):
        if self.done.is_set():
            return
        first = self.previous_sequence is None
        if not first and self.previous_sequence + 1 != sequence:
            self.error = '録音中に音声の欠落がありました。ほかの音声アプリを停止して録り直してください。'
        elif (raw.ndim != 1 or not raw.size or raw.shape != converted.shape
              or not np.isfinite(raw).all() or not np.isfinite(converted).all()):
            self.error = '変換前後の音声データが不正です。録り直してください。'
        if self.error:
            self.done.set()
            self.ready.set()
            return
        self.previous_sequence = sequence
        if self.stop.is_set() and not self.tail_started:
            self.target = min(self.target, self.frames + RATE // 2)
            self.tail_started = True
        stop = min(self.target, self.frames + len(raw))
        count = stop - self.frames
        self.raw[self.frames:stop] = raw[:count]
        self.converted[self.frames:stop] = converted[:count]
        self.peak = min(1., float(np.max(np.abs(raw[:count]))))
        self.frames = stop
        if first:
            self.started_utc = utc_now()
            self.ready.set()
        if self.frames == self.target:
            self.done.set()


def capture_converted(settings, microphone, stop, *, on_ready=None, on_progress=None,
                      cancel=None) -> PairedTake | None:
    """Record one 48 kHz pair to memory and include a half-second stop tail."""
    from audio import AudioController

    if cancel is not None and cancel.is_set():
        return None
    model_hashes = _model_hashes(settings)
    if cancel is not None and cancel.is_set():
        return None
    controller = AudioController()
    take = _PairedCapture(stop)
    run_settings = dict(settings, input_device=microphone['index'],
                        recording_input_identity={key: microphone[key] for key in ('name', 'hostapi')})

    def check_capture():
        if take.error:
            raise RuntimeError(take.error)
        if not controller.running and not take.done.is_set():
            raise RuntimeError(controller.error or '音声変換が停止しました。')

    try:
        controller.start(run_settings, record_pair=take.offer)
        startup_limit = time.monotonic() + 3
        while not take.ready.wait(.05):
            if cancel is not None and cancel.is_set():
                return None
            check_capture()
            if time.monotonic() >= startup_limit:
                raise RuntimeError('マイクから変換音声が届きません。接続を確認してください。')
        if cancel is not None and cancel.is_set():
            return None
        check_capture()
        if on_ready is not None:
            on_ready()
        limit = time.monotonic() + MAX_SECONDS + 3
        while not take.done.wait(.05):
            if cancel is not None and cancel.is_set():
                return None
            check_capture()
            if on_progress is not None:
                on_progress(take.frames / RATE, take.peak)
            if time.monotonic() >= limit:
                raise RuntimeError('音声入力が進みませんでした。マイクを確認してください。')
        check_capture()
        processing = {key: controller.stats[key] for key in (
            'engine_name', 'model_delay_estimate_ms', 'enhancement_delay_ms',
            'keyboard_filter_delay_ms', 'device_input_ms')}
    finally:
        controller.stop()

    if cancel is not None and cancel.is_set():
        return None
    if take.frames < RATE // 4:
        raise RuntimeError('録音が短すぎます。もう一度録音してください。')
    raw = take.raw[:take.frames].copy()
    converted = take.converted[:take.frames].copy()
    if not nonzero_pcm_samples(raw):
        raise RuntimeError(SILENT_TAKE_MESSAGE)
    if not nonzero_pcm_samples(converted):
        raise RuntimeError('変換後の音声が無音です。変換設定を確認して録り直してください。')
    if on_progress is not None:
        on_progress(take.frames / RATE, take.peak)
    return PairedTake(raw, converted, dict(
        settings=dict(settings), processing=processing, started_utc=take.started_utc,
        model_files_sha256=model_hashes,
        capture_point='same realtime processing blocks before output routing and gain'))

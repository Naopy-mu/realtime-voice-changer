"""Hidden GUI integration checks: no real audio, hotkeys, or user preferences.

Run with ``python -m unittest discover -s tests -v``. GUI checks skip on hosts
without a display. Model weights used here are empty placeholders; the fake
audio controller performs no AI inference or device access. TOML files
contain metadata fixtures; their corresponding model weights remain empty.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import tkinter as tk
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import gui
import settings


MIC_IDENTITY = {"name": "マイク AG03MK2", "hostapi": "Windows WASAPI"}
OFFICIAL_MODEL_TOML = '''[model]
version = "2.0.0-rc.0"
name = "Beatrice 2.0.0-rc.0 公式モデル 1"
[voice.0]
name = "つくよみちゃん (UTAU)"
[voice.1]
name = "つくよみちゃん (コーパス)"
[voice.2]
name = "刻鳴時雨"
[voice.3]
name = "OLUNE"
'''
CUSTOM_MODEL_TOML = '''[model]
version = "2.0.0-rc.0"
name = "custom metadata fixture"
[voice.0]
name = "木陰モノ テスト用"
average_pitch = 63.5
[voice.0.portrait]
path = "noimage.png"
'''


class FakeAudio:
    def __init__(self, *, start_gate=None, fail_start=False):
        self.running = False
        self.monitor = False
        self.gains = None
        self.actions = []
        self.start_gate = start_gate
        self.start_entered = threading.Event()
        self.fail_start = fail_start

    def enumerate_devices(self):
        return [
            dict(id=20, name=MIC_IDENTITY["name"], hostapi_name="Windows WASAPI", max_input_channels=2, max_output_channels=0),
            dict(id=21, name="CABLE Input", hostapi_name="Windows WASAPI", max_input_channels=0, max_output_channels=2),
            dict(id=22, name="ヘッドホン AG03MK2", hostapi_name="Windows WASAPI", max_input_channels=0, max_output_channels=2),
        ]

    def start(self, config):
        self.start_entered.set()
        if self.start_gate:
            if not self.start_gate.wait(3):
                raise RuntimeError("test start gate timed out")
        if self.fail_start:
            raise RuntimeError("controlled model load failure")
        self.actions.append("start")
        self.running = True
        self.config = config

    def stop(self):
        self.actions.append("stop")
        self.running = False

    def set_monitor(self, enabled):
        self.monitor = enabled

    def set_gains(self, call_gain, monitor_gain):
        self.gains = (call_gain, monitor_gain)

    def snapshot(self):
        return dict(running=self.running, error="", input_peak=.2,
                    processed_blocks=10 if self.running else 0,
                    inference_ms=2.5, inference_p95_ms=3., input_wait_ms=.1,
                    software_age_ms=30., device_input_ms=20.,
                    device_call_ms=20., device_monitor_ms=20.)


class FakeHotkey:
    def __init__(self, events):
        pass

    def close(self):
        pass


class TemporaryPreferences(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="koeswitch-test-")
        self.folder = Path(temporary.name)
        self.addCleanup(temporary.cleanup)
        for target in ("settings.app_dir", "gui.app_dir"):
            patcher = patch(target, return_value=self.folder)
            patcher.start()
            self.addCleanup(patcher.stop)


class SettingsTests(TemporaryPreferences):
    def test_unicode_identity_survives_save_and_index_changes(self):
        settings.save_settings({"input_device": MIC_IDENTITY, "monitor_gain": .72})
        restored, error = settings.load_settings()
        self.assertIsNone(error)
        self.assertEqual(restored["input_device"], MIC_IDENTITY)
        self.assertEqual(restored["monitor_gain"], .72)
        # Persisted name/host API should still locate the device after enumeration changes.
        devices = FakeAudio().enumerate_devices()
        devices.insert(0, dict(name="unrelated", hostapi_name="Windows WASAPI"))
        self.assertEqual(settings.find_device(devices, restored["input_device"]), 1)
        self.assertIsNone(settings.find_device([], restored["input_device"]))
        self.assertFalse((self.folder / "settings.json.tmp").exists())

    def test_missing_and_corrupt_settings_allow_reconfiguration(self):
        self.assertEqual(settings.load_settings(), ({}, None))
        (self.folder / "settings.json").write_text("{broken", encoding="utf-8")
        restored, error = settings.load_settings()
        self.assertEqual(restored, {})
        self.assertTrue(error)
        settings.save_settings({"monitor_enabled": False})
        self.assertEqual(settings.load_settings(), ({"monitor_enabled": False}, None))


class BeatriceMetadataTests(TemporaryPreferences):
    def test_permission_error_becomes_a_readable_metadata_error(self):
        model = self.folder / "denied.toml"
        with patch.object(Path, "open", side_effect=PermissionError(13, "アクセスが拒否されました", str(model))):
            with self.assertRaisesRegex(ValueError, "モデルのTOMLを読み取れません.*アクセスが拒否"):
                gui.read_beatrice_voices(model)

    def test_official_model_keeps_existing_voice_names_and_order(self):
        model = self.folder / "official.toml"
        model.write_text(OFFICIAL_MODEL_TOML, encoding="utf-8")
        self.assertEqual(gui.read_beatrice_voices(model), gui.VOICE_OPTIONS)

    def test_custom_model_reads_only_its_own_voice_ids_and_names(self):
        model = self.folder / "custom.toml"
        model.write_text(CUSTOM_MODEL_TOML, encoding="utf-8")
        self.assertEqual(gui.read_beatrice_voices(model), ((0, "ID 0  木陰モノ テスト用"),))

    def test_malformed_or_unsupported_metadata_has_readable_error(self):
        model = self.folder / "invalid.toml"
        for content in ("[broken", "", '[model]\nversion="old"',
                        '[model]\nversion="2.0.0-rc.0"\n[voice.0]\nname=3',
                        '[model]\nversion="2.0.0-rc.0"\n[voice.bad]\nname="bad"',
                        '[model]\nversion="2.0.0-rc.0"\n[voice.2147483648]\nname="bad"',
                        "#" * (1024 * 1024 + 1)):
            with self.subTest(content=content[:80]):
                model.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "モデルのTOMLを読み取れません"):
                    gui.read_beatrice_voices(model)


class HiddenGuiTests(TemporaryPreferences):
    def setUp(self):
        super().setUp()
        hotkey_patch = patch("gui.GlobalMonitorHotkey", FakeHotkey)
        hotkey_patch.start()
        self.addCleanup(hotkey_patch.stop)
        self.models = self.folder / "models"
        self.models.mkdir()
        for name in ("G_500000.pth", "config.json"):
            (self.models / name).touch()
        # Most lifecycle tests exercise an explicitly configured legacy engine.
        settings.save_settings({"engine_type": "llvc"})
        try:
            self.root = tk.Tk()
            self.root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"Tk display is unavailable: {exc}")
        self.callback_errors = []
        self.root.report_callback_exception = lambda *exc: self.callback_errors.append(exc)
        self.window = None
        self.addCleanup(self._cleanup_window)

    def _cleanup_window(self):
        if self.window is not None and not self.window.closing:
            self.window.close()
            self._pump_until(lambda: not self._exists())
        if self._exists():
            self.root.destroy()

    def _exists(self):
        try:
            return bool(self.root.winfo_exists())
        except tk.TclError:
            return False

    def _pump_until(self, predicate, timeout=3):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._exists():
                self.root.update()
            if predicate():
                self.assertEqual(self.callback_errors, [])
                return
            time.sleep(.005)
        self.fail("GUI operation did not complete before timeout")

    def _create_window(self, audio):
        self.window = gui.VoiceChangerWindow(self.root, audio)
        self.window.combos["input"].current(0)
        self.window.combos["output"].current(0)
        self.window.combos["monitor"].current(1)
        return self.window

    def _beatrice_assets(self):
        folder = self.folder / "external" / "beatrice"
        folder.mkdir(parents=True)
        plugin = folder / "beatrice.vst3"
        model = folder / "model.toml"
        plugin.touch()
        model.write_text(OFFICIAL_MODEL_TOML, encoding="utf-8")
        for name in gui.BEATRICE_FILES:
            (folder / name).touch()
        manifest = {"plugin": str(plugin.relative_to(self.folder)), "model": str(model.relative_to(self.folder))}
        (folder / "installation.json").write_text(json.dumps(manifest), encoding="utf-8")
        return plugin, model, manifest

    def test_selecting_single_voice_model_uses_its_name_and_id_zero(self):
        _, official, _ = self._beatrice_assets()
        custom = official.with_name("custom.toml")
        custom.write_text(CUSTOM_MODEL_TOML, encoding="utf-8")
        settings.save_settings({})
        audio = FakeAudio()
        window = self._create_window(audio)
        self.assertEqual(window.beatrice_voice.get(), 1)
        with patch("gui.filedialog.askopenfilename", return_value=str(custom)):
            window.select_beatrice_file("model")
        self.assertEqual(window.beatrice_voice.get(), 0)
        self.assertEqual(tuple(window.voice_combo["values"]), ("ID 0  木陰モノ テスト用",))
        self.assertEqual(window.voice_label.get(), "ID 0  木陰モノ テスト用")
        window.start_button.invoke()
        self._pump_until(lambda: window.running and not window.busy)
        self.assertEqual(audio.config["beatrice_voice"], 0)
        self.assertEqual(audio.config["beatrice_model"], str(custom))
        window._persist()
        saved, _ = settings.load_settings()
        self.assertEqual(saved["beatrice_voice"], 0)

    def test_saved_custom_model_replaces_unavailable_official_voice_id(self):
        plugin, model, _ = self._beatrice_assets()
        model.write_text(CUSTOM_MODEL_TOML, encoding="utf-8")
        settings.save_settings({"engine_type": "beatrice", "beatrice_plugin": str(plugin),
                                "beatrice_model": str(model), "beatrice_voice": 1})
        window = self._create_window(FakeAudio())
        self.assertEqual(window.beatrice_voice.get(), 0)
        self.assertEqual(window.voice_label.get(), "ID 0  木陰モノ テスト用")
        self.assertEqual(window._collect_settings(validate=True)["beatrice_voice"], 0)

    def test_invalid_toml_blocks_start_and_valid_reselection_recovers(self):
        _, official, _ = self._beatrice_assets()
        invalid = official.with_name("broken.toml")
        invalid.write_text("[broken", encoding="utf-8")
        settings.save_settings({})
        audio = FakeAudio()
        window = self._create_window(audio)
        with patch("gui.filedialog.askopenfilename", return_value=str(invalid)):
            window.select_beatrice_file("model")
        self.assertIn("モデルのTOMLを読み取れません", window.error.get())
        self.assertEqual(tuple(window.voice_combo["values"]), ())
        window.start_button.invoke()
        self.assertEqual(audio.actions, [])
        self.assertFalse(window.busy)
        with patch("gui.filedialog.askopenfilename", return_value=str(official)):
            window.select_beatrice_file("model")
        self.assertEqual(window.error.get(), "")
        self.assertEqual(window.voice_options, gui.VOICE_OPTIONS)
        window.start_button.invoke()
        self._pump_until(lambda: window.running and not window.busy)

    def test_missing_saved_toml_opens_gui_and_allows_reselection(self):
        plugin, official, _ = self._beatrice_assets()
        missing = official.with_name("removed-model.toml")
        settings.save_settings({"engine_type": "beatrice", "beatrice_plugin": str(plugin),
                                "beatrice_model": str(missing), "beatrice_voice": 1})
        audio = FakeAudio()
        window = self._create_window(audio)
        self.assertIn("モデルのTOMLを読み取れません", window.error.get())
        self.assertEqual(tuple(window.voice_combo["values"]), ())
        window.start_button.invoke()
        self.assertFalse(window.busy)
        self.assertEqual(audio.actions, [])
        with patch("gui.filedialog.askopenfilename", return_value=str(official)) as dialog:
            window.select_beatrice_file("model")
        self.assertEqual(dialog.call_args.kwargs["initialdir"], str(official.parent))
        self.assertEqual(window.error.get(), "")
        self.assertEqual(window.voice_options, gui.VOICE_OPTIONS)
        self.assertEqual(window._collect_settings(validate=True)["beatrice_model"], str(official))

    def test_inaccessible_saved_toml_keeps_startup_and_reselection_usable(self):
        plugin, denied, _ = self._beatrice_assets()
        replacement = denied.with_name("readable-custom.toml")
        replacement.write_text(CUSTOM_MODEL_TOML, encoding="utf-8")
        settings.save_settings({"engine_type": "beatrice", "beatrice_plugin": str(plugin),
                                "beatrice_model": str(denied), "beatrice_voice": 1})
        original_open, original_is_file = Path.open, Path.is_file

        def denied_open(path, *args, **kwargs):
            if path == denied:
                raise PermissionError(13, "アクセスが拒否されました", str(path))
            return original_open(path, *args, **kwargs)

        def denied_is_file(path):
            if path == denied:
                raise PermissionError(13, "アクセスが拒否されました", str(path))
            return original_is_file(path)

        audio = FakeAudio()
        with patch.object(Path, "open", denied_open), patch.object(Path, "is_file", denied_is_file):
            window = self._create_window(audio)
            self.assertIn("モデルのTOMLを読み取れません", window.error.get())
            self.assertIn("アクセスが拒否", window.error.get())
            self.assertEqual(tuple(window.voice_combo["values"]), ())
            with self.assertRaisesRegex(ValueError, "モデルのTOMLを読み取れません"):
                window._collect_settings(validate=True)
            window.start_button.invoke()
            self.assertFalse(window.busy)
            self.assertEqual(audio.actions, [])
            with patch("gui.filedialog.askopenfilename", return_value=str(replacement)) as dialog:
                window.select_beatrice_file("model")
            self.assertEqual(dialog.call_args.kwargs["initialdir"], str(self.folder))
            self.assertEqual(window.error.get(), "")
            self.assertEqual(window.beatrice_voice.get(), 0)
            self.assertEqual(window._collect_settings(validate=True)["beatrice_model"], str(replacement))
        self.assertEqual(audio.actions, [])

    def test_monitor_and_gain_changes_preserve_call_while_running(self):
        settings.save_settings({"model_dir": "models", "input_device": MIC_IDENTITY})
        audio = FakeAudio()
        window = self._create_window(audio)
        self.assertEqual(Path(window.model_path.get()), self.models)
        window.call_gain.set(1.2)
        window.monitor_gain.set(.4)
        window._gains_changed()
        self.assertEqual(audio.gains, (1.2, .4))
        window.start_button.invoke()
        self._pump_until(lambda: window.running and not window.busy)
        self.assertEqual((audio.config["input_device"], audio.config["output_device"], audio.config["monitor_device"]), (20, 21, 22))
        window.monitor_button.invoke()
        self.assertTrue(audio.monitor)
        self.assertTrue(audio.running)
        window.last_toggle = 0
        window.monitor_button.invoke()
        self.assertFalse(audio.monitor)
        self.assertTrue(audio.running)
        self.assertEqual(audio.actions, ["start"])
        window.start_button.invoke()
        self._pump_until(lambda: not window.running and not window.busy)
        self.assertEqual(audio.actions, ["start", "stop"])
        window.close()
        self._pump_until(lambda: not self._exists())
        saved = json.loads((self.folder / "settings.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["model_dir"], "models")
        self.assertEqual(saved["input_device"], MIC_IDENTITY)
        self.assertEqual((saved["call_gain"], saved["monitor_gain"]), (1.2, .4))

    def test_missing_saved_device_requires_selection(self):
        settings.save_settings({"input_device": {"name": "missing microphone", "hostapi": "Windows WASAPI"}})
        self.window = gui.VoiceChangerWindow(self.root, FakeAudio())
        self.assertEqual(self.window.combos["input"].current(), -1)
        self.assertTrue(self.window.error.get())
        self.window.start_button.invoke()
        self.assertFalse(self.window.busy)
        self.assertFalse(self.window.running)

    def test_duplicate_directsound_outputs_restore_to_wasapi(self):
        audio = FakeAudio()
        mic, call, monitor = audio.enumerate_devices()
        direct = "Windows DirectSound"
        legacy_mic = dict(mic, id=23, hostapi_name=direct)
        legacy_call = dict(call, id=24, hostapi_name=direct)
        legacy_monitor = dict(monitor, id=25, hostapi_name=direct)
        direct_only = dict(legacy_monitor, id=26, name="DirectSound-only output")
        ambiguous = dict(legacy_monitor, id=27, name="Shared name")
        devices = [mic, call, monitor, legacy_mic, legacy_call, legacy_monitor, direct_only, ambiguous,
                   dict(monitor, id=28, name=ambiguous["name"]), dict(monitor, id=29, name=ambiguous["name"])]
        settings.save_settings({"input_device": settings.device_identity(legacy_mic),
                                "output_device": settings.device_identity(legacy_call),
                                "monitor_device": settings.device_identity(legacy_monitor)})
        with patch.object(audio, "enumerate_devices", return_value=devices):
            self.window = gui.VoiceChangerWindow(self.root, audio)
        config = self.window._collect_settings()
        self.assertEqual((config["input_device"], config["output_device"], config["monitor_device"]), (23, 21, 22))
        for key in ("output", "monitor"):
            indices = {device["id"] for device in self.window.device_lists[key]}
            self.assertEqual(indices, {21, 22, 26, 27, 28, 29})
        self.window._persist()
        restored, _ = settings.load_settings()
        self.assertEqual(restored["output_device"], settings.device_identity(call))
        self.assertEqual(restored["monitor_device"], settings.device_identity(monitor))

    def test_scroll_over_closed_device_choices_keeps_selection(self):
        window = self._create_window(FakeAudio())
        self.root.update()
        with patch.object(tk.Canvas, "yview_scroll") as scroll:
            for combo in window.combos.values():
                index = combo.current()
                combo.event_generate("<MouseWheel>", delta=120, when="now")
                self.assertEqual(combo.current(), index)
        self.assertEqual(scroll.call_count, len(window.combos))
        scroll.assert_called_with(-1, "units")

    def test_close_during_model_loading_cannot_leave_audio_running(self):
        gate = threading.Event()
        audio = FakeAudio(start_gate=gate)
        window = self._create_window(audio)
        try:
            window.start_button.invoke()
            self.assertTrue(audio.start_entered.wait(1))
            window.close()
            # Closing must wait for start to finish before stopping its streams.
            self.assertEqual(audio.actions, [])
            gate.set()
            self._pump_until(lambda: not self._exists())
            self.assertEqual(audio.actions, ["start", "stop"])
            self.assertFalse(audio.running)
        finally:
            gate.set()

    def test_load_failure_returns_to_reselectable_stopped_state(self):
        window = self._create_window(FakeAudio(fail_start=True))
        window.start_button.invoke()
        self._pump_until(lambda: not window.busy)
        self.assertFalse(window.running)
        self.assertIn("controlled model load failure", window.error.get())
        self.assertEqual(str(window.combos["input"]["state"]), "readonly")
        self.assertEqual(str(window.start_button["state"]), "normal")

    def test_beatrice_manifest_defaults_and_independent_voice_settings(self):
        plugin, model, manifest = self._beatrice_assets()
        settings.save_settings({})
        audio = FakeAudio()
        window = self._create_window(audio)
        self.assertEqual(window.engine_type.get(), "beatrice")
        self.assertEqual(window.block_factor.get(), "1")
        self.assertEqual(window.beatrice_voice.get(), 1)
        self.assertEqual(window.pitch_shift.get(), 7)
        self.assertEqual(window.intonation_label.get(), "100%")
        self.assertEqual(window.vq_neighbors.get(), 0)
        self.assertTrue(window.tail_protection.get())
        self.assertEqual(window.clarity_mode.get(), "off")
        self.assertFalse(window.keyboard_suppression.get())
        self.assertFalse(window.vocal_fry_suppression.get())
        self.assertFalse(window.soften_treble.get())
        self.assertEqual(Path(window.beatrice_plugin.get()), plugin)
        self.assertEqual(Path(window.beatrice_model.get()), model)
        # Beatrice validation is independent of the legacy model files.
        (self.models / "G_500000.pth").unlink()
        window.voice_combo.current(2)
        window._voice_changed()
        window.pitch_shift.set(17.35)
        window.formant_shift.set(.5)
        window.intonation_combo.current(gui.INTONATION_OPTIONS.index("80%"))
        window.vq_combo.current(1)
        window._vq_changed()
        window.tail_check.invoke()
        window.clarity_combo.current(2)
        window._clarity_changed()
        window.keyboard_check.invoke()
        self.assertTrue(window.keyboard_suppression.get())
        self.assertFalse(window.vocal_fry_suppression.get())
        self.assertFalse(window.soften_treble.get())
        window.vocal_fry_check.invoke()
        window.treble_check.invoke()
        window.start_button.invoke()
        self._pump_until(lambda: window.running and not window.busy)
        self.assertEqual(audio.config["engine_type"], "beatrice")
        self.assertEqual(audio.config["output_buffer_ms"], 20)
        self.assertEqual(audio.config["beatrice_voice"], 2)
        self.assertEqual(audio.config["pitch_shift"], 17.35)
        self.assertEqual(audio.config["formant_shift"], .5)
        self.assertEqual(audio.config["intonation_intensity"], .8)
        self.assertEqual(audio.config["vq_neighbors"], 2)
        self.assertFalse(audio.config["tail_protection"])
        self.assertEqual(audio.config["clarity_mode"], "strong")
        self.assertIs(audio.config["keyboard_suppression"], True)
        self.assertIs(audio.config["vocal_fry_suppression"], True)
        self.assertIs(audio.config["soften_treble"], True)
        self.assertEqual(str(window.engine_combo["state"]), "disabled")
        self.assertEqual(str(window.voice_combo["state"]), "disabled")
        self.assertEqual(str(window.output_buffer_combo["state"]), "disabled")
        self.assertEqual(str(window.vq_combo["state"]), "disabled")
        self.assertEqual(str(window.intonation_combo["state"]), "disabled")
        self.assertTrue(all(slider.instate(("disabled",)) for slider in window.voice_sliders))
        self.assertIn("disabled", window.tail_check.state())
        self.assertEqual(str(window.clarity_combo["state"]), "disabled")
        self.assertIn("disabled", window.keyboard_check.state())
        self.assertIn("disabled", window.vocal_fry_check.state())
        self.assertIn("disabled", window.treble_check.state())
        window.start_button.invoke()
        self._pump_until(lambda: not window.running and not window.busy)
        self.assertNotIn("disabled", window.vocal_fry_check.state())
        window.keyboard_check.invoke()
        window._persist()
        restored, _ = settings.load_settings()
        self.assertEqual(restored["beatrice_plugin"], manifest["plugin"])
        self.assertEqual(restored["beatrice_model"], manifest["model"])
        self.assertEqual(restored["vq_neighbors"], 2)
        self.assertEqual(restored["pitch_shift"], 17.35)
        self.assertEqual(restored["intonation_intensity"], .8)
        self.assertFalse(restored["tail_protection"])
        self.assertEqual(restored["clarity_mode"], "strong")
        self.assertIs(restored["keyboard_suppression"], False)
        self.assertIs(restored["vocal_fry_suppression"], True)
        self.assertIs(restored["soften_treble"], True)

    def test_fresh_install_selects_japanese_engine_before_assets_exist(self):
        (self.folder / "settings.json").unlink()
        window = self._create_window(FakeAudio())
        self.assertEqual(window.engine_type.get(), "beatrice")
        self.assertEqual(window.block_factor.get(), "1")
        self.assertTrue(window.beatrice_frame.grid_info())
        self.assertFalse(window.llvc_frame.grid_info())
        self.assertEqual(str(window.setup_button["state"]), "normal")
        self.assertEqual(window.beatrice_plugin.get(), "")
        with self.assertRaisesRegex(ValueError, "Beatrice VST3"):
            window._collect_settings(validate=True)

    def test_output_playback_margin_restores_and_persists_independently(self):
        settings.save_settings({"engine_type": "llvc", "output_buffer_ms": 40, "device_latency_ms": 10})
        window = self._create_window(FakeAudio())
        self.assertEqual(window.output_buffer.get(), "40")
        self.assertEqual(window.device_latency.get(), "10")
        window.output_buffer_combo.set("20")
        window._persist()
        restored, _ = settings.load_settings()
        self.assertEqual(restored["output_buffer_ms"], 20)
        self.assertEqual(restored["device_latency_ms"], 10)

    def test_clipping_indicator_uses_actual_counts_not_gain_setting(self):
        window = self._create_window(FakeAudio())
        window.monitor_gain.set(1.21)
        stats = dict(processed_blocks=10, call_output_peak=.5, monitor_output_peak=.7,
                     call_clipped_samples=0, monitor_clipped_samples=0)
        window._display_stats(stats)
        self.assertNotIn("音割れ", window.output_peak_text.get())
        self.assertIn("70%", window.output_peak_text.get())
        self.assertEqual(str(window.output_peak_label["foreground"]), "#586780")
        stats.update(monitor_output_peak=.98, monitor_clipped_samples=12)
        window._display_stats(stats)
        self.assertIn("音割れ", window.output_peak_text.get())
        self.assertIn("12", window.output_peak_text.get())
        self.assertEqual(str(window.output_peak_label["foreground"]), "#a35c0b")
        stats["monitor_clipped_samples"] = 0
        window._display_stats(stats)
        self.assertNotIn("音割れ", window.output_peak_text.get())

    def test_clarity_control_restores_explicit_off(self):
        settings.save_settings({"engine_type": "llvc", "clarity_mode": "off"})
        window = self._create_window(FakeAudio())
        self.assertEqual(window.clarity_mode.get(), "off")
        self.assertEqual(window.clarity_label.get(), "切")
        self.assertEqual(window._collect_settings()["clarity_mode"], "off")

    def test_clarity_defaults_off_for_legacy_preferences(self):
        # Legacy preferences omit clarity_mode.
        window = self._create_window(FakeAudio())
        self.assertEqual(window.clarity_mode.get(), "off")
        window.clarity_combo.current(2)
        window._clarity_changed()
        window._persist()
        restored, _ = settings.load_settings()
        self.assertEqual(restored["clarity_mode"], "strong")

    def test_invalid_clarity_preference_falls_back_to_off(self):
        settings.save_settings({"engine_type": "llvc", "clarity_mode": []})
        window = self._create_window(FakeAudio())
        self.assertEqual(window.clarity_mode.get(), "off")

    def test_explicit_balanced_clarity_is_preserved(self):
        settings.save_settings({"engine_type": "llvc", "clarity_mode": "balanced"})
        window = self._create_window(FakeAudio())
        self.assertEqual(window.clarity_mode.get(), "balanced")
        self.assertEqual(window.clarity_label.get(), "標準")
        self.assertEqual(window._collect_settings()["clarity_mode"], "balanced")

    def test_explicit_strong_clarity_is_preserved(self):
        settings.save_settings({"engine_type": "llvc", "clarity_mode": "strong"})
        window = self._create_window(FakeAudio())
        self.assertEqual(window.clarity_mode.get(), "strong")
        self.assertEqual(window.clarity_label.get(), "強")
        self.assertEqual(window._collect_settings()["clarity_mode"], "strong")

    def test_optional_filters_restore_saved_booleans_only(self):
        settings.save_settings({"engine_type": "beatrice", "keyboard_suppression": "false",
                                "vocal_fry_suppression": True, "soften_treble": True})
        window = self._create_window(FakeAudio())
        self.assertIs(window._collect_settings()["keyboard_suppression"], False)
        self.assertIs(window._collect_settings()["vocal_fry_suppression"], True)
        self.assertIs(window._collect_settings()["soften_treble"], True)

    def test_saved_intonation_and_pitch_remain_in_slider_range(self):
        settings.save_settings({"engine_type": "beatrice", "intonation_intensity": .6, "pitch_shift": 24.})
        window = self._create_window(FakeAudio())
        self.assertEqual(window.intonation_label.get(), "60%")
        self.assertEqual(window._collect_settings()["intonation_intensity"], .6)
        self.assertEqual(tuple(window.intonation_combo["values"]), ("50%", "60%", "70%", "80%", "90%", "100%", "110%", "120%"))
        self.assertEqual(window.pitch_shift.get(), 24.)

    def test_non_finite_saved_voice_settings_restore_defaults(self):
        settings.save_settings({"engine_type": "beatrice", "intonation_intensity": "NaN", "pitch_shift": "Infinity"})
        window = self._create_window(FakeAudio())
        self.assertEqual(window.intonation_label.get(), "100%")
        self.assertEqual(window.pitch_shift.get(), 7.)

    def test_digital_levels_and_denoise_cost_do_not_claim_total_latency(self):
        window = self._create_window(FakeAudio())
        window._display_stats(dict(processed_blocks=10, input_rms=.01, input_session_peak=.5,
                                   inference_ms=1., denoise_ms=.2, denoise_p95_ms=.3,
                                   enhancement_delay_ms=20.))
        self.assertIn("-40.0 dBFS", window.input_level_text.get())
        self.assertIn("-6.0 dBFS", window.input_level_text.get())
        self.assertIn("0.2 ms", window.denoise_status.get())
        self.assertIn("0.3 ms", window.denoise_status.get())
        self.assertIn("設計値 20.0 ms", window.denoise_status.get())
        self.assertIn("全体遅延ではありません", window.denoise_status.get())
        self.assertIn("1.0 ms", window.performance.get())
        window._display_stats(dict(input_rms=0, input_session_peak=0))
        self.assertIn("−∞ dBFS", window.input_level_text.get())
        self.assertEqual(window.denoise_status.get(), "ノイズ抑制: 計測値なし")
        window._display_stats(dict(processed_blocks=10, enhancement_delay_ms=0., denoise_ms=0., denoise_p95_ms=0.))
        self.assertEqual(window.denoise_status.get(), "ノイズ抑制: 切")
        window._display_stats(dict(processed_blocks=10, enhancement_delay_ms=0., keyboard_filter_delay_ms=20.,
                                   keyboard_filter_ms=.15, treble_softener_ms=.12))
        self.assertIn("キー音抑制処理", window.denoise_status.get())
        self.assertIn("追加バッファー: 設計値 20.0 ms", window.denoise_status.get())
        self.assertIn("高音の調整処理: 0.1 ms", window.denoise_status.get())

    def test_voice_diagnostic_is_triggered_by_gui_countdown_and_exports_only_numbers(self):
        audio = FakeAudio()
        audio.profile = None
        audio.start_voice_diagnostic = lambda: setattr(audio, 'profile', dict(phase='quiet', seconds_remaining=2, result=None, error=''))
        audio.voice_diagnostic_snapshot = lambda: audio.profile
        window = self._create_window(audio)
        window.running = True
        audio.running = True
        window.start_voice_diagnostic()
        self.assertIsNone(audio.profile)
        self.assertIn('3秒後', window.voice_diagnostic_text.get())
        with patch('gui.time.monotonic', return_value=window._voice_countdown+1):
            window._update_voice_diagnostic()
        self.assertEqual(audio.profile['phase'], 'quiet')
        self.assertIn('黙って', window.voice_diagnostic_text.get())
        audio.profile = dict(phase='speaking', seconds_remaining=12, result=None, error='')
        window._update_voice_diagnostic()
        self.assertIn('普段の声', window.voice_diagnostic_text.get())
        audio.profile = dict(phase='done', seconds_remaining=0, error='', result=dict(
            started_utc='test-session', pitch_median_hz=140., audio_file_saved=False))
        window._update_voice_diagnostic()
        self.assertIn('測定完了', window.voice_diagnostic_text.get())
        report = json.loads((self.folder/'logs/voice-diagnostic.json').read_text(encoding='utf-8'))
        self.assertEqual(report['result']['pitch_median_hz'], 140.)
        self.assertFalse(report['result']['audio_file_saved'])

    def test_stopping_conversion_during_diagnostic_countdown_cancels_it(self):
        window = self._create_window(FakeAudio())
        window.running = True
        window.start_voice_diagnostic()
        window.running = False
        window._update_voice_diagnostic()
        self.assertIsNone(window._voice_countdown)
        self.assertIn('中止', window.voice_diagnostic_text.get())
        self.assertEqual(str(window.voice_diagnostic_button['state']), 'disabled')

    def test_legacy_engine_preserved_and_switch_changes_buffer_default(self):
        self._beatrice_assets()
        settings.save_settings({"model_dir": "models"})
        window = self._create_window(FakeAudio())
        self.assertEqual(window.engine_type.get(), "llvc")
        self.assertEqual(window.block_factor.get(), "2")
        window.engine_label.set(gui.ENGINE_LABELS["beatrice"])
        window._engine_changed()
        self.assertEqual(window.block_factor.get(), "1")
        window._collect_settings(validate=True)
        window.engine_label.set(gui.ENGINE_LABELS["llvc"])
        window._engine_changed()
        self.assertEqual(window.block_factor.get(), "2")

    def test_model_preparation_runs_off_gui_thread_and_selects_result(self):
        plugin, model, manifest = self._beatrice_assets()
        settings.save_settings({"engine_type": "llvc"})
        audio = FakeAudio()
        window = self._create_window(audio)
        module = types.ModuleType("setup_beatrice")
        install_thread = []
        def install(base, progress_callback=None):
            self.assertEqual(base, self.folder)
            install_thread.append(threading.current_thread())
            progress_callback("prepared fake assets")
            return manifest
        module.install = install
        with patch.dict(sys.modules, {"setup_beatrice": module}):
            window.setup_button.invoke()
            self._pump_until(lambda: not window.setup_active and not window.busy)
        self.assertNotEqual(install_thread, [threading.current_thread()])
        self.assertEqual(window.engine_type.get(), "beatrice")
        self.assertEqual(Path(window.beatrice_plugin.get()), plugin)
        self.assertEqual(Path(window.beatrice_model.get()), model)
        self.assertEqual(audio.actions, [])


if __name__ == "__main__":
    unittest.main()

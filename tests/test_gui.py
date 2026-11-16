"""Hidden GUI integration checks: no real audio, hotkeys, or user preferences.

Run with ``python -m unittest discover -s tests -v``. GUI checks skip on hosts
without a display. Model files used here are empty placeholders; the fake audio
controller deliberately performs no AI inference or device access.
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
        model.touch()
        for name in gui.BEATRICE_FILES:
            (folder / name).touch()
        manifest = {"plugin": str(plugin.relative_to(self.folder)), "model": str(model.relative_to(self.folder))}
        (folder / "installation.json").write_text(json.dumps(manifest), encoding="utf-8")
        return plugin, model, manifest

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
        self.assertEqual(window.vq_neighbors.get(), 0)
        self.assertTrue(window.tail_protection.get())
        self.assertEqual(Path(window.beatrice_plugin.get()), plugin)
        self.assertEqual(Path(window.beatrice_model.get()), model)
        # Beatrice validation is independent of the legacy model files.
        (self.models / "G_500000.pth").unlink()
        window.voice_combo.current(2)
        window._voice_changed()
        window.pitch_shift.set(5.5)
        window.formant_shift.set(.5)
        window.vq_combo.current(1)
        window._vq_changed()
        window.tail_check.invoke()
        window.start_button.invoke()
        self._pump_until(lambda: window.running and not window.busy)
        self.assertEqual(audio.config["engine_type"], "beatrice")
        self.assertEqual(audio.config["output_buffer_ms"], 20)
        self.assertEqual(audio.config["beatrice_voice"], 2)
        self.assertEqual(audio.config["pitch_shift"], 5.5)
        self.assertEqual(audio.config["formant_shift"], .5)
        self.assertEqual(audio.config["vq_neighbors"], 2)
        self.assertFalse(audio.config["tail_protection"])
        self.assertEqual(str(window.engine_combo["state"]), "disabled")
        self.assertEqual(str(window.voice_combo["state"]), "disabled")
        self.assertEqual(str(window.output_buffer_combo["state"]), "disabled")
        self.assertEqual(str(window.vq_combo["state"]), "disabled")
        self.assertIn("disabled", window.tail_check.state())
        window.start_button.invoke()
        self._pump_until(lambda: not window.running and not window.busy)
        window._persist()
        restored, _ = settings.load_settings()
        self.assertEqual(restored["beatrice_plugin"], manifest["plugin"])
        self.assertEqual(restored["beatrice_model"], manifest["model"])
        self.assertEqual(restored["vq_neighbors"], 2)
        self.assertFalse(restored["tail_protection"])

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

"""Verify the existing recorder's paired save and preview flow without devices."""
import json
from pathlib import Path
import sys
import tempfile
import time
import tkinter as tk
from unittest import mock
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'recorder'))
import recorder
from converted_capture import PairedTake


class ConvertedRecorderUITests(unittest.TestCase):
    def test_mode_switch_restores_source_and_starts_paired_independently(self):
        plan = json.loads((recorder.asset_root() / 'prompts.json').read_text(encoding='utf-8'))
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)

        def wait_ready():
            limit = time.monotonic() + 3
            while window.state != 'ready':
                self.assertLess(time.monotonic(), limit)
                root.update()
                time.sleep(.01)

        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(recorder, 'eligible_devices', return_value=([], [])):
            source = recorder.RecordingSession.create(temporary, plan)
            source.save_take(source.next_prompt()['id'], np.full(48_000, .125, np.float32), {})
            original = (source.folder / 'manifest.json').read_bytes()
            window = recorder.RecorderWindow(root, temporary, plan, Path('settings.json'))
            wait_ready()
            self.assertIsNone(window.session)
            self.assertEqual(window.recordings_root, Path(temporary) / 'paired')
            self.assertIn('変換前後の収録', window.progress.get())
            self.assertIn('0 / 32文', window.progress.get())

            window.record_converted.set(False)
            window._switch_recording_mode()
            wait_ready()
            self.assertEqual(window.session.folder, source.folder)
            self.assertEqual(window.session.recording_mode, 'source')

            window.record_converted.set(True)
            window._switch_recording_mode()
            wait_ready()
            window._ensure_session()
            self.assertEqual(window.session.recording_mode, 'paired')
            self.assertEqual(sum(row['status'] == 'accepted' for row in window.session.manifest['utterances']), 0)
            self.assertEqual(window.session.root, Path(temporary) / 'paired')
            self.assertEqual((source.folder / 'manifest.json').read_bytes(), original)
            window.closed = True

    def test_review_preview_save_and_retry_keep_the_two_tracks_together(self):
        plan = json.loads((recorder.asset_root() / 'prompts.json').read_text(encoding='utf-8'))
        microphone = dict(index=3, name='Test microphone', hostapi='Mock', label='Mic')
        headphones = dict(index=4, name='Test headphones', hostapi='Mock', label='Phones')
        raw = np.full(48_000, .125, dtype=np.float32)
        converted = raw * .4
        take = PairedTake(raw, converted, dict(settings=dict(pitch_shift=7.)))
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)

        def wait_for(condition):
            limit = time.monotonic() + 3
            while not condition():
                if time.monotonic() >= limit:
                    self.fail('Recorder did not reach the expected state')
                root.update()
                time.sleep(.01)

        def capture(settings, microphone, stop, *, on_ready, on_progress, cancel):
            on_ready()
            on_progress(1., .125)
            return take

        with (
            tempfile.TemporaryDirectory() as temporary,
            mock.patch.object(recorder, 'eligible_devices', return_value=([microphone], [headphones])),
            mock.patch.object(recorder.RecorderWindow, '_auto_resume'),
            mock.patch.object(recorder, 'load_conversion_settings', return_value={}),
            mock.patch.object(recorder, 'resolve_input_device', return_value=microphone),
            mock.patch.object(recorder, 'capture_converted', side_effect=capture),
            mock.patch.object(recorder, 'play_preview', return_value={}) as playback,
        ):
            window = recorder.RecorderWindow(root, temporary, plan, Path('settings.json'))
            window.toggle_record()
            self.assertEqual(window.state, 'countdown')
            window.countdown_until = time.monotonic() - 1
            wait_for(lambda: window.state == 'review')
            np.testing.assert_array_equal(window.preview, raw)
            np.testing.assert_array_equal(window.converted_preview, converted)
            self.assertEqual(str(window.play_converted_button.cget('state')), 'normal')

            window.output_label.set('Phones')
            window.play(converted=True)
            wait_for(lambda: not window.playing)
            np.testing.assert_array_equal(playback.call_args.args[0], converted)

            prompt_id = window.prompt['id']
            window.keep()
            wait_for(lambda: window.state == 'ready')
            reopened = recorder.RecordingSession.resume(window.session.folder, temporary, plan)
            accepted = next(row for row in reopened.manifest['utterances'] if row['id'] == prompt_id)
            self.assertEqual(accepted['status'], 'accepted')
            self.assertEqual(accepted['source']['format'], accepted['converted']['format'])
            self.assertIsNone(window.preview)
            self.assertIsNone(window.converted_preview)

            window.converted_preview = converted
            window.conversion_metadata = take.metadata
            window._show_review(raw)
            window.retry()
            self.assertIsNone(window.preview)
            self.assertIsNone(window.converted_preview)
            self.assertIsNone(window.conversion_metadata)
            window.closed = True


if __name__ == '__main__':
    unittest.main()

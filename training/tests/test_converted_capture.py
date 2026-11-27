"""Capture aligned block pairs and stop tails without real audio hardware."""
import hashlib
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

from training.recorder import converted_capture


class FakeController:
    def __init__(self):
        self.running = False
        self.error = ''
        self.stats = dict(engine_name='Beatrice', model_delay_estimate_ms=37.5,
                          enhancement_delay_ms=0., keyboard_filter_delay_ms=20.,
                          device_input_ms=10.)
        self.block = np.linspace(-.2, .4, 624, dtype=np.float32)

    def start(self, settings, *, record_pair):
        self.running = True
        self.settings = settings
        self.offer = record_pair
        self.deliver(15)

    def deliver(self, sequence):
        self.offer(self.block, .5 * self.block, sequence)

    def stop(self):
        self.running = False


class ConvertedCaptureTests(unittest.TestCase):
    microphone = dict(index=4, name='test mic', hostapi='WASAPI')

    def setUp(self):
        from setup_beatrice import BIN_FILES

        temporary = self.enterContext(tempfile.TemporaryDirectory())
        model = Path(temporary) / 'model.toml'
        model.write_bytes(b'dummy model configuration')
        for name in BIN_FILES:
            (model.parent / name).write_bytes(name.encode())
        self.settings = dict(engine_type='beatrice', beatrice_model=str(model))

    def test_stop_retains_the_same_blocks_and_half_second_tail(self):
        stop = threading.Event()
        controller = FakeController()

        def ready():
            stop.set()
            for sequence in range(16, 55):
                controller.deliver(sequence)
            # A discarded block after filling the take does not invalidate it.
            controller.deliver(60)

        with patch('audio.AudioController', return_value=controller):
            result = converted_capture.capture_converted(
                self.settings, self.microphone, stop, on_ready=ready)

        self.assertEqual(len(result.raw), 624 + 24000)
        np.testing.assert_array_equal(result.raw, np.resize(controller.block, len(result.raw)))
        np.testing.assert_array_equal(result.converted, result.raw * .5)
        self.assertEqual(result.metadata['processing']['model_delay_estimate_ms'], 37.5)
        files = result.metadata['model_files_sha256']
        self.assertEqual(len(files), 6)
        self.assertEqual(files['model.toml'], hashlib.sha256(b'dummy model configuration').hexdigest())
        self.assertEqual(controller.settings['input_device'], self.microphone['index'])
        self.assertEqual(controller.settings['recording_input_identity'],
                         dict(name='test mic', hostapi='WASAPI'))
        self.assertFalse(controller.running)

    def test_gap_between_retained_blocks_discards_entire_take(self):
        controller = FakeController()
        with patch('audio.AudioController', return_value=controller):
            with self.assertRaisesRegex(RuntimeError, '音声の欠落'):
                converted_capture.capture_converted(
                    self.settings, self.microphone, threading.Event(),
                    on_ready=lambda: controller.deliver(17))
        self.assertFalse(controller.running)

    def test_cancel_closes_microphone_without_returning_a_take(self):
        controller = FakeController()
        cancel = threading.Event()
        with patch('audio.AudioController', return_value=controller):
            result = converted_capture.capture_converted(
                self.settings, self.microphone, threading.Event(), on_ready=cancel.set, cancel=cancel)
        self.assertIsNone(result)
        self.assertFalse(controller.running)


if __name__ == '__main__':
    unittest.main()

"""Exercise recording-only conversion without opening real audio devices."""
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import audio


class RecordingModeTests(unittest.TestCase):
    def test_records_mic_and_conversion_without_opening_output_devices(self):
        controller = audio.AudioController()
        devices = [dict(id=0, hostapi_name='Mock', max_input_channels=1, max_output_channels=0)]
        engine = Mock(sample_rate=48_000, spec=['process', 'reset', 'close', 'sample_rate'])
        engine.process.side_effect = lambda source: source * .5
        capture = Mock(latency=.01, active=True, stopped=False)
        received = threading.Event()
        received_after_gap = threading.Event()
        pairs = []

        def record_pair(source, converted, sequence):
            pairs.append((source.copy(), converted.copy(), sequence))
            if len(pairs) == 2:
                received.set()
            if len(pairs) == 3:
                received_after_gap.set()

        with (
            patch.object(audio, 'enumerate_devices', return_value=devices),
            patch.object(audio.sd, 'InputStream', return_value=capture) as input_stream,
            patch.object(audio.sd, 'OutputStream') as output_stream,
            patch.object(audio.OutputRouter, 'publish') as publish,
            patch('engine_factory.create_engine', return_value=engine),
            patch.object(audio, 'time', SimpleNamespace(perf_counter=lambda: 1.0)),
        ):
            try:
                controller.start(dict(input_device=0, monitor_enabled=True), record_pair=record_pair)
                self.assertEqual(input_stream.call_count, 1)
                stream_settings = input_stream.call_args.kwargs
                self.assertEqual(stream_settings['samplerate'], 48_000)
                self.assertEqual(stream_settings['channels'], 1)
                capture.start.assert_called_once_with()

                # Processing the second block proves the worker finished handling the first.
                microphone = np.linspace(-.4, .6, 2 * controller.frames, dtype=np.float32)
                timing = SimpleNamespace(currentTime=1., inputBufferAdcTime=.99)
                stream_settings['callback'](microphone[:, None], len(microphone), timing, False)
                self.assertTrue(received.wait(2), controller.error or 'No converted recording arrived')
                after_gap = microphone[:controller.frames] * .25
                overflow = SimpleNamespace(input_overflow=True)
                stream_settings['callback'](after_gap[:, None], len(after_gap), timing, overflow)
                self.assertTrue(received_after_gap.wait(2), controller.error or 'No block arrived after overflow')
                self.assertTrue(controller.running)
                self.assertEqual(controller.error, '')
                self.assertEqual(controller.router.call.size, 0)
                self.assertEqual(controller.router.monitor.size, 0)
            finally:
                controller.stop()

            output_stream.assert_not_called()
            publish.assert_not_called()

        self.assertEqual([sequence for _, _, sequence in pairs], [0, 1, 3])
        expected_blocks = (*np.split(microphone, 2), after_gap)
        for (source, converted, _), expected in zip(pairs, expected_blocks, strict=True):
            np.testing.assert_array_equal(source, expected)
            np.testing.assert_array_equal(converted, expected * .5)
        self.assertFalse(controller.running)
        self.assertFalse(controller.worker.is_alive())
        capture.abort.assert_called_once_with()
        capture.close.assert_called_once_with()
        engine.close.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()

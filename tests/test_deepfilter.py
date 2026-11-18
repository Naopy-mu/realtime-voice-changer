"""Real pretrained neural-state reset, validation and fixed-delay checks."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
MODEL = ROOT/'models/enhancement/DeepFilterNet3_ll'


@unittest.skipUnless((MODEL/'MODEL.json').is_file(), 'prepare official DeepFilterNet model first')
class DeepFilterTests(unittest.TestCase):
    def setUp(self):
        from deepfilter import DeepFilter
        self.filter = DeepFilter()
        self.addCleanup(self.filter.close)

    def test_reset_repeats_identical_voice_and_removes_pending_tail(self):
        t = np.arange(480*35, dtype=np.float64)/48000.
        source = (.07*np.sin(2*np.pi*190*t)+.025*np.sin(2*np.pi*380*t)).astype(np.float32)
        def render():
            return np.concatenate([self.filter.process(source[i:i+480])
                                   for i in range(0, len(source), 480)])
        first = render()
        self.assertTrue(np.isfinite(first).all())
        self.assertGreater(float(np.max(np.abs(first))), 1e-6)
        self.filter.reset()
        np.testing.assert_allclose(render(), first, atol=1e-7, rtol=1e-6)
        self.filter.reset()
        for _ in range(8):
            np.testing.assert_array_equal(self.filter.process(np.zeros(480, np.float32)), np.zeros(480))

    def test_malformed_audio_fails_without_touching_neural_state(self):
        for invalid in (np.zeros(479, np.float32), np.zeros((480, 1), np.float32),
                        np.zeros(480, np.float64), np.full(480, np.nan, np.float32)):
            with self.subTest(shape=invalid.shape, dtype=invalid.dtype):
                with self.assertRaises(ValueError):
                    self.filter.process(invalid)
        np.testing.assert_array_equal(self.filter.process(np.zeros(480, np.float32)), np.zeros(480))
        self.filter.close()
        with self.assertRaises(RuntimeError):
            self.filter.process(np.zeros(480, np.float32))

    def test_hash_mismatch_is_a_startup_error(self):
        from deepfilter import DeepFilter
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as directory:
            destination = Path(directory)
            for source in MODEL.iterdir():
                if source.is_file():
                    shutil.copy2(source, destination/source.name)
            # Corrupt a trusted graph: it must be rejected before executing it.
            graph = destination/'enc.onnx'
            with graph.open('ab') as handle:
                handle.write(b'not-the-published-graph')
            with self.assertRaises((ValueError, RuntimeError)):
                DeepFilter(model_dir=destination)

    def test_default_streaming_wrapper_uses_model_and_keeps_13ms_output_length(self):
        from noise_suppression import StreamingNoiseSuppressor
        wrapper = StreamingNoiseSuppressor('balanced', self.filter)
        self.addCleanup(wrapper.close)
        self.assertEqual(wrapper.delay_samples, 960)
        zeros = np.zeros(624, np.float32)
        for _ in range(10):
            result = wrapper.process(zeros)
            np.testing.assert_array_equal(result, zeros)
            self.assertLess(len(wrapper.pending), 480)
            self.assertLessEqual(len(wrapper.ready), 480)


if __name__ == '__main__':
    unittest.main()

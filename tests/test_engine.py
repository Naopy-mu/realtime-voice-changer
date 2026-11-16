"""Regression checks against the actual published neural model (CPU only)."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from engine import LLVCEngine


@unittest.skipUnless((ROOT / "models" / "G_500000.pth").is_file()
                     and (ROOT / "models" / "config.json").is_file(),
                     "official LLVC checkpoint and config are not installed")
class ActualEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # One model load and trace for the entire class keeps this test practical.
        cls.engine = LLVCEngine(ROOT / "models", chunk_factor=2, threads=1)
        cls.traced_runner = cls.engine._runner
        cls.chunks = np.random.default_rng(8312).normal(0., .075, (4, cls.engine.chunk_size)).astype(np.float32)

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def setUp(self):
        self.engine._runner = self.traced_runner
        self.engine.reset()

    def test_traced_and_eager_inference_match_across_four_stateful_chunks(self):
        self.assertEqual(self.engine.optimization, "torchscript", self.engine.optimization_error)
        traced = np.concatenate([self.engine.process(chunk) for chunk in self.chunks])
        self.engine._runner = lambda *args: self.engine._model(*args, pad=not self.engine._model.lookahead)
        self.engine.reset()
        eager = np.concatenate([self.engine.process(chunk) for chunk in self.chunks])
        np.testing.assert_allclose(traced, eager, rtol=1e-4, atol=1e-6)
        self.assertTrue(np.isfinite(traced).all())
        self.assertEqual(traced.dtype, np.float32)
        self.assertGreater(float(np.max(np.abs(traced))), 0.)
        self.assertFalse(np.allclose(traced, self.chunks.reshape(-1)))

    def test_reset_discards_previous_voice_history(self):
        first = self.engine.process(self.chunks[0])
        self.engine.process(self.chunks[1])
        self.engine.reset()
        repeated = self.engine.process(self.chunks[0])
        np.testing.assert_array_equal(first, repeated)

    def test_invalid_shape_dtype_and_nonfinite_input_are_rejected(self):
        bad_inputs = [
            np.zeros(self.engine.chunk_size-1, np.float32),
            np.zeros((self.engine.chunk_size, 1), np.float32),
            np.zeros(self.engine.chunk_size, np.float64),
            np.full(self.engine.chunk_size, np.nan, np.float32),
            np.full(self.engine.chunk_size, np.inf, np.float32),
        ]
        for bad in bad_inputs:
            with self.subTest(shape=bad.shape, dtype=str(bad.dtype), finite=bool(np.isfinite(bad).all())):
                with self.assertRaises(ValueError):
                    self.engine.process(bad)


class MissingModelTests(unittest.TestCase):
    def test_missing_model_reports_required_files(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "G_500000.pth"):
                LLVCEngine(directory)


if __name__ == "__main__":
    unittest.main()

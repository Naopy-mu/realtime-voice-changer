"""Synthetic parity and no-CPU-fallback tests for the CUDA-only remote CLI."""
from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


gpu = module('gpu_fit_remote', ROOT / 'adaptation/gpu_fit_remote.py')
cpu = module('source_head', ROOT / 'adaptation/source_head.py')


class GPUFitTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(321)
        matrix = np.eye(128) + rng.normal(scale=.0015, size=(128, 128))
        bias = rng.normal(scale=.02, size=128)
        pairs = []
        for i in range(15):
            x = rng.normal(size=(80 + i, 128))
            pairs.append((x, x @ matrix.T + bias))
        return (np.concatenate([x for x, _ in pairs]), np.concatenate([y for _, y in pairs]),
                np.array([len(x) for x, _ in pairs], dtype='<i8'), pairs)

    def test_torch_float64_ridge_selection_matches_approved_numpy_recipe(self):
        torch.set_num_threads(4)
        x, y, lengths, pairs = self.fixture()
        expected, old = cpu.choose_correction(pairs[:12], pairs[12:])
        actual, selection, proof, timings = gpu.fit_select(x, y, lengths, 12, device='cpu')
        self.assertIsNotNone(actual)
        self.assertEqual(actual['regularization'], expected['regularization'])
        self.assertEqual(actual['strength'], expected['strength'])
        np.testing.assert_allclose(actual['matrix'], expected['matrix'], rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(actual['bias'], expected['bias'], rtol=1e-10, atol=1e-11)
        self.assertAlmostEqual(selection['baseline_validation_feature_error'], old['baseline_validation_feature_error'], places=13)
        self.assertAlmostEqual(selection['selected_validation_feature_error'], old['selected_validation_feature_error'], places=13)
        self.assertEqual(len(selection['trials']), 20)
        self.assertEqual(proof['linear_solves'], 5)
        self.assertEqual(proof['dtype'], 'torch.float64')
        self.assertFalse(selection['selection_uses_final_heldout'])
        self.assertTrue(all(value['cuda_event_elapsed_ms'] is None for value in timings.values()))

    def test_no_improvement_retains_baseline(self):
        torch.set_num_threads(4)
        x, y, lengths, pairs = self.fixture()
        offset = int(lengths[:12].sum())
        y[offset:] = x[offset:]
        selected, report, _, _ = gpu.fit_select(x, y, lengths, 12, device='cpu')
        self.assertIsNone(selected)
        self.assertEqual(report['baseline_validation_feature_error'], 0.)
        self.assertEqual(report['selected_validation_feature_error'], 0.)

    def test_transfer_schema_rejects_extra_heldout_field_and_cli_refuses_cpu(self):
        x, y, lengths, _ = self.fixture()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / 'features.npz'
            np.savez(path, x=x, y=y, lengths=lengths, fit_count=np.array(12, dtype='<i8'))
            loaded = gpu.load_dataset(path)
            self.assertEqual(loaded[3], 12)
            output = root / 'not-created'
            with patch.object(torch.cuda, 'is_available', return_value=False), redirect_stdout(io.StringIO()):
                self.assertEqual(gpu.main(['--dataset', str(path), '--output', str(output)]), 2)
            self.assertFalse(output.exists())
            wrong = root / 'extra-field.npz'
            np.savez(wrong, x=x, y=y, lengths=lengths, fit_count=np.array(12, dtype='<i8'), heldout=x[:10])
            with self.assertRaisesRegex(gpu.FitError, 'exactly x, y, lengths and fit_count'):
                gpu.load_dataset(wrong)


if __name__ == '__main__':
    unittest.main()

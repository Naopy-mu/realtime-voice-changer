"""Behavioral tests for the experimental source adapter, using synthetic data."""
import hashlib
import importlib.util
import io
import json
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np

MODULE = Path(__file__).resolve().parents[1] / 'adaptation/source_head.py'
spec = importlib.util.spec_from_file_location('source_head', MODULE)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class SourceAdaptationTests(unittest.TestCase):
    def test_pcm_fullscale_endpoints_rejected_but_unclipped_high_peaks_pass(self):
        rate = 48000
        tone = np.rint(10000 * np.sin(np.arange(rate) * (2 * np.pi * 100 / rate))).astype('<i2')
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'synthetic-pcm.wav'
            for peak in (32113, 32440, 32765, 32766, -32767, 32767, -32768):
                with self.subTest(received_pcm_peak=peak):
                    samples = tone.copy()
                    samples[1000] = peak
                    with wave.open(str(path), 'wb') as handle:
                        handle.setnchannels(1)
                        handle.setsampwidth(2)
                        handle.setframerate(rate)
                        handle.writeframes(samples.tobytes())
                    if peak in (32767, -32768):
                        with self.assertRaisesRegex(adapter.AdaptationError, r'Received PCM16 reaches \+32767 or -32768 in 1 samples'):
                            adapter.read_audio(path)
                    else:
                        converted, metadata = adapter.read_audio(path)
                        self.assertEqual(converted.dtype, np.float32)
                        self.assertTrue(np.isfinite(converted).all())
                        self.assertAlmostEqual(metadata['recording_peak'], abs(peak) / 32768)

    def test_affine_folding_preserves_output_without_new_temporal_work(self):
        rng = np.random.default_rng(11)
        values = rng.normal(size=(200, 128))
        weight = rng.normal(size=(128, 128, 1))
        bias = rng.normal(size=128)
        correction = np.eye(128) + rng.normal(scale=.005, size=(128, 128))
        correction_bias = rng.normal(scale=.01, size=128)
        folded_weight, folded_bias = adapter.fold_head(weight, bias, correction, correction_bias)
        expected = (values @ weight[:, :, 0].T + bias) @ correction.T + correction_bias
        actual = values @ folded_weight[:, :, 0].T + folded_bias
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
        self.assertEqual(folded_weight.shape, weight.shape)
        with self.assertRaises(adapter.AdaptationError):
            adapter.fold_head(weight, bias, correction * np.nan, correction_bias)

    def test_dtw_accepts_monotonic_duration_change_and_rejects_unrelated_pairs(self):
        rng = np.random.default_rng(21)
        features = rng.normal(size=(70, 128))
        x, aligned, metrics = adapter.dtw_align(features, np.repeat(features, 2, axis=0))
        np.testing.assert_allclose(x, aligned, rtol=1e-12, atol=1e-12)
        self.assertLess(metrics['mean_cosine_distance'], 1e-12)
        with self.assertRaises(adapter.AdaptationError):
            adapter.dtw_align(features, rng.normal(size=(70, 128)))
        with self.assertRaises(adapter.AdaptationError):
            adapter.dtw_align(features, np.repeat(features, 4, axis=0))

    def test_regularized_learning_improves_independent_validation(self):
        rng = np.random.default_rng(17)
        channels = 12
        transform = np.eye(channels) + rng.normal(scale=.015, size=(channels, channels))
        bias = rng.normal(scale=.03, size=channels)
        pairs = []
        for _ in range(12):
            values = rng.normal(size=(100, channels))
            pairs.append((values, values @ transform.T + bias))
        selected, report = adapter.choose_correction(pairs[:9], pairs[9:])
        self.assertIsNotNone(selected)
        self.assertLess(report['selected_validation_feature_error'], report['baseline_validation_feature_error'] * .1)
        self.assertFalse(report['selection_uses_final_heldout'])
        # Independent validation matching the baseline must retain the baseline,
        # even though training pairs strongly favor a learned transformation.
        unchanged_validation = [(x, x) for x, _ in pairs[9:]]
        selected, report = adapter.choose_correction(pairs[:9], unchanged_validation)
        self.assertIsNone(selected)
        self.assertEqual(report['selected_validation_feature_error'], 0)

    def test_final_heldout_is_excluded_from_training_and_validation_split(self):
        train = [dict(id=f'train-{i}', split='train') for i in range(24)]
        heldout = [dict(id=f'test-{i}', split='heldout') for i in range(8)]
        fit, validation = adapter.split_training(train + heldout)
        self.assertEqual(len(fit), 19)
        self.assertEqual(len(validation), 5)
        self.assertEqual({x['id'] for x in fit + validation}, {x['id'] for x in train})
        self.assertEqual(adapter.split_training(list(reversed(train)) + heldout), (fit, validation))

    def test_cache_identity_includes_audio_and_encoder_checkpoint(self):
        self.assertNotEqual(adapter.feature_cache_key('a' * 64), adapter.feature_cache_key('b' * 64))
        self.assertNotEqual(adapter.feature_cache_key('a' * 64), adapter.feature_cache_key('a' * 64, 'c' * 64))

    def test_pitch_measurement_uses_training_only_and_does_not_change_settings(self):
        entries = [dict(id='train-one', split='train', source_path='source.wav', target_path='target.wav'),
                   dict(id='final-test', split='heldout', source_path='DO-NOT-READ.wav', target_path='DO-NOT-READ.wav')]
        reads = []
        def read(path):
            reads.append(path.name)
            if path.name == 'DO-NOT-READ.wav':
                raise AssertionError('Final test recording used for pitch calibration')
            return np.full(16000, .1 if path.name == 'source.wav' else .2), {}
        world = SimpleNamespace(harvest=lambda audio, *args, **kwargs: (np.full(100, audio[0] * 1000), np.arange(100)))
        with patch.object(adapter, 'read_audio', side_effect=read), patch.dict('sys.modules', {'pyworld': world}):
            report = adapter.pitch_statistics(entries)
        self.assertEqual(reads, ['source.wav', 'target.wav'])
        self.assertEqual(report['suggested_constant_pitch_shift_semitones'], 12.)
        self.assertTrue(report['not_a_formant_measurement'])
        self.assertFalse(report['applied_automatically'])

    def phone_fixture(self):
        prefix = np.full(1000, .1, dtype='<f2')
        prefix[0] = .001
        head = np.full(adapter.PHONE_HEAD_BYTES // 2, .2, dtype='<f2')
        reference = np.concatenate((prefix, head))
        baseline = reference.copy()
        baseline[0] = np.nextafter(baseline[0], np.float16(1))
        return reference, baseline

    def test_platform_rounding_requires_explicit_hash_exact_head_and_tight_bounds(self):
        reference, baseline = self.phone_fixture()
        data, changed = reference.tobytes(), baseline.tobytes()
        trusted = hashlib.sha256(changed).hexdigest()
        with self.assertRaisesRegex(adapter.AdaptationError, 'Supply --base-phone-sha256'):
            adapter.validate_base_phone(data, changed)
        report = adapter.validate_base_phone(data, changed, trusted)
        self.assertEqual(report['changed_backbone_words'], 1)
        self.assertEqual(report['maximum_fp16_ulp_difference'], 1)
        self.assertTrue(report['head_exact'])
        with self.assertRaisesRegex(adapter.AdaptationError, 'supplied trusted'):
            adapter.validate_base_phone(data, changed, '0' * 64)
        baseline[0] = np.nextafter(baseline[0], np.float16(1))
        changed = baseline.tobytes()
        with self.assertRaisesRegex(adapter.AdaptationError, 'rounding limits'):
            adapter.validate_base_phone(data, changed, hashlib.sha256(changed).hexdigest())
        reference[-1] = .21
        changed = reference.tobytes()
        with self.assertRaisesRegex(adapter.AdaptationError, 'head differs'):
            adapter.validate_base_phone(data, changed, hashlib.sha256(changed).hexdigest())

    def test_new_bundle_preserves_baseline_backbone_credit_and_other_files(self):
        reference, baseline = self.phone_fixture()
        adapted = reference.copy()
        adapted[-1] = .21
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = root / 'baseline'
            base.mkdir()
            for name in adapter.BINS:
                (base / name).write_bytes(b'x' * 64)
            (base / 'phone_extractor.bin').write_bytes(baseline.tobytes())
            (base / 'model.toml').write_text('[voice.0]\nname="fixture"\n')
            credit = '学習元音声：きみのともだち（ITAコーパスを読み上げたもの）\n'.encode('utf-8')
            (base / 'CREDIT.txt').write_bytes(credit)
            (root / 'reference.bin').write_bytes(reference.tobytes())
            (root / 'adapted.bin').write_bytes(adapted.tobytes())
            hashes = {path.name: adapter.sha256(path) for path in base.iterdir()}
            report = adapter.create_adapted_bundle(base, root / 'adapted.bin', root / 'reference.bin',
                root / 'new-model', hashes['phone_extractor.bin'])
            result = (root / 'new-model/phone_extractor.bin').read_bytes()
            self.assertEqual(result[:-adapter.PHONE_HEAD_BYTES], baseline.tobytes()[:-adapter.PHONE_HEAD_BYTES])
            self.assertEqual(result[-adapter.PHONE_HEAD_BYTES:], adapted.tobytes()[-adapter.PHONE_HEAD_BYTES:])
            self.assertEqual((root / 'new-model/CREDIT.txt').read_bytes(), credit)
            self.assertTrue(report['credit_file_retained'])
            self.assertEqual({path.name: adapter.sha256(path) for path in base.iterdir()}, hashes)
            for name in adapter.BINS[1:]:
                self.assertEqual((root / 'new-model' / name).read_bytes(), (base / name).read_bytes())

    def make_fixture(self, root):
        own, target, upstream = root / 'source', root / 'target', root / 'upstream'
        (own / 'audio').mkdir(parents=True)
        target.mkdir()
        (upstream / 'beatrice_trainer').mkdir(parents=True)
        (upstream / 'assets/pretrained').mkdir(parents=True)
        script, checkpoint = upstream / 'beatrice_trainer/__main__.py', upstream / 'assets/pretrained/122_checkpoint_03000000.pt'
        script.write_text('raise RuntimeError("MUST NOT IMPORT FOR CHECK-ONLY")\n')
        checkpoint.write_bytes(b'not-a-torch-checkpoint')
        rows, targets = [], []
        for index in range(32):
            identifier = f'EMOTION100_{index + 1:03d}'
            split = 'train' if index < 24 else 'heldout'
            source_path, target_path = own / 'audio' / (identifier + '.wav'), target / (identifier + '.wav')
            for path, rate, amplitude in ((source_path, 48000, .05 + index * .001), (target_path, 24000, .1)):
                samples = (np.sin(np.arange(rate) * (index + 80) * 2 * np.pi / rate) * amplitude * 32767).astype('<i2')
                with wave.open(str(path), 'wb') as handle:
                    handle.setnchannels(1)
                    handle.setsampwidth(2)
                    handle.setframerate(rate)
                    handle.writeframes(samples.tobytes())
            target_sha = adapter.sha256(target_path)
            rows.append(dict(id=identifier, split=split, status='accepted', target_path=target_path.name,
                             target_sha256=target_sha,
                             source=dict(path='audio/' + source_path.name, sha256=adapter.sha256(source_path))))
            targets.append(dict(id=identifier, split=split, prepared=dict(path=target_path.name, sha256=target_sha)))
        targets.extend(dict(id='unused-' + str(i), split='train', prepared={}) for i in range(392))
        source_manifest, target_manifest = own / 'manifest.json', target / 'manifest.json'
        source_manifest.write_text(json.dumps(dict(schema_version=1, task='source-speaker-adaptation',
            target_corpus_id='kokage-mono-ita-v5', target_archive_sha256=adapter.CORPUS_SHA256, utterances=rows)))
        target_manifest.write_text(json.dumps(dict(complete=True, corpus_id='kokage-mono-ita-v5',
            source_archive=dict(sha256=adapter.CORPUS_SHA256), clips=targets)))
        return source_manifest, target_manifest, upstream, script, checkpoint

    def test_check_only_verifies_recordings_pairing_and_hashes_without_loading_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            own, target, upstream, script, checkpoint = self.make_fixture(root)
            output = root / 'untouched-output'
            with patch.object(adapter, 'SOURCE_SHA256', adapter.sha256(script)), patch.object(
                    adapter, 'CHECKPOINT_SHA256', adapter.sha256(checkpoint)), patch.object(
                    adapter, 'TARGET_MANIFEST_SHA256', adapter.sha256(target)):
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(adapter.main(['--source-manifest', str(own), '--target-manifest', str(target),
                        '--upstream', str(upstream), '--output', str(output), '--check-only']), 0)
                self.assertFalse(output.exists())
                plan = adapter.verify_inputs(own, target, upstream)
                self.assertEqual(len(plan['fit_ids']), 19)
                self.assertEqual(len(plan['validation_ids']), 5)
                self.assertEqual(len(plan['heldout_ids']), 8)
                source = json.loads(own.read_text())
                source['utterances'][0]['split'] = 'heldout'
                own.write_text(json.dumps(source))
                with self.assertRaisesRegex(adapter.AdaptationError, 'split mismatch'):
                    adapter.verify_inputs(own, target, upstream)
                source['utterances'][0]['split'] = 'train'
                source['utterances'][0]['source']['sha256'] = '0' * 64
                own.write_text(json.dumps(source))
                with self.assertRaisesRegex(adapter.AdaptationError, 'SHA256 mismatch'):
                    adapter.verify_inputs(own, target, upstream)

    def test_existing_output_is_not_modified_on_refusal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'existing'
            output.mkdir()
            existing = output / 'adaptation-report.json'
            existing.write_text('DO NOT CHANGE')
            with patch.object(adapter, 'verify_inputs', return_value={}), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                result = adapter.main(['--source-manifest', str(root / 's.json'),
                    '--target-manifest', str(root / 't.json'), '--upstream', str(root), '--output', str(output)])
            self.assertEqual(result, 2)
            self.assertEqual(existing.read_text(), 'DO NOT CHANGE')


if __name__ == '__main__':
    unittest.main()

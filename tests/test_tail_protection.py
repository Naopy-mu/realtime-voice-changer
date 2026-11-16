"""Exact-digital-silence tail protection, without recording a real microphone."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from beatrice_vst import BeatriceVSTEngine, SilenceTailProtection
from setup_beatrice import resolve_installation


class TailProtectionTests(unittest.TestCase):
    def test_cold_silence_advances_model_but_output_envelope_is_exactly_zero(self):
        protection = SilenceTailProtection()
        silence = np.zeros(624, np.float32)
        for _ in range(30):
            prepared, envelope = protection.prepare(silence)
            self.assertEqual(prepared.shape, silence.shape)
            self.assertEqual(prepared.dtype, np.float32)
            self.assertTrue(np.all(prepared != 0.))
            np.testing.assert_array_equal(prepared[::2], np.full(312, 1e-12, np.float32))
            np.testing.assert_array_equal(prepared[1::2], np.full(312, -1e-12, np.float32))
            np.testing.assert_array_equal(envelope, np.zeros(624))
        np.testing.assert_array_equal(silence, np.zeros(624))

    def test_even_extremely_quiet_nonzero_phoneme_is_never_gated_or_attenuated(self):
        protection = SilenceTailProtection()
        quiet = np.zeros(624, np.float32)
        quiet[311] = 1e-20
        prepared, envelope = protection.prepare(quiet)
        self.assertIs(prepared, quiet)
        self.assertIsNone(envelope)
        self.assertEqual(protection.silent_samples, 0)
        _, following = protection.prepare(np.zeros(624, np.float32))
        np.testing.assert_array_equal(following, np.ones(624))

    def test_200ms_hold_50ms_fade_and_exact_mute_are_sample_continuous_across_blocks(self):
        protection = SilenceTailProtection()
        protection.prepare(np.array([.1], np.float32))
        sizes = (480, 624, 2000, 3000, 624, 2500, 2496, 624, 1000)
        envelopes = []
        for size in sizes:
            prepared, envelope = protection.prepare(np.zeros(size, np.float32))
            self.assertEqual(prepared.shape, (size,))
            self.assertEqual(envelope.shape, (size,))
            envelopes.append(envelope)
        actual = np.concatenate(envelopes)
        expected = np.clip((12000-np.arange(len(actual), dtype=np.float64))/2400., 0., 1.).astype(np.float32)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual[:9600], np.ones(9600))
        self.assertTrue(np.all(np.diff(actual[9600:12001]) <= 0.))
        np.testing.assert_array_equal(actual[12000:], np.zeros(len(actual)-12000))

    def test_reset_discards_pending_tail_and_disabled_mode_preserves_baseline(self):
        protection = SilenceTailProtection()
        protection.prepare(np.ones(624, np.float32))
        self.assertEqual(protection.silent_samples, 0)
        protection.reset()
        _, envelope = protection.prepare(np.zeros(624, np.float32))
        np.testing.assert_array_equal(envelope, np.zeros(624))
        disabled = SilenceTailProtection(enabled=False)
        for audio in (np.zeros(624, np.float32), np.full(624, .25, np.float32)):
            prepared, envelope = disabled.prepare(audio)
            self.assertIs(prepared, audio)
            self.assertIsNone(envelope)


@unittest.skipUnless((ROOT / "external/beatrice/installation.json").is_file(),
                     "official external Beatrice plugin/model are not installed")
class ActualVSTTailTests(unittest.TestCase):
    def test_actual_vst_preserves_pending_voiced_tail_then_returns_exact_silence(self):
        installed = resolve_installation(ROOT)
        protected = BeatriceVSTEngine(installed["plugin"], installed["model"],
                                      chunk_size=624, tail_protection=True)
        self.addCleanup(protected.close)
        legacy = BeatriceVSTEngine(installed["plugin"], installed["model"],
                                   chunk_size=624, tail_protection=False)
        self.addCleanup(legacy.close)
        zeros = np.zeros(624, np.float32)
        for _ in range(30):
            np.testing.assert_array_equal(protected.process(zeros), zeros)
        # Continuous generated harmonics, cut at a block boundary. This exercises
        # the plugin's delayed voice output without involving an audio device.
        t = np.arange(624*24, dtype=np.float64)/48000.
        voiced = (.08*np.sin(2*np.pi*150*t)+.03*np.sin(2*np.pi*300*t)
                  +.01*np.sin(2*np.pi*450*t)).astype(np.float32)
        active_peaks = [0., 0.]
        for begin in range(0, len(voiced), 624):
            for index, engine in enumerate((protected, legacy)):
                converted = engine.process(voiced[begin:begin+624])
                self.assertEqual(converted.shape, (624,))
                active_peaks[index] = max(active_peaks[index], float(np.max(np.abs(converted))))
        self.assertTrue(all(peak > 1e-6 for peak in active_peaks))
        protected_tail, legacy_tail = [], []
        for _ in range(30):
            protected_tail.append(protected.process(zeros))
            legacy_tail.append(legacy.process(zeros))
        protected_tail = np.concatenate(protected_tail)
        legacy_tail = np.concatenate(legacy_tail)
        self.assertEqual(len(protected_tail), 30*624)
        self.assertTrue(np.isfinite(protected_tail).all())
        self.assertGreater(float(np.max(np.abs(protected_tail[:624*4]))), 1e-6)
        np.testing.assert_array_equal(legacy_tail, np.zeros_like(legacy_tail))
        np.testing.assert_array_equal(protected_tail[12000:], np.zeros(len(protected_tail)-12000))
        protected.reset()
        np.testing.assert_array_equal(protected.process(zeros), zeros)


if __name__ == "__main__":
    unittest.main()

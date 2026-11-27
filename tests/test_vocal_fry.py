"""Check causal repair of alternating voice cycles with generated signals."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from vocal_fry import VocalFrySuppressor


RATE = 48000


def synthetic_voice():
    time = np.arange(RATE) / RATE
    modal = .003 * np.sin(2 * np.pi * 140 * time) + .0007 * np.sin(2 * np.pi * 280 * time)
    alternating = .0016 * np.sin(2 * np.pi * 70 * time)
    audio = modal.copy()
    audio[14400:24000] += alternating[14400:24000]
    return audio.astype(np.float32), time


def amplitude(audio, time, frequency):
    return abs(np.dot(audio, np.exp(-2j * np.pi * frequency * time))) * 2 / len(audio)


class VocalFrySuppressorTests(unittest.TestCase):
    def test_reduces_low_alternation_without_attenuating_modal_harmonics(self):
        audio, time = synthetic_voice()
        result = VocalFrySuppressor().process(audio)
        affected = slice(19200, 24000)
        for frequency, expected, tolerance in ((70, .1, .015), (140, 1., .01), (280, 1., .01)):
            original = amplitude(audio[affected], time[affected], frequency)
            corrected = amplitude(result[affected], time[affected], frequency)
            self.assertAlmostEqual(corrected / original, expected, delta=tolerance)
        np.testing.assert_array_equal(result[:14400], audio[:14400])
        np.testing.assert_array_equal(result[25920:], audio[25920:])

    def test_preserves_ordinary_low_voice_and_unvoiced_audio(self):
        time = np.arange(RATE) / RATE
        ordinary = .009 * np.sin(2 * np.pi * 140 * time)
        ordinary[14400:28800] = .012 * np.sin(2 * np.pi * 70 * time[14400:28800])
        ordinary[28800:38400] = np.random.default_rng(42).normal(0, .001, 9600)
        ordinary[38400:] = 0.
        audio = ordinary.astype(np.float32)
        np.testing.assert_array_equal(VocalFrySuppressor().process(audio), audio)

    def test_keeps_repair_as_alternating_cycles_become_less_similar(self):
        audio, time = synthetic_voice()
        audio[17280:24000] += .0011 * np.sin(2 * np.pi * 70 * time[17280:24000])
        result = VocalFrySuppressor().process(audio)
        strong_alternation = slice(19200, 24000)
        original = amplitude(audio[strong_alternation], time[strong_alternation], 70)
        corrected = amplitude(result[strong_alternation], time[strong_alternation], 70)
        self.assertLess(corrected, original * .15)

    def test_pause_clears_modal_reference_before_lower_voice(self):
        time = np.arange(RATE) / RATE
        audio = .009 * np.sin(2 * np.pi * 180 * time)
        audio[14400:19200] = 0.
        audio[19200:] += .004 * np.sin(2 * np.pi * 90 * time[19200:])
        audio = audio.astype(np.float32)
        np.testing.assert_array_equal(VocalFrySuppressor().process(audio), audio)

    def test_preserves_fricative_and_silence_after_active_repair(self):
        audio, _ = synthetic_voice()
        audio[21600:24000] = np.random.default_rng(4).normal(0, .001, 2400)
        audio[24000:] = 0.
        result = VocalFrySuppressor().process(audio)
        np.testing.assert_array_equal(result[21672:], audio[21672:])
        self.assertGreater(np.max(np.abs(result[19200:21600] - audio[19200:21600])), .001)

        audio, _ = synthetic_voice()
        audio[21600:] = 0.
        result = VocalFrySuppressor().process(audio)
        np.testing.assert_array_equal(result[21624:], audio[21624:])

    def test_preserves_stream_shape_and_history_across_chunk_sizes(self):
        audio, _ = synthetic_voice()
        expected = VocalFrySuppressor().process(audio)
        for chunk_size in (1, 624, 1248, 2496):
            with self.subTest(chunk_size=chunk_size):
                stage = VocalFrySuppressor()
                pieces = [stage.process(audio[start:start+chunk_size])
                          for start in range(0, len(audio), chunk_size)]
                result = np.concatenate(pieces)
                np.testing.assert_array_equal(result, expected)
                self.assertEqual(result.dtype, np.float32)
                self.assertEqual(stage.delay_ms, 0.)

    def test_reset_discards_active_repair_and_pitch_context(self):
        audio, _ = synthetic_voice()
        stage = VocalFrySuppressor()
        stage.process(audio[:19213])
        stage.reset()
        rest = audio[19213:].copy()
        np.testing.assert_array_equal(stage.process(rest), VocalFrySuppressor().process(rest))

    def test_rejects_invalid_audio(self):
        stage = VocalFrySuppressor()
        for bad_audio in (np.zeros(5, np.float64), np.zeros((2, 3), np.float32),
                          np.array([np.nan], np.float32)):
            with self.subTest(input=bad_audio):
                with self.assertRaises(ValueError):
                    stage.process(bad_audio)


if __name__ == '__main__':
    unittest.main()

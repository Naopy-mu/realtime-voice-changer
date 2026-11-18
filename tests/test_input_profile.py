from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from input_profile import estimate_pitch


class PitchMeasurementTests(unittest.TestCase):
    def test_known_harmonic_frequencies_including_stronger_second_harmonic(self):
        t = np.arange(1280)/16000.
        for frequency in (80., 120., 160., 220., 320.):
            with self.subTest(hz=frequency):
                voice = .04*np.sin(2*np.pi*frequency*t)+.06*np.sin(4*np.pi*frequency*t)
                voice += np.random.default_rng(3).normal(0, .001, len(t))
                result = estimate_pitch(voice)
                self.assertIsNotNone(result)
                self.assertLess(abs(result['hz']-frequency)/frequency, .01)
                self.assertGreater(result['confidence'], .9)

    def test_silence_and_aperiodic_noise_are_not_reported_as_voice(self):
        self.assertIsNone(estimate_pitch(np.zeros(1280)))
        self.assertIsNone(estimate_pitch(np.random.default_rng(8).normal(0, .03, 1280)))

    def test_gui_diagnostic_range_includes_low_and_high_pitched_voice(self):
        t = np.arange(1280)/16000.
        for frequency in (50., 60., 440., 500.):
            with self.subTest(hz=frequency):
                voice = .05*np.sin(2*np.pi*frequency*t)+.02*np.sin(4*np.pi*frequency*t)
                result = estimate_pitch(voice, minimum_hz=50., maximum_hz=500.)
                self.assertIsNotNone(result)
                self.assertLess(abs(result['hz']-frequency)/frequency, .01)


if __name__ == '__main__':
    unittest.main()

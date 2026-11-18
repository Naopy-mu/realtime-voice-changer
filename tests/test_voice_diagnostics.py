"""Self-timed diagnostics use the real stream packets without changing audio."""
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from voice_diagnostics import VoiceDiagnosticSession


class VoiceDiagnosticTests(unittest.TestCase):
    def test_quiet_then_speech_reports_actual_packet_levels_and_pitch(self):
        quiet = np.zeros(4800, np.float32)
        t = np.arange(24000)/48000.
        speech = (.07*np.sin(2*np.pi*150*t)+.03*np.sin(2*np.pi*300*t)).astype(np.float32)
        source = np.concatenate((quiet, speech))
        original = source.copy()
        session = VoiceDiagnosticSession(.1, .5)
        self.addCleanup(session.cancel)
        for start in range(0, len(source), 624):
            packet = source[start:start+624]
            self.assertTrue(session.offer(packet, packet*.25))
            session.queue.join()
        session.thread.join(1)
        snapshot = session.snapshot()
        self.assertEqual(snapshot['phase'], 'done')
        result = snapshot['result']
        self.assertEqual(result['quiet']['input_rms'], 0.)
        self.assertEqual(result['speech']['seconds'], .5)
        self.assertAlmostEqual(result['speech']['converted_rms']/result['speech']['input_rms'], .25)
        self.assertAlmostEqual(result['pitch_median_hz'], 150., delta=1.)
        self.assertFalse(result['audio_file_saved'])
        self.assertFalse(result['secondary_microphone_opened'])
        self.assertEqual(result['dropped_diagnostic_packets'], 0)
        np.testing.assert_array_equal(source, original)

    def test_cancel_does_not_claim_a_completed_measurement(self):
        session = VoiceDiagnosticSession()
        session.cancel()
        self.assertEqual(session.snapshot()['phase'], 'cancelled')
        self.assertIsNone(session.snapshot()['result'])
        self.assertFalse(session.offer(np.ones(624, np.float32), np.ones(624, np.float32)))

    def test_slow_analysis_keeps_queue_bounded_and_offers_do_not_wait(self):
        entered, release = threading.Event(), threading.Event()
        def blocked_pitch(*args, **kwargs):
            entered.set()
            release.wait(3)
            return None
        with patch('voice_diagnostics.estimate_pitch', side_effect=blocked_pitch):
            session = VoiceDiagnosticSession(0., 1.)
            try:
                audio = np.ones(624, np.float32)*.04
                for _ in range(6):
                    session.offer(audio, audio)
                    session.queue.join()
                session.offer(audio, audio)
                self.assertTrue(entered.wait(1))
                accepted = sum(session.offer(audio, audio) for _ in range(50))
                self.assertLessEqual(accepted, 4)
                self.assertLessEqual(session.queue.qsize(), 4)
                self.assertGreaterEqual(session.snapshot()['dropped_packets'], 46)
            finally:
                release.set()
                session.cancel()

    def test_invalid_diagnostic_packet_is_an_isolated_error(self):
        session = VoiceDiagnosticSession(0., .2)
        self.addCleanup(session.cancel)
        session.offer(np.full(624, np.nan, np.float32), np.ones(624, np.float32))
        session.queue.join()
        session.thread.join(1)
        self.assertEqual(session.snapshot()['phase'], 'error')
        self.assertIsNone(session.snapshot()['result'])


if __name__ == '__main__':
    unittest.main()

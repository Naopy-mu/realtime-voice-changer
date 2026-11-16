"""IPC client validation; optional actual host checks never open audio devices."""
from pathlib import Path
import io
import queue
import struct
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from engine_beatrice import BeatriceEngine


class ClientUnitTests(unittest.TestCase):
    def client_shell(self):
        client = BeatriceEngine.__new__(BeatriceEngine)
        client.chunk_size = 8
        client.last_inference_ms = client.last_roundtrip_ms = 0.
        return client

    def test_plugin_time_is_distinct_from_ipc_roundtrip_and_output_is_owned(self):
        client = self.client_shell()
        converted = np.linspace(-.2, .2, 8, dtype="<f4")
        reply = b"A" + struct.pack("<d", 1.25) + converted.tobytes()
        client._request = Mock(return_value=reply)
        with patch("engine_beatrice.time.perf_counter", side_effect=[10., 10.008]):
            result = client.process(np.ones(8, np.float32))
        self.assertAlmostEqual(client.last_inference_ms, 1.25)
        self.assertAlmostEqual(client.last_roundtrip_ms, 8.)
        np.testing.assert_array_equal(result, converted)
        self.assertTrue(result.flags.owndata)
        self.assertEqual(client._request.call_args.args[0][:1], b"A")

    def test_invalid_input_does_not_reach_the_host(self):
        client = self.client_shell()
        client._request = Mock()
        for invalid in (np.zeros(7, np.float32), np.zeros((8, 1), np.float32),
                        np.zeros(8, np.float64), np.full(8, np.nan, np.float32)):
            with self.subTest(shape=invalid.shape, dtype=str(invalid.dtype)):
                with self.assertRaises(ValueError):
                    client.process(invalid)
        client._request.assert_not_called()

    def test_bad_audio_responses_raise_instead_of_returning_original_input(self):
        client = self.client_shell()
        for reply in (b"wrong", b"R"+b"\0"*40,
                      b"A"+struct.pack("<d", float("nan"))+np.ones(8, np.float32).tobytes(),
                      b"A"+struct.pack("<d", 1.)+np.full(8, np.nan, np.float32).tobytes()):
            with self.subTest(reply_prefix=reply[:1]):
                client._request = Mock(return_value=reply)
                with self.assertRaises(RuntimeError):
                    client.process(np.ones(8, np.float32))

    def test_host_error_and_missing_response_fail_closed(self):
        client = self.client_shell()
        client._closed = False
        client._lock = threading.RLock()
        client._process = SimpleNamespace(stdin=io.BytesIO())
        client._replies = queue.Queue()
        client._replies.put(b'E{"error":"model failed"}')
        with self.assertRaisesRegex(RuntimeError, "model failed"):
            client._request(b"R")
        client._terminate = Mock()
        with self.assertRaises(RuntimeError):
            client._request(b"R", timeout=.001)
        client._terminate.assert_called_once()


@unittest.skipUnless((ROOT / "external/beatrice/installation.json").is_file(),
                     "official external Beatrice plugin/model are not installed")
class ActualClientTests(unittest.TestCase):
    def new_client(self):
        engine = BeatriceEngine(dict(beatrice_voice=1, pitch_shift=7., formant_shift=0.), chunk_factor=1)
        self.addCleanup(engine.close)
        return engine

    def test_actual_13ms_conversion_reset_and_close_leave_no_helper_process(self):
        engine = self.new_client()
        self.assertEqual(engine.sample_rate, 48000)
        self.assertEqual(engine.chunk_size, 624)
        t = np.arange(624, dtype=np.float32)/48000
        chunk = (.05*np.sin(2*np.pi*150*t)+.02*np.sin(2*np.pi*300*t)).astype(np.float32)
        blocks = [engine.process(chunk) for _ in range(8)]
        self.assertTrue(all(block.shape == chunk.shape and np.isfinite(block).all() for block in blocks))
        self.assertGreater(max(float(np.max(np.abs(block))) for block in blocks), 1e-7)
        self.assertFalse(np.allclose(blocks[-1], chunk))
        self.assertGreaterEqual(engine.last_inference_ms, 0.)
        self.assertGreaterEqual(engine.last_roundtrip_ms, engine.last_inference_ms)
        engine.reset()
        self.assertEqual(engine.process(np.zeros(624, np.float32)).shape, (624,))
        engine.close()
        engine.close()
        self.assertEqual(engine._process.poll(), 0)
        engine._reader.join(2)
        self.assertFalse(engine._reader.is_alive())

    def test_terminated_actual_helper_raises_and_cannot_pass_through_original_voice(self):
        engine = self.new_client()
        process = engine._process
        process.terminate()
        process.wait(3)
        with self.assertRaises(RuntimeError):
            engine.process(np.full(engine.chunk_size, .25, np.float32))
        engine.close()
        self.assertIsNotNone(process.poll())
        engine._reader.join(2)
        self.assertFalse(engine._reader.is_alive())


if __name__ == "__main__":
    unittest.main()

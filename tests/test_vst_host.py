"""Framing and ordinary VST3 state checks; no external plugin or device needed."""
import io
import json
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from beatrice_vst import component_preset
from vst_host import MAX_FRAME, read_frame, serve, write_frame


def framed(payload):
    return struct.pack("<I", len(payload)) + payload


class PresetTests(unittest.TestCase):
    def test_standard_preset_preserves_class_id_and_points_to_component_chunk(self):
        class_id = b"1234567890ABCDEF1234567890ABCDEF"
        template = b"VST3" + struct.pack("<i", 1) + class_id + struct.pack("<q", 48)
        model = Path("external/日本語モデル/voice.toml").resolve()
        preset = component_preset(template, model, 1, 7., -.5)
        self.assertEqual(preset[:4], b"VST3")
        self.assertEqual(preset[8:40], class_id)
        list_offset = struct.unpack("<q", preset[40:48])[0]
        self.assertEqual(preset[list_offset:list_offset+12], b"List"+struct.pack("<i", 1)+b"Comp")
        component_offset, component_size = struct.unpack("<qq", preset[list_offset+12:list_offset+28])
        self.assertEqual(component_offset, 48)
        self.assertEqual(component_offset+component_size, list_offset)
        body_size = struct.unpack("<i", preset[48:52])[0]
        self.assertEqual(body_size+4, component_size)
        param_id, variant, path_size = struct.unpack("<hii", preset[52:62])
        self.assertEqual((param_id, variant), (1, 2))
        self.assertEqual(preset[62:62+path_size].decode("utf-8"), str(model))

    def test_invalid_vst_state_template_is_rejected(self):
        for template in (b"", b"VST3", b"NOT3"+b"\0"*48):
            with self.subTest(template=template[:4]):
                with self.assertRaises(ValueError):
                    component_preset(template, Path("model.toml"), 1, 7., 0.)


class FrameTests(unittest.TestCase):
    def test_round_trip_binary_frame_is_exact(self):
        payload = bytes(range(256))*3
        stream = io.BytesIO()
        write_frame(stream, payload)
        stream.seek(0)
        self.assertEqual(read_frame(stream), payload)

    def test_invalid_sizes_and_truncated_frames_are_rejected(self):
        for data in (struct.pack("<I", 0), struct.pack("<I", MAX_FRAME+1),
                     b"\x01\0", struct.pack("<I", 4), struct.pack("<I", 4)+b"ab"):
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    read_frame(io.BytesIO(data))


class StubEngine:
    sample_rate, chunk_size = 48000, 8
    engine_name, voice_name = "test VST", "test voice"
    reported_latency_samples, algorithmic_latency_base_ms = 0, 37.5

    def __init__(self, **configuration):
        self.closed = False

    def process(self, audio):
        return audio*.5

    def reset(self):
        pass

    def close(self):
        self.closed = True


class HostProtocolTests(unittest.TestCase):
    def test_audio_reset_and_quit_protocol_includes_processing_time(self):
        samples = np.linspace(-.25, .25, 8, dtype="<f4")
        request = framed(b"{}") + framed(b"A"+samples.tobytes()) + framed(b"R") + framed(b"Q")
        output = io.BytesIO()
        with patch("beatrice_vst.BeatriceVSTEngine", StubEngine):
            self.assertEqual(serve(io.BytesIO(request), output), 0)
        output.seek(0)
        self.assertTrue(json.loads(read_frame(output))["ok"])
        audio_reply = read_frame(output)
        self.assertEqual(audio_reply[:1], b"A")
        self.assertGreaterEqual(struct.unpack("<d", audio_reply[1:9])[0], 0.)
        np.testing.assert_array_equal(np.frombuffer(audio_reply[9:], dtype="<f4"), samples*.5)
        self.assertEqual(read_frame(output), b"R")
        self.assertEqual(read_frame(output), b"Q")

    def test_invalid_audio_or_unknown_command_reports_error_and_exits(self):
        for payload in (b"A"+b"\0"*4, b"Rextra", b"unknown"):
            with self.subTest(command=payload[:1]):
                output = io.BytesIO()
                with patch("beatrice_vst.BeatriceVSTEngine", StubEngine), patch("sys.stderr", io.StringIO()):
                    result = serve(io.BytesIO(framed(b"{}")+framed(payload)), output)
                self.assertEqual(result, 1)
                output.seek(0)
                self.assertTrue(json.loads(read_frame(output))["ok"])
                error = read_frame(output)
                self.assertEqual(error[:1], b"E")
                self.assertEqual(json.loads(error[1:])["error_type"], "ValueError")


if __name__ == "__main__":
    unittest.main()

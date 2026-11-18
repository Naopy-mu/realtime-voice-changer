from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RECORDER = ROOT / 'recorder'
sys.path.insert(0, str(RECORDER))
import core
import prepare_prompts
import recorder


class SourceRecorderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = json.loads((RECORDER / 'prompts.json').read_text(encoding='utf-8'))

    def test_pilot_extended_and_target_holdout_separation(self):
        target = json.loads((ROOT / 'work/kokage-mono-ita-v5/manifest.json').read_text(encoding='utf-8'))
        target_splits = {row['id']: row['split'] for row in target['clips']}
        pilot = core.selected_rows(self.plan)
        extended = core.selected_rows(self.plan, True)
        self.assertEqual(len(pilot), 32)
        self.assertEqual(sum(row['split'] == 'train' for row in pilot), 24)
        self.assertEqual(sum(row['split'] == 'heldout' for row in pilot), 8)
        self.assertEqual(len(extended), 70)
        self.assertEqual(sum(row['split'] == 'train' for row in extended), 60)
        self.assertEqual(sum(row['split'] == 'heldout' for row in extended), 10)
        self.assertTrue({row['id'] for row in pilot} <= {row['id'] for row in extended})
        for row in extended:
            self.assertEqual(row['split'], target_splits[row['id']])

    def test_pinned_text_payloads_hash_and_complete_ids(self):
        report = json.loads((RECORDER / 'ita-text-source.json').read_text(encoding='utf-8'))
        texts = {}
        for entry in report['files']:
            payload = (RECORDER / 'ita-text' / entry['path']).read_bytes()
            self.assertEqual(hashlib.sha256(payload).hexdigest(), entry['sha256'])
            if entry['path'] in ('emotion_transcript_utf8.txt', 'recitation_transcript_utf8.txt'):
                texts.update(prepare_prompts.parse_text(payload))
        self.assertEqual(len(texts), 424)
        self.assertEqual(set(texts), {row['id'] for row in self.plan['utterances']})

    def test_capture_is_bounded_and_refuses_nonfinite_samples(self):
        capture = core.CaptureBuffer(max_frames=100)
        self.assertTrue(capture.feed(np.ones(60, dtype=np.float32)))
        self.assertFalse(capture.feed(np.ones(70, dtype=np.float32)))
        self.assertFalse(capture.feed(np.ones(10, dtype=np.float32)))
        self.assertEqual(len(capture.finish()), 100)
        with self.assertRaises(ValueError):
            capture.feed(np.array([np.nan], dtype=np.float32))

    def test_save_raw_pcm_metrics_no_overwrite_and_resume_integrity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'recordings'
            session = core.RecordingSession.create(root, self.plan)
            prompt = session.next_prompt()
            self.assertEqual(list((session.folder / 'audio').iterdir()), [])
            samples = np.linspace(-1.1, 1.1, core.RATE, dtype=np.float32)
            row = session.save_take(prompt['id'], samples, dict(name='HyperX QuadCast 2', hostapi='Windows WASAPI'))
            path = session.folder / row['source']['path']
            with wave.open(str(path), 'rb') as audio:
                self.assertEqual(audio.getframerate(), 48000)
                self.assertEqual(audio.getnchannels(), 1)
                self.assertEqual(audio.getsampwidth(), 2)
                self.assertEqual(audio.getnframes(), len(samples))
                actual = np.frombuffer(audio.readframes(len(samples)), dtype='<i2')
            expected = np.clip(np.rint(samples.astype(np.float64) * 32768), -32768, 32767).astype('<i2')
            np.testing.assert_array_equal(actual, expected)
            self.assertGreater(row['source']['metrics']['clipping_count'], 0)
            with self.assertRaises(ValueError):
                session.save_take(prompt['id'], samples, {})
            resumed = core.RecordingSession.resume(session.folder, root, self.plan)
            self.assertNotEqual(resumed.next_prompt()['id'], prompt['id'])
            path.write_bytes(path.read_bytes()[:-2] + b'xx')
            with self.assertRaises(ValueError):
                core.RecordingSession.resume(session.folder, root, self.plan)

    def test_skip_extend_and_split_tampering(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'recordings'
            session = core.RecordingSession.create(root, self.plan)
            prompt = session.next_prompt()
            session.skip(prompt['id'])
            session.extend()
            self.assertEqual(len(session.manifest['utterances']), 70)
            self.assertEqual(session.manifest['utterances'][0]['status'], 'skipped')
            path = session.folder / 'manifest.json'
            manifest = json.loads(path.read_text(encoding='utf-8'))
            manifest['utterances'][0]['split'] = 'heldout' if manifest['utterances'][0]['split'] == 'train' else 'train'
            path.write_bytes(core.json_bytes(manifest))
            with self.assertRaises(ValueError):
                core.RecordingSession.resume(session.folder, root, self.plan)

    def test_device_selection_prefers_hyperx_wasapi_and_excludes_wdmks(self):
        hosts = [dict(name='Windows WASAPI'), dict(name='Windows WDM-KS'), dict(name='MME')]
        devices = [dict(name='Other Mic', hostapi=0, max_input_channels=1, max_output_channels=0),
                   dict(name='HyperX QuadCast 2', hostapi=2, max_input_channels=1, max_output_channels=0),
                   dict(name='HyperX QuadCast 2', hostapi=0, max_input_channels=1, max_output_channels=0),
                   dict(name='HyperX QuadCast 2', hostapi=1, max_input_channels=1, max_output_channels=0),
                   dict(name='Headphones', hostapi=0, max_input_channels=0, max_output_channels=2)]
        with mock.patch.object(recorder.sd, 'query_hostapis', return_value=hosts), mock.patch.object(recorder.sd, 'query_devices', return_value=devices):
            inputs, outputs = recorder.eligible_devices()
        self.assertEqual(inputs[0]['index'], 2)
        self.assertTrue(all('WDM-KS' not in row['hostapi'] for row in inputs))
        self.assertEqual(outputs[0]['name'], 'Headphones')

    def test_packaged_self_check_never_opens_microphone(self):
        with mock.patch.object(sys, 'argv', ['recorder.py', '--self-check']), mock.patch.object(recorder.sd, 'InputStream') as stream, mock.patch.object(recorder.tk, 'Tk') as tk_root:
            self.assertEqual(recorder.main(), 0)
        stream.assert_not_called()
        tk_root.assert_not_called()

    def test_fresh_input_identity_uses_wasapi_and_never_a_reused_index(self):
        selected = dict(index=3, name='HyperX QuadCast 2', hostapi='Windows WASAPI')
        hosts = [dict(name='Windows WDM-KS'), dict(name='Windows WASAPI')]
        devices = [dict(name='HyperX QuadCast 2', hostapi=0, max_input_channels=2),
                   dict(name='Other Mic', hostapi=1, max_input_channels=1),
                   dict(name='HyperX QuadCast 2', hostapi=1, max_input_channels=2)]
        with mock.patch.object(recorder.sd, 'query_hostapis', return_value=hosts), mock.patch.object(recorder.sd, 'query_devices', return_value=devices):
            actual = recorder.resolve_input_device(selected)
            self.assertEqual(actual['index'], 2)
            settings = recorder.input_stream_arguments(actual)
            self.assertEqual(settings['device'], 2)
            self.assertEqual(settings['blocksize'], 0)
            self.assertEqual(settings['latency'], .04)
            self.assertEqual(settings['samplerate'], 48000)
            self.assertIsInstance(settings['extra_settings'], recorder.sd.WasapiSettings)
            with self.assertRaises(RuntimeError):
                recorder.resolve_input_device(dict(selected, name='Missing microphone'))
            with self.assertRaises(RuntimeError):
                recorder.resolve_input_device(dict(selected, hostapi='Windows WDM-KS'))

    def test_windowed_self_check_report_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'check.json'
            with mock.patch.object(sys, 'argv', ['recorder.py', '--self-check-report', str(path)]), mock.patch.object(sys, 'stdout', None), mock.patch.object(recorder.sd, 'InputStream') as stream:
                self.assertEqual(recorder.main(), 0)
                with self.assertRaises(FileExistsError):
                    recorder.main()
            report = json.loads(path.read_text(encoding='utf-8'))
            self.assertTrue(report['ok'])
            self.assertFalse(report['microphone_opened'])
            self.assertEqual((report['train'], report['heldout']), (24, 8))
            stream.assert_not_called()

    def test_capture_worker_raw_samples_and_overflow_refusal(self):
        import queue
        for overflow in (False, True):
            window = recorder.RecorderWindow.__new__(recorder.RecorderWindow)
            window.stop = threading.Event()
            window.events = queue.Queue(maxsize=16)
            window.device_used = dict(index=4, name='HyperX QuadCast 2', hostapi='Windows WASAPI')
            window.elapsed, window.level = 0., 0.
            blocks = [np.full((1024, 1), .125, dtype=np.float32) for _ in range(16)]

            class FakeStream:
                def __init__(self, **kwargs):
                    self.callback = kwargs['callback']
                    self.kwargs = kwargs

                def __enter__(self):
                    def produce():
                        for block in blocks:
                            self.callback(block, len(block), None, overflow)
                            time.sleep(.003)
                        window.stop.set()
                    self.thread = threading.Thread(target=produce)
                    self.thread.start()
                    return self

                def __exit__(self, *args):
                    self.thread.join(timeout=2)

            with mock.patch.object(recorder.sd, 'InputStream', FakeStream), mock.patch.object(recorder, 'resolve_input_device', side_effect=lambda selected: selected):
                window._capture()
            event, payload = window.events.get_nowait()
            if overflow:
                self.assertEqual(event, 'error')
                self.assertIn('欠落', payload)
            else:
                self.assertEqual(event, 'captured')
                np.testing.assert_array_equal(payload, np.concatenate(blocks).reshape(-1))


if __name__ == '__main__':
    unittest.main()

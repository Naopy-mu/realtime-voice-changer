from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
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
        for overflow, amplitude in ((False, .125), (True, .125), (False, 0.), (False, 1 / 32768)):
            window = recorder.RecorderWindow.__new__(recorder.RecorderWindow)
            window.stop = threading.Event()
            window.events = queue.Queue(maxsize=16)
            window.device_used = dict(index=4, name='HyperX QuadCast 2', hostapi='Windows WASAPI')
            window.elapsed, window.level = 0., 0.
            blocks = [np.full((1024, 1), amplitude, dtype=np.float32) for _ in range(16)]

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
            if overflow or amplitude == 0:
                self.assertEqual(event, 'error')
                self.assertIn('欠落' if overflow else '無音', payload)
            else:
                self.assertEqual(event, 'captured')
                np.testing.assert_array_equal(payload, np.concatenate(blocks).reshape(-1))

    def test_capture_initializes_worker_com_before_portaudio_and_balances_failure(self):
        import queue
        for result in (0, 1):
            order = []
            ole32 = SimpleNamespace(
                CoInitializeEx=mock.Mock(side_effect=lambda *args: order.append('init') or result),
                CoUninitialize=mock.Mock(side_effect=lambda: order.append('uninit')))
            window = recorder.RecorderWindow.__new__(recorder.RecorderWindow)
            window.stop = threading.Event()
            window.events = queue.Queue(maxsize=16)
            window.device_used = dict(index=45, name='HyperX QuadCast 2', hostapi='Windows WASAPI')
            window.elapsed, window.level = 0., 0.

            def resolve(selected):
                order.append('resolve')
                return selected

            def fail_open(**kwargs):
                order.append('open')
                raise RuntimeError('simulated stream failure')

            with mock.patch.object(recorder.os, 'name', 'nt'), mock.patch.object(recorder.ctypes, 'WinDLL', return_value=ole32), mock.patch.object(recorder, 'resolve_input_device', side_effect=resolve), mock.patch.object(recorder.sd, 'InputStream', side_effect=fail_open):
                window._capture()
            self.assertEqual(order, ['init', 'resolve', 'open', 'uninit'])
            event, detail = window.events.get_nowait()
            self.assertEqual(event, 'error')
            self.assertIn('simulated stream failure', detail)
            ole32.CoInitializeEx.assert_called_once_with(None, 0)
            ole32.CoUninitialize.assert_called_once_with()

    def test_existing_com_apartment_is_accepted_without_uninitializing(self):
        ole32 = SimpleNamespace(CoInitializeEx=mock.Mock(return_value=-2147417850),
                                CoUninitialize=mock.Mock())
        with mock.patch.object(recorder.os, 'name', 'nt'), mock.patch.object(recorder.ctypes, 'WinDLL', return_value=ole32):
            with recorder.windows_audio_com():
                pass
        ole32.CoUninitialize.assert_not_called()

    def test_other_com_errors_refuse_audio_and_do_not_uninitialize(self):
        ole32 = SimpleNamespace(CoInitializeEx=mock.Mock(return_value=-2147467259),
                                CoUninitialize=mock.Mock())
        with mock.patch.object(recorder.os, 'name', 'nt'), mock.patch.object(recorder.ctypes, 'WinDLL', return_value=ole32):
            with self.assertRaisesRegex(RuntimeError, '0x80004005'):
                with recorder.windows_audio_com():
                    self.fail('Failed COM initialization must not reach audio work')
        ole32.CoUninitialize.assert_not_called()

    def test_playback_worker_also_initializes_com_and_balances_failure(self):
        import queue
        order = []
        ole32 = SimpleNamespace(
            CoInitializeEx=mock.Mock(side_effect=lambda *args: order.append('init') or 0),
            CoUninitialize=mock.Mock(side_effect=lambda: order.append('uninit')))
        window = recorder.RecorderWindow.__new__(recorder.RecorderWindow)
        window.state, window.playing = 'review', False
        window.preview = np.ones(48000, dtype=np.float32) * .125
        window.outputs = [dict(label='Headphones', index=8)]
        window.output_label = SimpleNamespace(get=lambda: 'Headphones')
        window.events = queue.Queue(maxsize=16)
        window._controls = lambda: None
        window.status = SimpleNamespace(set=lambda value: None)

        def fail_play(*args, **kwargs):
            order.append('play')
            raise RuntimeError('simulated playback failure')

        def inline_thread(*, target, **kwargs):
            return SimpleNamespace(start=target)

        with mock.patch.object(recorder.os, 'name', 'nt'), mock.patch.object(recorder.ctypes, 'WinDLL', return_value=ole32), mock.patch.object(recorder, 'play_preview', side_effect=fail_play), mock.patch.object(recorder.threading, 'Thread', side_effect=inline_thread):
            window.play()
        self.assertEqual(order, ['init', 'play', 'uninit'])
        event, detail = window.events.get_nowait()
        self.assertEqual(event, 'preview_finished')
        self.assertIn('simulated playback failure', detail['error'])

    def test_preview_resamples_to_native_rate_stereo_without_modifying_capture(self):
        samples = (.25 * np.sin(2 * np.pi * 1000 * np.arange(4800) / 48000)).astype(np.float32)
        before = samples.tobytes()
        device = dict(index=7, name='Headphones', hostapi='Windows WASAPI',
                      default_samplerate=44100, max_output_channels=2)
        data, arguments = recorder.preview_stream_data(samples, device)
        self.assertEqual(data.shape, (4410, 2))
        self.assertEqual(data.dtype, np.float32)
        np.testing.assert_array_equal(data[:, 0], data[:, 1])
        self.assertFalse(np.shares_memory(data, samples))
        self.assertEqual(samples.tobytes(), before)
        self.assertEqual(arguments['samplerate'], 44100)
        self.assertEqual(arguments['device'], 7)
        self.assertIsInstance(arguments['extra_settings'], recorder.sd.WasapiSettings)

    def test_preview_at_capture_rate_mono_does_not_need_resampler(self):
        samples = np.full(4800, .125, dtype=np.float32)
        device = dict(index=8, hostapi='MME', default_samplerate=48000, max_output_channels=1)
        with mock.patch.dict(sys.modules, {'scipy.signal': None}):
            data, arguments = recorder.preview_stream_data(samples, device)
        self.assertEqual(data.shape, (4800, 1))
        np.testing.assert_array_equal(data[:, 0], samples)
        self.assertFalse(np.shares_memory(data, samples))
        self.assertIsNone(arguments['extra_settings'])

    def test_preview_resolves_exact_output_and_validates_before_playing(self):
        selected = dict(index=42, name='My Headphones', hostapi='Windows WASAPI')
        hosts = [dict(name='MME'), dict(name='Windows WASAPI')]
        devices = [dict(name='My Headphones', hostapi=0, max_output_channels=2, default_samplerate=48000),
                   dict(name='Other Headphones', hostapi=1, max_output_channels=2, default_samplerate=48000),
                   dict(name='My Headphones', hostapi=1, max_output_channels=2, default_samplerate=44100)]
        calls = []
        samples = np.full(4800, .125, dtype=np.float32)

        class FakeOutputStream:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                calls.append(('open', kwargs))
            def start(self):
                out = np.empty((4500, self.kwargs['channels']), dtype=np.float32)
                try:
                    self.kwargs['callback'](out, len(out), None, False)
                except recorder.sd.CallbackStop:
                    self.kwargs['finished_callback']()
                calls.append(('written', out))
            def abort(self):
                calls.append(('abort',))
            def close(self):
                calls.append(('close',))

        with mock.patch.object(recorder.sd, 'query_hostapis', return_value=hosts), mock.patch.object(recorder.sd, 'query_devices', return_value=devices), mock.patch.object(recorder.sd, 'check_output_settings', side_effect=lambda **kwargs: calls.append(('check', kwargs))), mock.patch.object(recorder.sd, 'OutputStream', FakeOutputStream):
            actual = recorder.play_preview(samples, selected)
            self.assertEqual(actual['index'], 2)
            self.assertEqual(calls[0][0], 'check')
            self.assertEqual(calls[0][1]['device'], 2)
            self.assertEqual(calls[0][1]['channels'], 2)
            self.assertEqual(calls[0][1]['samplerate'], 44100)
            self.assertEqual(calls[1][0], 'open')
            self.assertEqual(calls[1][1]['channels'], 2)
            self.assertEqual(calls[1][1]['device'], 2)
            self.assertEqual(calls[2][0], 'written')
            self.assertEqual(calls[2][1].shape, (4500, 2))
            self.assertTrue(np.all(calls[2][1][4410:] == 0))
            self.assertEqual([row[0] for row in calls[-2:]], ['abort', 'close'])
            calls.clear()
            with self.assertRaises(RuntimeError):
                recorder.play_preview(samples, dict(selected, name='Disconnected Headphones'))
            self.assertEqual(calls, [])
            with self.assertRaises(RuntimeError):
                recorder.resolve_output_device(dict(selected, hostapi='Windows WDM-KS'))

    def test_playback_error_keeps_preview_and_save_retry_controls_available(self):
        import queue

        class Control:
            def __init__(self):
                self.options = {}
            def configure(self, **kwargs):
                self.options.update(kwargs)

        window = recorder.RecorderWindow.__new__(recorder.RecorderWindow)
        window.closed = False
        window.state, window.playing = 'review', True
        window.countdown_until = None
        window.prompt = dict(id='EMOTION100_001')
        original = np.full(4800, .125, dtype=np.float32)
        window.preview = original
        window.events = queue.Queue(maxsize=16)
        window.playback_job = dict(generation=3, cancel=threading.Event(), ui_finished=False,
                                   thread=SimpleNamespace(is_alive=lambda: False), deadline=100, started=0)
        window.events.put(('preview_finished', dict(generation=3, error='invalid sample rate', cancelled=False)))
        window.converted_preview = None
        for name in ('input_combo', 'output_combo', 'record_button', 'keep_button',
                     'retry_button', 'play_button', 'skip_button', 'resume_button', 'extend_button',
                     'conversion_check', 'conversion_button', 'play_converted_button'):
            setattr(window, name, Control())
        messages = []
        window.status = SimpleNamespace(set=messages.append)
        window.root = SimpleNamespace(after=lambda *args: None)
        window._poll()
        self.assertIs(window.preview, original)
        self.assertFalse(window.playing)
        self.assertEqual(window.state, 'review')
        self.assertEqual(window.keep_button.options['state'], 'normal')
        self.assertEqual(window.retry_button.options['state'], 'normal')
        self.assertEqual(window.play_button.options['state'], 'normal')
        self.assertEqual(window.output_combo.options['state'], 'readonly')
        self.assertIn('録音は保持しています', messages[-1])

    def preview_window(self):
        import queue

        class Control:
            def __init__(self):
                self.options = {}
            def configure(self, **kwargs):
                self.options.update(kwargs)

        window = recorder.RecorderWindow.__new__(recorder.RecorderWindow)
        window.closed = False
        window.state, window.playing = 'review', True
        window.countdown_until = None
        window.prompt = dict(id='EMOTION100_001')
        window.preview = np.full(4800, .125, dtype=np.float32)
        window.events = queue.Queue(maxsize=16)
        window.playback_job = dict(generation=1, cancel=threading.Event(), ui_finished=False,
                                   thread=SimpleNamespace(is_alive=lambda: True), deadline=10., started=0.)
        window.converted_preview = None
        for name in ('input_combo', 'output_combo', 'record_button', 'keep_button',
                     'retry_button', 'play_button', 'skip_button', 'resume_button', 'extend_button',
                     'conversion_check', 'conversion_button', 'play_converted_button'):
            setattr(window, name, Control())
        window.messages = []
        window.status = SimpleNamespace(set=window.messages.append)
        window.root = SimpleNamespace(after=lambda *args: None, destroy=mock.Mock())
        return window

    def test_stalled_driver_ui_watchdog_preserves_take_and_blocks_second_preview(self):
        window = self.preview_window()
        original = window.preview
        window._preview_watchdog(now=11.)
        self.assertFalse(window.playing)
        self.assertTrue(window.playback_job['cancel'].is_set())
        self.assertIs(window.preview, original)
        self.assertEqual(window.keep_button.options['state'], 'normal')
        self.assertEqual(window.retry_button.options['state'], 'normal')
        self.assertEqual(window.play_button.options['state'], 'disabled')
        with mock.patch.object(recorder.threading, 'Thread') as thread:
            window.play()
        thread.assert_not_called()
        self.assertIs(window.preview, original)

    def test_preview_stop_is_immediate_without_driver_calls_and_ignores_late_results(self):
        window = self.preview_window()
        original = window.preview
        with mock.patch.object(recorder.sd, 'stop') as global_stop:
            window.play()  # The active preview button is the stop action.
        global_stop.assert_not_called()
        self.assertFalse(window.playing)
        self.assertIs(window.preview, original)
        self.assertTrue(window.playback_job['cancel'].is_set())
        before = list(window.messages)
        window.state = 'ready'  # A subsequent user action must stay untouched.
        window._finish_preview(dict(generation=1, error='late old failure'))
        self.assertEqual(window.state, 'ready')
        self.assertEqual(window.messages, before)
        window.playback_job = dict(generation=2, ui_finished=False)
        window.playing = True
        window._finish_preview(dict(generation=1, error='previous generation'))
        self.assertTrue(window.playing)

    def test_preview_callback_watchdog_and_cancel_close_only_owned_stream(self):
        selected = dict(index=7, name='Headphones', hostapi='Windows WASAPI',
                        default_samplerate=48000, max_output_channels=2)
        calls = []

        class StalledOutput:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                calls.append('open')
            def start(self):
                calls.append('start')  # No callbacks and no finished notification.
            def abort(self):
                calls.append('abort')
            def close(self):
                calls.append('close')

        with mock.patch.object(recorder, 'resolve_output_device', return_value=selected), mock.patch.object(recorder.sd, 'check_output_settings'), mock.patch.object(recorder.sd, 'OutputStream', StalledOutput), mock.patch.object(recorder.sd, 'stop') as global_stop:
            with self.assertRaises(TimeoutError):
                recorder.play_preview(np.zeros(4800, dtype=np.float32), selected, timeout_seconds=.02)
            self.assertEqual(calls, ['open', 'start', 'abort', 'close'])
            calls.clear()
            cancel = threading.Event()
            timer = threading.Timer(.02, cancel.set)
            timer.start()
            recorder.play_preview(np.zeros(4800, dtype=np.float32), selected, cancel=cancel, timeout_seconds=1)
            timer.join()
            self.assertEqual(calls, ['open', 'start', 'abort', 'close'])
            global_stop.assert_not_called()

    def test_driver_premature_finished_is_failure_not_success(self):
        selected = dict(index=7, name='Headphones', hostapi='Windows WASAPI',
                        default_samplerate=48000, max_output_channels=2)

        class EarlyFinished:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
            def start(self):
                self.kwargs['finished_callback']()  # No audio was delivered.
            def abort(self):
                pass
            def close(self):
                pass

        with mock.patch.object(recorder, 'resolve_output_device', return_value=selected), mock.patch.object(recorder.sd, 'check_output_settings'), mock.patch.object(recorder.sd, 'OutputStream', EarlyFinished):
            with self.assertRaises(TimeoutError):
                recorder.play_preview(np.zeros(4800, dtype=np.float32), selected, timeout_seconds=1)

    def test_digital_zero_save_is_refused_but_one_lsb_is_not(self):
        with tempfile.TemporaryDirectory() as temporary:
            session = core.RecordingSession.create(Path(temporary) / 'recordings', self.plan)
            clip = session.next_prompt()['id']
            with self.assertRaisesRegex(ValueError, '無音'):
                session.save_take(clip, np.zeros(48000, dtype=np.float32), {})
            quiet = np.zeros(48000, dtype=np.float32)
            quiet[123] = 1 / 32768
            row = session.save_take(clip, quiet, {})
            self.assertEqual(row['status'], 'accepted')


if __name__ == '__main__':
    unittest.main()

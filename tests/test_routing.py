"""Behavioral audio tests: no microphone, speakers, or real PortAudio streams."""
from __future__ import annotations

from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import audio
from audio import AudioController, OutputRouter, SampleQueue


class SampleQueueTests(unittest.TestCase):
    def test_bounded_queue_drops_oldest_and_preserves_partial_read(self):
        queue = SampleQueue(6)
        queue.push(np.array([1, 2, 3, 4], np.float32))
        queue.push(np.array([5, 6, 7, 8], np.float32))
        self.assertEqual(queue.size, 4)
        self.assertEqual(queue.dropped, 1)
        np.testing.assert_array_equal(queue.read(2), [5, 6])
        self.assertEqual(queue.size, 2)
        np.testing.assert_array_equal(queue.read(4), [7, 8, 0, 0])
        self.assertEqual(queue.size, 0)
        self.assertEqual(queue.underruns, 1)

    def test_oversized_packet_retains_only_latest_samples_and_copies(self):
        queue = SampleQueue(4)
        packet = np.arange(8, dtype=np.float32)
        queue.push(packet)
        packet[:] = 99
        self.assertEqual(queue.size, 4)
        np.testing.assert_array_equal(queue.read(4), [4, 5, 6, 7])

    def test_stale_audio_is_silenced_instead_of_replayed(self):
        queue = SampleQueue(16, max_age=.15)
        with patch.object(audio.time, "perf_counter", return_value=10.):
            queue.push(np.ones(8, np.float32), origin=9.9)
        with patch.object(audio.time, "perf_counter", return_value=10.151):
            np.testing.assert_array_equal(queue.read(8), np.zeros(8))
        self.assertEqual(queue.size, 0)
        self.assertEqual(queue.dropped, 1)

    def test_partial_read_retains_capture_timestamp(self):
        queue = SampleQueue(16)
        with patch.object(audio.time, "perf_counter", return_value=10.):
            queue.push(np.ones(8, np.float32), origin=9.98)
        with patch.object(audio.time, "perf_counter", return_value=10.01):
            queue.read(4)
        self.assertAlmostEqual(queue.last_age_ms, 30.)
        with patch.object(audio.time, "perf_counter", return_value=10.02):
            queue.read(4)
        self.assertAlmostEqual(queue.last_age_ms, 40.)

    def test_prebuffer_waits_without_consuming_and_refills_after_underflow_or_clear(self):
        queue = SampleQueue(2400, prebuffer_samples=960)
        queue.push(np.full(624, .25, np.float32))
        np.testing.assert_array_equal(queue.read(480), np.zeros(480))
        self.assertEqual(queue.size, 624)
        self.assertEqual(queue.buffering_reads, 1)
        self.assertEqual(queue.underruns, 0)
        queue.push(np.full(624, .25, np.float32))
        np.testing.assert_array_equal(queue.read(480), np.full(480, .25))
        self.assertTrue(queue.primed)
        # A real starvation event consumes the available 768 samples, zeros the
        # rest, then returns to prebuffering instead of repeating tiny fragments.
        partial = queue.read(960)
        np.testing.assert_array_equal(partial[:768], np.full(768, .25))
        np.testing.assert_array_equal(partial[768:], np.zeros(192))
        self.assertEqual(queue.underruns, 1)
        self.assertFalse(queue.primed)
        queue.push(np.full(624, .5, np.float32))
        np.testing.assert_array_equal(queue.read(480), np.zeros(480))
        self.assertEqual(queue.size, 624)
        queue.push(np.full(624, .5, np.float32))
        np.testing.assert_array_equal(queue.read(480), np.full(480, .5))
        queue.clear()
        self.assertFalse(queue.primed)
        self.assertEqual(queue.size, 0)

    def test_prebuffer_discards_stale_audio_before_testing_readiness(self):
        queue = SampleQueue(2400, prebuffer_samples=960)
        with patch.object(audio.time, "perf_counter", return_value=10.):
            queue.push(np.full(1248, .25, np.float32))
        with patch.object(audio.time, "perf_counter", return_value=10.2):
            np.testing.assert_array_equal(queue.read(480), np.zeros(480))
        self.assertEqual(queue.size, 0)
        self.assertEqual(queue.dropped, 1)
        self.assertEqual(queue.buffering_reads, 1)
        self.assertEqual(queue.underruns, 0)

    def test_callback_larger_than_capacity_cannot_wait_forever_for_unreachable_prefill(self):
        queue = SampleQueue(1000, prebuffer_samples=960)
        queue.push(np.full(624, .25, np.float32))
        np.testing.assert_array_equal(queue.read(1440), np.zeros(1440))
        self.assertEqual(queue.buffering_reads, 1)
        queue.push(np.full(376, .5, np.float32))
        result = queue.read(1440)
        np.testing.assert_array_equal(result[:624], np.full(624, .25))
        np.testing.assert_array_equal(result[624:1000], np.full(376, .5))
        np.testing.assert_array_equal(result[1000:], np.zeros(440))
        self.assertEqual(queue.underruns, 1)
        self.assertEqual(queue.buffering_reads, 1)
        self.assertEqual(queue.size, 0)
        self.assertFalse(queue.primed)


class OutputRouterTests(unittest.TestCase):
    def test_monitor_off_keeps_call_output_and_never_accumulates_monitor_audio(self):
        router = OutputRouter(64, monitor_enabled=True)
        router.publish(np.full(4, .1, np.float32), router.epoch)
        router.set_monitor(False)
        self.assertEqual(router.monitor.size, 0)
        np.testing.assert_array_equal(router.call.read(4), np.full(4, .1, np.float32))
        for _ in range(50):
            packet = np.full(4, .2, np.float32)
            router.publish(packet, router.epoch)
            np.testing.assert_array_equal(router.call.read(4), packet)
            np.testing.assert_array_equal(router.read_monitor(4), np.zeros(4))
            self.assertEqual(router.monitor.size, 0)
        router.set_monitor(True)
        np.testing.assert_array_equal(router.read_monitor(4), np.zeros(4))
        packet = np.full(4, .3, np.float32)
        router.publish(packet, router.epoch)
        np.testing.assert_array_equal(router.read_monitor(4), packet)
        np.testing.assert_array_equal(router.call.read(4), packet)

    def test_in_flight_audio_from_before_off_on_cannot_burst_into_monitor(self):
        router = OutputRouter(64, monitor_enabled=True)
        in_flight_epoch = router.epoch
        router.set_monitor(False)
        router.set_monitor(True)
        packet = np.full(4, .4, np.float32)
        router.publish(packet, in_flight_epoch)
        np.testing.assert_array_equal(router.call.read(4), packet)
        np.testing.assert_array_equal(router.read_monitor(4), np.zeros(4))
        router.publish(packet, router.epoch)
        np.testing.assert_array_equal(router.read_monitor(4), packet)

    def test_failure_clears_and_permanently_mutes_both_routes(self):
        router = OutputRouter(64, monitor_enabled=True)
        packet = np.ones(4, np.float32)
        router.publish(packet, router.epoch)
        router.silence()
        router.set_monitor(True)
        router.publish(packet, router.epoch)
        self.assertTrue(router.muted)
        self.assertEqual(router.call.size, 0)
        self.assertEqual(router.monitor.size, 0)
        np.testing.assert_array_equal(router.call.read(4), np.zeros(4))
        np.testing.assert_array_equal(router.read_monitor(4), np.zeros(4))

    def test_13ms_packets_and_10ms_callbacks_remain_continuous_after_prebuffering(self):
        router = OutputRouter(2208, monitor_enabled=True, prebuffer_samples=960)
        events = []
        jitter_ms = (.9, 1.1, 3.5, .7, 4.5)
        generated = []
        for index in range(230):
            packet = (np.arange(index*624, (index+1)*624, dtype=np.float32)+1)/200000.
            generated.append(packet)
            events.append(((index+1)*.013+jitter_ms[index % len(jitter_ms)]/1000, 0, packet))
        for index in range(300):
            events.append(((index+1)*.010, 1, None))
        events.extend(((1., -1, False), (1.5, -1, True)))
        output = []
        monitoring = True
        for now, kind, payload in sorted(events, key=lambda item: (item[0], item[1])):
            with patch.object(audio.time, "perf_counter", return_value=now):
                if kind == -1:
                    router.set_monitor(payload)
                    monitoring = payload
                elif kind == 0:
                    router.publish(payload, router.epoch, origin=now)
                else:
                    call = router.call.read(480)
                    monitor = router.read_monitor(480)
                    if np.any(call):
                        self.assertTrue(np.all(call > 0), "a partial gap appeared after prebuffering")
                        output.append(call)
                    if not monitoring:
                        np.testing.assert_array_equal(monitor, np.zeros(480))
                        self.assertEqual(router.monitor.size, 0)
            self.assertLessEqual(router.call.size, router.call.capacity)
            self.assertLessEqual(router.monitor.size, router.monitor.capacity)
        consumed = np.concatenate(output)
        expected = np.concatenate(generated)[:len(consumed)]
        np.testing.assert_array_equal(consumed, expected)
        self.assertEqual(router.call.underruns, 0)
        self.assertEqual(router.monitor.underruns, 0)
        self.assertEqual(router.call.dropped, 0)
        self.assertEqual(router.monitor.dropped, 0)
        self.assertGreater(router.call.buffering_reads, 0)
        self.assertGreater(router.monitor.buffering_reads, router.call.buffering_reads)


class FakeStream:
    """Records callbacks without touching PortAudio or an operating-system device."""
    created = []

    def __init__(self, **kwargs):
        self.callback = kwargs["callback"]
        self.channels = kwargs["channels"]
        self.latency = .01
        self.stopped = True
        self.closed = False
        self.device = kwargs["device"]
        self.requested_latency = kwargs.get("latency")
        self.extra_settings = kwargs.get("extra_settings")
        self.created.append(self)

    def start(self):
        self.stopped = False

    @property
    def active(self):
        return not self.stopped and not self.closed

    def abort(self):
        self.stopped = True

    def close(self):
        self.stopped = True
        self.closed = True

    def output(self, frames):
        result = np.full((frames, self.channels), np.nan, np.float32)
        self.callback(result, frames, SimpleNamespace(), False)
        return result


class FakeEngine:
    latest = None

    def __init__(self, *args, **kwargs):
        type(self).latest = self
        self.closed = threading.Event()
        self.close_count = 0

    def process(self, x):
        return x * .5

    def reset(self):
        pass

    def close(self):
        self.close_count += 1
        self.closed.set()


class FailingEngine(FakeEngine):
    def process(self, x):
        raise RuntimeError("simulated inference failure")


class DormantWorker:
    """Never calls its target, so capture assembly can be inspected deterministically."""
    def __init__(self, target, args=(), **kwargs):
        self.engine = args[0]

    def start(self):
        pass

    def is_alive(self):
        return False

    def join(self, timeout=None):
        self.engine.close()


class ControllerTests(unittest.TestCase):
    def test_diagnostic_failure_does_not_stop_converted_audio(self):
        attempted = threading.Event()
        class NativeFake(FakeEngine):
            sample_rate = 48000
        class BrokenDiagnostic:
            active = True
            def offer(self, source, converted):
                attempted.set()
                raise RuntimeError('diagnostic-only failure')
            def abort(self, message):
                self.active = False
            def cancel(self):
                self.active = False
        with patch('engine.LLVCEngine', NativeFake):
            self.controller.start(self.settings)
        self.controller.voice_diagnostic = BrokenDiagnostic()
        capture = FakeStream.created[-1]
        data = np.full((self.controller.frames, 1), .2, np.float32)
        capture.callback(data, len(data), SimpleNamespace(currentTime=1., inputBufferAdcTime=.99), False)
        self.assertTrue(attempted.wait(2))
        self.assertTrue(self.controller.running)
        self.assertEqual(self.controller.error, '')
        self.assertGreater(self.controller.router.call.size, 0)

    def test_voice_diagnostic_receives_the_same_input_and_converted_stream(self):
        received = threading.Event()
        class NativeFake(FakeEngine):
            sample_rate = 48000
        class DiagnosticProbe:
            active = True
            def offer(self, source, converted):
                self.source, self.converted = source.copy(), converted.copy()
                received.set()
            def cancel(self):
                self.active = False
        with patch('engine.LLVCEngine', NativeFake):
            self.controller.start(self.settings)
        diagnostic = DiagnosticProbe()
        self.controller.voice_diagnostic = diagnostic
        capture = FakeStream.created[-1]
        data = np.full((self.controller.frames, 1), .2, np.float32)
        capture.callback(data, len(data), SimpleNamespace(currentTime=1., inputBufferAdcTime=.99), False)
        self.assertTrue(received.wait(2))
        np.testing.assert_allclose(diagnostic.source, .2)
        np.testing.assert_allclose(diagnostic.converted, .1)
        self.assertTrue(self.controller.running)
        self.controller.stop()
        self.assertFalse(diagnostic.active)

    def setUp(self):
        FakeStream.created = []
        self.devices = [
            dict(id=0, hostapi_name="Mock", max_input_channels=1, max_output_channels=0),
            dict(id=1, hostapi_name="Mock", max_input_channels=0, max_output_channels=2),
            dict(id=2, hostapi_name="Mock", max_input_channels=0, max_output_channels=2),
        ]
        self.settings = dict(input_device=0, output_device=1, monitor_device=2,
                             model_dir="unused", monitor_enabled=True, block_factor=2,
                             call_gain=.5, monitor_gain=1.5)
        self.patches = [
            patch.object(audio, "enumerate_devices", return_value=self.devices),
            patch.object(audio.sd, "OutputStream", FakeStream),
            patch.object(audio.sd, "InputStream", FakeStream),
            patch.object(audio.traceback, "print_exc"),
        ]
        for item in self.patches:
            item.start()
        self.controller = AudioController()

    def tearDown(self):
        self.controller.stop()
        for item in reversed(self.patches):
            item.stop()

    def test_callbacks_use_independent_gains_and_monitor_switch_leaves_call_live(self):
        with patch("engine.LLVCEngine", FakeEngine):
            self.controller.start(self.settings)
        call, monitor, _ = FakeStream.created
        packet = np.array([.2, -.4, .1, -.2], np.float32)
        self.controller.router.publish(packet, self.controller.router.epoch)
        np.testing.assert_allclose(call.output(4), np.repeat((packet*.5)[:, None], 2, axis=1))
        np.testing.assert_allclose(monitor.output(4), np.repeat((packet*1.5)[:, None], 2, axis=1))
        self.controller.set_monitor(False)
        self.controller.router.publish(packet, self.controller.router.epoch)
        np.testing.assert_array_equal(monitor.output(4), np.zeros((4, 2)))
        np.testing.assert_allclose(call.output(4)[:, 0], packet*.5)
        self.assertEqual(self.controller.stats["call_frames"], 8)
        self.assertEqual(self.controller.stats["monitor_frames"], 8)
        self.assertEqual(self.controller.stats["call_signal_samples"], 8)
        self.assertEqual(self.controller.stats["monitor_signal_samples"], 4)
        self.controller.set_gains(0., 0.)
        ramp_samples = audio.RATE // 200
        tail = np.full(ramp_samples + 4, .25, np.float32)
        self.controller.router.publish(tail, self.controller.router.epoch)
        fade = call.output(len(tail))[:, 0]
        np.testing.assert_allclose(fade[:ramp_samples], np.linspace(.125, 0., ramp_samples + 1)[1:], atol=1e-7)
        np.testing.assert_array_equal(fade[ramp_samples:], np.zeros(4))
        self.assertEqual(self.controller.stats["call_signal_samples"], 8 + len(tail))
        self.assertEqual(self.controller.stats["call_sent_nonzero_samples"], 8 + ramp_samples - 1)
        self.controller.stop()
        np.testing.assert_array_equal(call.output(4), np.zeros((4, 2)))
        self.assertTrue(FakeEngine.latest.closed.is_set())
        self.assertEqual(FakeEngine.latest.close_count, 1)
        self.assertTrue(all(stream.closed for stream in FakeStream.created))

    def test_live_gain_changes_ramp_across_callbacks_and_retarget_from_current_gain(self):
        with patch("engine.LLVCEngine", FakeEngine):
            self.controller.start(self.settings)
        call, monitor, _ = FakeStream.created
        ramp_samples = audio.RATE // 200
        packet = np.full(ramp_samples * 2, .4, np.float32)
        self.controller.router.publish(packet, self.controller.router.epoch)
        self.controller.set_gains(1., 1.5)
        partial = ramp_samples // 4
        head = call.output(partial)[:, 0]
        np.testing.assert_allclose(head, .4 * np.linspace(.5, 1., ramp_samples + 1)[1:partial+1], atol=1e-7)
        np.testing.assert_allclose(monitor.output(partial)[:, 0], .6, atol=1e-7)
        self.controller.set_gains(0., 1.5)
        fade = np.concatenate((call.output(partial)[:, 0], call.output(ramp_samples)[:, 0]))
        np.testing.assert_allclose(fade[:ramp_samples], np.linspace(head[-1], 0., ramp_samples + 1)[1:], atol=1e-7)
        np.testing.assert_array_equal(fade[ramp_samples:], np.zeros(partial))
        self.assertEqual(len(FakeStream.created), 3)

    def test_directsound_outputs_use_unambiguous_wasapi_aliases(self):
        for device, name in ((1, "Call"), (2, "Monitor")):
            self.devices[device].update(name=name, hostapi_name="Windows DirectSound", default_low_output_latency=.120)
            self.devices.append(dict(id=device+2, name=name, hostapi_name="Windows WASAPI",
                                     max_input_channels=0, max_output_channels=2))
        with (patch("engine.LLVCEngine", FakeEngine),
              patch.object(audio.sd, "WasapiSettings", return_value="shared format conversion") as wasapi):
            self.controller.start(self.settings)
        call, monitor, capture = FakeStream.created
        self.assertEqual(wasapi.call_count, 2)
        self.assertEqual([call.device, monitor.device, capture.device], [3, 4, 0])
        for stream in (call, monitor):
            self.assertEqual(stream.requested_latency, .010)
            self.assertEqual(stream.extra_settings, "shared format conversion")

    def test_unmatched_directsound_uses_advertised_minimum_output_latency(self):
        self.devices[2].update(name="Monitor", hostapi_name="Windows DirectSound", default_low_output_latency=.120)
        with patch("engine.LLVCEngine", FakeEngine):
            self.controller.start(self.settings)
        call, monitor, capture = FakeStream.created
        self.assertEqual([call.requested_latency, monitor.requested_latency, capture.requested_latency], [.010, .120, .010])

    def test_alias_resolution_does_not_open_two_streams_to_same_output(self):
        self.devices[1].update(name="Shared endpoint", hostapi_name="Windows DirectSound")
        self.devices[2].update(name="Shared endpoint", hostapi_name="Windows WASAPI")
        with patch("engine.LLVCEngine", FakeEngine):
            with self.assertRaisesRegex(ValueError, "別の機器"):
                self.controller.start(self.settings)
        self.assertEqual(FakeStream.created, [])
        self.assertTrue(FakeEngine.latest.closed.is_set())

    def test_engine_failure_discards_queued_audio_and_never_passes_through_mic(self):
        with patch("engine.LLVCEngine", FailingEngine):
            self.controller.start(self.settings)
        call, monitor, capture = FakeStream.created
        self.controller.router.publish(np.full(4, .8, np.float32), self.controller.router.epoch)
        microphone = np.full((self.controller.frames, 1), .25, np.float32)
        timing = SimpleNamespace(currentTime=3., inputBufferAdcTime=2.99)
        capture.callback(microphone, len(microphone), timing, False)
        self.assertTrue(FailingEngine.latest.closed.wait(3), "inference worker did not finish")
        self.assertFalse(self.controller.running)
        self.assertTrue(self.controller.stop_event.is_set())
        self.assertIn("simulated inference failure", self.controller.error)
        self.assertEqual(self.controller.stats["processed_blocks"], 0)
        self.assertEqual(self.controller.router.call.size, 0)
        self.assertEqual(self.controller.router.monitor.size, 0)
        np.testing.assert_array_equal(call.output(8), np.zeros((8, 2)))
        np.testing.assert_array_equal(monitor.output(8), np.zeros((8, 2)))
        self.assertEqual(FailingEngine.latest.close_count, 1)
        self.assertTrue(all(stream.closed for stream in FakeStream.created))

    def test_output_peak_and_clipping_are_measured_per_route(self):
        with patch("engine.LLVCEngine", FakeEngine):
            self.controller.start(self.settings)
        call, monitor, _ = FakeStream.created
        packet = np.array([.8, -.8, .2, -.2], np.float32)
        self.controller.router.publish(packet, self.controller.router.epoch)
        call_audio = call.output(4)
        monitor_audio = monitor.output(4)
        np.testing.assert_allclose(call_audio[:, 0], packet*.5)
        np.testing.assert_allclose(monitor_audio[:, 0], [.98, -.98, .3, -.3], atol=1e-6)
        self.assertEqual(self.controller.stats['call_clipped_samples'], 0)
        self.assertEqual(self.controller.stats['monitor_clipped_samples'], 2)
        self.assertAlmostEqual(self.controller.stats['call_output_peak'], .4, places=6)
        self.assertAlmostEqual(self.controller.stats['monitor_output_peak'], .98, places=6)
        self.controller.set_monitor(False)
        monitor.output(4)
        self.assertEqual(self.controller.stats['monitor_output_peak'], 0.)
        self.assertEqual(self.controller.stats['monitor_clipped_samples'], 2)

    def test_device_stop_and_missing_capture_are_detected_without_input_blocks(self):
        self.controller.started_at = 10.
        self.controller.last_input_at = 10.
        stream = FakeStream(callback=lambda *args: None, channels=1, device=0)
        stream.start()
        self.controller.streams = [stream]
        with patch.object(audio.time, "perf_counter", return_value=10.6):
            self.controller._check_stream_health()
        stream.stopped = True
        with patch.object(audio.time, "perf_counter", return_value=10.6):
            with self.assertRaisesRegex(RuntimeError, "停止"):
                self.controller._check_stream_health()
        stream.start()
        with patch.object(audio.time, "perf_counter", return_value=12.01):
            with self.assertRaisesRegex(RuntimeError, "2秒"):
                self.controller._check_stream_health()

    def test_late_inference_discards_pending_audio_and_recovers_without_raw_passthrough(self):
        clock = [100.]
        late_handled, published = threading.Event(), threading.Event()
        original_health_check = self.controller._check_stream_health

        class LateOnceEngine(FakeEngine):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.calls = 0
                self.resets = 0

            def process(self, x):
                self.calls += 1
                if self.calls == 1:
                    clock[0] += .3
                # Clearly different from the .25 microphone signal, so recovery
                # cannot accidentally succeed by sending the original voice.
                return np.full_like(x, .75)

            def reset(self):
                self.resets += 1

        def health_check():
            original_health_check()
            engine = LateOnceEngine.latest
            if engine is not None and engine.calls == 1 and engine.resets:
                late_handled.set()

        with patch.object(audio.time, "perf_counter", side_effect=lambda: clock[0]):
            with patch.object(self.controller, "_check_stream_health", side_effect=health_check):
                with patch("engine.LLVCEngine", LateOnceEngine):
                    self.controller.start(self.settings)
                call, monitor, capture = FakeStream.created
                microphone = np.full((self.controller.frames, 1), .25, np.float32)
                timing = SimpleNamespace(currentTime=3., inputBufferAdcTime=2.99)
                self.controller.router.publish(np.full(4, .2, np.float32), self.controller.router.epoch)
                capture.callback(microphone, len(microphone), timing, False)
                self.assertTrue(late_handled.wait(2), "late inference did not reset and continue")
                self.assertEqual(self.controller.stats["rejected_late_blocks"], 1)
                self.assertEqual(self.controller.stats["processed_blocks"], 0)
                self.assertTrue(self.controller.running)
                self.assertFalse(self.controller.stop_event.is_set())
                self.assertFalse(self.controller.error)
                self.assertGreaterEqual(LateOnceEngine.latest.resets, 1)
                np.testing.assert_array_equal(call.output(8), np.zeros((8, 2)))
                np.testing.assert_array_equal(monitor.output(8), np.zeros((8, 2)))

                original_publish = self.controller.router.publish

                def notify_publish(*args, **kwargs):
                    original_publish(*args, **kwargs)
                    published.set()

                with patch.object(self.controller.router, "publish", side_effect=notify_publish):
                    capture.callback(microphone, len(microphone), timing, False)
                    self.assertTrue(published.wait(2), "fresh converted audio did not resume")
                recovered = self.controller.router.call.read(self.controller.frames)
                self.assertGreater(float(np.max(np.abs(recovered))), .5)
                self.assertFalse(np.allclose(recovered, microphone[:, 0]))
                self.assertTrue(self.controller.running)
                self.assertFalse(self.controller.error)
                self.assertEqual(self.controller.stats["rejected_late_blocks"], 1)
                self.controller.stop()

    def test_one_broken_stream_does_not_prevent_other_streams_from_closing(self):
        with patch("engine.LLVCEngine", FakeEngine):
            self.controller.start(self.settings)
        call, monitor, capture = FakeStream.created
        with patch.object(call, "abort", side_effect=RuntimeError("unplugged")):
            with patch.object(call, "close", side_effect=RuntimeError("unplugged")):
                self.controller.stop()
        self.assertTrue(monitor.closed)
        self.assertTrue(capture.closed)
        self.assertTrue(FakeEngine.latest.closed.is_set())

    def test_native_48khz_engine_receives_624_samples_without_resampling_or_filter_delay(self):
        published = threading.Event()

        class NativeEngine(FakeEngine):
            sample_rate = 48000
            last_inference_ms = 1.25
            last_roundtrip_ms = 1.75

            def process(self, x):
                self.received = x.copy()
                return x*.5

        native = NativeEngine()
        settings = {**self.settings, "engine_type": "beatrice", "block_factor": 1, "output_buffer_ms": 0}
        with patch("engine_factory.create_engine", return_value=native):
            self.controller.start(settings)
        capture = FakeStream.created[-1]
        original_publish = self.controller.router.publish

        def notify_publish(*args, **kwargs):
            original_publish(*args, **kwargs)
            published.set()

        with patch.object(self.controller.router, "publish", side_effect=notify_publish):
            packet = np.linspace(-.4, .4, 624, dtype=np.float32)
            cursor = 0
            timing = SimpleNamespace(currentTime=3., inputBufferAdcTime=2.99)
            for count in (240, 240, 144):
                capture.callback(packet[cursor:cursor+count, None], count, timing, False)
                cursor += count
            self.assertTrue(published.wait(2))
            np.testing.assert_array_equal(native.received, packet)
            np.testing.assert_array_equal(self.controller.router.call.read(624), packet*.5)
            np.testing.assert_array_equal(self.controller.router.read_monitor(624), packet*.5)
            self.assertEqual(self.controller.snapshot()["inference_ms"], 1.25)
            self.assertEqual(self.controller.snapshot()["host_roundtrip_ms"], 1.75)
            self.controller.set_monitor(False)
            published.clear()
            capture.callback(packet[:, None], 624, timing, False)
            self.assertTrue(published.wait(2))
            np.testing.assert_array_equal(self.controller.router.call.read(624), packet*.5)
            np.testing.assert_array_equal(self.controller.router.read_monitor(624), np.zeros(624))
            self.assertTrue(self.controller.running)
            self.assertFalse(self.controller.error)

    def test_beatrice_default_output_buffer_is_bounded_and_reported(self):
        settings = {**self.settings, "engine_type": "beatrice", "block_factor": 1}
        with patch("engine_factory.create_engine", return_value=FakeEngine()):
            self.controller.start(settings)
        self.assertEqual(self.controller.stats["output_buffer_target_ms"], 20.)
        self.assertEqual(self.controller.router.call.prebuffer_samples, 960)
        self.assertEqual(self.controller.router.call.capacity, 2208)
        self.assertEqual(self.controller.router.monitor.capacity, 2208)

    def test_variable_capture_callbacks_assemble_exact_frames_and_preserve_residual_origin(self):
        with patch("engine.LLVCEngine", FakeEngine), patch.object(audio.threading, "Thread", DormantWorker):
            self.controller.start(self.settings)
        _, _, capture = FakeStream.created
        cursor = 0

        def deliver(samples):
            nonlocal cursor
            data = np.arange(cursor, cursor+samples, dtype=np.float32).reshape(-1, 1)
            now = 10. + (cursor+samples)/audio.RATE
            timing = SimpleNamespace(currentTime=3., inputBufferAdcTime=3.-samples/audio.RATE)
            with patch.object(audio.time, "perf_counter", return_value=now):
                capture.callback(data, samples, timing, False)
            cursor += samples

        deliver(480)
        deliver(480)
        self.assertEqual(len(self.controller.inputs), 0)
        deliver(480)
        self.assertEqual(len(self.controller.inputs), 1)
        first, queued, origin, sequence = self.controller.inputs[0]
        np.testing.assert_array_equal(first, np.arange(1248, dtype=np.float32))
        self.assertAlmostEqual(queued, 10.+1440/audio.RATE)
        self.assertAlmostEqual(origin, 10.)
        self.assertEqual(sequence, 0)
        # 192 residual samples from the third callback form the start of the
        # second AI block. Its origin must advance by 1248 samples, rather than
        # being replaced by the fourth callback's ADC timestamp.
        deliver(1056)
        self.assertEqual(len(self.controller.inputs), 2)
        second, queued, origin, sequence = self.controller.inputs[1]
        np.testing.assert_array_equal(second, np.arange(1248, 2496, dtype=np.float32))
        self.assertAlmostEqual(queued, 10.+2496/audio.RATE)
        self.assertAlmostEqual(origin, 10.+1248/audio.RATE)
        self.assertEqual(sequence, 1)
        self.assertEqual(self.controller.stats["dropped_input"], 0)

    def test_large_native_capture_is_bounded_and_only_latest_complete_frames_are_kept(self):
        with patch("engine.LLVCEngine", FakeEngine), patch.object(audio.threading, "Thread", DormantWorker):
            self.controller.start(self.settings)
        _, _, capture = FakeStream.created
        frames = self.controller.frames
        initial_samples = frames*3 + 17
        data = np.arange(initial_samples, dtype=np.float32).reshape(-1, 1)
        timing = SimpleNamespace(currentTime=3., inputBufferAdcTime=3.-initial_samples/audio.RATE)
        with patch.object(audio.time, "perf_counter", return_value=10.+initial_samples/audio.RATE):
            capture.callback(data, initial_samples, timing, False)
        self.assertEqual(len(self.controller.inputs), self.controller.input_capacity)
        self.assertEqual(self.controller.stats["dropped_input"], 1)
        np.testing.assert_array_equal(self.controller.inputs[0][0], np.arange(frames, frames*2, dtype=np.float32))
        np.testing.assert_array_equal(self.controller.inputs[1][0], np.arange(frames*2, frames*3, dtype=np.float32))
        self.assertAlmostEqual(self.controller.inputs[0][2], 10.+frames/audio.RATE)
        self.assertAlmostEqual(self.controller.inputs[1][2], 10.+frames*2/audio.RATE)
        # The 17-sample remainder must survive even though a whole queued block
        # was evicted. Completing it should produce exactly the fourth block.
        remainder = frames-17
        data = np.arange(initial_samples, frames*4, dtype=np.float32).reshape(-1, 1)
        timing = SimpleNamespace(currentTime=3., inputBufferAdcTime=3.-remainder/audio.RATE)
        with patch.object(audio.time, "perf_counter", return_value=10.+frames*4/audio.RATE):
            capture.callback(data, remainder, timing, False)
        self.assertEqual(len(self.controller.inputs), self.controller.input_capacity)
        self.assertEqual(self.controller.stats["dropped_input"], 2)
        np.testing.assert_array_equal(self.controller.inputs[-1][0], np.arange(frames*3, frames*4, dtype=np.float32))
        self.assertAlmostEqual(self.controller.inputs[-1][2], 10.+frames*3/audio.RATE)

    def test_overflow_and_timestamp_gap_discard_pending_samples_and_queued_audio(self):
        for overflow in (True, False):
            with self.subTest(input_overflow=overflow):
                self.controller.stop()
                self.controller = AudioController()
                with patch("engine.LLVCEngine", FakeEngine), patch.object(audio.threading, "Thread", DormantWorker):
                    self.controller.start(self.settings)
                capture = FakeStream.created[-1]
                frames = self.controller.frames

                def deliver(data, origin, status=False):
                    n = len(data)
                    timing = SimpleNamespace(currentTime=3., inputBufferAdcTime=3.-n/audio.RATE)
                    with patch.object(audio.time, "perf_counter", return_value=origin+n/audio.RATE):
                        capture.callback(np.asarray(data, np.float32)[:, None], n, timing, status)

                deliver(np.full(frames+17, -.5), 10.)
                self.assertEqual(len(self.controller.inputs), 1)
                epoch = self.controller.capture_epoch
                origin = 10.+(frames+17)/audio.RATE + (0. if overflow else .5)
                status = SimpleNamespace(input_overflow=True) if overflow else False
                deliver(np.full(frames-17, .5), origin, status)
                self.assertEqual(self.controller.capture_epoch, epoch+1)
                self.assertEqual(len(self.controller.inputs), 0)
                self.assertGreaterEqual(self.controller.stats["dropped_input"], 1)
                deliver(np.full(17, .5), origin+(frames-17)/audio.RATE)
                self.assertEqual(len(self.controller.inputs), 1)
                packet, _, actual_origin, sequence = self.controller.inputs[0]
                np.testing.assert_array_equal(packet, np.full(frames, .5, np.float32))
                self.assertAlmostEqual(actual_origin, origin)
                self.assertEqual(sequence, 2)

    def test_overflow_rejects_in_flight_previous_capture_epoch(self):
        entered, released, finished = threading.Event(), threading.Event(), threading.Event()
        next_iteration = threading.Event()
        original_health_check = self.controller._check_stream_health

        def check_health():
            original_health_check()
            if finished.is_set():
                next_iteration.set()

        class GatedEngine(FakeEngine):
            def process(self, x):
                entered.set()
                if not released.wait(2):
                    raise RuntimeError("test inference was not released")
                finished.set()
                return np.full_like(x, .75)

        with patch.object(self.controller, "_check_stream_health", side_effect=check_health):
            with patch("engine.LLVCEngine", GatedEngine):
                self.controller.start(self.settings)
            capture = FakeStream.created[-1]
            timing = SimpleNamespace(currentTime=3., inputBufferAdcTime=2.99)
            try:
                data = np.full((self.controller.frames, 1), .25, np.float32)
                capture.callback(data, len(data), timing, False)
                self.assertTrue(entered.wait(2))
                epoch = self.controller.capture_epoch
                # A partial post-overflow block must invalidate the already-running
                # inference without creating another complete block for the worker.
                capture.callback(data[:17], 17, timing, SimpleNamespace(input_overflow=True))
                self.assertEqual(self.controller.capture_epoch, epoch+1)
                released.set()
                # Observing the next worker iteration proves it has passed the
                # publication point, before stop() can clear or mute the queues.
                self.assertTrue(next_iteration.wait(2))
                self.assertTrue(self.controller.running)
                self.assertEqual(self.controller.stats["processed_blocks"], 0)
                self.assertEqual(self.controller.router.call.size, 0)
                self.assertEqual(self.controller.router.monitor.size, 0)
                self.assertFalse(self.controller.error)
            finally:
                released.set()
                self.controller.stop()


if __name__ == "__main__":
    unittest.main()

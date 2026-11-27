"""Bounded live audio graph. Only converted samples can enter either output."""
from __future__ import annotations

from collections import deque
import threading
import time
import traceback
import numpy as np
import sounddevice as sd
from scipy.signal import firwin, lfilter
from settings import wasapi_output_aliases
from windows_audio import com_apartment, with_com

RATE = 48000


@with_com
def enumerate_devices():
    apis = sd.query_hostapis()
    return [dict(d, id=i, hostapi_name=apis[d['hostapi']]['name'],
                 hostapi_label=apis[d['hostapi']]['name'])
            for i, d in enumerate(sd.query_devices())]


class SampleQueue:
    """A bounded output FIFO with stale-audio eviction and zero on underflow."""
    def __init__(self, capacity, max_age=0.15, prebuffer_samples=0):
        self.capacity = capacity
        self.max_age = max_age
        self.prebuffer_samples = min(capacity, max(0, int(prebuffer_samples)))
        self.primed = False
        self.items = deque()
        self.size = 0
        self.dropped = 0
        self.underruns = 0
        self.buffering_reads = 0
        self.lock = threading.Lock()
        self.last_age_ms = 0.0

    def clear(self):
        with self.lock:
            self.items.clear()
            self.size = 0
            self.primed = False

    def push(self, x, origin=None):
        now = time.perf_counter()
        with self.lock:
            if len(x) > self.capacity:
                x = x[-self.capacity:]
            while self.items and self.size + len(x) > self.capacity:
                old, _, _ = self.items.popleft()
                self.size -= len(old)
                self.dropped += 1
            self.items.append((x.copy(), now, origin or now))
            self.size += len(x)

    def read(self, frames):
        out = np.zeros(frames, np.float32)
        now = time.perf_counter()
        with self.lock:
            while self.items and now - self.items[0][1] > self.max_age:
                old, _, _ = self.items.popleft()
                self.size -= len(old)
                self.dropped += 1
            if self.prebuffer_samples and not self.primed:
                if self.size < min(self.capacity, max(frames, self.prebuffer_samples)):
                    self.buffering_reads += 1
                    return out
            self.primed = True
            pos = 0
            while self.items and pos < frames:
                data, stamp, origin = self.items.popleft()
                n = min(len(data), frames - pos)
                out[pos:pos+n] = data[:n]
                self.size -= n
                pos += n
                self.last_age_ms = (now - origin) * 1000
                if n < len(data):
                    self.items.appendleft((data[n:], stamp, origin))
            if pos < frames:
                self.underruns += 1
                if self.prebuffer_samples:
                    self.primed = False
        return out


class OutputRouter:
    """Switching monitor never modifies the call queue; epochs reject in-flight audio."""
    def __init__(self, capacity, monitor_enabled=False, prebuffer_samples=0):
        self.call = SampleQueue(capacity, prebuffer_samples=prebuffer_samples)
        self.monitor = SampleQueue(capacity, prebuffer_samples=prebuffer_samples)
        self.monitor_enabled = monitor_enabled
        self.epoch = 0
        self.lock = threading.Lock()
        self.muted = False

    def set_monitor(self, enabled):
        with self.lock:
            self.monitor_enabled = bool(enabled)
            self.epoch += 1
            self.monitor.clear()

    def publish(self, data, epoch, origin=None):
        with self.lock:
            if self.muted:
                return
            self.call.push(data, origin)
            if self.monitor_enabled and epoch == self.epoch:
                self.monitor.push(data, origin)

    def read_monitor(self, frames):
        with self.lock:
            if not self.monitor_enabled or self.muted:
                return np.zeros(frames, np.float32)
            return self.monitor.read(frames)

    def discard_pending(self):
        with self.lock:
            self.call.clear()
            self.monitor.clear()

    def silence(self):
        with self.lock:
            self.muted = True
            self.monitor_enabled = False
            self.epoch += 1
            self.call.clear()
            self.monitor.clear()


class RateConverter:
    """Continuous anti-alias FIR filters; total fixed filter delay is 2 ms."""
    def __init__(self):
        self.taps = firwin(97, 1/3, window=('kaiser', 7.5)).astype(np.float32)
        self.zi_in = np.zeros(96, np.float32)
        self.zi_out = np.zeros(96, np.float32)

    def down(self, x):
        y, self.zi_in = lfilter(self.taps, [1.0], x, zi=self.zi_in)
        return np.asarray(y[::3], np.float32)

    def up(self, x):
        z = np.zeros(len(x)*3, np.float32)
        z[::3] = x
        y, self.zi_out = lfilter(self.taps*3, [1.0], z, zi=self.zi_out)
        return np.asarray(y, np.float32)


class NativeRateConverter:
    def down(self, x):
        return np.asarray(x, np.float32)

    def up(self, x):
        return np.asarray(x, np.float32)


def _rate_converter(engine):
    return NativeRateConverter() if getattr(engine, 'sample_rate', 16000) == RATE else RateConverter()


class AudioController:
    enumerate_devices = staticmethod(enumerate_devices)

    def __init__(self):
        self.running = False
        self.error = ''
        self.stop_event = threading.Event()
        self.input_event = threading.Event()
        self.input_lock = threading.Lock()
        self.inputs = deque()
        self.streams = []
        self.stream_lock = threading.Lock()
        self.worker = None
        self.router = OutputRouter(2496)
        self.call_gain = 1.0
        self.monitor_gain = .5
        self.stats = {}
        self.times = deque(maxlen=200)
        self.roundtrips = deque(maxlen=200)
        self.denoise_times = deque(maxlen=200)
        self.keyboard_filter_times = deque(maxlen=200)
        self.treble_softener_times = deque(maxlen=200)
        self.input_peak = 0.0
        self.started_at = 0.0
        self.last_input_at = 0.0
        self.capture_epoch = 0
        self.voice_diagnostic = None

    def start_voice_diagnostic(self):
        if not self.running:
            raise RuntimeError('先に変換を開始してください。')
        if self.voice_diagnostic and self.voice_diagnostic.active:
            raise RuntimeError('診断はすでに進行中です。')
        if self.voice_diagnostic:
            self.voice_diagnostic.cancel()
        from voice_diagnostics import VoiceDiagnosticSession
        self.voice_diagnostic = VoiceDiagnosticSession()

    def voice_diagnostic_snapshot(self):
        return self.voice_diagnostic.snapshot() if self.voice_diagnostic else None

    def cancel_voice_diagnostic(self):
        if self.voice_diagnostic:
            self.voice_diagnostic.cancel()

    def set_monitor(self, enabled):
        self.router.set_monitor(enabled)

    def set_gains(self, call_gain, monitor_gain):
        self.call_gain = max(0., min(2., float(call_gain)))
        self.monitor_gain = max(0., min(2., float(monitor_gain)))

    @with_com
    def start(self, settings, *, record_pair=None):
        """Start live conversion or call record_pair(input, converted, sequence)."""
        if self.running or (self.worker and self.worker.is_alive()):
            raise RuntimeError('すでに変換中です。')
        from engine_factory import create_engine
        recording = record_pair is not None
        required = ('input_device',) if recording else ('input_device', 'output_device', 'monitor_device')
        if any(settings.get(k) is None for k in required):
            raise ValueError('マイクを選択してください。' if recording else
                             'マイク・通話用出力・モニター用機器を選択してください。')
        if not recording and settings['output_device'] == settings['monitor_device']:
            raise ValueError('通話用出力とモニターは別の機器を選択してください。')
        factor = int(settings.get('block_factor', 2))
        if factor not in (1, 2, 4):
            raise ValueError('処理単位は13 / 26 / 52 msから選択してください。')
        frames = 208 * factor * 3
        self.frames = frames
        self.input_capacity = max(1, min(4, int(settings.get('input_queue_blocks', 2))))
        buffer_default = 20 if settings.get('engine_type') == 'beatrice' else 0
        output_buffer_ms = max(0., min(80., float(settings.get('output_buffer_ms', buffer_default))))
        prebuffer_samples = round(output_buffer_ms*RATE/1000)
        output_capacity = max(frames*2, prebuffer_samples+frames*2)
        self.router = OutputRouter(output_capacity, settings.get('monitor_enabled', False),
                                   prebuffer_samples=prebuffer_samples)
        self.set_gains(settings.get('call_gain', 1.), settings.get('monitor_gain', .5))
        self.error = ''
        self.stats = dict(dropped_input=0, processed_blocks=0, input_wait_ms=0.,
                          device_input_ms=0., device_call_ms=0., device_monitor_ms=0.,
                          callback_status_count=0, input_block_ms=frames/RATE*1000,
                          output_buffer_target_ms=output_buffer_ms,
                          call_frames=0, monitor_frames=0,
                          call_signal_samples=0, monitor_signal_samples=0,
                          call_sent_nonzero_samples=0, monitor_sent_nonzero_samples=0,
                          converted_peak=0., converted_session_peak=0.,
                          converted_rms=0., input_rms=0., input_session_peak=0.,
                          input_zero_callbacks=0, input_zero_blocks=0,
                          call_output_peak=0., monitor_output_peak=0.,
                          call_clipped_samples=0, monitor_clipped_samples=0,
                          rejected_late_blocks=0)
        self.times.clear()
        self.roundtrips.clear()
        self.denoise_times.clear()
        self.keyboard_filter_times.clear()
        self.treble_softener_times.clear()
        self.inputs.clear()
        self.stop_event.clear()
        self.input_event.clear()
        self.capture_epoch = 0
        self.streams = []
        engine = None
        try:
            engine = create_engine(settings, factor)
            self.stats['optimization'] = getattr(engine, 'optimization', 'eager')
            self.stats['engine_name'] = getattr(engine, 'engine_name', 'AI音声変換')
            self.stats['sample_rate'] = getattr(engine, 'sample_rate', 16000)
            self.stats['model_delay_estimate_ms'] = getattr(engine, 'model_delay_estimate_ms', None)
            self.stats['enhancement_delay_ms'] = getattr(engine, 'enhancement_delay_ms', 0.)
            self.stats['keyboard_filter_delay_ms'] = getattr(engine, 'keyboard_filter_delay_ms', 0.)
            latency = max(.005, min(.2, float(settings.get('device_latency_ms', 10))/1000))
            devs = enumerate_devices()
            devices = {d['id']: d for d in devs}
            for k in required:
                if settings[k] not in devices:
                    raise RuntimeError('機器が見つかりません。機器一覧を更新して再選択してください。')
            expected_microphone = settings.get('recording_input_identity')
            if recording and expected_microphone is not None:
                from settings import device_identity
                microphone = devices[settings['input_device']]
                if (not microphone['max_input_channels']
                        or device_identity(microphone) != expected_microphone):
                    raise RuntimeError('選択したマイクの接続が変わりました。レコーダーを開き直してください。')

            def extra(device):
                return sd.WasapiSettings(auto_convert=True) if 'WASAPI' in devices[device]['hostapi_name'] else None

            def out_stream(device, monitor):
                device_info = devices[device]
                channels = min(2, int(device_info['max_output_channels']))
                if channels < 1:
                    raise ValueError('出力に録音機器が選ばれています。')
                output_latency = latency
                if device_info['hostapi_name'] == 'Windows DirectSound':
                    minimum = float(device_info.get('default_low_output_latency') or 0.)
                    if np.isfinite(minimum):
                        output_latency = max(latency, minimum)
                route = 'monitor' if monitor else 'call'
                gain_current = gain_target = self.monitor_gain if monitor else self.call_gain
                gain_step = 0.
                gain_remaining = 0

                def callback(outdata, n, timing, status):
                    nonlocal gain_current, gain_target, gain_step, gain_remaining
                    try:
                        self.stats[f'{route}_frames'] += n
                        if status:
                            self.stats['callback_status_count'] += 1
                        if not self.running or self.stop_event.is_set() or self.router.muted:
                            outdata.fill(0)
                            self.stats[f'{route}_output_peak'] = 0.
                            return
                        x = self.router.read_monitor(n) if monitor else self.router.call.read(n)
                        requested_gain = self.monitor_gain if monitor else self.call_gain
                        self.stats[f'{route}_signal_samples'] += int(np.count_nonzero(x))
                        if requested_gain != gain_target:
                            gain_target = requested_gain
                            gain_remaining = RATE // 200  # 5 ms
                            gain_step = (gain_target - gain_current) / gain_remaining
                        scaled = x * gain_target
                        if gain_remaining:
                            count = min(n, gain_remaining)
                            ramp = gain_current + gain_step * np.arange(1, count+1, dtype=np.float32)
                            gain_remaining -= count
                            if gain_remaining:
                                gain_current += gain_step * count
                            else:
                                gain_current = gain_target
                                ramp[-1] = gain_target
                            scaled[:count] = x[:count] * ramp
                        self.stats[f'{route}_clipped_samples'] += int(np.count_nonzero(np.abs(scaled) > .98))
                        sent = np.clip(scaled, -.98, .98)
                        self.stats[f'{route}_output_peak'] = float(np.max(np.abs(sent))) if len(sent) else 0.
                        self.stats[f'{route}_sent_nonzero_samples'] += int(np.count_nonzero(sent))
                        outdata[:] = sent[:, None]
                    except Exception:
                        outdata.fill(0)
                        self._fail('音声出力でエラーが発生しました。')
                return sd.OutputStream(device=device, samplerate=RATE, channels=channels,
                                       dtype='float32', blocksize=0, latency=output_latency,
                                       extra_settings=extra(device), callback=callback)

            if not recording:
                aliases = wasapi_output_aliases(devs)
                call_device = aliases.get(settings['output_device'], settings['output_device'])
                monitor_device = aliases.get(settings['monitor_device'], settings['monitor_device'])
                if call_device == monitor_device:
                    raise ValueError('通話用出力とモニターは別の機器を選択してください。')
                call_stream = out_stream(call_device, False)
                self.streams.append(call_stream)
                mon_stream = out_stream(monitor_device, True)
                self.streams.append(mon_stream)
                self.stats.update(device_call_ms=call_stream.latency*1000,
                                  device_monitor_ms=mon_stream.latency*1000)

            pending = np.empty(0, np.float32)
            pending_origin = 0.
            expected_origin = None
            sequence = 0

            def capture(indata, n, timing, status):
                nonlocal pending, pending_origin, expected_origin, sequence
                try:
                    if self.stop_event.is_set():
                        return
                    now = time.perf_counter()
                    self.last_input_at = now
                    self.input_peak = float(np.max(np.abs(indata)))
                    self.stats['input_rms'] = float(np.sqrt(np.mean(indata[:, 0]**2)))
                    self.stats['input_session_peak'] = max(self.stats['input_session_peak'], self.input_peak)
                    if not np.any(indata[:, 0]):
                        self.stats['input_zero_callbacks'] += 1
                    if status:
                        self.stats['callback_status_count'] += 1
                    # PortAudio ADC timestamp is in its own clock domain.
                    adc_age = max(0., float(timing.currentTime - timing.inputBufferAdcTime))
                    origin = now - adc_age
                    discontinuity = bool(getattr(status, 'input_overflow', False))
                    if expected_origin is not None and abs(origin-expected_origin) > max(.05, frames/RATE*2):
                        discontinuity = True
                    expected_origin = origin + n/RATE
                    if discontinuity:
                        pending = np.empty(0, np.float32)
                        # At least one position separates blocks across an ADC gap.
                        sequence += 1
                        with self.input_lock:
                            self.stats['dropped_input'] += max(1, len(self.inputs))
                            self.inputs.clear()
                            self.capture_epoch += 1
                    if not len(pending):
                        pending_origin = origin
                    pending = np.concatenate((pending, indata[:, 0]))
                    with self.input_lock:
                        while len(pending) >= frames:
                            if len(self.inputs) >= self.input_capacity:
                                self.inputs.popleft()
                                self.stats['dropped_input'] += 1
                            self.inputs.append((pending[:frames].copy(), now, pending_origin, sequence))
                            sequence += 1
                            pending = pending[frames:]
                            pending_origin += frames/RATE
                    self.input_event.set()
                except Exception:
                    self._fail('マイク入力でエラーが発生しました。')

            capture_stream = sd.InputStream(device=settings['input_device'], samplerate=RATE,
                                            channels=1, dtype='float32', blocksize=0,
                                            latency=latency, extra_settings=extra(settings['input_device']),
                                            callback=capture)
            self.streams.append(capture_stream)
            self.stats['device_input_ms'] = capture_stream.latency*1000
            self.running = True
            self.started_at = self.last_input_at = time.perf_counter()
            self.stats.update(started_at=self.started_at)
            self.worker = threading.Thread(target=self._process, args=(engine, record_pair),
                                           daemon=True, name='AI-inference')
            self.worker.start()
            for stream in self.streams:
                stream.start()
        except Exception:
            self.stop_event.set()
            self.running = False
            self.router.silence()
            self._close_streams()
            if self.worker and self.worker.is_alive():
                self.input_event.set()
                self.worker.join(3)
            elif engine is not None:
                engine.close()
            raise

    @with_com
    def _close_streams(self):
        # Stop and failure cleanup can race; each stream is detached only once.
        # A broken device must not prevent cleanup of the other two devices.
        with self.stream_lock:
            streams, self.streams = self.streams, []
        for stream in streams:
            try:
                stream.abort()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _check_stream_health(self):
        if self.stop_event.is_set():
            return
        now = time.perf_counter()
        # The worker begins before PortAudio starts the three streams. Allow a
        # short startup grace, then detect stopped input even if no blocks arrive.
        if now - self.started_at > .5:
            with self.stream_lock:
                streams = tuple(self.streams)
            if any(not stream.active or stream.stopped for stream in streams):
                raise RuntimeError('音声機器が停止しました。接続を確認して再選択してください。')
        if now - self.last_input_at > 2.:
            raise RuntimeError('マイク入力が2秒以上届いていません。機器の接続を確認してください。')

    def _fail(self, message):
        self.error = message
        self.running = False
        self.router.silence()
        self.stop_event.set()
        self.input_event.set()

    def _process(self, engine, record_pair=None):
        try:
            with com_apartment():
                self._process_initialized(engine, record_pair)
        except Exception as exc:
            self._fail(f'Windows音声処理を停止しました: {exc}')
            traceback.print_exc()
            try:
                self._close_streams()
            except Exception:
                traceback.print_exc()
            engine.close()

    def _process_initialized(self, engine, record_pair=None):
        converter = _rate_converter(engine)
        filter_timings = (('last_denoise_ms', self.denoise_times),
                          ('last_keyboard_filter_ms', self.keyboard_filter_times),
                          ('last_treble_softener_ms', self.treble_softener_times))
        last_drops = 0
        try:
            while not self.stop_event.is_set():
                self.input_event.wait(.1)
                self._check_stream_health()
                if self.stop_event.is_set():
                    break
                with self.input_lock:
                    if not self.inputs:
                        self.input_event.clear()
                        continue
                    x, queued, origin, sequence = self.inputs.popleft()
                    input_epoch = self.capture_epoch
                # Skip old capture after pauses instead of playing a burst later.
                if time.perf_counter() - queued > self.frames/RATE*self.input_capacity:
                    self.stats['dropped_input'] += 1
                    continue
                drops = self.stats['dropped_input']
                if drops != last_drops:
                    engine.reset()
                    converter = _rate_converter(engine)
                    last_drops = drops
                self.stats['input_wait_ms'] = (time.perf_counter()-queued)*1000
                epoch = self.router.epoch
                if not np.any(x):
                    self.stats['input_zero_blocks'] += 1
                audio = converter.down(x)
                begin = time.perf_counter()
                converted = engine.process(audio)
                elapsed = (time.perf_counter()-begin)*1000
                self.times.append(getattr(engine, 'last_inference_ms', elapsed))
                if hasattr(engine, 'last_roundtrip_ms'):
                    self.roundtrips.append(engine.last_roundtrip_ms)
                for attribute, measurements in filter_timings:
                    duration = getattr(engine, attribute, None)
                    if duration is not None:
                        measurements.append(duration)
                if input_epoch != self.capture_epoch:
                    continue
                if len(converted) != len(audio) or not np.isfinite(converted).all():
                    raise RuntimeError('AIが不正な音声データを返しました。')
                peak = float(np.max(np.abs(converted))) if len(converted) else 0.
                self.stats['converted_peak'] = peak
                self.stats['converted_rms'] = float(np.sqrt(np.mean(converted**2))) if len(converted) else 0.
                self.stats['converted_session_peak'] = max(self.stats['converted_session_peak'], peak)
                output = converter.up(converted)
                if not self.stop_event.is_set():
                    if time.perf_counter() - origin > max(.15, self.frames/RATE*4):
                        self.stats['rejected_late_blocks'] += 1
                        self.router.discard_pending()
                        engine.reset()
                        converter = _rate_converter(engine)
                        with self.input_lock:
                            while len(self.inputs) > 1:
                                self.inputs.popleft()
                                self.stats['dropped_input'] += 1
                        last_drops = self.stats['dropped_input']
                        continue
                    if record_pair is None:
                        self.router.publish(output, epoch, origin)
                    else:
                        record_pair(x, output, sequence)
                    self.stats['processed_blocks'] += 1
                    diagnostic = self.voice_diagnostic
                    if diagnostic and diagnostic.active:
                        try:
                            diagnostic.offer(x, output)
                        except Exception as exc:
                            # Diagnostics must never stop the actual voice path.
                            self.stats['voice_diagnostic_error'] = str(exc)
                            try:
                                diagnostic.abort(str(exc))
                            except Exception:
                                self.voice_diagnostic = None
        except Exception as exc:
            self._fail(f'変換を停止しました: {exc}（地声は送信しません）')
            traceback.print_exc()
        finally:
            self.router.silence()
            self.running = False
            self.cancel_voice_diagnostic()
            self._close_streams()
            engine.close()

    @with_com
    def stop(self):
        self.running = False
        self.stop_event.set()
        self.router.silence()
        self.input_event.set()
        self._close_streams()
        self.cancel_voice_diagnostic()
        if self.worker and self.worker is not threading.current_thread():
            self.worker.join(5)
        with self.input_lock:
            self.inputs.clear()
        self.input_peak = 0.
        self.stats['input_rms'] = 0.

    def snapshot(self):
        times = list(self.times)
        keyboard_times = list(self.keyboard_filter_times)
        treble_times = list(self.treble_softener_times)
        result = dict(self.stats)
        result.update(running=self.running, error=self.error, input_peak=self.input_peak,
                      inference_ms=float(np.mean(times)) if times else 0.,
                      inference_p95_ms=float(np.percentile(times, 95)) if times else 0.,
                      host_roundtrip_ms=float(np.mean(list(self.roundtrips))) if self.roundtrips else None,
                      denoise_ms=float(np.mean(list(self.denoise_times))) if self.denoise_times else 0.,
                      denoise_p95_ms=float(np.percentile(list(self.denoise_times), 95)) if self.denoise_times else 0.,
                      keyboard_filter_ms=float(np.mean(keyboard_times)) if keyboard_times else None,
                      treble_softener_ms=float(np.mean(treble_times)) if treble_times else None,
                      call_queue_ms=self.router.call.size/RATE*1000,
                      monitor_queue_ms=self.router.monitor.size/RATE*1000,
                      dropped_call=self.router.call.dropped, dropped_monitor=self.router.monitor.dropped,
                      underruns=self.router.call.underruns + self.router.monitor.underruns,
                      buffering_reads=self.router.call.buffering_reads + self.router.monitor.buffering_reads,
                      software_age_ms=self.router.call.last_age_ms,
                      capture_age_ms=max(0., (time.perf_counter()-self.last_input_at)*1000) if self.running else 0.,
                      monitor_enabled=self.router.monitor_enabled)
        return result

"""Button-triggered, bounded, RAM-only profiling of the app's actual audio.

The diagnostic consumes copies from the conversion worker, not a second input
device. It never changes or returns audio to the output path.
"""
from __future__ import annotations

import math
import queue
import threading
import time
from datetime import datetime, timezone

import numpy as np

from input_profile import estimate_pitch

RATE = 48000


class VoiceDiagnosticSession:
    def __init__(self, quiet_seconds=2., speech_seconds=12.):
        if not 0 <= quiet_seconds <= 5 or not .1 <= speech_seconds <= 30:
            raise ValueError('診断時間が範囲外です。')
        from audio import RateConverter
        self.converter = RateConverter()
        self.quiet_samples = round(quiet_seconds*16000)*3
        self.speech_samples = round(speech_seconds*16000)*3
        self.total_samples = self.quiet_samples+self.speech_samples
        self.queue = queue.Queue(maxsize=4)
        self.lock = threading.Lock()
        self.cancelled = threading.Event()
        self.phase = 'quiet' if self.quiet_samples else 'speaking'
        self.seen = 0
        self.dropped_packets = 0
        self.error = ''
        self.result = None
        self.started = time.monotonic()
        self.started_utc = datetime.now(timezone.utc).isoformat()
        self.window = np.empty(0, np.float32)
        self.pitches, self.confidences = [], []
        self.energy = {'quiet': [0., 0., 0, 0., 0.], 'speaking': [0., 0., 0, 0., 0.]}
        self.thread = threading.Thread(target=self._work, name='Voice-diagnostic', daemon=True)
        self.thread.start()

    @property
    def active(self):
        return self.phase in ('quiet', 'speaking') and not self.cancelled.is_set()

    def offer(self, source, converted):
        """Never wait for diagnostic processing on the audio worker."""
        if not self.active:
            return False
        try:
            self.queue.put_nowait((source.copy(), converted.copy()))
            return True
        except queue.Full:
            with self.lock:
                self.dropped_packets += 1
            return False

    def _consume(self, source, converted):
        if (source.ndim != 1 or source.shape != converted.shape
                or not np.isfinite(source).all() or not np.isfinite(converted).all()):
            raise ValueError('診断用音声の形式が不正です。')
        offset = 0
        while offset < len(source) and self.seen < self.total_samples:
            phase = 'quiet' if self.seen < self.quiet_samples else 'speaking'
            boundary = self.quiet_samples if phase == 'quiet' else self.total_samples
            count = min(len(source)-offset, boundary-self.seen)
            x, y = source[offset:offset+count], converted[offset:offset+count]
            sums = self.energy[phase]
            sums[0] += float(np.dot(x.astype(np.float64), x))
            sums[1] += float(np.dot(y.astype(np.float64), y))
            sums[2] += count
            sums[3] = max(sums[3], float(np.max(np.abs(x))))
            sums[4] = max(sums[4], float(np.max(np.abs(y))))
            self.window = np.concatenate((self.window, self.converter.down(x)))[-1280:]
            if phase == 'speaking' and len(self.window) == 1280:
                pitch = estimate_pitch(self.window, minimum_hz=50., maximum_hz=500.)
                if pitch:
                    self.pitches.append(pitch['hz'])
                    self.confidences.append(pitch['confidence'])
            with self.lock:
                self.seen += count
                self.phase = phase
            offset += count

    def _finish(self):
        levels = {}
        for name, (in_energy, out_energy, count, in_peak, out_peak) in self.energy.items():
            levels[name] = dict(input_rms=math.sqrt(in_energy/count) if count else 0.,
                                converted_rms=math.sqrt(out_energy/count) if count else 0.,
                                input_peak=in_peak, converted_peak=out_peak,
                                seconds=count/RATE)
        valid = len(self.pitches) >= 10
        self.result = dict(started_utc=self.started_utc,
                           completed_utc=datetime.now(timezone.utc).isoformat(),
                           audio_file_saved=False, secondary_microphone_opened=False,
                           quiet=levels['quiet'], speech=levels['speaking'],
                           pitch_median_hz=float(np.median(self.pitches)) if valid else None,
                           pitch_p10_hz=float(np.percentile(self.pitches, 10)) if valid else None,
                           pitch_p90_hz=float(np.percentile(self.pitches, 90)) if valid else None,
                           voiced_windows=len(self.pitches),
                           pitch_range_hz=[50., 500.],
                           confidence_median=float(np.median(self.confidences)) if valid else None,
                           dropped_diagnostic_packets=self.dropped_packets,
                           note='Pitch estimate only; audio is not saved. Input and converted levels have model latency and are not sample-aligned. No settings changed.')
        self.phase = 'done'

    def _work(self):
        last_drops = 0
        try:
            while not self.cancelled.is_set():
                if time.monotonic()-self.started > self.total_samples/RATE+5.:
                    raise RuntimeError('診断に必要な入力が届きませんでした。変換を開始して再試行してください。')
                try:
                    source, converted = self.queue.get(timeout=.1)
                except queue.Empty:
                    continue
                try:
                    if self.dropped_packets != last_drops:
                        self.window = np.empty(0, np.float32)
                        from audio import RateConverter
                        self.converter = RateConverter()
                        last_drops = self.dropped_packets
                    self._consume(source, converted)
                finally:
                    self.queue.task_done()
                if self.seen >= self.total_samples:
                    self._finish()
                    return
            if self.phase != 'error':
                self.phase = 'cancelled'
        except Exception as exc:
            self.error = str(exc)
            self.phase = 'error'
        finally:
            self.window = np.empty(0, np.float32)
            self.converter = None
            while True:
                try:
                    self.queue.get_nowait()
                    self.queue.task_done()
                except queue.Empty:
                    break

    def snapshot(self):
        with self.lock:
            left = (self.quiet_samples-self.seen) if self.phase == 'quiet' else (self.total_samples-self.seen)
            return dict(phase=self.phase, seconds_remaining=max(0, math.ceil(left/RATE)),
                        result=self.result, error=self.error, dropped_packets=self.dropped_packets)

    def cancel(self):
        if self.active:
            self.cancelled.set()
        if self.thread is not threading.current_thread():
            self.thread.join(1.)

    def abort(self, message):
        self.error = str(message)
        self.phase = 'error'
        self.cancelled.set()

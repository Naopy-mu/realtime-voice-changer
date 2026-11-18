"""Microphone level and pitch diagnostics. No audio file or audio output.

Pitch uses the cumulative normalized difference principle from de Cheveigne
and Kawahara, YIN (2002), https://doi.org/10.1121/1.1458024.
This is an estimate for converter setup, not a naturalness score.
"""
from __future__ import annotations

import math
import time

import numpy as np

from windows_audio import with_com


def estimate_pitch(audio, sample_rate=16000, minimum_hz=70., maximum_hz=400.):
    audio = np.asarray(audio, np.float64)
    if audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError('ピッチ計測には有限のモノラル音声が必要です。')
    max_lag = int(sample_rate/minimum_hz)
    min_lag = max(2, int(sample_rate/maximum_hz))
    width = len(audio)-max_lag
    if width < max_lag:
        raise ValueError('ピッチ計測の音声が短すぎます。')
    centered = audio-np.mean(audio)
    if np.sqrt(np.mean(centered**2)) < .001:
        return None
    windows = np.lib.stride_tricks.sliding_window_view(centered, width)
    difference = windows[:max_lag+1]-centered[:width]
    difference = np.einsum('ij,ij->i', difference, difference)
    lags = np.arange(1, max_lag+1)
    normalized = np.ones(max_lag+1)
    normalized[1:] = difference[1:]*lags/np.maximum(np.cumsum(difference[1:]), 1e-30)
    chosen = None
    for lag in range(min_lag, max_lag):
        if normalized[lag] < .15:
            while lag+1 <= max_lag and normalized[lag+1] < normalized[lag]:
                lag += 1
            chosen = lag
            break
    if chosen is None:
        return None
    offset = 0.
    if 0 < chosen < max_lag:
        left, middle, right = normalized[chosen-1:chosen+2]
        denominator = left-2.*middle+right
        if denominator > 1e-15:
            offset = float(np.clip(.5*(left-right)/denominator, -.5, .5))
    frequency = sample_rate/(chosen+offset)
    if not minimum_hz <= frequency <= maximum_hz*1.02:
        return None
    return dict(hz=float(frequency), confidence=float(1.-normalized[chosen]))


@with_com
def profile_input(device_id, seconds=10.):
    if not math.isfinite(seconds) or not 2. <= seconds <= 30.:
        raise ValueError('マイク診断は2〜30秒で指定してください。')
    import sounddevice as sd
    from audio import RATE, RateConverter
    device = sd.query_devices(device_id, 'input')
    api = sd.query_hostapis(device['hostapi'])['name']
    extra = sd.WasapiSettings(auto_convert=True) if 'WASAPI' in api else None
    converter = RateConverter()
    window = np.empty(0, np.float32)
    pitches, confidences, rms_levels = [], [], []
    peak, overflows, frames, windows = 0., 0, 0, 0
    begin = time.monotonic()
    with sd.InputStream(device=device_id, samplerate=RATE, channels=1, dtype='float32',
                        blocksize=0, latency=.01, extra_settings=extra) as stream:
        device_latency_ms = stream.latency*1000
        for _ in range(math.ceil(seconds/.02)):
            audio, overflow = stream.read(960)
            overflows += bool(overflow)
            if not np.isfinite(audio).all():
                raise RuntimeError('マイクが不正な音声を返しました。')
            samples = audio[:, 0]
            peak = max(peak, float(np.max(np.abs(samples))))
            rms_levels.append(float(np.sqrt(np.mean(samples**2))))
            window = np.concatenate((window, converter.down(samples)))[-1280:]
            frames += len(samples)
            if len(window) == 1280:
                windows += 1
                estimate = estimate_pitch(window)
                if estimate:
                    pitches.append(estimate['hz'])
                    confidences.append(estimate['confidence'])
    median = float(np.median(pitches)) if len(pitches) >= 10 else None
    return dict(device_name=device['name'], host_api=api, input_seconds=frames/RATE,
                wall_seconds=time.monotonic()-begin, audio_file_saved=False, audio_output_opened=False,
                input_peak=peak, input_rms=float(np.sqrt(np.mean(np.square(rms_levels)))),
                input_peak_dbfs=20*math.log10(peak) if peak > 0 else None,
                capture_overflows=overflows, analyzed_windows=windows, voiced_windows=len(pitches),
                median_pitch_hz=median,
                pitch_p10_hz=float(np.percentile(pitches, 10)) if median else None,
                pitch_p90_hz=float(np.percentile(pitches, 90)) if median else None,
                median_periodicity_confidence=float(np.median(confidences)) if median else None,
                pitch_note='70–400 Hz estimate from periodic speech only; errors or octave mistakes are possible; settings are not changed',
                current_shift_plus_7_result_hz=median*2**(7/12) if median else None)

"""Offline pitch and spectral measurements for matched speech clips."""

import numpy as np
from scipy.signal import resample_poly


SAMPLE_RATE = 48000
PITCH_RATE = 16000
HOP_MS = 5
FRAME_MS = 25
JUMP_SEMITONES = 2.0


def _power_db(power):
    return float(10 * np.log10(power)) if power > 0 else None


def _band_power(frames, sample_rate):
    window = np.hanning(frames.shape[1])
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    frequencies = np.fft.rfftfreq(len(window), 1 / sample_rate)
    # Only interior FFT bins are used. Each bin has a reflected counterpart.
    scale = 2 / (len(window) * np.sum(window ** 2))
    speech = (frequencies >= 120) & (frequencies <= 8000)
    high = (frequencies >= 4000) & (frequencies <= 8000)
    return power[:, speech].sum(axis=1) * scale, power[:, high].sum(axis=1) * scale


def analyze(audio, pyworld, sample_rate=SAMPLE_RATE):
    """Measure a normalized mono waveform at 48 kHz, using WORLD for pitch.

    Quantiles use active voiced frames. The jump rate describes adjacent voiced
    pitch estimates. The 4–8 kHz powers describe estimated unvoiced frames and
    can vary with microphone, recording gain and fricative timing.
    """
    samples = np.asarray(audio, dtype=np.float64)
    if sample_rate != SAMPLE_RATE or samples.ndim != 1 or len(samples) < sample_rate // 10:
        raise ValueError('Expected at least 100 ms of mono 48 kHz audio')
    if not np.isfinite(samples).all():
        raise ValueError('Audio must contain only finite samples')

    downsampled = np.ascontiguousarray(resample_poly(samples, 1, SAMPLE_RATE // PITCH_RATE))
    pitch, times = pyworld.dio(downsampled, PITCH_RATE, f0_floor=65., f0_ceil=550., frame_period=HOP_MS)
    pitch = pyworld.stonemask(downsampled, pitch, times, PITCH_RATE)

    frame_size = sample_rate * FRAME_MS // 1000
    padded = np.pad(samples, frame_size // 2)
    windows = np.lib.stride_tricks.sliding_window_view(padded, frame_size)
    centers = np.rint(times * sample_rate).astype(np.intp)
    centers = np.clip(centers, 0, len(samples))
    frames = windows[centers]
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    active = rms > max(1e-5, float(rms.max()) * 0.032)
    voiced = active & np.isfinite(pitch) & (pitch >= 65.) & (pitch <= 550.)
    midi = np.full(len(pitch), np.nan)
    midi[voiced] = 69 + 12 * np.log2(pitch[voiced] / 440.)
    pitch_frames = int(np.count_nonzero(voiced))
    active_frames = int(np.count_nonzero(active))
    if pitch_frames:
        p10, median, p90 = (float(value) for value in np.percentile(midi[voiced], [10, 50, 90]))
    else:
        p10 = median = p90 = None

    adjacent_voiced = voiced[1:] & voiced[:-1]
    jump_count = int(np.count_nonzero(np.abs(np.diff(midi)[adjacent_voiced]) > JUMP_SEMITONES))
    adjacent_seconds = float(np.count_nonzero(adjacent_voiced)) * HOP_MS / 1000
    # Exclude centers within 10 ms of detected vowels from the unvoiced proxy.
    near_voiced = np.convolve(voiced.astype(np.int8), np.ones(5, dtype=np.int8), mode='same') > 0
    unvoiced = active & ~near_voiced
    speech_power, high_power = _band_power(frames[unvoiced], sample_rate)
    if len(high_power):
        unvoiced_highband_rms = _power_db(float(np.mean(high_power)))
        unvoiced_highband_share = (
            _power_db(float(high_power.sum() / speech_power.sum())) if speech_power.sum() > 0 else None
        )
    else:
        unvoiced_highband_rms = unvoiced_highband_share = None
    return dict(
        sample_rate=sample_rate,
        duration_seconds=len(samples) / sample_rate,
        hop_ms=HOP_MS,
        pitch_midi_median=median,
        pitch_midi_p10=p10,
        pitch_midi_p90=p90,
        pitch_midi_spread=None if median is None else p90 - p10,
        pitch_frames=pitch_frames,
        active_frames=active_frames,
        voiced_fraction_active=pitch_frames / active_frames if active_frames else None,
        large_voiced_jumps=jump_count,
        large_voiced_jump_threshold_st=JUMP_SEMITONES,
        large_voiced_jumps_per_second=jump_count / adjacent_seconds if adjacent_seconds else None,
        unvoiced_highband_rms_dbfs=unvoiced_highband_rms,
        unvoiced_highband_share_db=unvoiced_highband_share,
        unvoiced_highband_frames=int(np.count_nonzero(unvoiced)),
    )


def compare_pairs(pairs):
    """Summarize same-text `(candidate, reference)` clip measurements equally."""
    pairs = list(pairs)

    def differences(key):
        return [candidate[key] - reference[key] for candidate, reference in pairs
                if candidate.get(key) is not None and reference.get(key) is not None]

    def median(values):
        return float(np.median(values)) if len(values) else None

    pitch_errors = differences('pitch_midi_median')
    spread_errors = differences('pitch_midi_spread')
    return dict(
        pair_count=len(pairs),
        pitch_pairs=len(pitch_errors),
        signed_median_pitch_error_st=median(pitch_errors),
        median_absolute_median_pitch_error_st=median(np.abs(pitch_errors)),
        signed_median_pitch_spread_error_st=median(spread_errors),
        median_absolute_pitch_spread_error_st=median(np.abs(spread_errors)),
        median_voiced_fraction_change=median(differences('voiced_fraction_active')),
        median_large_voiced_jumps_change_per_second=median(differences('large_voiced_jumps_per_second')),
        median_unvoiced_highband_rms_error_db=median(differences('unvoiced_highband_rms_dbfs')),
        median_unvoiced_highband_share_error_db=median(differences('unvoiced_highband_share_db')),
    )

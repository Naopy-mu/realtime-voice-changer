"""Experimental voiced-only spectral Wiener suppression; never used by the app.

Reference/noise are passed through the SAME frozen masks for honest attribution.
No gate, no learned model, no microphone, and no extra dependencies.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
from scipy import ndimage, signal
from scipy.io import wavfile

SR, N, HOP = 48000, 960, 480
WINDOW = np.sqrt(signal.windows.hann(N, sym=False))
FREQUENCIES = np.fft.rfftfreq(N, 1/SR)
BAND = (FREQUENCIES >= 3000) & (FREQUENCIES <= 12000)


class VoicedDehiss:
    def __init__(self, alpha=1.25, bypass=False):
        self.alpha = alpha
        self.bypass = bypass
        self.previous = np.zeros(HOP)
        self.overlap = np.zeros(HOP)
        self.previous_mask = np.ones(N//2+1)
        self.first = True
        self.masks, self.voiced, self.correlation, self.timings = [], [], [], []

    def process(self, data):
        start = time.perf_counter()
        assert data.shape == (HOP,)
        frame = np.concatenate((self.previous, data))
        spectrum = np.fft.rfft(frame*WINDOW)
        low_spectrum = np.fft.rfft(frame)
        low_spectrum[FREQUENCIES > 1800] = 0
        low = np.fft.irfft(low_spectrum, n=N)
        low -= low.mean()
        correlation = signal.correlate(low, low, mode='full', method='fft')[N-1:]
        # F0 range 80..400 Hz. Normalize each overlapping pair, not by frame RMS.
        lags = np.arange(120, 601)
        energy = np.concatenate(([0.], np.cumsum(low*low)))
        norm = np.sqrt(np.maximum(energy[N-lags]*(energy[N]-energy[lags]), 1e-30))
        periodicity = float(np.max(correlation[lags]/norm)) if energy[-1] > 1e-16 else 0.
        low_ratio = float(np.sum(low*low)/(np.sum(frame*frame)+1e-30))
        voiced = periodicity > .55 and low_ratio > .5
        mask = np.ones(N//2+1)
        if voiced and not self.bypass:
            power = np.abs(spectrum)**2
            noise_floor = ndimage.median_filter(power, size=9, mode='nearest')/math.log(2)
            candidate = np.clip(1-self.alpha*noise_floor/(power+1e-30), .25, 1.)
            # Attack 60%, release 35%; frequency smoothing reduces isolated bins.
            rate = np.where(candidate < self.previous_mask, .6, .35)
            candidate = rate*candidate + (1-rate)*self.previous_mask
            candidate = ndimage.uniform_filter1d(candidate, size=3, mode='nearest')
            mask[BAND] = candidate[BAND]
        # Unvoiced consonants immediately use unity; no carried attenuation.
        self.previous_mask = mask.copy()
        reconstructed = np.fft.irfft(spectrum*mask, n=N)*WINDOW
        out = reconstructed[:HOP] + self.overlap
        self.overlap = reconstructed[HOP:]
        self.previous = data.copy()
        if self.first:
            out.fill(0.)
            self.first = False
        self.masks.append(mask)
        self.voiced.append(voiced)
        self.correlation.append(periodicity)
        self.timings.append((time.perf_counter()-start)*1000)
        return out


def render(data, alpha=1.25, bypass=False):
    processor = VoicedDehiss(alpha, bypass)
    padded = np.pad(data, (0, (-len(data)) % HOP + 2*HOP))
    output = np.concatenate([processor.process(padded[i:i+HOP])
                             for i in range(0, len(padded), HOP)])
    return output, processor


def frozen_mask_render(data, masks):
    padded = np.pad(data, (0, len(masks)*HOP-len(data)))
    prev, overlap, frames = np.zeros(HOP), np.zeros(HOP), []
    for index, mask in enumerate(masks):
        chunk = padded[index*HOP:(index+1)*HOP]
        frame = np.concatenate((prev, chunk))
        value = np.fft.irfft(np.fft.rfft(frame*WINDOW)*mask, n=N)*WINDOW
        result = value[:HOP]+overlap
        if index == 0:
            result.fill(0.)
        frames.append(result)
        overlap, prev = value[HOP:], chunk
    return np.concatenate(frames)


def read_audio(path):
    rate, audio = wavfile.read(path)
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float64)/max(abs(np.iinfo(audio.dtype).min), np.iinfo(audio.dtype).max)
    else:
        audio = audio.astype(np.float64)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != SR:
        divisor = math.gcd(rate, SR)
        audio = signal.resample_poly(audio, SR//divisor, rate//divisor)
    return audio


def activity(data):
    padded = np.pad(data, (0, (-len(data)) % HOP))
    rms = np.sqrt(np.mean(padded.reshape(-1, HOP)**2, axis=1))
    return np.repeat(rms > max(np.max(rms)*.001, 1e-7), HOP)[:len(data)]


def injected_noise(clean, snr_db=18):
    active = activity(clean)
    random = np.random.default_rng(20261116)
    noise = signal.sosfilt(signal.butter(8, [3000, 12000], fs=SR, btype='bandpass', output='sos'),
                          random.normal(size=len(clean)))
    noise *= active
    scale = np.sqrt(np.mean(clean[active]**2)/(np.mean(noise[active]**2)+1e-30))*10**(-snr_db/20)
    return noise*scale, active


def db(value):
    return float(10*np.log10(max(float(value), 1e-30)))


def si_sdr(reference, output):
    scale = np.dot(output, reference)/(np.dot(reference, reference)+1e-30)
    target = scale*reference
    return db(np.dot(target, target)/(np.dot(output-target, output-target)+1e-30))


def energy_ratio(output, original, selected):
    return db(np.sum(output[selected]**2)/(np.sum(original[selected]**2)+1e-30)) if np.any(selected) else None


def correlation_lag(output, reference):
    correlation = signal.correlate(output, reference, mode='full', method='fft')
    center = len(reference)-1
    window = correlation[center-N*2:center+N*2+1]
    return int(np.argmax(window)-N*2)


def evaluate(clean, label, destination, alpha, coda_end=None):
    noise, active = injected_noise(clean)
    mixture = clean+noise
    raw, processor = render(mixture, alpha)
    delay = correlation_lag(raw, clean)
    assert delay >= 0
    output = raw[delay:delay+len(clean)]
    passed_clean = frozen_mask_render(clean, processor.masks)[delay:delay+len(clean)]
    passed_noise = frozen_mask_render(noise, processor.masks)[delay:delay+len(clean)]
    decomposition_error = float(np.max(np.abs(output-passed_clean-passed_noise)))
    assert decomposition_error < 1e-10
    voiced = np.repeat(processor.voiced, HOP)[delay:delay+len(clean)]
    active_voiced = active & voiced
    active_unvoiced = active & ~voiced
    end = coda_end if coda_end is not None else np.flatnonzero(active)[-1]+1
    coda = np.zeros(len(clean), bool)
    coda[max(0, end-int(.15*SR)):end] = True
    gain = energy_ratio(passed_clean, clean, active)
    noise_change = energy_ratio(passed_noise, noise, active)
    result = dict(case=label, alpha=alpha, input_snr_db=db(np.sum(clean[active]**2)/np.sum(noise[active]**2)),
                  measured_waveform_lag_samples=delay, measured_waveform_lag_ms=delay/SR*1000,
                  speech_component_gain_db=gain, injected_hiss_reduction_db=-noise_change,
                  differential_snr_gain_db=gain-noise_change,
                  si_sdr_before_db=si_sdr(clean, mixture), si_sdr_after_db=si_sdr(clean, output),
                  voiced_active_fraction=float(np.mean(voiced[active])),
                  voiced_hiss_reduction_db=-energy_ratio(passed_noise, noise, active_voiced) if active_voiced.any() else None,
                  unvoiced_hiss_reduction_db=-energy_ratio(passed_noise, noise, active_unvoiced) if active_unvoiced.any() else None,
                  quiet_coda_speech_gain_db=energy_ratio(passed_clean, clean, coda),
                  unvoiced_speech_gain_db=energy_ratio(passed_clean, clean, active_unvoiced),
                  clean_component_si_sdr_db=si_sdr(clean, passed_clean),
                  frozen_mask_decomposition_max_error=decomposition_error,
                  mean_process_ms=float(np.mean(processor.timings)),
                  p95_process_ms=float(np.percentile(processor.timings, 95)),
                  target_10db_reduction_met=bool(-noise_change >= 10),
                  subjective_quality='not evaluated')
    prefix = destination/f'{label}-alpha-{alpha}'
    wavfile.write(str(prefix)+'-input.wav', SR, mixture.astype(np.float32))
    wavfile.write(str(prefix)+'-output-aligned.wav', SR, output.astype(np.float32))
    return result


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--public-source', type=Path, default=root/'research/LLVC-main/test_wavs/174-50561-0000.wav')
    parser.add_argument('--converted', type=Path, default=root/'artifacts/clarity-before.wav')
    parser.add_argument('--destination', type=Path, default=root/'artifacts/voiced-dehiss')
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    probe = np.random.default_rng(1).normal(0, .01, SR)
    identity, _ = render(probe, bypass=True)
    identity_lag = correlation_lag(identity, probe)
    np.testing.assert_allclose(identity[HOP:HOP+len(probe)], probe, atol=1e-12)
    report = dict(experimental_only=True, production_changed=False, sample_rate=SR,
                  fft_samples=N, hop_samples=HOP, fft_ms=N/SR*1000, hop_ms=HOP/SR*1000,
                  identity_waveform_lag_samples=identity_lag,
                  identity_waveform_lag_ms=identity_lag/SR*1000,
                  timing_note='Waveform lag excludes 10ms input-block collection and device buffering; no acoustic measurement.',
                  injection_activity_rule='10ms clean RMS > max(0.001*peak frame RMS,1e-7); used only to synthesize noise, never to gate output.',
                  algorithm='sqrt-Hann WOLA, 9-bin median Wiener, voiced autocorrelation>0.55 and lowband-energy-ratio>0.5, mask floor0.25, temporal/frequency smoothing',
                  references=[], results=[], acoustic_end_to_end_ms=None)
    for path, label in ((args.public_source, 'public-speech'), (args.converted, 'converted-public-speech')):
        if not path.exists():
            continue
        clean = read_audio(path)
        report['references'].append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                          converted_reference_includes_existing_vocoder_artifacts=label.startswith('converted')))
        # Controlled quiet ending: last300ms of active speech fade down to3%.
        end = np.flatnonzero(activity(clean))[-1]+1
        quiet = clean.copy()
        begin = max(0, end-int(.3*SR))
        quiet[begin:end] *= np.linspace(1., .03, end-begin)
        for alpha in (1.25, 2.):
            report['results'].append(evaluate(clean, label, args.destination, alpha, end))
            report['results'].append(evaluate(quiet, label+'-quiet-coda', args.destination, alpha, end))
        rng = np.random.default_rng(9)
        fricative = signal.sosfilt(signal.butter(6, [3500, 8500], fs=SR, btype='bandpass', output='sos'),
                                  rng.normal(size=int(.22*SR)))
        fricative *= np.sqrt(np.mean(clean*clean))/(np.sqrt(np.mean(fricative*fricative))+1e-30)*.03
        fricative *= np.minimum(np.arange(len(fricative))/480., 1.)
        fricative *= np.linspace(1., .1, len(fricative))
        with_fricative = np.concatenate((clean[:end], fricative, np.zeros(int(.1*SR))))
        report['results'].append(evaluate(with_fricative, label+'-synthetic-quiet-unvoiced-coda',
                                          args.destination, 1.25, end+len(fricative)))
        own_raw, _ = render(clean)
        wavfile.write(args.destination/f'{label}-existing-only-filtered.wav', SR, own_raw[HOP:HOP+len(clean)].astype(np.float32))
    (args.destination/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

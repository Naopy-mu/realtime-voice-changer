"""Controlled model/pitch sweep for speech-only noise in natural recordings."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'src'))

from evaluate_natural_capture import baseline_settings, render
from source_head import relative_file
from listening_compare import wav_bytes

RATE = 48_000
FRAME = 1920
HOP = 960
DELAY = 2760  # Existing Beatrice 37.5 ms plus input keyboard-filter 20 ms.


def read_audio(path):
    with wave.open(str(path)) as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (RATE, 1, 2):
            raise ValueError('Expected mono PCM16 at 48 kHz')
        return np.frombuffer(source.readframes(source.getnframes()), dtype='<i2').astype(np.float32) / 32768.


def pitch_track(audio, world):
    from scipy.signal import resample_poly
    down = np.ascontiguousarray(resample_poly(audio.astype(np.float64), 1, 3))
    pitch, times = world.dio(down, 16_000, f0_floor=65., f0_ceil=700., frame_period=5.)
    pitch = world.stonemask(down, pitch, times, 16_000)
    return pitch, times


def frame_data(audio, starts):
    return np.stack([audio[start:start + FRAME] for start in starts])


def masks(source, world):
    starts = np.arange(0, len(source) - FRAME + 1, HOP)
    frames = frame_data(source, starts)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    pitch, times = pitch_track(source, world)
    centers = (starts + FRAME / 2) / RATE
    indices = np.minimum(np.rint(centers / .005).astype(int), len(pitch) - 1)
    voiced = (pitch[indices] >= 65) & (rms > max(1e-4, float(np.max(rms)) * .04))
    quiet = rms < max(.001, float(np.percentile(rms, 90)) * .02)
    # Keep stable interiors, excluding consonant transitions and speech edges.
    voiced = np.convolve(voiced.astype(int), np.ones(5, dtype=int), mode='same') == 5
    quiet = np.convolve(quiet.astype(int), np.ones(5, dtype=int), mode='same') == 5
    return starts, voiced, quiet


def db(value):
    return float(10 * np.log10(max(float(value), 1e-20)))


def measure(source, converted, source_masks, world):
    starts, voiced, quiet = source_masks
    aligned = converted[DELAY:DELAY + len(source)]
    frames = frame_data(aligned, starts).astype(np.float64)
    result = dict(stable_source_voiced_frames=int(voiced.sum()), stable_source_quiet_frames=int(quiet.sum()),
                  converted_peak=float(np.max(np.abs(converted))))
    if quiet.any():
        result['quiet_rms_dbfs'] = db(np.mean(frames[quiet] ** 2))
    else:
        result['quiet_rms_dbfs'] = None
    if not voiced.any():
        raise ValueError('No stable source-voiced frames')
    samples = frames[voiced]
    window = np.hanning(FRAME)
    power = np.abs(np.fft.rfft(samples * window, axis=1)) ** 2
    frequencies = np.fft.rfftfreq(FRAME, 1 / RATE)
    low = (frequencies >= 150) & (frequencies < 3000)
    high = (frequencies >= 3000) & (frequencies <= 12000)
    result['voiced_high_to_low_db'] = db(power[:, high].sum() / max(power[:, low].sum(), 1e-20))
    flatness = np.exp(np.mean(np.log(power[:, high] + 1e-20), axis=1)) / np.maximum(np.mean(power[:, high], axis=1), 1e-20)
    result['voiced_highband_flatness_db_median'] = db(np.median(flatness))
    result['voiced_rms_dbfs'] = db(np.mean(samples ** 2))

    pitch, times = pitch_track(aligned, world)
    centers = (starts[voiced] + FRAME / 2) / RATE
    indices = np.minimum(np.rint(centers / .005).astype(int), len(pitch) - 1)
    f0 = pitch[indices]
    spectral_band = (frequencies >= 200) & (frequencies <= 12000)
    ratios = []
    for spectrum, fundamental in zip(power, f0):
        if not 65 <= fundamental <= 700:
            continue
        distance = np.abs(frequencies - np.rint(frequencies / fundamental) * fundamental)
        harmonic = spectral_band & (distance <= max(25., fundamental * .15))
        residual = spectral_band & ~harmonic
        if harmonic.any() and residual.any():
            ratios.append(np.mean(spectrum[residual]) / max(np.mean(spectrum[harmonic]), 1e-20))
    result['voiced_output_pitch_frames'] = len(ratios)
    result['interharmonic_to_harmonic_power_db_median'] = db(np.median(ratios)) if ratios else None
    result['output_f0_hz_median'] = float(np.median(f0[f0 > 0])) if np.any(f0 > 0) else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    sys.path.append(str(ROOT / 'training/.venv-verify/Lib/site-packages'))
    import pyworld

    manifest_path = ROOT / 'training/recordings/paired/paired-20261120-055144-1c891a/manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    report = json.loads((ROOT / 'training/output/source-fit-20261120-natural32-gpu/adaptation-report.json').read_text(encoding='utf-8'))
    rows = {row['id']: row for row in manifest['utterances']}
    ids = sorted(report['effective_split_ids']['fit_ids'], key=lambda key: rows[key]['source']['format']['frames'])[:3]
    takes = []
    for key in ids:
        row = rows[key]
        path = relative_file(manifest_path.parent, row['source']['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['source']['sha256']:
            raise ValueError('Source SHA mismatch')
        takes.append(dict(id=key, source=read_audio(path)))
    source_masks = [masks(take['source'], pyworld) for take in takes]
    settings = baseline_settings(ROOT / 'training/output/gpu-features-20261120-natural32/baseline-settings.json')
    install = ROOT / 'dist/0.3.7/KoeSwitch'
    settings.update(beatrice_app_dir=str(install), keyboard_suppression=True, clarity_mode='off',
                    soften_treble=False, tail_protection=False, formant_shift=0., intonation_intensity=.6,
                    beatrice_plugin=str(install / 'external/beatrice-plugin/beatrice_2.0.0-rc.3.vst3/Contents/x86_64-win/beatrice_2.0.0-rc.3.vst3'))
    models = dict(old036=settings['beatrice_model'], new037=str(install / 'external/personal-natural32/beatrice_paraphernalia_train_00010000.toml'))
    result = dict(source_ids=ids, source_split='fit_ids', sample_rate=RATE, input_keyboard_suppression=True,
                  output_clarity_mode='off', common_runtime=str(install), frame_samples=FRAME, hop_samples=HOP,
                  assumed_processing_delay_samples=DELAY, cases={},
                  limitations='Fixed source-voiced masks select stable speech interiors. Spectral and harmonic measures are diagnostic proxies. Model comparisons at equal pitch are primary; pitch shifts change harmonic spacing and spectral envelopes.')
    output_audio = {}
    for name, model in models.items():
        for pitch in (0., 11.46, 15.04):
            key = f'{name}-pitch-{pitch:.2f}'
            audio = render(takes, dict(settings, beatrice_model=model, pitch_shift=pitch))
            measured = [measure(take['source'], clip, mask, pyworld)
                        for take, clip, mask in zip(takes, audio, source_masks)]
            medians = {metric: float(np.median([clip[metric] for clip in measured if clip[metric] is not None]))
                       for metric in measured[0]
                       if any(clip[metric] is not None for clip in measured)}
            result['cases'][key] = dict(model=model, pitch_shift=pitch,
                per_clip=dict(zip(ids, measured)), median_across_clips=medians)
            output_audio[key] = audio
            print(json.dumps(dict(case=key, summary=medians)), flush=True)
    args.output.mkdir(parents=True)
    peak = max(float(np.max(np.abs(clip))) for clips in output_audio.values() for clip in clips)
    gain = min(1., .96 / max(peak, 1e-20))
    gap = np.zeros(RATE // 2, np.float32)
    result['shared_audio_gain'] = gain
    for name, clips in output_audio.items():
        joined = np.concatenate([part for clip in clips for part in (clip, gap)][:-1])
        (args.output / (name + '.wav')).write_bytes(wav_bytes(joined, gain))
    (args.output / 'report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

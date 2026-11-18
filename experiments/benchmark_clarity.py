"""Reproducible engineering check of post-conversion RNNoise; no audio devices.

Run from the repository: .venv/Scripts/python.exe experiments/benchmark_clarity.py
Only a bundled public test utterance is used. No user preferences are read or
saved. The three WAVs contain converted public speech, never microphone audio.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, correlate, correlation_lags, resample_poly, sosfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from engine_beatrice import BeatriceEngine
from noise_suppression import FRAME, RNNoise, StreamingNoiseSuppressor

RATE = 48000
BLOCK = 624
DELAY = 960
EPS = 1e-24


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)))


def db(value):
    return float(20 * np.log10(max(float(value), 1e-12)))


def si_sdr(reference, result):
    x = np.asarray(reference, np.float64)
    y = np.asarray(result, np.float64)
    x = x - np.mean(x)
    y = y - np.mean(y)
    target = x * (np.dot(x, y) / max(np.dot(x, x), EPS))
    return float(10 * np.log10((np.dot(target, target) + EPS)
                              / (np.dot(y-target, y-target) + EPS)))


def lag_samples(reference, result, maximum=1920):
    values = correlate(np.asarray(result, np.float64),
                       np.asarray(reference, np.float64), mode="full", method="fft")
    lags = correlation_lags(len(result), len(reference), mode="full")
    keep = (lags >= 0) & (lags <= maximum)
    return int(lags[keep][np.argmax(values[keep])])


class ConditionedRNNoise:
    """Experiment-only constant gain; no level tracking or voice gate."""
    def __init__(self, gain, dll):
        self.gain = float(gain)
        self.native = RNNoise(dll)

    def process(self, audio):
        conditioned = np.asarray(audio * self.gain, dtype=np.float32)
        return self.native.process(conditioned) / self.gain

    def reset(self):
        self.native.reset()

    def close(self):
        self.native.close()


def suppress(audio, mode, gain, dll):
    filter_ = StreamingNoiseSuppressor(mode, ConditionedRNNoise(gain, dll))
    output, timings = [], []
    try:
        for start in range(0, len(audio), BLOCK):
            frame = audio[start:start+BLOCK]
            begin = time.perf_counter()
            converted = filter_.process(frame)
            timings.append((time.perf_counter() - begin) * 1000.)
            assert converted.shape == frame.shape and converted.dtype == np.float32
            assert np.isfinite(converted).all()
            assert len(filter_.pending) < FRAME and len(filter_.ready) <= FRAME
            output.append(converted)
        return np.concatenate(output), {
            "mean_ms_per_624_samples": float(np.mean(timings)),
            "p95_ms_per_624_samples": float(np.percentile(timings, 95)),
            "max_ms_per_624_samples": float(np.max(timings)),
            "blocks": len(timings),
        }
    finally:
        filter_.close()


def convert_once(public_input):
    rate, pcm = wavfile.read(public_input)
    if pcm.ndim != 1:
        raise ValueError("Public sample must be mono")
    if np.issubdtype(pcm.dtype, np.integer):
        pcm = pcm.astype(np.float32) / float(1 << (np.iinfo(pcm.dtype).bits-1))
    audio = resample_poly(pcm, RATE, int(rate)).astype(np.float32)
    # Flush conversion context after the utterance; baseline and every variant
    # subsequently receive the exact same already-converted data.
    audio = np.pad(audio, (0, RATE // 2))
    audio = np.pad(audio, (0, (-len(audio)) % BLOCK))
    engine = BeatriceEngine(dict(beatrice_voice=1, pitch_shift=7., formant_shift=0.,
                                 vq_neighbors=2, tail_protection=False), chunk_factor=1)
    result, inference, roundtrips = [], [], []
    try:
        for start in range(0, len(audio), BLOCK):
            result.append(engine.process(audio[start:start+BLOCK]))
            inference.append(engine.last_inference_ms)
            roundtrips.append(engine.last_roundtrip_ms)
        output = np.concatenate(result)
        assert np.isfinite(output).all() and np.any(output)
        return output, dict(
            configuration=dict(voice_id=1, pitch_shift=7., formant_shift=0.,
                               vq_neighbors=2, tail_protection=False),
            host_info=engine.host_info,
            mean_model_ms=float(np.mean(inference)),
            p95_model_ms=float(np.percentile(inference, 95)),
            mean_ipc_roundtrip_ms=float(np.mean(roundtrips)),
            input_rate=int(rate), input_samples=len(pcm))
    finally:
        engine.close()


def band_power(audio, low, high):
    # Welch is unnecessary for a same-length A/B ratio: a Hann FFT suffices.
    x = np.asarray(audio, np.float64)
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    frequency = np.fft.rfftfreq(len(x), 1. / RATE)
    return float(np.sum(spectrum[(frequency >= low) & (frequency < high)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=ROOT/"research/LLVC-main/test_wavs/174-50561-0000.wav")
    parser.add_argument("--dll", type=Path, default=ROOT/"native/rnnoise.dll")
    parser.add_argument("--gain", type=float, default=1.,
                        help="Conditioning gain used for the three listening WAVs")
    parser.add_argument("--gains", default="1,4,16,32",
                        help="Comma-separated constant conditioning gains to compare")
    parser.add_argument("--output", type=Path, default=ROOT/"artifacts")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.dll.is_file():
        raise FileNotFoundError(args.dll)
    baseline, conversion = convert_once(args.input)
    # Low-level simulation resembles the reported converted peak. It preserves
    # the public utterance's original crest factor rather than normalizing RMS.
    low = np.asarray(baseline * (.034 / max(np.max(np.abs(baseline)), 1e-12)), np.float32)
    levels = {"public_original_level": baseline, "converted_peak_0.034": low}
    report = dict(
        purpose="Engineering metrics, not naturalness or perceptual quality scores",
        source=str(args.input.relative_to(ROOT)),
        source_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        source_attribution="LibriSpeech public utterance distributed in official LLVC test_wavs; https://www.openslr.org/12/",
        rnnoise=dict(version="v0.1.1", source="https://github.com/xiph/rnnoise/tree/v0.1.1",
                     dll_sha256=hashlib.sha256(args.dll.read_bytes()).hexdigest(),
                     native_algorithmic_delay_source_samples=480,
                     adapter_priming_samples=480, total_design_delay_samples=DELAY),
        sample_rate=RATE, block_size=BLOCK,
        conversion=conversion, levels={}, listening_wav_conditioning_gain=args.gain,
        warnings=["Synthetic high-band hiss is not a recording of the user's reported noise.",
                  "Incremental noise residual compares nonlinear F(clean+hiss)-F(clean).",
                  "Speech retention and distortion must be considered alongside noise reduction."])
    listening = None
    for name, clean in levels.items():
        reference = clean[:-DELAY]
        # A 20ms local-energy mask distinguishes active/quiet converted speech.
        local = np.sqrt(np.convolve(clean.astype(np.float64)**2,
                                    np.ones(960)/960., mode="same"))
        active = local[:-DELAY] > max(float(np.max(local)) * .1, 1e-8)
        quiet = (local[:-DELAY] > float(np.max(local)) * .015) & ~active
        rng = np.random.default_rng(1701)
        hiss = sosfilt(butter(3, [3000, 12000], btype="bandpass", fs=RATE,
                             output="sos"), rng.standard_normal(len(clean)))
        hiss = hiss / max(rms(hiss), 1e-12) * rms(reference[active]) * 10**(-18./20.)
        # Noise exists while speech is active, matching the user's description.
        envelope = np.minimum(local / max(float(np.max(local)) * .1, 1e-12), 1.)
        hiss = np.asarray(hiss * envelope, np.float32)
        noisy = np.asarray(clean + hiss, np.float32)
        level_report = dict(peak=float(np.max(np.abs(clean))), rms_dbfs=db(rms(clean)),
                            synthetic_hiss_rms_dbfs=db(rms(hiss)),
                            noisy_input_si_sdr_db=si_sdr(reference[active], noisy[:-DELAY][active]),
                            variants={})
        for gain in sorted({float(value) for value in args.gains.split(",")} | {float(args.gain)}):
            for mode in ("balanced", "strong"):
                filtered_clean, clean_timing = suppress(clean, mode, gain, args.dll)
                filtered_noisy, noisy_timing = suppress(noisy, mode, gain, args.dll)
                y = filtered_clean[DELAY:]
                yn = filtered_noisy[DELAY:]
                incremental = yn - y
                noise_ref = hiss[:-DELAY]
                key = f"{mode}_gain{gain:g}"
                level_report["variants"][key] = dict(
                    clean_speech_rms_retention_db=db(rms(y[active]) / max(rms(reference[active]), 1e-12)),
                    clean_speech_projected_gain=float(np.dot(reference[active], y[active])
                                                      / max(np.dot(reference[active], reference[active]), EPS)),
                    quiet_speech_rms_retention_db=db(rms(y[quiet]) / max(rms(reference[quiet]), 1e-12)) if quiet.any() else None,
                    clean_si_sdr_db=si_sdr(reference[active], y[active]),
                    noisy_output_si_sdr_db=si_sdr(reference[active], yn[active]),
                    incremental_hiss_attenuation_db=db(rms(incremental[active]) / max(rms(noise_ref[active]), 1e-12)),
                    clean_highband_6_12khz_power_change_db=float(10*np.log10((band_power(y, 6000, 12000)+EPS)/(band_power(reference, 6000, 12000)+EPS))),
                    measured_correlation_lag_samples=lag_samples(clean, filtered_clean),
                    clean_output_peak=float(np.max(np.abs(filtered_clean))),
                    clean_runtime=clean_timing, noisy_runtime=noisy_timing)
                if name == "public_original_level" and gain == args.gain:
                    if listening is None:
                        listening = {"before": clean}
                    listening[mode] = filtered_clean
        report["levels"][name] = level_report
    # Independent exact-480 API check verifies native delay without adapter.
    native = RNNoise(args.dll)
    try:
        whole = np.pad(baseline, (0, (-len(baseline)) % FRAME))
        raw = np.concatenate([native.process(whole[i:i+FRAME])
                              for i in range(0, len(whole), FRAME)])
        report["rnnoise"]["native_measured_correlation_lag_samples"] = lag_samples(whole, raw)
    finally:
        native.close()
    for label, audio in listening.items():
        wavfile.write(args.output/f"clarity-{label}.wav", RATE, audio)
    destination = args.output/"clarity-quality.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(destination)
    print(json.dumps(dict(rnnoise=report["rnnoise"], levels=report["levels"]), indent=2))


if __name__ == "__main__":
    main()

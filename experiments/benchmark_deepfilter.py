"""Offline public-speech evaluation of stateful official DeepFilterNet3_ll."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt
from benchmark_clarity import ROOT, RATE, BLOCK, DELAY, rms, db, si_sdr, lag_samples
from deepfilter_stream import DeepFilter
from noise_suppression import StreamingNoiseSuppressor


def run(audio, mode, gain):
    instance = StreamingNoiseSuppressor(mode, DeepFilter(gain=gain))
    result, timings = [], []
    try:
        for start in range(0, len(audio), BLOCK):
            begin = time.perf_counter()
            out = instance.process(audio[start:start+BLOCK])
            timings.append((time.perf_counter()-begin)*1000.)
            assert out.dtype == np.float32 and np.isfinite(out).all()
            result.append(out)
        return np.concatenate(result), dict(mean_ms_per_624=float(np.mean(timings)),
                                            p95_ms_per_624=float(np.percentile(timings, 95)),
                                            max_ms_per_624=float(np.max(timings)))
    finally:
        instance.close()


def main():
    rate, original = wavfile.read(ROOT/"artifacts/clarity-before.wav")
    assert rate == RATE and original.dtype == np.float32
    low = np.asarray(original*(.034/np.max(np.abs(original))), np.float32)
    report = dict(
        model="Official DeepFilterNet3_ll_onnx, original archive unchanged",
        source="https://github.com/Rikorose/DeepFilterNet/tree/main/models",
        model_license="MIT or Apache-2.0, author clarification commit7b14b89, 2026-11-06",
        source_archive_sha256=hashlib.sha256((ROOT/"research/DeepFilterNet3_ll_onnx.tar.gz").read_bytes()).hexdigest(),
        implementation="Research prototype, explicit 6 GRU +9 causal convolution states. No RMS or local-SNR hard gate. Windows CPUExecutionProvider, one thread.",
        design_delay_samples=DELAY,
        warning="Engineering comparison with synthetic hiss; no naturalness or actual microphone quality claim.",
        levels={})
    for label, clean in [("public_original_level", original), ("converted_peak_0.034", low)]:
        local = np.sqrt(np.convolve(clean.astype(np.float64)**2, np.ones(960)/960., mode="same"))
        active = local[:-DELAY] > max(np.max(local)*.1, 1e-8)
        quiet = (local[:-DELAY] > np.max(local)*.015) & ~active
        reference = clean[:-DELAY]
        hiss = sosfilt(butter(3, [3000, 12000], btype="bandpass", fs=RATE, output="sos"),
                       np.random.default_rng(1701).standard_normal(len(clean)))
        hiss = hiss/rms(hiss)*rms(reference[active])*10**(-18./20.)
        hiss = np.asarray(hiss*np.minimum(local/max(np.max(local)*.1, 1e-12), 1.), np.float32)
        noisy = np.asarray(clean+hiss, np.float32)
        item = dict(peak=float(np.max(np.abs(clean))), rms_dbfs=db(rms(clean)),
                    input_si_sdr_db=si_sdr(reference[active], noisy[:-DELAY][active]), variants={})
        for gain in (1., 4., 16.):
            for mode in ("balanced", "strong"):
                filtered, clean_runtime = run(clean, mode, gain)
                mixed, noisy_runtime = run(noisy, mode, gain)
                y, yn = filtered[DELAY:], mixed[DELAY:]
                variant = dict(
                    speech_rms_retention_db=db(rms(y[active])/rms(reference[active])),
                    quiet_speech_rms_retention_db=db(rms(y[quiet])/rms(reference[quiet])),
                    speech_projection_gain=float(np.dot(reference[active], y[active])/np.dot(reference[active], reference[active])),
                    clean_si_sdr_db=si_sdr(reference[active], y[active]),
                    noisy_output_si_sdr_db=si_sdr(reference[active], yn[active]),
                    incremental_hiss_attenuation_db=db(rms((yn-y)[active])/rms(hiss[:-DELAY][active])),
                    measured_correlation_lag_samples=lag_samples(clean, filtered),
                    output_peak=float(np.max(np.abs(filtered))),
                    clean_runtime=clean_runtime, noisy_runtime=noisy_runtime)
                item["variants"][f"{mode}_gain{gain:g}"] = variant
                print(label, mode, gain, json.dumps(variant))
                if label == "public_original_level" and gain == 1.:
                    wavfile.write(ROOT/f"artifacts/clarity-dfn-{mode}.wav", RATE, filtered)
        report["levels"][label] = item
    (ROOT/"artifacts/dfn-clarity-quality.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Research-only NSNet2 48 kHz streaming prototype; never opens audio devices.

Reference: Microsoft DNS-Challenge commit
a052ad5a7714bcc6069b515666e837bf973099de/NSNet2-baseline.
Official inference code is MIT; model/non-code content is CC BY 4.0.
The original model's two GRU state interfaces are exposed without retraining.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import wave

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
from scipy.io import wavfile
from scipy.signal import butter, correlate, correlation_lags, resample_poly, sosfilt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "research" / "nsnet2"
COMMIT = "a052ad5a7714bcc6069b515666e837bf973099de"
MODEL_NAME = "nsnet2-20ms-48k-baseline.onnx"
EXPECTED_SHA256 = "e7386855e8cb99b8b502eedb891a243e8746c019b6d29327633e2344ca520453"
BASE_URL = f"https://github.com/microsoft/DNS-Challenge/tree/{COMMIT}"
RAW_MODEL = f"https://raw.githubusercontent.com/microsoft/DNS-Challenge/{COMMIT}/NSNet2-baseline/{MODEL_NAME}"
RATE, WINDOW, FFT = 48000, 960, 1024


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def expose_gru_states(path, target):
    graph = onnx.load(str(path))
    gru_nodes = [node for node in graph.graph.node if node.op_type == "GRU"]
    if len(gru_nodes) != 2:
        raise ValueError("Expected the official two-GRU baseline")
    for index, node in enumerate(gru_nodes, start=1):
        hidden = next(attribute.i for attribute in node.attribute if attribute.name == "hidden_size")
        if hidden != 600:
            raise ValueError("Unexpected GRU size")
        state_name = f"h{index}"
        node.input[5] = state_name
        graph.graph.input.append(helper.make_tensor_value_info(state_name, TensorProto.FLOAT, [1, 1, hidden]))
        graph.graph.output.append(helper.make_tensor_value_info(node.output[1], TensorProto.FLOAT, [1, 1, hidden]))
    graph.doc_string += "\nResearch modification: explicit initial/final GRU states; trained weights unchanged."
    onnx.checker.check_model(graph)
    onnx.save(graph, str(target))


def check_state_parity(original, stateful):
    features = np.random.default_rng(481).normal(-3, 2, (1, 37, 513)).astype(np.float32)
    expected = original.run(None, {"input": features})[0]
    h1 = np.zeros((1, 1, 600), np.float32)
    h2 = h1.copy()
    output = []
    for index in range(features.shape[1]):
        mask, h1, h2 = stateful.run(None, {"input": features[:, index:index+1], "h1": h1, "h2": h2})
        output.append(mask)
    actual = np.concatenate(output, axis=1)
    maximum = float(np.max(np.abs(expected-actual)))
    if not np.allclose(expected, actual, atol=3e-5, rtol=1e-5):
        raise RuntimeError(f"GRU streaming interface parity failed: {maximum}")
    return dict(frames=features.shape[1], max_absolute_mask_difference=maximum,
                passed=True, hidden_shape=[1, 1, 600], hidden_states=2)


class STFTStream:
    def __init__(self, hop):
        self.hop = hop
        self.window = np.sqrt(.5-.5*np.cos(2*np.pi*np.arange(WINDOW)/WINDOW)).astype(np.float32)
        phases = np.arange(WINDOW) % hop
        normalizer = np.bincount(phases, weights=self.window**2, minlength=hop)
        self.synthesis = self.window / normalizer[phases]
        self.history = np.zeros(WINDOW-hop, np.float32)
        self.ola = np.zeros(WINDOW, np.float64)

    def spectrum(self, audio):
        frame = np.concatenate((self.history, audio))
        self.history = frame[self.hop:].copy()
        return np.fft.rfft(frame*self.window, n=FFT)

    def synthesize(self, spectrum):
        self.ola += np.fft.irfft(spectrum, n=FFT)[:WINDOW]*self.synthesis
        result = self.ola[:self.hop].astype(np.float32)
        self.ola[:-self.hop] = self.ola[self.hop:]
        self.ola[-self.hop:] = 0
        return result


class NSNet2Stream:
    def __init__(self, model, hop=512):
        self.model = model
        self.hop = hop
        self.stft = STFTStream(hop)
        self.h1 = np.zeros((1, 1, 600), np.float32)
        self.h2 = self.h1.copy()
        self.last_mask = None
        self.times = []

    def process(self, audio):
        if audio.shape != (self.hop,) or audio.dtype != np.float32:
            raise ValueError("Exactly one float32 hop is required")
        begin = time.perf_counter()
        spectrum = self.stft.spectrum(audio)
        features = np.log10(np.maximum(np.abs(spectrum)**2, 1e-12)).astype(np.float32).reshape(1, 1, 513)
        mask, self.h1, self.h2 = self.model.run(None, {"input": features, "h1": self.h1, "h2": self.h2})
        self.last_mask = np.clip(mask[0, 0], 0, 1)
        output = self.stft.synthesize(spectrum*self.last_mask)
        self.times.append((time.perf_counter()-begin)*1000)
        if not np.isfinite(output).all():
            raise RuntimeError("Nonfinite enhanced audio")
        return output


class NSNet2Adapter:
    """Prototype arbitrary-block adapter: native448 + priming512 = 960 samples."""
    delay_samples = 960

    def __init__(self, model, gain=1., wet=1.):
        self.stream = NSNet2Stream(model, 512)
        self.gain, self.wet = gain, wet
        self.pending = np.empty(0, np.float32)
        self.ready = np.zeros(512, np.float32)
        self.dry = np.zeros(self.delay_samples, np.float32)

    def process(self, audio):
        pending = np.concatenate((self.pending, audio))
        completed = []
        offset = 0
        while offset+512 <= len(pending):
            completed.append(self.stream.process(np.asarray(pending[offset:offset+512]*self.gain, np.float32))/self.gain)
            offset += 512
        self.pending = pending[offset:].copy()
        self.ready = np.concatenate((self.ready, *completed))
        if len(self.ready) < len(audio):
            raise RuntimeError("Prototype adapter underflow")
        wet = self.ready[:len(audio)]
        self.ready = self.ready[len(audio):].copy()
        dry_buffer = np.concatenate((self.dry, audio))
        dry = dry_buffer[:len(audio)]
        self.dry = dry_buffer[len(audio):].copy()
        return np.asarray(wet*self.wet+dry*(1-self.wet), np.float32)


def read_public_speech():
    path = ROOT / "research" / "LLVC-main" / "test_wavs" / "174-50561-0000.wav"
    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise ValueError("The public reference is expected to be mono PCM16")
        rate = handle.getframerate()
        source = np.frombuffer(handle.readframes(handle.getnframes()), np.int16).astype(np.float32)/32768
    return resample_poly(source, RATE, rate).astype(np.float32), str(path)


def convert_reference(source):
    sys.path.insert(0, str(ROOT / "src"))
    from beatrice_vst import BeatriceVSTEngine
    plugin = ROOT / "research/beatrice_rc3/beatrice_2.0.0-rc.3/beatrice_2.0.0-rc.3.vst3/Contents/x86_64-win/beatrice_2.0.0-rc.3.vst3"
    model = ROOT / "research/beatrice_official_model_1/beatrice_2.0.0-rc.0_official_model_1/beatrice_2.0.0-rc.0_official_model_1.toml"
    engine = BeatriceVSTEngine(plugin, model, voice_id=1, pitch_shift=7, formant_shift=0,
                               chunk_size=624, vq_neighbors=0, tail_protection=True)
    padded = np.pad(source, (0, (-len(source)) % 624))
    try:
        return np.concatenate([engine.process(padded[start:start+624])
                               for start in range(0, len(padded), 624)])[:len(source)]
    finally:
        engine.close()


def db_ratio(numerator, denominator):
    return float(10*np.log10(max(float(numerator), 1e-30)/max(float(denominator), 1e-30)))


def rms(audio):
    return float(np.sqrt(np.mean(np.asarray(audio, np.float64)**2)))


def si_sdr(reference, result):
    x = np.asarray(reference, np.float64)
    y = np.asarray(result, np.float64)
    x, y = x-np.mean(x), y-np.mean(y)
    target = x*(np.dot(x, y)/max(np.dot(x, x), 1e-24))
    return db_ratio(np.dot(target, target), np.dot(y-target, y-target))


def lag_samples(reference, result):
    values = correlate(result, reference, mode="full", method="fft")
    lags = correlation_lags(len(result), len(reference), mode="full")
    keep = (lags >= 0) & (lags <= 1920)
    return int(lags[keep][np.argmax(values[keep])])


def matched_run(model, audio, gain, wet):
    instance = NSNet2Adapter(model, gain, wet)
    result, times = [], []
    for start in range(0, len(audio), 624):
        block = audio[start:start+624]
        begin = time.perf_counter()
        converted = instance.process(block)
        times.append((time.perf_counter()-begin)*1000)
        assert converted.shape == block.shape and np.isfinite(converted).all()
        assert len(instance.pending) < 512 and len(instance.ready) <= 512
        result.append(converted)
    return np.concatenate(result), dict(mean_ms_per_624=float(np.mean(times[10:])),
                                        p95_ms_per_624=float(np.percentile(times[10:], 95)),
                                        max_ms_per_624=float(np.max(times[10:])))


def matched_benchmark(model):
    rate, original = wavfile.read(ROOT/"artifacts/clarity-before.wav")
    if rate != RATE or original.dtype != np.float32 or original.ndim != 1:
        raise ValueError("Expected the public Beatrice voice1/pitch7/VQ2 float32 reference")
    report = dict(reference="artifacts/clarity-before.wav", configuration="voice1,pitch7,VQ2,tail_protection=False",
                  reference_sha256=hashlib.sha256((ROOT/"artifacts/clarity-before.wav").read_bytes()).hexdigest(),
                  design_delay_samples=960, native_delay_samples=448, adapter_priming_samples=512,
                  scope="Same reference, synthetic speech-only bandpass hiss, masks and metrics as benchmark_deepfilter.py; no user audio.", levels={})
    low = np.asarray(original*(.034/np.max(np.abs(original))), np.float32)
    for label, clean in (("public_original_level", original), ("converted_peak_0.034", low)):
        local = np.sqrt(np.convolve(clean.astype(np.float64)**2, np.ones(960)/960, mode="same"))
        reference = clean[:-960]
        active = local[:-960] > max(float(np.max(local))*.1, 1e-8)
        quiet = (local[:-960] > float(np.max(local))*.015) & ~active
        hiss = sosfilt(butter(3, [3000, 12000], btype="bandpass", fs=RATE, output="sos"),
                       np.random.default_rng(1701).standard_normal(len(clean)))
        hiss = hiss/rms(hiss)*rms(reference[active])*10**(-18/20)
        hiss = np.asarray(hiss*np.minimum(local/max(np.max(local)*.1, 1e-12), 1.), np.float32)
        noisy = np.asarray(clean+hiss, np.float32)
        item = dict(peak=float(np.max(np.abs(clean))),
                    input_si_sdr_db=si_sdr(reference[active], noisy[:-960][active]), variants={})
        for gain in (1., 4., 16.):
            for mode, wet in (("balanced", .9), ("strong", 1.)):
                filtered, clean_time = matched_run(model, clean, gain, wet)
                noisy_filtered, noisy_time = matched_run(model, noisy, gain, wet)
                y, yn = filtered[960:], noisy_filtered[960:]
                item["variants"][f"{mode}_gain{gain:g}"] = dict(
                    speech_rms_retention_db=db_ratio(np.mean(y[active]**2), np.mean(reference[active]**2)),
                    quiet_speech_rms_retention_db=db_ratio(np.mean(y[quiet]**2), np.mean(reference[quiet]**2)),
                    clean_si_sdr_db=si_sdr(reference[active], y[active]),
                    noisy_output_si_sdr_db=si_sdr(reference[active], yn[active]),
                    incremental_hiss_attenuation_db=db_ratio(np.mean((yn-y)[active]**2), np.mean(hiss[:-960][active]**2)),
                    measured_correlation_lag_samples=lag_samples(clean, filtered),
                    output_peak=float(np.max(np.abs(filtered))),
                    clean_runtime=clean_time, noisy_runtime=noisy_time)
                if label == "public_original_level" and gain == 1:
                    wavfile.write(DATA/f"matched-{mode}-clean.wav", RATE, filtered)
                    wavfile.write(DATA/f"matched-{mode}-hiss.wav", RATE, noisy_filtered)
        report["levels"][label] = item
    return report


def save_wave(path, audio):
    # Public reference/synthetic noise only, never microphone audio.
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes(np.clip(audio*32768, -32768, 32767).astype("<i2").tobytes())


def evaluate(model, clean, hop, snr_db, prefix):
    smooth = np.sqrt(np.convolve(clean.astype(np.float64)**2, np.ones(960)/960, mode="same"))
    active = smooth > max(1e-7, float(smooth.max())*.1)
    rng = np.random.default_rng(4701)
    noise = sosfilt(butter(2, 2500, fs=RATE, btype="highpass", output="sos"), rng.normal(size=len(clean)))
    noise *= np.sqrt(np.mean(clean[active]**2))/np.sqrt(np.mean(noise[active]**2))/10**(snr_db/20)
    noise = noise.astype(np.float32)
    mixture = (clean+noise).astype(np.float32)
    pad = (-(len(clean)+WINDOW*3)) % hop + WINDOW*3
    padded = [np.pad(value, (0, pad)) for value in (mixture, clean, noise)]
    enhancer = NSNet2Stream(model, hop)
    clean_stft, noise_stft, unity = STFTStream(hop), STFTStream(hop), STFTStream(hop)
    enhanced, speech_part, noise_part, reconstructed = [], [], [], []
    for start in range(0, len(padded[0]), hop):
        mixed_hop, clean_hop, noise_hop = (value[start:start+hop] for value in padded)
        enhanced.append(enhancer.process(mixed_hop))
        mask = enhancer.last_mask
        speech_part.append(clean_stft.synthesize(clean_stft.spectrum(clean_hop)*mask))
        noise_part.append(noise_stft.synthesize(noise_stft.spectrum(noise_hop)*mask))
        reconstructed.append(unity.synthesize(unity.spectrum(mixed_hop)))
    delay = WINDOW-hop
    aligned = [np.concatenate(values)[delay:delay+len(clean)]
               for values in (enhanced, speech_part, noise_part, reconstructed)]
    enhanced, speech_part, noise_part, reconstructed = aligned
    unity_error = float(np.max(np.abs(reconstructed[WINDOW:]-mixture[WINDOW:])))
    decomposition_error = float(np.max(np.abs(enhanced-speech_part-noise_part)))
    if unity_error > 1e-6 or decomposition_error > 1e-6:
        raise RuntimeError(f"STFT reconstruction failed: {unity_error}, {decomposition_error}")
    # Separate known additive components using the *same* neural masks. This
    # measures suppression/voice attenuation without pretending all changes are noise.
    speech_gain = db_ratio(np.mean(speech_part[active]**2), np.mean(clean[active]**2))
    reduction = db_ratio(np.mean(noise[active]**2), np.mean(noise_part[active]**2))
    timings = np.asarray(enhancer.times[10:])
    save_wave(DATA/f"{prefix}-input.wav", mixture)
    save_wave(DATA/f"{prefix}-enhanced.wav", enhanced)
    return dict(hop_samples=hop, hop_ms=hop/RATE*1000, window_samples=WINDOW, fft_size=FFT,
                input_snr_db=snr_db, speech_active_fraction=float(np.mean(active)),
                noise_reduction_during_speech_db=reduction, speech_gain_db=speech_gain,
                snr_improvement_db=reduction+speech_gain,
                mean_cpu_ms=float(timings.mean()), p95_cpu_ms=float(np.percentile(timings, 95)),
                max_cpu_ms=float(timings.max()), measured_frames=len(timings),
                unity_reconstruction_max_error=unity_error, component_decomposition_max_error=decomposition_error,
                output_peak=float(np.max(np.abs(enhanced))), finite=bool(np.isfinite(enhanced).all()),
                notes="Known synthetic high-passed noise; same-mask component decomposition, not a subjective naturalness score. Streaming DSP frame delay excludes frame collection and all device latency.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hop", type=int, choices=(480, 512), default=512)
    parser.add_argument("--snr", type=float, default=10.)
    parser.add_argument("--beatrice", action="store_true")
    parser.add_argument("--matched", action="store_true")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    original_path = DATA/MODEL_NAME
    digest = hashlib.sha256(original_path.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError("Official model hash mismatch")
    stateful_path = DATA/"nsnet2-48k-explicit-gru-states.onnx"
    expose_gru_states(original_path, stateful_path)
    original, stateful = session(original_path), session(stateful_path)
    parity = check_state_parity(original, stateful)
    clean, reference = read_public_speech()
    if args.beatrice:
        clean = convert_reference(clean)
    prefix = f"{'beatrice' if args.beatrice else 'public'}-hop{args.hop}-snr{args.snr:g}"
    result = dict(model_url=RAW_MODEL, source_commit=COMMIT, model_sha256=digest,
                  source_bytes=original_path.stat().st_size,
                  stateful_model_sha256=hashlib.sha256(stateful_path.read_bytes()).hexdigest(),
                  model_license="CC-BY-4.0: repository non-code content under official legal notices",
                  code_license="MIT: LICENSE-CODE", attribution="Microsoft Corporation; DNS-Challenge NSNet2 baseline; Sebastian Braun and Ivan Tashev",
                  modifications="GRU initial/final state graph interfaces exposed; weights unchanged; custom streaming STFT adapter",
                  reference_source=reference, beatrice_conversion=args.beatrice,
                  ort_version=ort.__version__, providers=stateful.get_providers(),
                  state_parity=parity, results=evaluate(stateful, clean, args.hop, args.snr, prefix),
                  official_inference_notes="Pinned official 48k script uses window960/nfft1024/hop512; hop480 is a separate 50-percent overlap experiment.")
    if args.matched:
        result["matched"] = matched_benchmark(stateful)
    (DATA/f"{prefix}-report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

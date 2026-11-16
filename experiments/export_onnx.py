"""CPU TorchScript experiment, preserving explicit LLVC streaming caches.

No app code or weights are modified. Run from the repository Python environment.
The name is retained for a potential later ONNX comparison; no ONNX package is
required for the TorchScript measurements performed here.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import warnings
import wave

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from llvc.model import Net


class StreamingStep(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, audio, enc, dec, out, pre):
        return self.model(audio, enc, dec, out, pre, pad=False)


def states(model):
    return (*model.init_buffers(1, torch.device('cpu')),
            model.convnet_pre.init_ctx_buf(1, torch.device('cpu')))


def windows(factor, count):
    sample = ROOT / 'research/LLVC-main/test_wavs/174-50561-0000.wav'
    with wave.open(str(sample), 'rb') as stream:
        assert stream.getframerate() == 16000 and stream.getnchannels() == 1
        audio = np.frombuffer(stream.readframes(stream.getnframes()), np.int16).astype(np.float32) / 32768
    audio = np.tile(audio, int(np.ceil(count * factor * 208 / len(audio))))
    history = np.zeros(32, np.float32)
    for offset in range(0, count * factor * 208, factor * 208):
        chunk = audio[offset:offset+factor*208]
        yield torch.from_numpy(np.concatenate((history, chunk))).reshape(1, 1, -1)
        history = chunk[-32:].copy()


def sequence(function, model, inputs, measure=True):
    cache = states(model)
    durations = []
    result = []
    with torch.inference_mode():
        for audio in inputs:
            begin = time.perf_counter()
            output, *cache = function(audio, *cache)
            durations.append((time.perf_counter() - begin) * 1000)
            # Copy output so subsequent aliasing/cache updates cannot affect comparison.
            result.append(output.numpy().copy())
    return np.concatenate(result, axis=-1), durations


def stats(durations):
    # The first 10 calls warm kernels; report all later calls.
    values = np.asarray(durations[10:])
    return dict(mean_ms=float(values.mean()), median_ms=float(np.median(values)),
                p95_ms=float(np.percentile(values, 95)), maximum_ms=float(values.max()))


def run(factor, count, variants=('traced', 'frozen', 'optimized')):
    config = json.loads((ROOT / 'models/config.json').read_text(encoding='utf-8'))
    model = Net(**config['model_params']).eval()
    model.load_state_dict(torch.load(ROOT / 'models/G_500000.pth', weights_only=True, map_location='cpu')['model'])
    wrapper = StreamingStep(model).eval()
    inputs = list(windows(factor, count))
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.simplefilter('ignore', torch.jit.TracerWarning)
        traced = torch.jit.trace(wrapper, (inputs[0], *states(model)), check_trace=False)
        candidates = {'traced': traced}
        if 'frozen' in variants or 'optimized' in variants:
            candidates['frozen'] = torch.jit.freeze(traced.eval())
        if 'optimized' in variants:
            candidates['optimized'] = torch.jit.optimize_for_inference(candidates['frozen'])
    expected, base_times = sequence(wrapper, model, inputs)
    results = dict(factor=factor, chunk_ms=13*factor, chunks=count, eager=stats(base_times))
    for name in variants:
        variant = candidates[name]
        actual, timings = sequence(variant, model, inputs)
        diff = np.abs(expected - actual)
        results[name] = dict(**stats(timings), max_abs_error=float(diff.max()),
                             rms_error=float(np.sqrt(np.mean(diff**2))),
                             parity=bool(np.allclose(expected, actual, atol=1e-5, rtol=1e-4)))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--factor', type=int, default=2)
    parser.add_argument('--chunks', type=int, default=110)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--disable-mkldnn', action='store_true')
    parser.add_argument('--only', type=str, default='traced,frozen,optimized')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.backends.mkldnn.enabled = not args.disable_mkldnn
    result = run(args.factor, args.chunks, tuple(args.only.split(',')))
    print(json.dumps(dict(torch=str(torch.__version__), mkldnn=torch.backends.mkldnn.enabled, threads=args.threads, **result), indent=2), flush=True)

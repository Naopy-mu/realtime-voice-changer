"""Fit paired Beatrice input-feature correction on one university CUDA GPU.

Only aligned fit/validation features are accepted; raw audio and final held-out
features are not part of the transfer schema. The CLI never falls back to CPU.
The same internal routine can run on CPU solely for synthetic parity tests.
No audio devices, remote connections, or active app settings are accessed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
import zipfile

PENALTIES = (.01, .1, 1., 10., 100.)
STRENGTHS = (.1, .25, .5, 1.)
DISCLAIMER = ('Feature error is not a naturalness, intelligibility, speaker similarity, '
              'or audible-noise measurement. Final held-out listening is required.')


class FitError(ValueError):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def no_links(path):
    for item in (path, *path.parents):
        if item.is_symlink() or (item.exists() and getattr(item.lstat(), 'st_file_attributes', 0) & 0x400):
            raise FitError('Symlink/reparse paths are refused')


def load_dataset(path):
    """Load only the agreed numeric four-field schema, never object pickles."""
    import numpy as np
    path = Path(path)
    no_links(path)
    if not path.is_file() or not 0 < path.stat().st_size <= 1536 * 1024 * 1024:
        raise FitError('Unexpected feature dataset file size')
    with zipfile.ZipFile(path) as package:
        if sum(row.file_size for row in package.infolist()) > 1536 * 1024 * 1024:
            raise FitError('Uncompressed feature dataset exceeds the size limit')
    with np.load(path, allow_pickle=False) as package:
        if len(package.files) != 4 or set(package.files) != {'x', 'y', 'lengths', 'fit_count'}:
            raise FitError('Dataset must contain exactly x, y, lengths and fit_count; no held-out fields')
        x, y, lengths, count = (package[key] for key in ('x', 'y', 'lengths', 'fit_count'))
    if (x.dtype != np.dtype('<f8') or y.dtype != np.dtype('<f8')
            or x.ndim != 2 or x.shape != y.shape or x.shape[1] != 128
            or not x.flags.c_contiguous or not y.flags.c_contiguous):
        raise FitError('x/y must be contiguous float64 arrays with shape [frames,128]')
    if (lengths.dtype != np.dtype('<i8') or lengths.ndim != 1
            or count.dtype != np.dtype('<i8') or count.shape != ()):
        raise FitError('lengths must be int64 vector and fit_count an int64 scalar')
    fit_count = int(count)
    if (not 15 <= len(lengths) <= 424 or not 12 <= fit_count <= len(lengths) - 3
            or np.any(lengths < 2) or np.any(lengths > 1500)
            or int(lengths.sum()) != len(x)):
        raise FitError('Invalid clip lengths or fit/validation counts')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise FitError('Non-finite feature values are refused')
    return x, y, lengths, fit_count


class PhaseTimers:
    def __init__(self, torch, device):
        self.torch, self.device, self.values = torch, device, {}

    @contextmanager
    def measure(self, name):
        cuda = self.device.type == 'cuda'
        if cuda:
            self.torch.cuda.synchronize(self.device)
            begin, end = (self.torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
        started = time.perf_counter()
        yield
        if cuda:
            end.record()
            end.synchronize()
        self.values[name] = dict(wall_seconds=time.perf_counter() - started,
            cuda_event_elapsed_ms=float(begin.elapsed_time(end)) if cuda else None)


def fit_select(x, y, lengths, fit_count, device='cpu'):
    """Torch float64 implementation of source_head.choose_correction.

    CPU is available here for synthetic parity checks, never selected by main.
    All feature matrices, Gram/cross products, linear solves, SVD guard values,
    and normalized feature losses stay on the requested device.
    """
    import numpy as np
    import torch
    device = torch.device(device)
    if device.type not in ('cpu', 'cuda'):
        raise FitError('Unsupported math device')
    timers = PhaseTimers(torch, device)
    channels = 128
    with torch.inference_mode():
        with timers.measure('host_to_device'):
            tx = torch.as_tensor(x, dtype=torch.float64, device=device)
            ty = torch.as_tensor(y, dtype=torch.float64, device=device)
            splits, offset = [], 0
            for length in lengths:
                length = int(length)
                splits.append((tx[offset:offset + length], ty[offset:offset + length]))
                offset += length
            if offset != len(tx) or not 0 < fit_count < len(splits):
                raise FitError('Invalid fit/validation split')
            fit_pairs, validation_pairs = splits[:fit_count], splits[fit_count:]
            identity = torch.eye(channels, dtype=torch.float64, device=device)
            zero = torch.zeros(channels, dtype=torch.float64, device=device)

        def normalize(values):
            return values / torch.linalg.vector_norm(values, dim=1, keepdim=True).clamp_min(1e-8)

        def losses(matrix, bias):
            return torch.stack([
                ((normalize(own @ matrix.T + bias) - normalize(target)).square().sum(dim=1)).mean()
                for own, target in validation_pairs])

        with timers.measure('gram_and_cross_products'):
            # Equal contribution per clip, irrespective of recording duration.
            scale = torch.sqrt(torch.stack([own.square().mean() for own, _ in fit_pairs]).sum() / len(fit_pairs))
            if not bool(torch.isfinite(scale)) or float(scale) < 1e-8:
                raise FitError('Degenerate training features')
            gram = torch.zeros((channels + 1, channels + 1), dtype=torch.float64, device=device)
            cross = torch.zeros((channels + 1, channels), dtype=torch.float64, device=device)
            for own, target in fit_pairs:
                design = torch.cat((own / scale, torch.ones((len(own), 1), dtype=torch.float64, device=device)), dim=1)
                weight = 1 / (len(own) * len(fit_pairs))
                gram += (design.T @ design) * weight
                cross += (design.T @ (target / scale)) * weight
            prior = torch.cat((identity, zero[None, :]), dim=0)
            regularizer = torch.eye(channels + 1, dtype=torch.float64, device=device)
            baseline_losses = losses(identity, zero)
            baseline_mean = float(baseline_losses.mean())
            if not math.isfinite(baseline_mean):
                raise FitError('Non-finite baseline feature error')

        best_mean, selected, trials = baseline_mean, None, []
        with timers.measure('five_solves_and_twenty_candidate_checks'):
            for penalty in PENALTIES:
                coefficients = torch.linalg.solve(gram + penalty * regularizer, cross + penalty * prior)
                if not bool(torch.isfinite(coefficients).all()):
                    raise FitError('Non-finite ridge solution')
                full_matrix, full_bias = coefficients[:-1].T, coefficients[-1] * scale
                for strength in STRENGTHS:
                    matrix = identity + strength * (full_matrix - identity)
                    bias = strength * full_bias
                    relative_update = float(torch.linalg.vector_norm(matrix - identity) / math.sqrt(channels))
                    singular = torch.linalg.svdvals(matrix)
                    if relative_update > .25 or float(singular.min()) < .65 or float(singular.max()) > 1.35:
                        trials.append(dict(regularization=penalty, strength=strength, rejected='excessive_head_change'))
                        continue
                    candidate_losses = losses(matrix, bias)
                    mean_error = float(candidate_losses.mean())
                    guard = bool(torch.all(candidate_losses <= baseline_losses * 1.1 + 1e-8))
                    trials.append(dict(regularization=penalty, strength=strength,
                        mean_validation_feature_error=mean_error, relative_matrix_update=relative_update,
                        validation_clip_guard_passed=guard))
                    if guard and mean_error < best_mean and mean_error <= baseline_mean * .99:
                        best_mean = mean_error
                        selected = dict(matrix=matrix.clone(), bias=bias.clone(), regularization=penalty,
                                        strength=strength, validation_losses=candidate_losses.clone())
        math_proof = dict(requested_device=str(device), feature_device=str(tx.device),
            gram_device=str(gram.device), cross_device=str(cross.device),
            solve_device=str(coefficients.device), validation_loss_device=str(baseline_losses.device),
            dtype=str(tx.dtype), method='closed-form per-clip-balanced ridge regression toward identity',
            linear_solves=len(PENALTIES), candidate_configurations=len(PENALTIES) * len(STRENGTHS),
            stochastic_optimizer_steps=0, learned_affine_coefficients=channels * channels + channels,
            matrix_shape=[channels, channels], bias_shape=[channels])
        if device.type == 'cuda' and not all(value.is_cuda for value in (tx, ty, gram, cross, coefficients, baseline_losses)):
            raise FitError('CUDA computation was not preserved throughout the fit')
        with timers.measure('result_copy_to_cpu'):
            baseline_clip_values = baseline_losses.cpu().tolist()
            if selected is not None:
                selected['matrix'] = selected['matrix'].cpu().numpy().astype(np.float64, copy=True)
                selected['bias'] = selected['bias'].cpu().numpy().astype(np.float64, copy=True)
                selected['validation_losses'] = selected['validation_losses'].cpu().tolist()
    selection = dict(baseline_validation_feature_error=baseline_mean,
        baseline_validation_clip_errors=baseline_clip_values, trials=trials,
        selected_validation_feature_error=best_mean, selection_uses_final_heldout=False,
        disclaimer=DISCLAIMER)
    return selected, selection, math_proof, timers.values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected-dataset-sha256', help='Optional exact hash verified before loading')
    args = parser.parse_args(argv)
    started, owns_output = time.perf_counter(), False
    report = dict(schema_version=1, experiment='paired-source-phone-head-gpu-fit-v1', status='checking',
        started_utc=datetime.now(timezone.utc).isoformat(), naturalness_verified=False, disclaimer=DISCLAIMER,
        timing_note='CUDA events measure synchronized stream intervals, including launch gaps; not kernel profiling or audio latency')
    code = 2
    try:
        no_links(args.dataset)
        no_links(args.output)
        if args.output.exists():
            raise FitError('Output exists; choose a NEW directory')
        dataset_sha = sha256(args.dataset)
        if args.expected_dataset_sha256 and dataset_sha != args.expected_dataset_sha256.lower():
            raise FitError('Dataset SHA256 differs from the expected transferred file')
        x, y, lengths, fit_count = load_dataset(args.dataset)
        report['dataset'] = dict(sha256=dataset_sha, bytes=args.dataset.stat().st_size,
            shape=list(x.shape), clip_count=len(lengths), fit_clip_count=fit_count,
            validation_clip_count=len(lengths) - fit_count, fit_frames=int(lengths[:fit_count].sum()),
            validation_frames=int(lengths[fit_count:].sum()),
            split_layout='first fit_count clips are fit, remaining clips are validation',
            transfer_contract='no raw audio or final-heldout rows; source identities checked by the local packer')
        import numpy as np
        import torch
        torch.set_num_threads(4)
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise FitError('Exactly one visible CUDA GPU is required; CPU fallback is prohibited')
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device('cuda:0')
        properties = torch.cuda.get_device_properties(device)
        report['environment'] = dict(torch_version=torch.__version__, numpy_version=np.__version__,
            cuda_runtime=torch.version.cuda, device_type='cuda', visible_gpu_count=1,
            gpu_name=properties.name, compute_capability=[properties.major, properties.minor],
            logical_device=0, total_gpu_memory_bytes=properties.total_memory,
            cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), tf32_enabled=False,
            script_sha256=sha256(Path(__file__)))
        args.output.mkdir(parents=True, mode=0o700)
        if os.name == 'posix':
            args.output.chmod(0o700)
        owns_output = True
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        selected, selection, computation, timings = fit_select(x, y, lengths, fit_count, device)
        torch.cuda.synchronize(device)
        report.update(selection=selection, computation=computation, timings=timings,
                      peak_gpu_allocated_bytes=int(torch.cuda.max_memory_allocated(device)))
        if selected is None:
            report['status'] = 'baseline_retained_no_candidate_passed_validation'
            code = 3
        else:
            correction = args.output / 'learned-correction.npz'
            with correction.open('xb') as handle:
                np.savez(handle, matrix=selected['matrix'], bias=selected['bias'])
            report.update(status='experimental_correction_selected',
                selected={key: value for key, value in selected.items() if key not in ('matrix', 'bias')},
                correction=dict(filename=correction.name, sha256=sha256(correction),
                    matrix_shape=[128, 128], bias_shape=[128], coefficients=16512, dtype='float64'))
            code = 0
    except Exception as exc:
        # Numerical messages never include feature tensors or utterance content.
        report.update(status='failed', error=type(exc).__name__ + ': ' + str(exc))
    report['elapsed_wall_seconds'] = time.perf_counter() - started
    report['finished_utc'] = datetime.now(timezone.utc).isoformat()
    report['exit_code'] = code
    if owns_output:
        with (args.output / 'report.json').open('x', encoding='utf-8') as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return code


if __name__ == '__main__':
    raise SystemExit(main())

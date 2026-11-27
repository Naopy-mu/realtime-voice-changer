"""Verify a university CUDA fit locally and export the Beatrice phone head."""

import argparse
import json
import math
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np

# Allow invoking the script with Python's isolated mode (-I).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import source_head as head
from prepare_gpu_fit import aligned_pairs, build_dataset


REMOTE_EXPERIMENT = 'paired-source-phone-head-gpu-fit-v1'
SELECTED = 'experimental_correction_selected'
RETAINED = 'baseline_retained_no_candidate_passed_validation'
EXPORTED = 'experimental_head_exported_listening_required'
CHANNELS = 128


def require(condition, message):
    if not condition:
        raise head.AdaptationError(message)


def read_arrays(path, layout):
    """Enforce the NPZ member set, layout, and a bound before loading arrays."""
    head.no_links(path)
    expected_names = {name + '.npy' for name in layout}
    with ZipFile(path) as archive:
        members = archive.infolist()
        require(len(members) == len(expected_names)
                and {item.filename for item in members} == expected_names,
                'Unexpected NPZ files')
        for item in members:
            shape, dtype = layout[item.filename.removesuffix('.npy')]
            data_bytes = math.prod(shape) * np.dtype(dtype).itemsize
            require(data_bytes < item.file_size <= data_bytes + 512, 'Unexpected NPZ array size')
            with archive.open(item) as handle:
                require(np.lib.format.read_magic(handle) == (1, 0), 'Unexpected NPY format version')
                stored_shape, _, stored_dtype = np.lib.format.read_array_header_1_0(handle, max_header_size=512)
                require(stored_shape == shape and stored_dtype == np.dtype(dtype)
                        and item.file_size == handle.tell() + data_bytes, 'Unexpected NPZ array layout')
    with np.load(path, allow_pickle=False, max_header_size=512) as archive:
        arrays = {name: archive[name] for name in layout}
    for name, array in arrays.items():
        shape, dtype = layout[name]
        require(array.shape == shape and array.dtype == np.dtype(dtype)
                and np.isfinite(array).all(), 'Unexpected NPZ array layout or nonfinite values')
    return arrays


def validation_pairs(arrays):
    ends = np.cumsum(arrays['lengths'])
    first = int(arrays['fit_count'])
    return [(arrays['x'][ends[index - 1]:ends[index]], arrays['y'][ends[index - 1]:ends[index]])
            for index in range(first, len(ends))]


def verify_remote(report, dataset, arrays):
    require(report['schema_version'] == 1 and report['experiment'] == REMOTE_EXPERIMENT
            and report['status'] in (SELECTED, RETAINED), 'Unexpected remote run report')
    metadata = report['dataset']
    lengths = arrays['lengths']
    first = int(arrays['fit_count'])
    require(metadata['sha256'] == head.sha256(dataset) and metadata['bytes'] == dataset.stat().st_size
            and metadata['shape'] == list(arrays['x'].shape) and metadata['clip_count'] == len(lengths)
            and metadata['fit_clip_count'] == first and metadata['validation_clip_count'] == len(lengths) - first
            and metadata['fit_frames'] == int(lengths[:first].sum())
            and metadata['validation_frames'] == int(lengths[first:].sum()),
            'Remote report did not use the exact approved fit and validation data')
    environment = report['environment']
    computation = report['computation']
    script = Path(__file__).with_name('gpu_fit_remote.py')
    require(environment['device_type'] == 'cuda' and environment['visible_gpu_count'] == 1
            and environment['logical_device'] == 0 and bool(environment['gpu_name'])
            and bool(environment['cuda_runtime']) and computation['dtype'] == 'torch.float64'
            and environment['script_sha256'] == head.sha256(script)
            and report['peak_gpu_allocated_bytes'] > 0
            and computation['linear_solves'] == 5 and computation['candidate_configurations'] == 20
            and all(computation[name] == 'cuda:0' for name in ('requested_device', 'feature_device',
                    'gram_device', 'cross_device', 'solve_device', 'validation_loss_device')),
            'Expected one CUDA device and a full CUDA fitting run')
    fitting_time = report['timings']['five_solves_and_twenty_candidate_checks']['cuda_event_elapsed_ms']
    require(math.isfinite(fitting_time) and fitting_time > 0, 'Missing CUDA event timing for the fit')
    selection = report['selection']
    require(selection['selection_uses_final_heldout'] is False and len(selection['trials']) == 20,
            'Unexpected candidate selection or use of held-out data')


def assert_close(reported, measured, label):
    observed = np.asarray(reported, dtype=np.float64)
    expected = np.asarray(measured, dtype=np.float64)
    require(observed.shape == expected.shape and np.isfinite(observed).all()
            and np.allclose(observed, expected, atol=1e-9, rtol=1e-8),
            'Remote and local validation differ: ' + label)


def verify_correction(remote, correction, pairs):
    identity, zero = np.eye(CHANNELS), np.zeros(CHANNELS)
    baseline_losses = head.pair_loss(pairs, identity, zero)
    baseline_loss = float(np.mean(baseline_losses))
    selection = remote['selection']
    assert_close(selection['baseline_validation_clip_errors'], baseline_losses, 'baseline per clip')
    assert_close(selection['baseline_validation_feature_error'], baseline_loss, 'baseline mean')
    remote_baseline = selection['baseline_validation_feature_error']
    accepted_trials = [trial for trial in selection['trials']
                       if trial.get('validation_clip_guard_passed') is True
                       and trial['mean_validation_feature_error'] <= remote_baseline * .99]
    if remote['status'] == RETAINED:
        require(not accepted_trials and not remote.get('selected') and not remote.get('correction')
                and not correction.exists(), 'Baseline decision conflicts with the remote fit artifacts')
        assert_close(selection['selected_validation_feature_error'], baseline_loss, 'retained baseline')
        return None

    head.no_links(correction)
    metadata = remote['correction']
    expected_matrix, expected_bias = (CHANNELS, CHANNELS), (CHANNELS,)
    require(metadata['sha256'] == head.sha256(correction)
            and metadata['matrix_shape'] == list(expected_matrix) and metadata['bias_shape'] == list(expected_bias)
            and metadata['coefficients'] == CHANNELS * (CHANNELS + 1), 'Remote correction hash or layout differs')
    correction_arrays = read_arrays(correction, {'matrix': (expected_matrix, '<f8'), 'bias': (expected_bias, '<f8')})
    matrix, bias = correction_arrays['matrix'], correction_arrays['bias']
    matrix_update = float(np.linalg.norm(matrix - identity) / math.sqrt(CHANNELS))
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    losses = head.pair_loss(pairs, matrix, bias)
    mean_loss = float(np.mean(losses))
    require(matrix_update <= .25 and singular_values.min() >= .65 and singular_values.max() <= 1.35
            and mean_loss <= baseline_loss * .99 and mean_loss < baseline_loss
            and all(loss <= old * 1.1 + 1e-8 for loss, old in zip(losses, baseline_losses)),
            'The CUDA correction failed the local affine or validation guard')
    selected = remote['selected']
    require(selected['regularization'] in (.01, .1, 1., 10., 100.)
            and selected['strength'] in (.1, .25, .5, 1.) and accepted_trials,
            'Unexpected selected CUDA configuration')
    winning_trial = min(accepted_trials, key=lambda trial: trial['mean_validation_feature_error'])
    require(all(winning_trial[name] == selected[name] for name in ('regularization', 'strength')),
            'Remote correction did not match the best reported validation candidate')
    assert_close(winning_trial['relative_matrix_update'], matrix_update, 'affine matrix update')
    assert_close(winning_trial['mean_validation_feature_error'], mean_loss, 'winning candidate mean')
    assert_close(selection['selected_validation_feature_error'], mean_loss, 'selected candidate mean')
    assert_close(selected['validation_losses'], losses, 'selected candidate per clip')
    return matrix, bias, dict(regularization=selected['regularization'], strength=selected['strength'],
                              validation_losses=losses, mean_validation_feature_error=mean_loss,
                              baseline_validation_feature_error=baseline_loss,
                              relative_matrix_update=matrix_update,
                              min_singular_value=float(singular_values.min()),
                              max_singular_value=float(singular_values.max()))


def export_bundle(args, report, matrix, bias):
    import torch

    checkpoint_path = args.upstream / 'assets/pretrained/122_checkpoint_03000000.pt'
    head.no_links(checkpoint_path)
    head.no_links(args.upstream / 'beatrice_trainer/__main__.py')
    require(head.sha256(checkpoint_path) == head.CHECKPOINT_SHA256, 'Official checkpoint SHA256 differs')
    torch.set_num_threads(4)
    official = head.load_official(args.upstream.resolve())
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    extractor = official.PhoneExtractor()
    result = extractor.load_state_dict(checkpoint['phone_extractor'], strict=False)
    require(not result.missing_keys, 'Official checkpoint has missing PhoneExtractor weights')
    extractor.eval().requires_grad_(False)
    phone_path = args.output / 'phone_extractor.bin'
    baseline_phone = args.output / 'baseline-phone-verification.bin'
    head.export_phone(extractor, matrix, bias, phone_path, torch)
    head.export_phone(extractor, np.eye(CHANNELS), np.zeros(CHANNELS), baseline_phone, torch)
    destination = args.output / 'experimental-paraphernalia'
    report.update(head.create_adapted_bundle(args.base_bundle, phone_path, baseline_phone,
                                            destination, args.base_phone_sha256))
    report.update(phone_extractor_sha256=head.sha256(phone_path),
                  checkpoint_unexpected_keys=list(result.unexpected_keys), export_device='cpu')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source-report', 'cache-dir', 'dataset', 'remote-report', 'remote-correction',
                 'upstream', 'base-bundle', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--base-phone-sha256', required=True)
    parser.add_argument('--source-manifest', type=Path, help='Verify the current recording manifest against the prepared report')
    args = parser.parse_args(argv)
    started = time.monotonic()
    owns_output = False
    report = dict(schema_version=1, experiment='paired-source-phone-head-v1',
                  status='checking', naturalness_verified=False, disclaimer=head.DISCLAIMER)
    try:
        head.no_links(args.output)
        require(not args.output.exists() and not args.output.resolve().is_relative_to(args.base_bundle.resolve()),
                'Choose a new output directory outside the baseline bundle')
        prepared = head.read_json(args.source_report)
        inputs = prepared['inputs']
        require(prepared['schema_version'] == 1 and prepared['experiment'] == 'paired-source-phone-head-v1'
                and prepared['status'] == 'features_prepared_for_gpu_fit' and inputs['ready'] is True
                and inputs['official_source_sha256'] == head.SOURCE_SHA256
                and inputs['checkpoint_sha256'] == head.CHECKPOINT_SHA256
                and inputs['target_manifest_sha256'] == head.TARGET_MANIFEST_SHA256,
                'Unexpected local adaptation feature provenance')
        if args.source_manifest:
            head.no_links(args.source_manifest)
            require(head.sha256(args.source_manifest) == inputs['source_manifest_sha256'],
                    'Recording manifest changed after feature preparation')
        expected = build_dataset(prepared, args.cache_dir)
        approved = read_arrays(args.dataset, {name: (array.shape, array.dtype) for name, array in expected.items()})
        require(all(np.array_equal(approved[name], array) for name, array in expected.items()),
                'Approved dataset differs from the locally aligned fit and validation features')
        remote = head.read_json(args.remote_report)
        verify_remote(remote, args.dataset, approved)
        correction = verify_correction(remote, args.remote_correction, validation_pairs(expected))
        report.update(inputs=inputs, effective_split_ids=prepared['effective_split_ids'],
                      alignments=prepared['alignments'], rejected_clips=prepared['rejected_clips'],
                      selection=remote['selection'], source_report_sha256=head.sha256(args.source_report),
                      remote_report_sha256=head.sha256(args.remote_report), remote_cuda_fit=remote)
        args.output.mkdir(parents=True)
        owns_output = True
        if correction is None:
            report['status'] = RETAINED
            return 3

        matrix, bias, selected = correction
        report.update(selected=selected, learned_affine_coefficients=int(matrix.size + bias.size))
        # Load held-out data only after verifying the candidate using validation.
        heldout = aligned_pairs(prepared, args.cache_dir, 'heldout_ids')
        require(len(heldout) >= 4, 'Not enough untouched aligned clips for the final evaluation')
        report['final_heldout_feature_error'] = dict(
            baseline=head.pair_loss(heldout, np.eye(CHANNELS), np.zeros(CHANNELS)),
            adapted=head.pair_loss(heldout, matrix, bias),
            used_for_fitting_or_selection=False, interpretation=head.DISCLAIMER)
        np.savez(args.output / 'learned-correction.npz', matrix=matrix, bias=bias)
        export_bundle(args, report, matrix, bias)
        report['status'] = EXPORTED
        return 0
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        print(report['error'], file=sys.stderr)
        return 2
    finally:
        report['elapsed_seconds'] = round(time.monotonic() - started, 3)
        if owns_output:
            (args.output / 'adaptation-report.json').write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(json.dumps({key: report[key] for key in ('status', 'elapsed_seconds', 'naturalness_verified')}))


if __name__ == '__main__':
    raise SystemExit(main())

"""Experimental paired source-speaker adaptation for the pinned Beatrice model.

This is a separate MIT-licensed extension, not an official Beatrice recipe.
It learns a regularized affine correction from the owner's phone features to
aligned target features. The correction folds into the existing final 1x1
PhoneExtractor head; it is not an explicit formant filter or a quality score.
No recording, upload, upstream modification, or active app setting is performed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import sys
import time
import wave

SOURCE_SHA256 = 'c191a4fabdb63730b749fc2fbbe27384223fc27862a06a0d9db713bdee688e83'
CHECKPOINT_SHA256 = '46e2d609825ace2158c83672cfc9cc1dcb3c2b7c8d294ee911fcb6840a592bae'
CORPUS_SHA256 = '798130d4acd44d1cf3a37397b0d643390f0174026a883e8b2728b297e68363f6'
TARGET_MANIFEST_SHA256 = '5168724642121f14f6eff6a4f8c9460dd0fd7bb5aa4c5f596f1a58fa31356f24'
BINS = ('phone_extractor.bin', 'pitch_estimator.bin', 'waveform_generator.bin',
        'embedding_setter.bin', 'speaker_embeddings.bin')
PHONE_HEAD_BYTES = (128 * 128 + 128) * 2
DISCLAIMER = ('Experimental input-feature correction; feature error is not a measure '
              'of naturalness, intelligibility, target similarity, or audible noise. '
              'Compare real held-out conversions by listening before adopting.')


class AdaptationError(ValueError):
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
            raise AdaptationError('Symlink/reparse path refused: ' + str(item))


def relative_file(root, value):
    if (not isinstance(value, str) or not value or '\\' in value
            or PurePosixPath(value).is_absolute() or PureWindowsPath(value).drive
            or any(part in ('', '.', '..') or ':' in part for part in value.split('/'))):
        raise AdaptationError('Expected a safe relative file path')
    root = Path(root).resolve()
    path = root.joinpath(*PurePosixPath(value).parts)
    no_links(path)
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise AdaptationError('Missing/unsafe file: ' + value)
    return path


def read_json(path):
    no_links(path)
    if path.stat().st_size > 4 * 1024 * 1024:
        raise AdaptationError('Manifest is unexpectedly large')
    value = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(value, dict):
        raise AdaptationError('Expected a manifest object')
    return value


def wav_info(path, expected_rate):
    with wave.open(str(path), 'rb') as audio:
        values = (audio.getframerate(), audio.getnchannels(), audio.getsampwidth(), audio.getcomptype())
        frames = audio.getnframes()
    if values != (expected_rate, 1, 2, 'NONE') or not .7 <= frames / expected_rate <= 30:
        raise AdaptationError('Expected mono PCM16 WAV, 0.7–30s: ' + str(path))
    return dict(sample_rate=expected_rate, frames=frames, duration_seconds=frames / expected_rate)


def verify_inputs(source_manifest, target_manifest, upstream):
    """Stdlib-only validation; never imports torch, writes files, or starts work."""
    source_manifest, target_manifest, upstream = map(Path, (source_manifest, target_manifest, upstream))
    for path in (source_manifest, target_manifest, upstream):
        no_links(path)
    source, target = read_json(source_manifest), read_json(target_manifest)
    if sha256(target_manifest) != TARGET_MANIFEST_SHA256:
        raise AdaptationError('Selected prepared target manifest SHA256 mismatch')
    if (source.get('schema_version') != 1 or source.get('task') != 'source-speaker-adaptation'
            or source.get('target_corpus_id') != 'kokage-mono-ita-v5'
            or source.get('target_archive_sha256') != CORPUS_SHA256):
        raise AdaptationError('Unexpected recording manifest identity')
    if (not target.get('complete') or target.get('corpus_id') != 'kokage-mono-ita-v5'
            or target.get('source_archive', {}).get('sha256') != CORPUS_SHA256):
        raise AdaptationError('Unexpected selected target corpus')
    clips = target.get('clips', [])
    target_by_id = {clip['id']: clip for clip in clips}
    if len(clips) != 424 or len(target_by_id) != 424:
        raise AdaptationError('Expected the complete 424-clip target manifest')
    entries, ids, hashes = [], set(), set()
    utterances = source.get('utterances')
    if not isinstance(utterances, list) or len(utterances) > 424:
        raise AdaptationError('Invalid recording manifest utterances')
    for row in utterances:
        identifier = row.get('id')
        if not isinstance(identifier, str) or identifier in ids or identifier not in target_by_id:
            raise AdaptationError('Unknown/duplicate recording ID')
        ids.add(identifier)
        if row.get('status') != 'accepted':
            continue
        other = target_by_id[identifier]
        split = row.get('split')
        if split not in ('train', 'heldout') or split != other['split']:
            raise AdaptationError('Recording/target split mismatch: ' + identifier)
        prepared = other['prepared']
        if row.get('target_sha256') != prepared['sha256'] or row.get('target_path') != prepared['path']:
            raise AdaptationError('Recording target pairing mismatch: ' + identifier)
        own = row.get('source', {})
        source_path = relative_file(source_manifest.parent, own.get('path'))
        target_path = relative_file(target_manifest.parent, prepared['path'])
        own_sha, target_sha = sha256(source_path), sha256(target_path)
        if own_sha != own.get('sha256') or target_sha != prepared['sha256']:
            raise AdaptationError('Audio SHA256 mismatch: ' + identifier)
        if own_sha in hashes or own_sha == target_sha:
            raise AdaptationError('Duplicate/source-equals-target audio refused')
        hashes.add(own_sha)
        source_info, target_info = wav_info(source_path, 48000), wav_info(target_path, 24000)
        entries.append(dict(id=identifier, split=split, source_path=str(source_path),
                            target_path=str(target_path), source_sha256=own_sha,
                            target_sha256=target_sha, source_format=source_info,
                            target_format=target_info))
    train = [entry for entry in entries if entry['split'] == 'train']
    heldout = [entry for entry in entries if entry['split'] == 'heldout']
    if len(train) < 20 or len(heldout) < 8:
        raise AdaptationError('Pilot requires at least 20 accepted training clips and 8 held-out clips')
    script = upstream / 'beatrice_trainer/__main__.py'
    checkpoint = upstream / 'assets/pretrained/122_checkpoint_03000000.pt'
    for path, expected in ((script, SOURCE_SHA256), (checkpoint, CHECKPOINT_SHA256)):
        no_links(path)
        if not path.is_file() or sha256(path) != expected:
            raise AdaptationError('Pinned official source/checkpoint SHA256 mismatch')
    fit, validation = split_training(train)
    return dict(entries=entries, fit_ids=[entry['id'] for entry in fit],
                validation_ids=[entry['id'] for entry in validation],
                heldout_ids=[entry['id'] for entry in heldout],
                source_manifest_sha256=sha256(source_manifest),
                target_manifest_sha256=sha256(target_manifest),
                official_source_sha256=SOURCE_SHA256, checkpoint_sha256=CHECKPOINT_SHA256,
                ready=True, disclaimer=DISCLAIMER)


def split_training(entries):
    """Select validation only within the training split, deterministically."""
    train = [entry for entry in entries if entry['split'] == 'train']
    ordered = sorted(train, key=lambda entry: hashlib.sha256(
        ('source-head-validation-v1:' + entry['id']).encode()).hexdigest())
    count = max(3, round(len(ordered) * .2))
    if len(ordered) - count < 12:
        raise AdaptationError('Not enough training-only clips for a validation split')
    return ordered[count:], ordered[:count]


def normalized(features):
    import numpy as np
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or len(values) < 2 or not np.isfinite(values).all():
        raise AdaptationError('Invalid feature array')
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)


def dtw_align(source, target, band=.25, max_cost=.5):
    """50Hz offline cosine DTW, with duration, confidence and warp rejection.

    The path is computed ONCE with the baseline and reused for every candidate.
    This alignment is not speech recognition and cannot prove the text is right.
    """
    import numpy as np
    x, y = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise AdaptationError('Feature dimensions differ')
    n, m = len(x), len(y)
    if min(n, m) < 20 or max(n, m) > 1500 or not .45 <= n / m <= 2.2:
        raise AdaptationError('Alignment duration/ratio is outside the pilot limits')
    distance = np.maximum(0, 1 - normalized(x) @ normalized(y).T)
    cost = np.full((n + 1, m + 1), np.inf)
    previous = np.zeros((n, m), dtype=np.uint8)
    cost[0, 0] = 0
    for i in range(1, n + 1):
        center = i * m / n
        lo, hi = max(1, int(center - band * m)), min(m, math.ceil(center + band * m))
        for j in range(lo, hi + 1):
            candidates = (cost[i - 1, j - 1], cost[i - 1, j] + .03, cost[i, j - 1] + .03)
            direction = min(range(3), key=candidates.__getitem__)
            cost[i, j] = distance[i - 1, j - 1] + candidates[direction]
            previous[i - 1, j - 1] = direction
    if not math.isfinite(cost[n, m]):
        raise AdaptationError('No finite alignment path')
    i, j, pairs = n, m, []
    longest, streak, last = 0, 0, -1
    while i > 0 and j > 0:
        pairs.append((i - 1, j - 1))
        direction = int(previous[i - 1, j - 1])
        streak = streak + 1 if direction == last and direction else (1 if direction else 0)
        longest, last = max(longest, streak), direction
        i -= direction != 2
        j -= direction != 1
    if i or j:
        raise AdaptationError('Incomplete alignment path')
    pairs.reverse()
    pi, pj = np.asarray(pairs, dtype=np.int32).T
    path_cost = distance[pi, pj]
    metrics = dict(source_frames=n, target_frames=m, path_frames=len(pairs),
                   mean_cosine_distance=float(path_cost.mean()),
                   p90_cosine_distance=float(np.quantile(path_cost, .9)),
                   longest_repeat_frames=longest, offline_feature_rate_hz=50)
    if metrics['mean_cosine_distance'] > max_cost or metrics['p90_cosine_distance'] > .85 or longest > 30:
        raise AdaptationError('Unreliable paired alignment: ' + json.dumps(metrics))
    # Average each target's aligned frames onto the source time axis. Never warp
    # audio or use target rhythm in real-time inference.
    aligned = np.zeros_like(x)
    counts = np.zeros(n, dtype=np.float64)
    np.add.at(aligned, pi, y[pj])
    np.add.at(counts, pi, 1)
    aligned /= counts[:, None]
    return x, aligned, metrics


def fit_affine(pairs, regularization):
    """Balanced per-clip ridge regression toward the identity transformation."""
    import numpy as np
    if not pairs or regularization <= 0:
        raise AdaptationError('Positive regularization and training pairs are required')
    channels = pairs[0][0].shape[1]
    scale = math.sqrt(sum(float(np.mean(x * x)) for x, _ in pairs) / len(pairs))
    if not math.isfinite(scale) or scale < 1e-8:
        raise AdaptationError('Degenerate training features')
    gram, cross = np.zeros((channels + 1, channels + 1)), np.zeros((channels + 1, channels))
    for x, y in pairs:
        if x.shape != y.shape or x.shape[1] != channels or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise AdaptationError('Invalid paired training features')
        design = np.column_stack((x / scale, np.ones(len(x))))
        weight = 1 / (len(x) * len(pairs))
        gram += design.T @ design * weight
        cross += design.T @ (y / scale) * weight
    prior = np.vstack((np.eye(channels), np.zeros((1, channels))))
    coefficients = np.linalg.solve(gram + regularization * np.eye(channels + 1),
                                   cross + regularization * prior)
    return coefficients[:-1].T, coefficients[-1] * scale


def pair_loss(pairs, matrix, bias):
    import numpy as np
    return [float(np.mean(np.sum((normalized(x @ matrix.T + bias) - normalized(y)) ** 2, axis=1)))
            for x, y in pairs]


def choose_correction(fit_pairs, validation_pairs):
    """Held-out final recordings must never be passed to this function."""
    import numpy as np
    channels = fit_pairs[0][0].shape[1]
    identity, zero = np.eye(channels), np.zeros(channels)
    baseline = pair_loss(validation_pairs, identity, zero)
    best_loss, best = float(np.mean(baseline)), None
    trials = []
    for penalty in (.01, .1, 1., 10., 100.):
        full_matrix, full_bias = fit_affine(fit_pairs, penalty)
        for strength in (.1, .25, .5, 1.):
            matrix = identity + strength * (full_matrix - identity)
            bias = strength * full_bias
            relative_update = float(np.linalg.norm(matrix - identity) / math.sqrt(channels))
            singular = np.linalg.svd(matrix, compute_uv=False)
            if relative_update > .25 or singular.min() < .65 or singular.max() > 1.35:
                trials.append(dict(regularization=penalty, strength=strength, rejected='excessive_head_change'))
                continue
            losses = pair_loss(validation_pairs, matrix, bias)
            loss = float(np.mean(losses))
            safe = all(value <= old * 1.1 + 1e-8 for value, old in zip(losses, baseline))
            trials.append(dict(regularization=penalty, strength=strength,
                               mean_validation_feature_error=loss,
                               relative_matrix_update=relative_update,
                               validation_clip_guard_passed=safe))
            if safe and loss < best_loss and loss <= float(np.mean(baseline)) * .99:
                best_loss = loss
                best = dict(matrix=matrix, bias=bias, regularization=penalty,
                            strength=strength, validation_losses=losses)
    return best, dict(baseline_validation_feature_error=float(np.mean(baseline)),
                      baseline_validation_clip_errors=baseline, trials=trials,
                      selected_validation_feature_error=best_loss,
                      selection_uses_final_heldout=False, disclaimer=DISCLAIMER)


def fold_head(weight, bias, matrix, correction_bias):
    """For row features y=xW^T+b, fold z=yA^T+c exactly into the head."""
    import numpy as np
    weight, bias, matrix, correction_bias = map(np.asarray, (weight, bias, matrix, correction_bias))
    if (weight.ndim != 3 or weight.shape[2] != 1 or matrix.shape != (weight.shape[0], weight.shape[0])
            or bias.shape != (weight.shape[0],) or correction_bias.shape != bias.shape
            or not all(np.isfinite(value).all() for value in (weight, bias, matrix, correction_bias))):
        raise AdaptationError('Invalid head/correction shapes or values')
    return (matrix @ weight[:, :, 0])[:, :, None], matrix @ bias + correction_bias


def feature_cache_key(audio_sha, checkpoint_sha=CHECKPOINT_SHA256):
    return hashlib.sha256(json.dumps(dict(audio_sha256=audio_sha, checkpoint_sha256=checkpoint_sha,
        pipeline='pcm16-mono-resample-poly-16k-context-trim-v1-50hz', dtype='float32'), sort_keys=True).encode()).hexdigest()


def load_official(upstream):
    module_path = upstream / 'beatrice_trainer/__main__.py'
    if sha256(module_path) != SOURCE_SHA256:
        raise AdaptationError('Official trainer changed')
    spec = importlib.util.spec_from_file_location('koeswitch_pinned_beatrice', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_audio(path):
    import numpy as np
    from scipy.signal import resample_poly
    with wave.open(str(path), 'rb') as handle:
        rate = handle.getframerate()
        pcm = np.frombuffer(handle.readframes(handle.getnframes()), dtype='<i2')
    # Compare the signed PCM endpoints directly. In particular, -32767 is
    # unsaturated even though its magnitude equals the positive full scale.
    full_scale_count = int(np.count_nonzero((pcm == 32767) | (pcm == -32768)))
    if full_scale_count:
        raise AdaptationError(
            f'Received PCM16 reaches +32767 or -32768 in {full_scale_count} samples; '
            'full-scale recording refused: ' + str(path))
    audio = pcm.astype(np.float32) / 32768
    if not np.isfinite(audio).all():
        raise AdaptationError('Non-finite received PCM16 recording: ' + str(path))
    frame = rate // 50
    blocks = len(audio) // frame
    rms = np.sqrt(np.mean(audio[:blocks * frame].reshape(blocks, frame) ** 2, axis=1))
    if len(rms) == 0 or float(np.quantile(rms, .9)) < .002:
        raise AdaptationError('Recording is too quiet for the pilot: ' + str(path))
    threshold = max(.001, float(np.quantile(rms, .9)) * .04)
    active = np.flatnonzero(rms >= threshold)
    if len(active) < 15:
        raise AdaptationError('Less than 0.3s of usable speech: ' + str(path))
    # Crop only feature extraction context; original WAV is kept unmodified.
    start = max(0, int(active[0]) * frame - rate // 5)
    end = min(len(audio), (int(active[-1]) + 1) * frame + rate // 5)
    cropped = audio[start:end]
    factor = math.gcd(rate, 16000)
    converted = resample_poly(cropped, 16000 // factor, rate // factor).astype(np.float32)
    return converted, dict(original_frames=len(audio), feature_crop_start=start,
        feature_crop_end=end, original_sample_rate=rate,
        feature_crop_seconds=(end - start) / rate,
        recording_rms=float(np.sqrt(np.mean(audio ** 2))),
        recording_peak=float(np.max(np.abs(audio))))


def extract_features(path, audio_sha, extractor, torch, device, cache):
    import numpy as np
    key = feature_cache_key(audio_sha)
    metadata_path, feature_path = cache / (key + '.json'), cache / (key + '.npz')
    if metadata_path.exists() != feature_path.exists():
        raise AdaptationError('Incomplete feature cache entry; inspect before retrying')
    if metadata_path.exists() and feature_path.exists():
        metadata = read_json(metadata_path)
        if metadata.get('audio_sha256') != audio_sha or metadata.get('feature_sha256') != sha256(feature_path):
            raise AdaptationError('Feature cache SHA256 mismatch')
        with np.load(feature_path, allow_pickle=False) as stored:
            features = stored['features']
        if features.ndim != 2 or features.shape[1] != 128 or not np.isfinite(features).all():
            raise AdaptationError('Invalid cached features')
        return features.astype(np.float64), metadata
    audio, metadata = read_audio(path)
    pad = -len(audio) % 160
    if pad:
        audio = np.pad(audio, (0, pad))
    with torch.inference_mode():
        tensor = torch.from_numpy(audio).to(device)[None, None, :]
        units = extractor.units(tensor)[0].float().cpu().numpy()
    # 100Hz extractor output -> 50Hz alignment/fit features, using local averages.
    even = len(units) // 2 * 2
    features = units[:even].reshape(-1, 2, 128).mean(1).astype(np.float32)
    if len(features) < 20 or not np.isfinite(features).all():
        raise AdaptationError('Too few/non-finite extracted features')
    np.savez_compressed(feature_path, features=features)
    metadata.update(audio_sha256=audio_sha, checkpoint_sha256=CHECKPOINT_SHA256,
                    feature_sha256=sha256(feature_path), feature_frames=len(features),
                    device=str(device), torch_version=torch.__version__)
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    return features.astype(np.float64), metadata


def pitch_statistics(entries):
    """Measure training recordings only. Never apply settings automatically."""
    import numpy as np
    import pyworld
    collected, per_clip = {'source': [], 'target': []}, []
    for entry in entries:
        if entry['split'] != 'train':
            continue
        clip = dict(id=entry['id'])
        for side in ('source', 'target'):
            audio, _ = read_audio(Path(entry[side + '_path']))
            f0, _ = pyworld.harvest(audio.astype(np.float64), 16000,
                                  f0_floor=60, f0_ceil=700, frame_period=10)
            voiced = f0[np.isfinite(f0) & (f0 >= 60) & (f0 <= 700)]
            clip[side] = dict(voiced_frames=len(voiced),
                              median_hz=float(np.median(voiced)) if len(voiced) else None)
            collected[side].extend(voiced.tolist())
        per_clip.append(clip)
    report = dict(method='WORLD Harvest, 16kHz, 10ms, 60–700Hz, train split only',
                  per_clip=per_clip, applied_automatically=False,
                  not_a_formant_measurement=True)
    for side, values in collected.items():
        report[side] = dict(voiced_frames=len(values))
        if len(values) >= 50:
            report[side].update(median_hz=float(np.median(values)),
                                p10_hz=float(np.quantile(values, .1)),
                                p90_hz=float(np.quantile(values, .9)),
                                log2_std=float(np.std(np.log2(values))))
    if all('median_hz' in report[side] for side in collected):
        report['suggested_constant_pitch_shift_semitones'] = round(12 * math.log2(
            report['target']['median_hz'] / report['source']['median_hz']), 1)
    return report


def export_phone(extractor, matrix, bias, destination, torch):
    """Fold before upstream weight merges; preserve exact binary architecture."""
    import numpy as np
    # weight_norm contains non-leaf derived tensors, which torch does not permit
    # deepcopying. The pinned extractor has a fixed default architecture.
    adapted = type(extractor)().cpu().float()
    adapted.load_state_dict(extractor.state_dict(), strict=True)
    adapted.eval()
    adapted.remove_weight_norm()
    weight, head_bias = fold_head(adapted.head.weight.detach().numpy(),
        adapted.head.bias.detach().numpy(), matrix, bias)
    with torch.no_grad():
        adapted.head.weight.copy_(torch.from_numpy(np.asarray(weight, dtype=np.float32)))
        adapted.head.bias.copy_(torch.from_numpy(np.asarray(head_bias, dtype=np.float32)))
    adapted.merge_weights()
    adapted.half()
    adapted.dump(destination)


def validate_base_phone(reference_data, base_data, expected_base_sha256=None):
    """Allow tightly bounded FP16 rounding only with explicit trusted provenance.

    Default is exact equality. An explicitly supplied archive-manifest SHA must
    match the complete baseline file; it does not bypass numerical checks.
    The fitted head must be identical even in the opt-in rounding case.
    """
    import numpy as np
    reference_sha = hashlib.sha256(reference_data).hexdigest()
    base_sha = hashlib.sha256(base_data).hexdigest()
    if expected_base_sha256 is not None:
        if (not isinstance(expected_base_sha256, str) or len(expected_base_sha256) != 64
                or base_sha != expected_base_sha256.lower()):
            raise AdaptationError('Baseline phone SHA256 differs from the supplied trusted export manifest')
    if len(reference_data) != len(base_data) or len(base_data) <= PHONE_HEAD_BYTES or len(base_data) % 2:
        raise AdaptationError('Baseline phone binary has a different layout/size')
    report = dict(cpu_reference_sha256=reference_sha, baseline_sha256=base_sha,
                  trusted_export_sha256_supplied=expected_base_sha256 is not None,
                  exact_match=reference_data == base_data,
                  frozen_head_bytes=PHONE_HEAD_BYTES)
    if reference_data == base_data:
        report.update(changed_backbone_words=0, maximum_fp16_ulp_difference=0,
                      head_exact=True, validation='exact_binary_match')
        return report
    if expected_base_sha256 is None:
        raise AdaptationError('Baseline PhoneExtractor differs. Supply --base-phone-sha256 from the trusted completed export manifest to inspect platform rounding')
    if reference_data[-PHONE_HEAD_BYTES:] != base_data[-PHONE_HEAD_BYTES:]:
        raise AdaptationError('Baseline PhoneExtractor head differs; source correction cannot be folded safely')
    reference = np.frombuffer(reference_data[:-PHONE_HEAD_BYTES], dtype='<f2')
    baseline = np.frombuffer(base_data[:-PHONE_HEAD_BYTES], dtype='<f2')
    if not np.isfinite(reference).all() or not np.isfinite(baseline).all():
        raise AdaptationError('Non-finite baseline phone parameters')
    old_bits, new_bits = reference.view('<u2'), baseline.view('<u2')
    def ordered(bits):
        values = bits.astype(np.int32)
        return np.where(values & 0x8000, 0x8000 - (values & 0x7fff), 0x8000 + values)
    ulp = np.abs(ordered(old_bits) - ordered(new_bits))
    delta = reference.astype(np.float64) - baseline.astype(np.float64)
    count = int(np.count_nonzero(old_bits != new_bits))
    maximum_ulp = int(ulp.max())
    maximum_absolute = float(np.max(np.abs(delta)))
    relative_rms = float(np.linalg.norm(delta) / max(np.linalg.norm(reference.astype(np.float64)), 1e-12))
    if count > 64 or maximum_ulp > 1 or maximum_absolute > 1e-4 or relative_rms > 1e-6:
        raise AdaptationError('Baseline phone differences exceed the documented platform-rounding limits')
    report.update(changed_backbone_words=count, maximum_fp16_ulp_difference=maximum_ulp,
                  maximum_absolute_parameter_difference=maximum_absolute,
                  relative_rms_parameter_difference=relative_rms,
                  head_exact=True, validation='explicit_provenance_and_bounded_fp16_backbone_rounding')
    return report


def create_adapted_bundle(base, adapted_phone, reference_phone, destination, expected_base_sha256=None):
    """Copy a verified bundle and replace only its final 33,024 head bytes."""
    base, adapted_phone, reference_phone, destination = map(Path, (base, adapted_phone, reference_phone, destination))
    for path in (base, adapted_phone, reference_phone, destination):
        no_links(path)
    if destination.exists() or destination.resolve().is_relative_to(base.resolve()):
        raise AdaptationError('Use a new bundle directory outside the baseline')
    for name in BINS:
        path = base / name
        no_links(path)
        if not path.is_file() or not 0 < path.stat().st_size < 128 * 1024 * 1024:
            raise AdaptationError('Incomplete baseline inference bundle')
    if len(list(base.glob('*.toml'))) != 1:
        raise AdaptationError('Expected one baseline model TOML')
    original_data, reference_data, adapted_data = ((base / 'phone_extractor.bin').read_bytes(),
        reference_phone.read_bytes(), adapted_phone.read_bytes())
    validation = validate_base_phone(reference_data, original_data, expected_base_sha256)
    if len(adapted_data) != len(reference_data) or adapted_data[:-PHONE_HEAD_BYTES] != reference_data[:-PHONE_HEAD_BYTES]:
        raise AdaptationError('Adapted export changed parameters outside the final phone head')
    files = []
    for path in base.iterdir():
        no_links(path)
        if path.is_file() and (path.name in BINS or path.suffix.lower() in ('.toml', '.png', '.txt', '.md', '.json')):
            if path.stat().st_size > 128 * 1024 * 1024:
                raise AdaptationError('Unexpectedly large inference metadata')
            files.append(path)
    baseline_hashes = {path.name: sha256(path) for path in files}
    destination.mkdir()
    for path in files:
        shutil.copy2(path, destination / path.name)
    phone_output = destination / 'phone_extractor.bin'
    phone_output.write_bytes(original_data[:-PHONE_HEAD_BYTES] + adapted_data[-PHONE_HEAD_BYTES:])
    (destination / 'EXPERIMENTAL-SOURCE-ADAPTATION.txt').write_text(DISCLAIMER + '\n', encoding='utf-8')
    return dict(experimental_bundle=str(destination), baseline_bundle_hashes=baseline_hashes,
                baseline_phone_validation=validation,
                experimental_bundle_phone_sha256=sha256(phone_output),
                preserved_baseline_backbone_bytes=len(original_data) - PHONE_HEAD_BYTES,
                patched_head_bytes=PHONE_HEAD_BYTES,
                credit_file_retained='CREDIT.txt' in baseline_hashes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-manifest', type=Path, required=True)
    parser.add_argument('--target-manifest', type=Path, required=True)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path,
                        help='Optional reusable baseline feature cache; every entry is hash-checked')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--prepare-features-only', action='store_true',
                      help='validate and align audio features without fitting a correction')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--allocation-confirmed', action='store_true')
    parser.add_argument('--base-bundle', type=Path,
                        help='Optional completed baseline paraphernalia folder; never modified')
    parser.add_argument('--base-phone-sha256',
                        help='Optional exact phone SHA256 from the trusted completed export manifest; enables only tightly bounded FP16 backbone rounding differences')
    args = parser.parse_args(argv)
    started = time.monotonic()
    owns_output = False
    report = dict(schema_version=1, experiment='paired-source-phone-head-v1',
                  status='checking', naturalness_verified=False,
                  input_clipping_policy='reject received signed PCM16 endpoints +32767/-32768; allow unsaturated high peaks',
                  disclaimer=DISCLAIMER)
    try:
        plan = verify_inputs(args.source_manifest, args.target_manifest, args.upstream)
        report['inputs'] = plan
        if args.check_only:
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        no_links(args.output)
        if args.output.exists():
            raise AdaptationError('Choose a NEW output directory; existing artifacts are never overwritten')
        if args.base_bundle and args.output.resolve().is_relative_to(args.base_bundle.resolve()):
            raise AdaptationError('Output must not be inside the original baseline bundle')
        if args.device == 'cuda' and not args.allocation_confirmed:
            raise AdaptationError('Confirm an assigned single-GPU compute allocation explicitly')
        import numpy as np
        import torch
        torch.set_num_threads(4)
        if args.device == 'cuda' and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
            raise AdaptationError('Exactly one visible CUDA GPU is required; no silent CPU fallback')
        args.output.mkdir(parents=True)
        owns_output = True
        cache = args.cache_dir or args.output / 'feature-cache'
        no_links(cache)
        if args.base_bundle and cache.resolve().is_relative_to(args.base_bundle.resolve()):
            raise AdaptationError('Feature cache must not be inside the original baseline bundle')
        cache.mkdir(parents=True, exist_ok=True)
        report.update(status='extracting_baseline_features', device=args.device,
                      torch_version=torch.__version__, numpy_version=np.__version__,
                      started_utc=datetime.now(timezone.utc).isoformat())
        official = load_official(args.upstream.resolve())
        checkpoint_path = args.upstream / 'assets/pretrained/122_checkpoint_03000000.pt'
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        extractor = official.PhoneExtractor()
        result = extractor.load_state_dict(checkpoint['phone_extractor'], strict=False)
        if result.missing_keys:
            raise AdaptationError('Official checkpoint has missing PhoneExtractor weights')
        report['checkpoint_unexpected_keys'] = list(result.unexpected_keys)
        extractor.eval().requires_grad_(False).to(args.device)
        features, rejections = {}, []
        report['alignments'] = []
        for entry in plan['entries']:
            try:
                own, own_metadata = extract_features(Path(entry['source_path']), entry['source_sha256'],
                    extractor, torch, args.device, cache)
                target, target_metadata = extract_features(Path(entry['target_path']), entry['target_sha256'],
                    extractor, torch, args.device, cache)
                x, y, alignment = dtw_align(own, target)
                features[entry['id']] = (x, y)
                report['alignments'].append(dict(id=entry['id'], split=entry['split'], **alignment,
                    source_feature_crop=own_metadata, target_feature_crop=target_metadata))
                print('Aligned ' + entry['id'], flush=True)
            except AdaptationError as exc:
                rejections.append(dict(id=entry['id'], split=entry['split'], reason=str(exc)))
                print('Rejected ' + entry['id'] + ': ' + str(exc), flush=True)
        report['rejected_clips'] = rejections
        fit_pairs = [features[key] for key in plan['fit_ids'] if key in features]
        validation_pairs = [features[key] for key in plan['validation_ids'] if key in features]
        heldout_pairs = [features[key] for key in plan['heldout_ids'] if key in features]
        report['effective_split_ids'] = {
            name: [key for key in plan[name] if key in features]
            for name in ('fit_ids', 'validation_ids', 'heldout_ids')}
        if len(fit_pairs) < 12 or len(validation_pairs) < 3 or len(heldout_pairs) < 4:
            raise AdaptationError('Too few reliably aligned clips for the training/validation/final test split')
        if args.prepare_features_only:
            report['status'] = 'features_prepared_for_gpu_fit'
            return 0
        selected, selection = choose_correction(fit_pairs, validation_pairs)
        report['selection'] = selection
        report['pitch_statistics'] = pitch_statistics([entry for entry in plan['entries'] if entry['id'] in features])
        if selected is None:
            report['status'] = 'baseline_retained_no_candidate_passed_validation'
            return 3
        matrix, bias = selected['matrix'], selected['bias']
        report['selected'] = {key: value for key, value in selected.items() if key not in ('matrix', 'bias')}
        report['learned_affine_coefficients'] = int(matrix.size + bias.size)
        report['final_heldout_feature_error'] = dict(
            baseline=pair_loss(heldout_pairs, np.eye(128), np.zeros(128)),
            adapted=pair_loss(heldout_pairs, matrix, bias),
            used_for_fitting_or_selection=False, interpretation=DISCLAIMER)
        np.savez(args.output / 'learned-correction.npz', matrix=matrix, bias=bias)
        phone_path = args.output / 'phone_extractor.bin'
        export_phone(extractor, matrix, bias, phone_path, torch)
        report['phone_extractor_sha256'] = sha256(phone_path)
        if args.base_bundle:
            baseline_phone = args.output / 'baseline-phone-verification.bin'
            export_phone(extractor, np.eye(128), np.zeros(128), baseline_phone, torch)
            destination = args.output / 'experimental-paraphernalia'
            report.update(create_adapted_bundle(args.base_bundle, phone_path, baseline_phone,
                                                destination, args.base_phone_sha256))
        report['status'] = 'experimental_head_exported_listening_required'
        return 0
    except Exception as exc:
        report.update(status='failed', error=type(exc).__name__ + ': ' + str(exc))
        print(report['error'], file=sys.stderr)
        return 2
    finally:
        report['elapsed_seconds'] = round(time.monotonic() - started, 3)
        if not args.check_only and owns_output:
            (args.output / 'adaptation-report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        if not args.check_only:
            print(json.dumps({key: report[key] for key in ('status', 'elapsed_seconds', 'naturalness_verified')}, indent=2))


if __name__ == '__main__':
    raise SystemExit(main())

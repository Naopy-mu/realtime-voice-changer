"""Reconstruct accepted aligned feature pairs and pack only fit/validation arrays."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from source_head import (
    AdaptationError, CHECKPOINT_SHA256, SOURCE_SHA256, TARGET_MANIFEST_SHA256,
    dtw_align, feature_cache_key, no_links, read_json, sha256,
)


SPLITS = ('fit_ids', 'validation_ids', 'heldout_ids')
ALIGNMENT_FIELDS = (
    'source_frames', 'target_frames', 'path_frames', 'mean_cosine_distance',
    'p90_cosine_distance', 'longest_repeat_frames', 'offline_feature_rate_hz',
)
MAX_FEATURE_BYTES = 1500 * 128 * 4 + 4096


def _feature(cache, audio_sha, recorded):
    import numpy as np

    if not isinstance(audio_sha, str) or not re.fullmatch(r'[0-9a-f]{64}', audio_sha):
        raise AdaptationError('Invalid source or target digest in the report')
    key = feature_cache_key(audio_sha)
    metadata_path, feature_path = cache / (key + '.json'), cache / (key + '.npz')
    metadata = read_json(metadata_path)
    if (metadata != recorded or metadata.get('audio_sha256') != audio_sha
            or metadata.get('checkpoint_sha256') != CHECKPOINT_SHA256):
        raise AdaptationError('Cached feature metadata does not match the checked alignment')

    no_links(feature_path)
    with feature_path.open('rb') as handle:
        payload = handle.read(MAX_FEATURE_BYTES + 1)
    if (len(payload) > MAX_FEATURE_BYTES
            or hashlib.sha256(payload).hexdigest() != metadata.get('feature_sha256')):
        raise AdaptationError('Cached feature digest or size mismatch')
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = archive.infolist()
        if (len(members) != 1 or members[0].filename != 'features.npy'
                or members[0].file_size > MAX_FEATURE_BYTES):
            raise AdaptationError('Invalid cached feature archive')
    with np.load(io.BytesIO(payload), allow_pickle=False) as cached:
        features = cached['features']
    if (features.ndim != 2 or features.dtype != np.dtype('<f4')
            or features.shape[1] != 128 or not 20 <= len(features) <= 1500
            or len(features) != metadata.get('feature_frames')
            or not np.isfinite(features).all()):
        raise AdaptationError('Invalid cached feature dimensions, type or values')
    return features


def _indices(report):
    plan = report['inputs']
    if (report['status'] not in ('features_prepared_for_gpu_fit',
                                  'experimental_head_exported_listening_required',
                                  'baseline_retained_no_candidate_passed_validation')
            or not plan['ready'] or plan['checkpoint_sha256'] != CHECKPOINT_SHA256
            or plan['official_source_sha256'] != SOURCE_SHA256
            or plan['target_manifest_sha256'] != TARGET_MANIFEST_SHA256):
        raise AdaptationError('Expected an adaptation report for the pinned input plan')

    entries = {row['id']: row for row in plan['entries']}
    matches = {row['id']: row for row in report['alignments']}
    if len(entries) != len(plan['entries']) or len(matches) != len(report['alignments']):
        raise AdaptationError('Duplicate entries in the local adaptation report')

    split_ids = report['effective_split_ids']
    declared_ids, effective_ids = set(), set()
    for split in SPLITS:
        expected_split = 'heldout' if split == 'heldout_ids' else 'train'
        declared, effective = plan[split], split_ids[split]
        if (len(set(declared)) != len(declared) or len(set(effective)) != len(effective)
                or declared_ids.intersection(declared) or effective_ids.intersection(effective)
                or any(entries[key]['split'] != expected_split for key in declared)
                or any(matches[key]['split'] != expected_split for key in effective)
                or [key for key in declared if key in matches] != effective):
            raise AdaptationError('Inconsistent fit, validation or held-out membership')
        declared_ids.update(declared)
        effective_ids.update(effective)
    if declared_ids != set(entries) or effective_ids != set(matches):
        raise AdaptationError('Adaptation entries do not match the reported splits')
    return entries, matches, split_ids


def aligned_pairs(report: dict, cache_dir: Path, split: str):
    """Reconstruct one split, preserving the original order and 50Hz alignment.

    Held-out pairs are available for evaluation on the local PC only. The
    transfer builder below asks this helper only for fit and validation.
    """
    if split not in SPLITS:
        raise AdaptationError('Unknown adaptation split')
    cache = Path(cache_dir).absolute()
    no_links(cache)
    entries, matches, split_ids = _indices(report)
    pairs = []
    for key in split_ids[split]:
        entry, match = entries[key], matches[key]
        source = _feature(cache, entry['source_sha256'], match['source_feature_crop'])
        target = _feature(cache, entry['target_sha256'], match['target_feature_crop'])
        x, y, alignment = dtw_align(source, target)
        if not all(math.isclose(alignment[name], match[name], rel_tol=1e-10, abs_tol=1e-12)
                   for name in ALIGNMENT_FIELDS):
            raise AdaptationError('Reconstructed alignment differs from the local report')
        pairs.append((x, y))
    return pairs


def build_dataset(report: dict, cache_dir: Path):
    import numpy as np

    fit = aligned_pairs(report, cache_dir, 'fit_ids')
    validation = aligned_pairs(report, cache_dir, 'validation_ids')
    if len(fit) < 12 or len(validation) < 3:
        raise AdaptationError('Need at least 12 fit and 3 validation pairs')
    pairs = fit + validation
    return dict(
        x=np.ascontiguousarray(np.concatenate([x for x, _ in pairs]), dtype='<f8'),
        y=np.ascontiguousarray(np.concatenate([y for _, y in pairs]), dtype='<f8'),
        lengths=np.asarray([len(x) for x, _ in pairs], dtype='<i8'),
        fit_count=np.asarray(len(fit), dtype='<i8'),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adaptation-report', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)

    import numpy as np
    output = args.output.absolute()
    no_links(output)
    if output.suffix.lower() != '.npz' or output.exists():
        parser.error('Use a new .npz output file in an existing directory')
    dataset = build_dataset(read_json(args.adaptation_report.absolute()), args.cache_dir)
    with output.open('xb') as handle:
        np.savez_compressed(handle, **dataset)
    fit_count = int(dataset['fit_count'].item())
    print(json.dumps(dict(
        fit_count=fit_count, validation_count=len(dataset['lengths']) - fit_count,
        frame_count=len(dataset['x']), channels=dataset['x'].shape[1],
        heldout_rows=0, dataset_sha256=sha256(output),
    )))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

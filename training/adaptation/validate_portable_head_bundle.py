"""Test trusted cross-platform base-bundle handling with synthetic coefficients.

This does NOT train or personalize a voice. No microphone, playback, uploads,
active settings, or original bundle files are touched.
"""
import argparse
import importlib.util
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--base-bundle', type=Path, required=True)
    parser.add_argument('--base-phone-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new synthetic test output')
    spec = importlib.util.spec_from_file_location('source_head', Path(__file__).with_name('source_head.py'))
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    import numpy as np
    import torch
    torch.set_num_threads(4)
    official = adapter.load_official(args.upstream.resolve())
    checkpoint_path = args.upstream / 'assets/pretrained/122_checkpoint_03000000.pt'
    if adapter.sha256(checkpoint_path) != adapter.CHECKPOINT_SHA256:
        raise ValueError('Unexpected checkpoint')
    model = official.PhoneExtractor().eval()
    loaded = model.load_state_dict(torch.load(checkpoint_path, map_location='cpu', weights_only=True)['phone_extractor'], strict=False)
    if loaded.missing_keys:
        raise ValueError('Missing extractor weights')
    before = {path.name: adapter.sha256(path) for path in args.base_bundle.iterdir() if path.is_file()}
    rng = np.random.default_rng(101)
    matrix = np.eye(128) + rng.normal(scale=.001, size=(128, 128))
    bias = rng.normal(scale=.001, size=128)
    args.output.mkdir(parents=True)
    reference, adapted = args.output / 'reference-phone.bin', args.output / 'synthetic-phone.bin'
    adapter.export_phone(model, np.eye(128), np.zeros(128), reference, torch)
    adapter.export_phone(model, matrix, bias, adapted, torch)
    result = adapter.create_adapted_bundle(args.base_bundle, adapted, reference,
        args.output / 'SYNTHETIC-TEST-ONLY-paraphernalia', args.base_phone_sha256)
    after = {path.name: adapter.sha256(path) for path in args.base_bundle.iterdir() if path.is_file()}
    if before != after:
        raise RuntimeError('Original baseline unexpectedly changed')
    output_phone = Path(result['experimental_bundle']) / 'phone_extractor.bin'
    original_phone = args.base_bundle / 'phone_extractor.bin'
    if output_phone.read_bytes()[:-adapter.PHONE_HEAD_BYTES] != original_phone.read_bytes()[:-adapter.PHONE_HEAD_BYTES]:
        raise RuntimeError('Backbone bytes were not preserved exactly')
    report = dict(ok=True, synthetic_coefficients_only=True, user_recordings_used=False,
                  voice_quality_verified=False, original_bundle_unchanged=True, **result)
    (args.output / 'SYNTHETIC-TEST-REPORT.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

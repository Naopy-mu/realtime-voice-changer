"""Validate the head fold and binary schema with the actual pinned CPU model.

Random tensors exercise arithmetic; these are not voice-quality measurements.
The upstream source and checkpoint are never modified.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    module_path = Path(__file__).resolve().parent / 'source_head.py'
    spec = importlib.util.spec_from_file_location('source_head', module_path)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    import numpy as np
    import torch
    torch.set_num_threads(4)
    checkpoint_path = args.upstream / 'assets/pretrained/122_checkpoint_03000000.pt'
    if adapter.sha256(checkpoint_path) != adapter.CHECKPOINT_SHA256:
        raise ValueError('Checkpoint hash mismatch')
    official = adapter.load_official(args.upstream.resolve())
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    baseline = official.PhoneExtractor().eval()
    incompatibility = baseline.load_state_dict(checkpoint['phone_extractor'], strict=False)
    if incompatibility.missing_keys:
        raise ValueError('Missing checkpoint weights')
    rng = np.random.default_rng(101)
    matrix = np.eye(128) + rng.normal(scale=.001, size=(128, 128))
    bias = rng.normal(scale=.001, size=128)
    transformed = official.PhoneExtractor().eval()
    transformed.load_state_dict(baseline.state_dict())
    transformed.remove_weight_norm()
    weight, head_bias = adapter.fold_head(transformed.head.weight.detach().numpy(),
        transformed.head.bias.detach().numpy(), matrix, bias)
    with torch.no_grad():
        transformed.head.weight.copy_(torch.tensor(weight, dtype=torch.float32))
        transformed.head.bias.copy_(torch.tensor(head_bias, dtype=torch.float32))
        noise = torch.tensor(rng.normal(scale=.01, size=(1, 1, 16000)), dtype=torch.float32)
        original = baseline.units(noise).numpy()
        actual = transformed.units(noise).numpy()
    expected = original @ matrix.T + bias
    maximum_error = float(np.max(np.abs(actual - expected)))
    if maximum_error > 5e-5:
        raise ValueError('Full extractor fold numerical parity failed')
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        identity_path, reference_path, adapted_path = root / 'identity.bin', root / 'reference.bin', root / 'adapted.bin'
        reference = official.PhoneExtractor()
        reference.load_state_dict(baseline.state_dict())
        reference.remove_weight_norm()
        reference.merge_weights()
        reference.half()
        if not all(torch.isfinite(value).all() for value in reference.parameters()):
            raise ValueError('Non-finite reference FP16 weights')
        reference.dump(reference_path)
        adapter.export_phone(baseline, np.eye(128), np.zeros(128), identity_path, torch)
        adapter.export_phone(baseline, matrix, bias, adapted_path, torch)
        reference_sha, identity_sha, adapted_sha = map(adapter.sha256, (reference_path, identity_path, adapted_path))
        if reference_sha != identity_sha or adapted_sha == identity_sha or adapted_path.stat().st_size != reference_path.stat().st_size:
            raise ValueError('Binary identity/schema verification failed')
        report = dict(ok=True, torch_version=torch.__version__, device='cpu',
            source_sha256=adapter.SOURCE_SHA256, checkpoint_sha256=adapter.CHECKPOINT_SHA256,
            full_extractor_fold_max_abs_error=maximum_error, reference_sha256=reference_sha,
            identity_export_sha256=identity_sha, changed_export_sha256=adapted_sha,
            binary_bytes=adapted_path.stat().st_size, identical_binary_layout=True,
            used_user_recordings=False, voice_quality_measured=False,
            native_vst_loading_tested=False, note='Synthetic arithmetic and actual-model export validation only')
    if args.report.exists():
        raise FileExistsError('Report already exists; choose a new report filename')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

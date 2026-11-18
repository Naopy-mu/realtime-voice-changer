"""Compare the frozen trainer phone export against this platform's CPU export."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--phone-bin', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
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
        raise ValueError('Missing pinned extractor weights')
    with tempfile.TemporaryDirectory() as temporary:
        local = Path(temporary) / 'phone.bin'
        adapter.export_phone(model, np.eye(128), np.zeros(128), local, torch)
        if local.stat().st_size != args.phone_bin.stat().st_size:
            raise ValueError('Different phone binary sizes')
        expected, actual = np.frombuffer(local.read_bytes(), dtype='<f2'), np.frombuffer(args.phone_bin.read_bytes(), dtype='<f2')
        old, new = expected.view('<u2'), actual.view('<u2')
        unequal = old != new
        def order(bits):
            values = bits.astype(np.int32)
            return np.where(values & 0x8000, 0x8000 - (values & 0x7fff), 0x8000 + values)
        ulp = np.abs(order(old) - order(new))
        differences = expected.astype(np.float64) - actual.astype(np.float64)
        head_words = 128 * 128 + 128
        report = dict(cpu_identity_sha256=adapter.sha256(local), compared_phone_sha256=adapter.sha256(args.phone_bin),
            binary_bytes=local.stat().st_size, fp16_words=len(old), changed_words=int(unequal.sum()),
            changed_fraction=float(unequal.mean()), maximum_float16_ulp_difference=int(ulp.max()),
            maximum_absolute_parameter_difference=float(np.max(np.abs(differences))),
            relative_rms_parameter_difference=float(np.linalg.norm(differences) / np.linalg.norm(expected.astype(np.float64))),
            changed_head_words=int(unequal[-head_words:].sum()),
            changed_backbone_words=int(unequal[:-head_words].sum()),
            all_parameters_finite=bool(np.isfinite(expected).all() and np.isfinite(actual).all()),
            source_sha256=adapter.SOURCE_SHA256, checkpoint_sha256=adapter.CHECKPOINT_SHA256,
            measured_on='Windows CPU torch ' + torch.__version__,
            compared_archive_provenance='supplied separately by caller',
            interpretation='Raw parameter comparison; cause of differences is not established by this report alone')
    if args.report.exists():
        raise FileExistsError('Choose a new report filename')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

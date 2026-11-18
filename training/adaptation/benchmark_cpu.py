"""Measure local CPU preparation using public target clips, never a microphone."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--target-manifest', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('source_head', Path(__file__).with_name('source_head.py'))
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    import numpy as np
    import pyworld
    import torch
    torch.set_num_threads(4)
    target = adapter.read_json(args.target_manifest)
    if adapter.sha256(args.target_manifest) != adapter.TARGET_MANIFEST_SHA256:
        raise ValueError('Unexpected target manifest')
    ranked = sorted(target['clips'], key=lambda clip: clip['prepared']['metrics']['duration_seconds'])
    selected = [ranked[len(ranked) // 4], ranked[len(ranked) // 2], ranked[-1]]
    official = adapter.load_official(args.upstream.resolve())
    checkpoint_path = args.upstream / 'assets/pretrained/122_checkpoint_03000000.pt'
    if adapter.sha256(checkpoint_path) != adapter.CHECKPOINT_SHA256:
        raise ValueError('Unexpected checkpoint')
    model = official.PhoneExtractor().eval().requires_grad_(False)
    incompatible = model.load_state_dict(torch.load(checkpoint_path, map_location='cpu', weights_only=True)['phone_extractor'], strict=False)
    if incompatible.missing_keys:
        raise ValueError('Checkpoint does not fit')
    measurements = []
    with tempfile.TemporaryDirectory() as temporary:
        cache = Path(temporary)
        for clip in selected:
            info = clip['prepared']
            audio_path = adapter.relative_file(args.target_manifest.parent, info['path'])
            if adapter.sha256(audio_path) != info['sha256']:
                raise ValueError('Clip hash mismatch')
            started = time.perf_counter()
            features, metadata = adapter.extract_features(audio_path, info['sha256'], model, torch, 'cpu', cache)
            feature_seconds = time.perf_counter() - started
            audio, _ = adapter.read_audio(audio_path)
            started = time.perf_counter()
            pyworld.harvest(audio.astype(np.float64), 16000, f0_floor=60, f0_ceil=700, frame_period=10)
            pitch_seconds = time.perf_counter() - started
            started = time.perf_counter()
            adapter.dtw_align(features, features)
            align_seconds = time.perf_counter() - started
            measurements.append(dict(id=clip['id'], original_seconds=info['metrics']['duration_seconds'],
                feature_crop_seconds=metadata['feature_crop_seconds'], feature_seconds=feature_seconds,
                world_harvest_seconds=pitch_seconds, identity_dtw_seconds=align_seconds,
                feature_frames=len(features)))
    report = dict(device='cpu', torch_version=torch.__version__, cpu_threads=4,
                  used_microphone=False, voice_quality_measured=False, measurements=measurements)
    try:
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
                'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
        values = Counters()
        values.cb = ctypes.sizeof(values)
        ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        ctypes.windll.psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(values), values.cb):
            report['process_peak_working_set_bytes'] = values.PeakWorkingSetSize
    except (AttributeError, OSError):
        pass
    if args.report.exists():
        raise FileExistsError('Choose a new report path')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

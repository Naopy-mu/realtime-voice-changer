#!/usr/bin/env python3
"""Check an allocated Linux CUDA environment; never use recordings or train a model."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback

PINNED_VERSIONS = {
    "torch": "2.5.1+cu118",
    "torchaudio": "2.5.1+cu118",
    "numpy": "1.26.4",
    "scipy": "1.14.1",
    "soundfile": "0.13.1",
    "pyworld": "0.3.5",
    "tensorboard": "2.20.0",
    "tqdm": "4.67.1",
}
SCHEDULER_KEYS = ("SLURM_JOB_ID", "PBS_JOBID", "LSB_JOBID", "JOB_ID")


def kit_root() -> Path:
    return Path(__file__).resolve().parent.parent


def allocation_environment() -> dict[str, str]:
    keys = SCHEDULER_KEYS + ("CUDA_VISIBLE_DEVICES", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS")
    return {key: os.environ[key] for key in keys if os.environ.get(key)}


def require_allocation(confirmed: bool = False) -> None:
    if not confirmed and not any(os.environ.get(key) for key in SCHEDULER_KEYS):
        raise RuntimeError(
            "No scheduler allocation was detected. Run inside your assigned compute job. "
            "For another job manager or an approved dedicated compute allocation, "
            "pass --allocation-confirmed explicitly; do not run on a login node."
        )


def collect_report(root: Path | None = None, allocation_confirmed: bool = False) -> dict:
    """Return JSON-serializable diagnostics, including errors, without CPU fallback."""
    root = (root or kit_root()).resolve()
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "ok": False,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "allocation": allocation_environment(),
        "allocation_confirmed_explicitly": allocation_confirmed,
        "versions": {},
        "cuda_test": {"passed": False, "description": "small random CUDA matrix forward/backward"},
        "errors": [],
    }
    try:
        require_allocation(allocation_confirmed)
        if sys.platform != "linux":
            raise RuntimeError("The training runner requires Linux with NVIDIA CUDA.")
        if platform.python_implementation() != "CPython" or not (3, 10) <= sys.version_info[:2] <= (3, 12):
            raise RuntimeError("Use CPython 3.10-3.12 (3.11 recommended).")
        expected_venv = root / ".venv-training"
        if Path(sys.prefix).resolve() != expected_venv.resolve() or sys.prefix == sys.base_prefix:
            raise RuntimeError("Use this kit's .venv-training/bin/python; run toolkit/setup_server.sh first.")
        cfg = (expected_venv / "pyvenv.cfg").read_text(encoding="utf-8").lower()
        if "include-system-site-packages = true" in cfg:
            raise RuntimeError("The training venv must not include system site packages.")
        for package, expected in PINNED_VERSIONS.items():
            actual = importlib.metadata.version(package)
            report["versions"][package] = actual
            if actual != expected:
                raise RuntimeError(f"{package} is {actual}; expected {expected}. Run setup_server.sh.")

        import torch
        import torchaudio
        for module in (torch, torchaudio):
            if not Path(module.__file__).resolve().is_relative_to(expected_venv.resolve()):
                raise RuntimeError(f"{module.__name__} was imported from outside the isolated training venv.")
        report["torch_cuda_runtime"] = torch.version.cuda
        report["cudnn_version"] = torch.backends.cudnn.version()
        report["torchaudio_backends"] = torchaudio.list_audio_backends()
        if "soundfile" not in report["torchaudio_backends"]:
            raise RuntimeError("torchaudio's soundfile backend is required by the official trainer.")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; CPU training is refused. Check the allocated GPU and driver.")
        count = torch.cuda.device_count()
        report["cuda_visible_device_count"] = count
        if count != 1:
            raise RuntimeError(
                f"Expected one scheduler-assigned visible GPU, found {count}. Request one GPU and "
                "preserve the scheduler's CUDA_VISIBLE_DEVICES; this trainer does not use DDP."
            )
        properties = torch.cuda.get_device_properties(0)
        report["gpu"] = {
            "logical_device": 0,
            "name": properties.name,
            "total_memory_bytes": properties.total_memory,
            "compute_capability": [properties.major, properties.minor],
        }
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10, check=False,
            )
            report["nvidia_driver_versions"] = sorted(set(result.stdout.splitlines()))
        except (OSError, subprocess.TimeoutExpired) as exc:
            report["nvidia_smi_note"] = str(exc)
        # A genuine GPU operation exercises CUDA kernels and autograd using random
        # tensors only. It is environment validation, not model-quality evidence.
        with torch.cuda.device(0):
            left = torch.randn(256, 256, device="cuda", requires_grad=True)
            right = torch.randn(256, 256, device="cuda", requires_grad=True)
            loss = (left @ right).square().mean()
            loss.backward()
            torch.cuda.synchronize()
            if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(left.grad).all()):
                raise RuntimeError("CUDA forward/backward produced non-finite values.")
            report["cuda_test"].update(passed=True, loss=float(loss.detach().cpu()))
            del left, right, loss
            torch.cuda.empty_cache()
        report["ok"] = True
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report["error_detail"] = traceback.format_exc()
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write JSON diagnostics to this new file")
    parser.add_argument("--allocation-confirmed", action="store_true", help="confirm an approved compute allocation for an unrecognized job manager")
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error("--output already exists; choose a new report filename")
    report = collect_report(allocation_confirmed=args.allocation_confirmed)
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(payload)
    print(payload, end="")
    return 0 if report["ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())

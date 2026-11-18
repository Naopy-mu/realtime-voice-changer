#!/usr/bin/env python3
"""Run the pinned official Beatrice trainer in an isolated, allocated CUDA job.

Use --check-only first to inspect the complete generated configuration without
importing torch, writing output, or starting GPU work. Smoke runs validate the
pipeline only; neither losses nor held-out target clips establish voice quality.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import subprocess
import sys
import time
import uuid
import wave

SOURCE_REVISION = "f34836de014b86956096878aecb8d3b17feaaa0b"
SOURCE_SHA256 = "c191a4fabdb63730b749fc2fbbe27384223fc27862a06a0d9db713bdee688e83"
SOURCE_PATH = "upstream/beatrice_trainer/__main__.py"
ASSET_PATH_KEYS = (
    "phone_extractor_file", "pitch_estimator_file", "pretrained_file",
    "in_ir_wav_dir", "in_noise_wav_dir", "in_test_wav_dir",
)
CHECKPOINT_RE = re.compile(r"checkpoint_train_(\d{8})\.pt\.gz$")
SHA256_RE = re.compile(r"[0-9a-f]{64}$")


class ValidationError(ValueError):
    pass


def kit_root() -> Path:
    return Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValidationError(f"Expected a nonempty relative POSIX path: {relative!r}")
    pure = PurePosixPath(relative)
    if pure.is_absolute() or PureWindowsPath(relative).drive or any(
            not part or part in (".", "..") or ":" in part or part.rstrip(" .") != part
            for part in relative.split("/")):
        raise ValidationError(f"Unsafe relative path: {relative!r}")
    destination = root / Path(*pure.parts)
    for parent in (destination, *destination.parents):
        reject_link(parent)
        if parent == root:
            break
    resolved = destination.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValidationError(f"Path escapes the kit: {relative!r}")
    return resolved


def reject_link(path: Path) -> None:
    attributes = getattr(path.lstat(), "st_file_attributes", 0) if path.exists() else 0
    if path.is_symlink() or attributes & 0x400:
        raise ValidationError(f"Symlink/reparse path refused: {path}")


def regular_files(directory: Path, exclude_git: bool = False) -> set[Path]:
    result = set()
    reject_link(directory)
    for path in directory.rglob("*"):
        if exclude_git and ".git" in path.relative_to(directory).parts:
            continue
        reject_link(path)
        if path.is_file():
            result.add(path.resolve())
    return result


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValidationError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValidationError(f"Expected a JSON object in {path}")
    return value


def checked_hash(path: Path, expected: str) -> None:
    if not isinstance(expected, str) or not SHA256_RE.fullmatch(expected):
        raise ValidationError(f"Missing or invalid SHA256 for {path}")
    if path.is_symlink() or not path.is_file():
        raise ValidationError(f"Expected a regular, prepared file: {path}")
    if sha256_file(path) != expected:
        raise ValidationError(f"SHA256 mismatch: {path}")


def verify_upstream(root: Path) -> dict:
    report_path = root / "upstream_source_report.json"
    report = read_json(report_path)
    revision = report.get("revision", report.get("source_revision"))
    if revision != SOURCE_REVISION or report.get("source_sha256") != SOURCE_SHA256:
        raise ValidationError("The source report does not identify the pinned official trainer.")
    checked_hash(safe_path(root, SOURCE_PATH), SOURCE_SHA256)
    entries = report.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValidationError("Source report has no verified file list; run prepare_sources.py first.")
    expected = set()
    for item in entries:
        if not isinstance(item, dict):
            raise ValidationError("Invalid source-report file entry.")
        relative = item.get("path", "")
        if not isinstance(relative, str) or not relative.startswith("upstream/") or ".git" in PurePosixPath(relative).parts:
            raise ValidationError(f"Unexpected source-report path: {relative!r}")
        path = safe_path(root, relative)
        if path in expected:
            raise ValidationError(f"Duplicate source-report file: {relative}")
        checked_hash(path, item.get("sha256"))
        if "size" in item and path.stat().st_size != item["size"]:
            raise ValidationError(f"Size mismatch: {relative}")
        expected.add(path)
    upstream = root / "upstream"
    actual = regular_files(upstream, exclude_git=True)
    if actual != expected:
        raise ValidationError("Upstream files differ from the verified report (extra or missing files).")
    if not (upstream / ".git").is_dir():
        raise ValidationError("Missing upstream/.git repository-root locator; run prepare_sources.py.")
    reject_link(upstream / ".git")
    return {"revision": revision, "source_sha256": SOURCE_SHA256,
            "report_sha256": sha256_file(report_path), "verified_file_count": len(expected)}


def verify_dataset(root: Path) -> dict:
    manifest_path = root / "data" / "manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("schema_version") != 1 or manifest.get("complete") is not True:
        raise ValidationError("Dataset manifest must be a complete schema_version=1 preparation report.")
    if manifest.get("corpus_id") != "kokage-mono-ita-v5" or manifest.get("speaker_id") != "kokage_mono":
        raise ValidationError("Expected the selected kokage-mono-ita-v5 corpus and kokage_mono speaker.")
    clips = manifest.get("clips")
    if not isinstance(clips, list) or len(clips) != 424:
        raise ValidationError("Expected the selected corpus's 424 clips (404 train / 20 heldout).")
    prepared = {"train": set(), "heldout": set()}
    source_hashes = {"train": set(), "heldout": set()}
    prepared_hashes = {"train": set(), "heldout": set()}
    ids = set()
    for clip in clips:
        if not isinstance(clip, dict):
            raise ValidationError("Invalid dataset clip entry.")
        split = clip.get("split")
        if split not in prepared:
            raise ValidationError(f"Unknown clip split: {split!r}")
        if not clip.get("id") or clip["id"] in ids:
            raise ValidationError("Dataset clip identifiers must be present and unique.")
        ids.add(clip["id"])
        info = clip.get("prepared", {})
        if not isinstance(info, dict) or not isinstance(clip.get("source"), dict):
            raise ValidationError("Invalid source/prepared dataset clip entry.")
        relative = info.get("path", "")
        path = safe_path(manifest_path.parent, relative)
        parts = PurePosixPath(relative).parts
        if len(parts) != 3 or parts[:2] != (split, "kokage_mono") or path.suffix != ".wav":
            raise ValidationError(f"Unexpected selected-corpus path: {relative!r}")
        if path in prepared[split]:
            raise ValidationError(f"Duplicate dataset path: {relative}")
        checked_hash(path, info.get("sha256"))
        source_sha = clip.get("source", {}).get("sha256")
        if not isinstance(source_sha, str) or not SHA256_RE.fullmatch(source_sha):
            raise ValidationError(f"Missing source SHA256: {clip['id']}")
        try:
            with wave.open(str(path), "rb") as audio:
                actual_format = (audio.getframerate(), audio.getnchannels(), audio.getsampwidth(), audio.getcomptype())
                frames = audio.getnframes()
        except (OSError, wave.Error) as exc:
            raise ValidationError(f"Cannot read prepared WAV {path}: {exc}") from exc
        if actual_format != (24000, 1, 2, "NONE") or frames <= 0:
            raise ValidationError(f"Expected nonempty 24kHz mono PCM16 WAV: {relative}")
        declared = info.get("format", {})
        if (declared.get("sample_rate"), declared.get("channels"), declared.get("sample_width_bytes"), declared.get("frames")) != (24000, 1, 2, frames):
            raise ValidationError(f"Prepared WAV header differs from manifest: {relative}")
        prepared[split].add(path)
        source_hashes[split].add(source_sha)
        prepared_hashes[split].add(info["sha256"])
    if tuple(len(prepared[key]) for key in ("train", "heldout")) != (404, 20):
        raise ValidationError("Dataset split must contain exactly 404 train and 20 heldout clips.")
    if source_hashes["train"] & source_hashes["heldout"] or prepared_hashes["train"] & prepared_hashes["heldout"]:
        raise ValidationError("Identical audio occurs in both train and heldout splits.")
    for split, paths in prepared.items():
        base = root / "data" / split
        actual = regular_files(base)
        if actual != paths:
            raise ValidationError(f"Unexpected or missing files in data/{split}; training with extra audio is refused.")
    return {"corpus_id": manifest.get("corpus_id"), "manifest_sha256": sha256_file(manifest_path),
            "source_archive": manifest.get("source_archive"), "train_clips": 404, "heldout_clips": 20,
            "train_path": "data/train", "reserved_target_path": "data/heldout",
            "heldout_usage": "reserved target references; not passed to trainer or scored automatically"}


def build_config(root: Path, output: Path, args: argparse.Namespace) -> dict:
    config = read_json(root / "upstream" / "assets" / "default_config.json")
    config.update(batch_size=args.batch_size, num_workers=args.workers,
                  n_steps=args.steps if args.steps is not None else (20 if args.smoke else 10000),
                  warmup_steps=args.warmup_steps,
                  save_interval=args.save_interval or (20 if args.smoke else 2000),
                  evaluation_interval=args.evaluation_interval or (20 if args.smoke else 2000),
                  data_dir=str((root / "data" / "train").resolve()), out_dir=str(output.resolve()))
    for key in ASSET_PATH_KEYS:
        value = config.get(key)
        if not isinstance(value, str):
            raise ValidationError(f"Pinned default configuration requires {key}.")
        asset = safe_path(root / "upstream", value)
        if not asset.exists():
            raise ValidationError(f"Missing upstream asset: {value}")
        config[key] = str(asset)
    for key in ("in_ir_wav_dir", "in_noise_wav_dir", "in_test_wav_dir"):
        directory = Path(config[key])
        if not directory.is_dir() or not any(p.suffix.lower() in (".wav", ".flac") for p in directory.rglob("*")):
            raise ValidationError(f"Upstream audio assets are missing: {directory}")
    if Path(config["in_test_wav_dir"]) != (root / "upstream" / "assets" / "test").resolve():
        raise ValidationError("Evaluation must use upstream public source voices in assets/test.")
    return config


def saved_steps(output: Path) -> int:
    values = [int(match.group(1)) for path in output.glob("checkpoint_train_*.pt.gz")
              if (match := CHECKPOINT_RE.fullmatch(path.name))]
    return max(values, default=0)


def comparable_config(config: dict) -> dict:
    return {key: value for key, value in config.items()
            if key not in (*ASSET_PATH_KEYS, "data_dir", "out_dir", "n_steps")}


def validate_output(output: Path, resume: bool, identity: dict, config: dict, mode: str) -> None:
    reject_link(output)
    if not output.exists():
        if resume:
            raise ValidationError("--resume requires an existing run and checkpoint_latest.pt.gz.")
        return
    if not resume:
        raise ValidationError(f"Output already exists: {output}. Choose --output-name or explicitly --resume.")
    if not output.is_dir():
        raise ValidationError("--resume requires an existing run directory.")
    # The official trainer writes several fixed filenames when resuming.
    # Refuse aliased files/directories before allowing it to write anything.
    regular_files(output)
    if not (output / "checkpoint_latest.pt.gz").is_file():
        raise ValidationError("--resume requires checkpoint_latest.pt.gz in the selected output.")
    previous = read_json(output / "runner_metadata.json")
    if previous.get("identity") != identity or previous.get("mode") != mode:
        raise ValidationError("Resume identity differs: dataset, pinned source, or smoke/main mode changed.")
    if previous.get("training_hyperparameters") != comparable_config(config):
        raise ValidationError("Resume hyperparameters changed. Retain the previous settings; only --steps may increase.")
    if config["n_steps"] <= saved_steps(output):
        raise ValidationError("--steps is a total target and must exceed the latest saved step when resuming.")
    latest_step = saved_steps(output)
    if not latest_step or sha256_file(output / "checkpoint_latest.pt.gz") != sha256_file(
            output / f"checkpoint_train_{latest_step:08d}.pt.gz"):
        raise ValidationError("Latest checkpoint differs from the highest saved step; review this run before resuming.")


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="20-step pipeline check; not a quality demonstration")
    parser.add_argument("--check-only", action="store_true", help="verify all file hashes and print config; no torch, writes, or GPU work")
    parser.add_argument("--resume", action="store_true", help="explicitly resume the selected run; --steps is the new total target")
    parser.add_argument("--output-name", help="new run directory below output/ (default smoke or main)")
    parser.add_argument("--steps", type=int, help="total training steps (default 20 smoke / 10000 main)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=5000)
    parser.add_argument("--save-interval", type=int)
    parser.add_argument("--evaluation-interval", type=int)
    parser.add_argument("--allocation-confirmed", action="store_true", help="confirm approved compute allocation for an unrecognized job manager")
    args = parser.parse_args(argv)
    for name in ("steps", "batch_size", "warmup_steps", "save_interval", "evaluation_interval"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.workers < 0:
        parser.error("--workers must be zero or more")
    args.output_name = args.output_name or ("smoke" if args.smoke else "main")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.output_name):
        parser.error("--output-name must contain 1-80 letters, digits, underscores or hyphens")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = kit_root()
    try:
        identity = {"dataset": verify_dataset(root), "upstream": verify_upstream(root)}
        output = safe_path(root, f"output/{args.output_name}")
        config = build_config(root, output, args)
        mode = "smoke" if args.smoke else "main"
        validate_output(output, args.resume, identity, config, mode)
        plan = {"mode": mode, "resume": args.resume, "output": f"output/{args.output_name}",
                "identity": identity, "training_config": config,
                "quality_assessment": "not performed; smoke validates execution only; listen to real conversions after main training"}
        print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
        if args.check_only:
            return 0
        # Import locally because isolated Python (-I) deliberately excludes the
        # script directory from sys.path. --help and --check-only need no torch.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import preflight
        preflight.require_allocation(args.allocation_confirmed)
        output.mkdir(parents=True, exist_ok=args.resume)
        lock = output / ".training.lock"
        try:
            lock_fd = os.open(str(lock), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as exc:
            raise ValidationError("Run is locked. Verify no job is active before removing a stale .training.lock.") from exc
        with os.fdopen(lock_fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"pid": os.getpid(), "allocation": preflight.allocation_environment()}))
    except (ValidationError, OSError, RuntimeError, TypeError, KeyError) as exc:
        print(f"Training refused: {exc}", file=sys.stderr)
        return 2

    started = time.monotonic()
    attempt_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    attempt = output / "attempts" / attempt_id
    metadata = {"schema_version": 1, "attempt_id": attempt_id, "mode": mode, "resume": args.resume,
                "identity": identity, "training_hyperparameters": comparable_config(config),
                "paths": {"output": output.relative_to(root).as_posix(), "config": (attempt / "config.json").relative_to(root).as_posix()},
                "requested_total_steps": config["n_steps"], "saved_steps_before": saved_steps(output),
                "started_at_utc": datetime.now(timezone.utc).isoformat(), "status": "preflight",
                "quality_assessment": plan["quality_assessment"], "trainer_exit_code": None}
    process = None
    result_code = 4
    try:
        attempt.mkdir(parents=True)
        config_path = attempt / "config.json"
        write_json(config_path, config)
        report = preflight.collect_report(root, args.allocation_confirmed)
        write_json(attempt / "preflight.json", report)
        metadata["environment"] = report
        if not report["ok"]:
            metadata["status"] = "preflight_failed"
            raise RuntimeError("CUDA preflight failed: " + "; ".join(report["errors"]))
        command = [sys.executable, "-I", "-u", str((root / SOURCE_PATH).resolve()), "-c", str(config_path.resolve())]
        if args.resume:
            command.append("--resume")
        metadata["command_relative_to_kit"] = [".venv-training/bin/python", "-I", "-u", SOURCE_PATH, "-c", metadata["paths"]["config"]] + (["--resume"] if args.resume else [])
        metadata["status"] = "running"
        write_json(attempt / "metadata.json", metadata)
        write_json(output / "runner_metadata.json", metadata)
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment.pop("PYTHONHOME", None)
        environment["PYTHONNOUSERSITE"] = "1"
        with (attempt / "console.log").open("x", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=root / "upstream", env=environment,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace", bufsize=1)
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            return_code = process.wait()
        metadata["trainer_exit_code"] = return_code
        final_checkpoint = output / f"checkpoint_train_{config['n_steps']:08d}.pt.gz"
        final_export = output / f"paraphernalia_train_{config['n_steps']:08d}"
        if return_code == 0 and final_checkpoint.is_file() and final_export.is_dir():
            metadata["status"] = "completed_smoke" if args.smoke else "completed_training"
            result_code = 0
        else:
            metadata["status"] = "trainer_failed" if return_code else "missing_final_artifacts"
            metadata["error"] = f"Trainer exit={return_code}; required final checkpoint/export not confirmed."
    except KeyboardInterrupt:
        metadata["status"] = "interrupted"
        result_code = 130
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        metadata["trainer_exit_code"] = process.returncode if process else None
    except Exception as exc:
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        if metadata["status"] != "preflight_failed":
            metadata["status"] = "runner_failed"
        print(metadata["error"], file=sys.stderr)
    finally:
        metadata.update(finished_at_utc=datetime.now(timezone.utc).isoformat(),
                        wall_seconds=round(time.monotonic() - started, 3),
                        saved_steps_after=saved_steps(output), runner_exit_code=result_code)
        try:
            write_json(attempt / "metadata.json", metadata)
            write_json(output / "runner_metadata.json", metadata)
        finally:
            lock.unlink(missing_ok=True)
    print(f"{metadata['status']}: {output.relative_to(root).as_posix()} (exit {result_code})")
    return result_code


if __name__ == "__main__":
    raise SystemExit(main())

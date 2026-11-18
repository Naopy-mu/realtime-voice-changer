"""Bounded, reproducible import of the privately acquired Kokage Mono ITA corpus.

No archive paths are extracted. Audio is only resampled and quantized; quiet
clips and quality flags never cause automatic exclusion. No microphone is used.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import stat
import sys
import wave
import zipfile
import zlib

import numpy as np
from scipy import __version__ as SCIPY_VERSION
from scipy.signal import resample_poly


REPO_ROOT = Path(__file__).resolve().parents[2]
WORK_ROOT = REPO_ROOT / "training" / "work"
CORPUS_ID = "kokage-mono-ita-v5"
ARCHIVE_SHA256 = "798130d4acd44d1cf3a37397b0d643390f0174026a883e8b2728b297e68363f6"
CREDIT = "学習元音声：きみのともだち（ITAコーパスを読み上げたもの）"
TERMS_URL = "https://oyasumi-zutto.com/規約について/規約：itaコーパス・manaコーパス読み上げ音声/"
SOURCE_URL = "https://booth.pm/ja/items/7273556"
EXPECTED_IDS = tuple(
    [f"EMOTION100_{n:03d}" for n in range(1, 101)]
    + [f"RECITATION324_{n:03d}" for n in range(1, 325)]
)
EXPECTED_ID_SET = frozenset(EXPECTED_IDS)
SPLIT_SEED = "kokage-mono-ita-v5-holdout-v1:"
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
MAX_ENTRIES = 1024
MAX_MEMBER_BYTES = 32 * 1024 * 1024
MAX_TEXT_BYTES = 1024 * 1024
MAX_EXPANDED_BYTES = 512 * 1024 * 1024
MAX_COMPRESSION_RATIO = 200
MAX_DURATION_SECONDS = 120


class CorpusError(ValueError):
    """An input failed validation; it must not be used for training."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def decode_member_name(info: zipfile.ZipInfo) -> str:
    # The official Windows ZIP has CP932 names without the UTF-8 flag. Python
    # initially decodes these bytes as CP437; audio IDs themselves are ASCII.
    name = info.orig_filename
    if not info.flag_bits & 0x800:
        try:
            name = name.encode("cp437").decode("cp932")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return name


def _safe_name(name: str) -> None:
    if (not name or "\\" in name or ":" in name or "\x00" in name
            or any(ord(c) < 32 for c in name)):
        raise CorpusError(f"Unsafe ZIP path: {name!r}")
    path = PurePosixPath(name)
    if path.is_absolute() or any(p in ("", ".", "..") for p in name.rstrip("/").split("/")):
        raise CorpusError(f"Unsafe ZIP path: {name!r}")
    if any(p.endswith((" ", ".")) for p in path.parts):
        raise CorpusError(f"Unsafe ZIP path: {name!r}")


def _scan_zip(archive: zipfile.ZipFile) -> tuple[dict, list, list]:
    entries = archive.infolist()
    if len(entries) > MAX_ENTRIES:
        raise CorpusError("Too many ZIP entries")
    seen_paths: set[str] = set()
    audio: dict[str, tuple[zipfile.ZipInfo, str]] = {}
    notices: list[tuple[zipfile.ZipInfo, str]] = []
    excluded: list[dict] = []
    expanded = 0
    for info in entries:
        name = decode_member_name(info)
        _safe_name(name)
        key = name.rstrip("/").casefold()
        if key in seen_paths:
            raise CorpusError(f"Duplicate ZIP path: {name!r}")
        seen_paths.add(key)
        mode = info.external_attr >> 16
        kind = stat.S_IFMT(mode)
        if (stat.S_ISLNK(mode) or info.external_attr & 0x400
                or kind not in (0, stat.S_IFREG, stat.S_IFDIR)):
            raise CorpusError(f"Symlink or special ZIP entry: {name!r}")
        if info.flag_bits & 1:
            raise CorpusError(f"Encrypted ZIP entry: {name!r}")
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise CorpusError(f"Unsupported ZIP compression: {name!r}")
        if info.file_size < 0 or info.file_size > MAX_MEMBER_BYTES:
            raise CorpusError(f"Oversized ZIP member: {name!r}")
        expanded += info.file_size
        if expanded > MAX_EXPANDED_BYTES:
            raise CorpusError("Oversized expanded ZIP")
        if info.file_size > MAX_COMPRESSION_RATIO * max(1, info.compress_size):
            raise CorpusError(f"Excessive ZIP compression ratio: {name!r}")
        if info.is_dir():
            if info.file_size:
                raise CorpusError(f"Nonempty ZIP directory: {name!r}")
            continue
        member = PurePosixPath(name)
        if member.suffix.lower() == ".wav":
            clip_id = member.stem
            if clip_id not in EXPECTED_ID_SET:
                raise CorpusError(f"Unexpected audio ID: {name!r}")
            if clip_id in audio:
                raise CorpusError(f"Duplicate audio ID: {clip_id}")
            audio[clip_id] = (info, name)
        elif member.suffix.lower() == ".txt":
            if info.file_size > MAX_TEXT_BYTES:
                raise CorpusError(f"Oversized notice: {name!r}")
            notices.append((info, name))
        else:
            excluded.append({"archive_member": name, "reason": "non_audio_non_text"})
    missing = sorted(EXPECTED_ID_SET - audio.keys())
    if missing:
        raise CorpusError(f"Missing {len(missing)} expected audio files: {', '.join(missing[:5])}")
    return audio, notices, excluded


def _read_bounded(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
    with archive.open(info, "r") as handle:
        data = handle.read(MAX_MEMBER_BYTES + 1)
    if len(data) != info.file_size or len(data) > MAX_MEMBER_BYTES:
        raise CorpusError(f"ZIP member length mismatch: {info.filename!r}")
    return data


def decode_wav(data: bytes, name: str) -> tuple[np.ndarray, dict]:
    try:
        with wave.open(io.BytesIO(data), "rb") as handle:
            fmt = {"sample_rate": handle.getframerate(), "channels": handle.getnchannels(),
                   "sample_width_bytes": handle.getsampwidth(), "encoding": "PCM_S16LE",
                   "frames": handle.getnframes()}
            if (fmt["sample_rate"] != 48000 or fmt["channels"] != 1
                    or fmt["sample_width_bytes"] != 2 or handle.getcomptype() != "NONE"):
                raise CorpusError(f"Expected 48 kHz mono PCM16 WAV: {name}")
            if not 0 < fmt["frames"] <= 48000 * MAX_DURATION_SECONDS:
                raise CorpusError(f"Empty or oversized WAV duration: {name}")
            raw = handle.readframes(fmt["frames"])
            if len(raw) != fmt["frames"] * 2:
                raise CorpusError(f"Truncated WAV: {name}")
    except (wave.Error, EOFError, OverflowError) as exc:
        raise CorpusError(f"Invalid or unsupported WAV ({name}): {exc}") from exc
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if not np.isfinite(samples).all():
        raise CorpusError(f"Nonfinite audio: {name}")
    return samples, fmt


def metrics(samples: np.ndarray, rate: int) -> dict:
    if samples.size == 0 or not np.isfinite(samples).all():
        raise CorpusError("Empty or nonfinite audio in quality analysis")
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples * samples)))
    return {"frames": int(samples.size), "duration_seconds": samples.size / rate,
            "peak": peak, "peak_dbfs": float(20 * np.log10(peak)) if peak else None,
            "rms": rms, "rms_dbfs": float(20 * np.log10(rms)) if rms else None,
            "dc_offset": float(np.mean(samples)),
            "clipping_count": int(np.count_nonzero((samples <= -1.0) | (samples >= 32767 / 32768))),
            "zero_sample_count": int(np.count_nonzero(samples == 0))}


def quality_flags(measured: dict) -> list[str]:
    flags = []
    if measured["peak"] == 0:
        flags.append("all_zero")
    if measured["duration_seconds"] < 0.5:
        flags.append("duration_lt_0_5s")
    if measured["duration_seconds"] > 20:
        flags.append("duration_gt_20s")
    if measured["peak"] > 10 ** (-1 / 20):
        flags.append("peak_gt_minus_1_dbfs")
    if measured["rms"] < 10 ** (-45 / 20):
        flags.append("rms_lt_minus_45_dbfs")
    if abs(measured["dc_offset"]) > 0.01:
        flags.append("abs_dc_gt_0_01")
    if measured["clipping_count"]:
        flags.append("full_scale_samples")
    return flags


def choose_heldout(clip_ids=EXPECTED_IDS) -> frozenset[str]:
    clip_ids = tuple(clip_ids)
    result = []
    for prefix, count in (("EMOTION100_", 5), ("RECITATION324_", 15)):
        group = [name for name in clip_ids if name.startswith(prefix)]
        group.sort(key=lambda name: (sha256((SPLIT_SEED + name).encode("ascii")), name))
        result.extend(group[:count])
    return frozenset(result)


def _pcm16_wav(samples: np.ndarray) -> tuple[bytes, np.ndarray, int]:
    if not np.isfinite(samples).all():
        raise CorpusError("Nonfinite resampled audio")
    quantized = np.rint(samples * 32768)
    clamped = int(np.count_nonzero((quantized < -32768) | (quantized > 32767)))
    pcm = np.clip(quantized, -32768, 32767).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(pcm.tobytes())
    return out.getvalue(), pcm.astype(np.float64) / 32768, clamped


def _output_path(output: Path) -> Path:
    work = WORK_ROOT.resolve()
    target = output.resolve()
    if not work.is_relative_to(REPO_ROOT.resolve()) or not target.is_relative_to(work) or target == work:
        raise CorpusError(f"Output must be a new subdirectory of {WORK_ROOT}")
    if target.exists():
        raise CorpusError(f"Output already exists; refusing to overwrite: {target}")
    return target


def _aggregate(clips: list[dict], field: str) -> dict:
    measures = [clip[field]["metrics"] for clip in clips]
    frames = sum(m["frames"] for m in measures)
    return {"files": len(measures),
            "total_duration_seconds": sum(m["duration_seconds"] for m in measures),
            "min_duration_seconds": min(m["duration_seconds"] for m in measures),
            "max_duration_seconds": max(m["duration_seconds"] for m in measures),
            "max_peak": max(m["peak"] for m in measures),
            "rms_all_samples": float(np.sqrt(sum(m["rms"] ** 2 * m["frames"] for m in measures) / frames)),
            "max_abs_dc_offset": max(abs(m["dc_offset"]) for m in measures),
            "clipping_count": sum(m["clipping_count"] for m in measures)}


def prepare_corpus(archive_path: Path, output: Path, expected_sha256: str | None = ARCHIVE_SHA256) -> dict:
    archive_path = Path(archive_path)
    output = _output_path(Path(output))
    if not archive_path.is_file() or archive_path.stat().st_size > MAX_ARCHIVE_BYTES:
        raise CorpusError("Missing or oversized source ZIP")
    archive_hash = file_sha256(archive_path)
    if expected_sha256 is not None and archive_hash != expected_sha256.lower():
        raise CorpusError("Source archive SHA256 mismatch")
    try:
        with zipfile.ZipFile(archive_path) as archive:
            audio, notice_members, exclusions = _scan_zip(archive)
            heldout = choose_heldout(audio)
            clips = []
            # Validate all WAV inputs and notice text before creating any output.
            for clip_id in sorted(audio):
                info, name = audio[clip_id]
                data = _read_bounded(archive, info)
                samples, fmt = decode_wav(data, name)
                measured = metrics(samples, 48000)
                clips.append({"id": clip_id, "split": "heldout" if clip_id in heldout else "train",
                              "source": {"archive_member": name, "sha256": sha256(data),
                                         "format": fmt, "metrics": measured},
                              "source_flags": quality_flags(measured)})
            notices = []
            for index, (info, name) in enumerate(sorted(notice_members, key=lambda pair: pair[1]), 1):
                data = _read_bounded(archive, info)
                for encoding in ("utf-8-sig", "cp932"):
                    try:
                        decoded = data.decode(encoding)
                        break
                    except UnicodeDecodeError:
                        continue
                else:
                    raise CorpusError(f"Unsupported notice encoding: {name}")
                notices.append(({"archive_member": name, "source_sha256": sha256(data),
                                 "source_encoding": encoding,
                                 "original_path": f"notices/notice-{index:02d}.original.bin",
                                 "decoded_path": f"notices/notice-{index:02d}.utf8.txt"}, data, decoded))
            # All output names below are generated here, never ZIP member paths.
            output.mkdir(parents=True, exist_ok=False)
            for split in ("train", "heldout"):
                (output / split / "kokage_mono").mkdir(parents=True)
            (output / "notices").mkdir()
            for clip in clips:
                samples, _ = decode_wav(_read_bounded(archive, audio[clip["id"]][0]), clip["id"])
                resampled = resample_poly(samples, 1, 2, window=("kaiser", 5.0), padtype="constant")
                prepared, quantized, clamped = _pcm16_wav(resampled)
                relative = f"{clip['split']}/kokage_mono/{clip['id']}.wav"
                (output / relative).write_bytes(prepared)
                measured = metrics(quantized, 24000)
                clip["prepared"] = {"path": relative, "sha256": sha256(prepared),
                                    "format": {"sample_rate": 24000, "channels": 1,
                                               "sample_width_bytes": 2, "encoding": "PCM_S16LE",
                                               "frames": len(quantized)},
                                    "metrics": measured, "quantization_clamped_samples": clamped}
                clip["prepared_flags"] = quality_flags(measured)
            for metadata, original, decoded in notices:
                (output / metadata["original_path"]).write_bytes(original)
                (output / metadata["decoded_path"]).write_bytes(decoded.encode("utf-8"))
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError, zlib.error) as exc:
        raise CorpusError(f"Invalid ZIP: {exc}") from exc
    flags = Counter(flag for clip in clips for flag in set(clip["source_flags"] + clip["prepared_flags"]))
    manifest = {
        "schema_version": 1, "complete": True, "corpus_id": CORPUS_ID, "speaker_id": "kokage_mono",
        "credit": CREDIT, "terms_url": TERMS_URL,
        "source_archive": {"name": archive_path.name, "sha256": archive_hash,
                           "size_bytes": archive_path.stat().st_size, "official_page": SOURCE_URL},
        "preprocessing": {"operation": "48000_to_24000_resample_poly",
                          "filter": "scipy.signal.resample_poly, Kaiser beta=5.0, constant zero padding",
                          "quantization": "nearest PCM16, saturate to [-32768,32767], no dither",
                          "normalization": False, "denoising": False, "trimming": False,
                          "numpy_version": np.__version__,
                          "scipy_version": SCIPY_VERSION,
                          "flagged_audio_policy": "retain_all; flags are for review, never automatic exclusion"},
        "split": {"method": "lowest SHA256(seed+ASCII clip ID) per category",
                  "seed": SPLIT_SEED, "train_count": len(clips) - len(heldout),
                  "heldout_count": len(heldout), "heldout_ids": sorted(heldout)},
        "notices": [notice[0] for notice in notices], "exclusions": exclusions, "clips": clips,
    }
    report = {"schema_version": 1, "complete": True, "corpus_id": CORPUS_ID,
              "source_archive_sha256": archive_hash, "credit": CREDIT,
              "train_count": manifest["split"]["train_count"], "heldout_count": len(heldout),
              "source": _aggregate(clips, "source"), "prepared": _aggregate(clips, "prepared"),
              "flagged_clip_count": sum(bool(c["source_flags"] or c["prepared_flags"]) for c in clips),
              "flag_counts": dict(sorted(flags.items())), "audio_exclusions": [],
              "quantization_clamped_samples": sum(c["prepared"]["quantization_clamped_samples"] for c in clips),
              "metric_notes": {"scale": "PCM integer / 32768; RMS and DC include silence",
                               "clipping_count": "Count of samples at either PCM16 full-scale endpoint; not proof of audible clipping",
                               "not_measured": ["SNR", "naturalness", "VC quality", "training quality"]}}
    (output / "CREDIT.txt").write_text(CREDIT + "\n" + TERMS_URL + "\n", encoding="utf-8")
    (output / "quality_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # Written last: consumers must require complete=true and this final manifest.
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=REPO_ROOT / "training/incoming/ITA_KokageMono_normal_v5.zip")
    parser.add_argument("--output", type=Path, default=WORK_ROOT / CORPUS_ID)
    parser.add_argument("--expected-sha256", default=ARCHIVE_SHA256)
    args = parser.parse_args()
    if len(args.expected_sha256) != 64 or any(c not in "0123456789abcdefABCDEF" for c in args.expected_sha256):
        parser.error("--expected-sha256 must contain 64 hexadecimal characters")
    try:
        report = prepare_corpus(args.archive, args.output, args.expected_sha256)
    except (CorpusError, OSError) as exc:
        print(f"Corpus preparation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"ok": True, "output": str(args.output.resolve()), "report": report}, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

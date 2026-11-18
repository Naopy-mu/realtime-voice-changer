"""Verify/extract a Beatrice export and exercise the normal CPU IPC engine.

Reads a public test WAV, never opens audio devices, never plays or saves audio,
and never reads or changes active app preferences. Timings exclude audio I/O.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import sys
import time
import tomllib
import wave
import zipfile

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ('phone_extractor.bin', 'pitch_estimator.bin', 'waveform_generator.bin',
           'embedding_setter.bin', 'speaker_embeddings.bin')
IDENTITY_PHONE_SHA256 = '1ce7259a72c695106eaa0d971d60c3c92d77cabed5c2887fbed5667b99d44f6d'


def sha256(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def no_links(path):
    for ancestor in (path, *path.parents):
        if ancestor.is_symlink() or (ancestor.exists() and getattr(ancestor.lstat(), 'st_file_attributes', 0) & 0x400):
            raise ValueError('Symlink/reparse path refused: ' + str(ancestor))


def extract_archive(archive_path, expected_sha256, destination):
    no_links(archive_path)
    no_links(destination)
    if len(expected_sha256) != 64 or sha256(archive_path).lower() != expected_sha256.lower():
        raise ValueError('Archive SHA256 mismatch')
    if destination.exists():
        raise FileExistsError('Choose a NEW extraction directory')
    with zipfile.ZipFile(archive_path) as archive:
        entries = archive.infolist()
        names, prefix = set(), None
        if not 7 <= len(entries) <= 16 or sum(info.file_size for info in entries) > 128 * 1024 * 1024:
            raise ValueError('Unexpected model archive size/count')
        for info in entries:
            name = info.filename
            pure = PurePosixPath(name)
            if (pure.is_absolute() or '\\' in name or ':' in name or '..' in pure.parts
                    or len(pure.parts) != 2 or info.is_dir() or name in names
                    or stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError('Unsafe or duplicate archive path')
            names.add(name)
            prefix = prefix or pure.parts[0]
            if prefix != pure.parts[0]:
                raise ValueError('Expected one model directory')
            basename = pure.parts[1]
            if basename not in WEIGHTS and basename != 'CREDIT.txt' and not basename.lower().endswith(('.toml', '.png')):
                raise ValueError('Unexpected file in inference archive')
        if archive.testzip() is not None:
            raise ValueError('Archive CRC failure')
        destination.mkdir(parents=True, mode=0o700)
        model_dir = destination / prefix
        model_dir.mkdir(mode=0o700)
        for info in entries:
            path = model_dir / PurePosixPath(info.filename).name
            with archive.open(info) as source, path.open('xb') as target:
                shutil.copyfileobj(source, target, 1024 * 1024)
    return model_dir


def measure_cpu(model_dir, input_path, voice_id, pitch_shift, plugin=None):
    import numpy as np
    from scipy.signal import resample_poly
    sys.path.insert(0, str(ROOT / 'src'))
    from engine_beatrice import BeatriceEngine
    with wave.open(str(input_path), 'rb') as handle:
        source_rate, channels, width = handle.getframerate(), handle.getnchannels(), handle.getsampwidth()
        if channels != 1 or width != 2 or handle.getcomptype() != 'NONE':
            raise ValueError('Expected a public mono PCM16 test WAV')
        source = np.frombuffer(handle.readframes(handle.getnframes()), dtype='<i2').astype(np.float32) / 32768
    if len(source) / source_rate > 30:
        raise ValueError('Use a public test sample of at most 30 seconds')
    import math
    divisor = math.gcd(source_rate, 48000)
    audio = resample_poly(source, 48000 // divisor, source_rate // divisor).astype(np.float32)
    toml_paths = list(model_dir.glob('*.toml'))
    if len(toml_paths) != 1:
        raise ValueError('Expected one inference TOML')
    settings = dict(beatrice_model=str(toml_paths[0].resolve()), beatrice_voice=voice_id,
                    pitch_shift=pitch_shift, formant_shift=0., vq_neighbors=0, tail_protection=True)
    if plugin:
        settings['beatrice_plugin'] = str(plugin.resolve())
    started = time.perf_counter()
    engine = BeatriceEngine(settings, chunk_factor=1)
    load_seconds = time.perf_counter() - started
    native_times, ipc_times, outputs = [], [], []
    child = engine._process
    try:
        block = engine.chunk_size
        padded = np.pad(audio, (0, -len(audio) % block))
        started = time.perf_counter()
        for offset in range(0, len(padded), block):
            outputs.append(engine.process(padded[offset:offset + block]))
            native_times.append(engine.last_inference_ms)
            ipc_times.append(engine.last_roundtrip_ms)
        conversion_wall = time.perf_counter() - started
        output = np.concatenate(outputs)
        if not np.isfinite(output).all() or float(np.max(np.abs(output))) < 1e-7:
            raise RuntimeError('Non-finite or silent neural output')
        native, ipc = np.asarray(native_times[20:]), np.asarray(ipc_times[20:])
        if len(native) < 40:
            raise ValueError('Public input is too short for the timing sample')
        def stats(values):
            return dict(mean=float(values.mean()), median=float(np.median(values)),
                        p95=float(np.quantile(values, .95)), maximum=float(values.max()))
        result = dict(engine_load_and_self_test_seconds=load_seconds,
            input_file=str(input_path), input_sha256=sha256(input_path),
            input_audio_seconds=len(audio) / 48000, chunks=len(native_times), warmup_chunks_excluded=20,
            chunk_samples=block, chunk_audio_ms=block / 48,
            native_plugin_inference_ms=stats(native), ipc_roundtrip_ms=stats(ipc),
            full_offline_conversion_wall_seconds=conversion_wall,
            full_offline_realtime_factor=conversion_wall / (len(audio) / 48000),
            output_peak=float(np.max(np.abs(output))), output_rms=float(np.sqrt(np.mean(output ** 2))),
            output_is_finite=True, output_is_nonzero=True,
            output_matches_unconverted_input=bool(np.array_equal(output, padded)),
            host_information=engine.host_info, microphone_opened=False, audio_played=False,
            output_audio_saved=False, acoustic_end_to_end_latency_measured=False,
            timing_scope='CPU plugin inference and application IPC only; excludes capture, audio buffers and playback',
            voice_quality_verified=False)
        engine.reset()
    finally:
        engine.close()
    result['helper_exit_code'] = child.poll()
    result['helper_reader_alive_after_close'] = engine._reader.is_alive()
    if result['helper_exit_code'] != 0 or result['helper_reader_alive_after_close']:
        raise RuntimeError('Normal engine helper did not close cleanly')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--archive', type=Path)
    source.add_argument('--model-dir', type=Path, help='Read an already extracted model without changing it')
    parser.add_argument('--sha256')
    parser.add_argument('--extract-dir', type=Path)
    parser.add_argument('--public-wav', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--plugin', type=Path)
    parser.add_argument('--expected-phone-sha256', help='Optional exact trusted export-manifest phone hash')
    parser.add_argument('--voice-id', type=int, default=0)
    parser.add_argument('--pitch-shift', type=float, default=7.)
    args = parser.parse_args()
    if args.archive and (not args.sha256 or not args.extract_dir):
        parser.error('--archive requires --sha256 and --extract-dir')
    if args.report.exists():
        raise FileExistsError('Choose a new report filename')
    report = dict(checked_at_utc=datetime.now(timezone.utc).isoformat(), status='checking',
                  archive=str(args.archive) if args.archive else None, expected_archive_sha256=args.sha256,
                  voice_quality_verified=False)
    result_code = 2
    try:
        if args.archive:
            model_dir = extract_archive(args.archive, args.sha256, args.extract_dir)
            report.update(archive_sha256=sha256(args.archive), archive_crc_ok=True)
        else:
            model_dir = args.model_dir
            no_links(model_dir)
            if not model_dir.is_dir():
                raise ValueError('Model directory does not exist')
        tomls = list(model_dir.glob('*.toml'))
        if len(tomls) != 1:
            raise ValueError('Expected one TOML')
        config = tomllib.loads(tomls[0].read_text(encoding='utf-8'))
        if config.get('model', {}).get('version') != '2.0.0-rc.0' or str(args.voice_id) not in config.get('voice', {}):
            raise ValueError('Unsupported model version or missing voice ID')
        for name in WEIGHTS:
            if not (model_dir / name).is_file() or (model_dir / name).stat().st_size < 32:
                raise ValueError('Missing model weights')
        report.update(model_directory=str(model_dir), model_version=config['model']['version'],
                      voice_ids=list(config['voice']), voice_id=args.voice_id,
                      weight_sha256={name: sha256(model_dir / name) for name in WEIGHTS})
        if (args.expected_phone_sha256 and report['weight_sha256']['phone_extractor.bin'] != args.expected_phone_sha256.lower()):
            raise ValueError('Phone binary differs from the trusted export manifest')
        report['trusted_phone_sha256_verified'] = bool(args.expected_phone_sha256)
        report['credit_file_present'] = (model_dir / 'CREDIT.txt').is_file()
        report['phone_matches_cpu_identity_export'] = report['weight_sha256']['phone_extractor.bin'] == IDENTITY_PHONE_SHA256
        report['cpu_offline'] = measure_cpu(model_dir, args.public_wav, args.voice_id, args.pitch_shift, args.plugin)
        report['status'] = 'verified_format_and_offline_cpu_conversion'
        result_code = 0
    except Exception as exc:
        report.update(status='failed', error=type(exc).__name__ + ': ' + str(exc))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return result_code


if __name__ == '__main__':
    raise SystemExit(main())

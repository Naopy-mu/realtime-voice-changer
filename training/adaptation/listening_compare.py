"""Render a private, offline A/B pair from held-out source recordings."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from source_head import BINS, no_links, read_json, relative_file, sha256

RATE = 48000
STATUS = 'experimental_head_exported_listening_required'


def checked_path(path, within):
    path = path.absolute()
    no_links(path)
    resolved = path.resolve()
    if resolved == within or not resolved.is_relative_to(within):
        raise ValueError(f'Path must be inside {within}')
    return resolved


def selected_inputs(manifest_path, report, count):
    manifest = read_json(manifest_path)
    inputs = report['inputs']
    if sha256(manifest_path) != inputs['source_manifest_sha256']:
        raise ValueError('Recording manifest no longer matches the completed adaptation')
    original_holdout = set(inputs['heldout_ids'])
    effective_holdout = set(report['effective_split_ids']['heldout_ids'])
    used = set(inputs['fit_ids']) | set(inputs['validation_ids'])
    if not effective_holdout <= original_holdout or used & original_holdout:
        raise ValueError('Inconsistent held-out split in adaptation report')
    matches = sorted((row for row in manifest['utterances']
                      if row['id'] in effective_holdout and row['split'] == 'heldout'
                      and row['status'] == 'accepted'), key=lambda row: row['id'])
    if len(matches) < count or len({row['id'] for row in matches}) != len(matches):
        raise ValueError('Not enough unique held-out recordings for comparison')
    entries = {entry['id']: entry for entry in inputs['entries'] if entry['split'] == 'heldout'}
    takes = []
    for row in matches[:count]:
        recorded = row['source']
        path = relative_file(manifest_path.parent, recorded['path'])
        if path.stat().st_size > RATE * 30 * 2 + 4096:
            raise ValueError('Held-out WAV exceeds the allowed size')
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != recorded['sha256'] or digest != entries[row['id']]['source_sha256']:
            raise ValueError('Held-out WAV digest differs from the checked manifest')
        with wave.open(io.BytesIO(payload), 'rb') as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (RATE, 1, 2, 'NONE'):
                raise ValueError('Expected 48 kHz mono PCM16 input')
            frames = wav.getnframes()
            if not .7 * RATE <= frames <= 30 * RATE:
                raise ValueError('Unexpected held-out duration')
            pcm = wav.readframes(frames)
        samples = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0
        if len(samples) != frames or not np.any(samples):
            raise ValueError('Incomplete or silent held-out input')
        takes.append((row['id'], digest, samples))
    return takes


def model_pair(base, adapted, report):
    base_toml, adapted_toml = list(base.glob('*.toml')), list(adapted.glob('*.toml'))
    if len(base_toml) != 1 or len(adapted_toml) != 1 or base_toml[0].name != adapted_toml[0].name:
        raise ValueError('Expected corresponding inference TOML files')
    hashes = report['baseline_bundle_hashes']
    for name in (*BINS, base_toml[0].name):
        first, second = base / name, adapted / name
        no_links(first)
        no_links(second)
        if any(not path.is_file() or not 0 < path.stat().st_size <= 128 * 1024 * 1024
               for path in (first, second)):
            raise ValueError('Invalid inference file: ' + name)
        expected = report['experimental_bundle_phone_sha256'] if name == 'phone_extractor.bin' else hashes[name]
        if sha256(first) != hashes[name] or sha256(second) != expected:
            raise ValueError('Inference file differs from the completed adaptation: ' + name)
    return base_toml[0], adapted_toml[0]


def render(model, plugin, takes, pitch_shift, engine_factory):
    settings = dict(beatrice_model=str(model), beatrice_plugin=str(plugin), beatrice_voice=0,
                    pitch_shift=pitch_shift, formant_shift=0.0, vq_neighbors=0,
                    tail_protection=True)
    engine = engine_factory(settings, chunk_factor=1)
    results = []
    try:
        if engine.sample_rate != RATE or engine.chunk_size != 624:
            raise RuntimeError('Expected the normal 13 ms Beatrice stream format')
        block = engine.chunk_size
        for _, _, source in takes:
            engine.reset()
            keep_length = len(source) + RATE // 4
            padded = np.pad(source, (0, keep_length - len(source) + (-keep_length % block)))
            result = np.concatenate([engine.process(padded[i:i + block])
                                    for i in range(0, len(padded), block)])[:keep_length]
            if result.shape != (keep_length,) or not np.isfinite(result).all() or not np.any(result):
                raise RuntimeError('Unexpected neural conversion output')
            results.append(result)
    finally:
        engine.close()
    return results


def stats(samples):
    return dict(peak=float(np.max(np.abs(samples))),
                rms=float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))))


def wav_bytes(samples, gain):
    buffer = io.BytesIO()
    pcm = np.rint(samples * gain * 32768).astype('<i2')
    with wave.open(buffer, 'wb') as wav:
        wav.setparams((1, 2, RATE, len(pcm), 'NONE', 'not compressed'))
        wav.writeframes(pcm.tobytes())
    return buffer.getvalue()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source-manifest', 'adaptation-report', 'base-bundle', 'adapted-bundle', 'plugin', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--pitch-shift', type=float, default=7.0)
    parser.add_argument('--count', type=int, choices=(2, 3), default=3)
    args = parser.parse_args(argv)
    if not math.isfinite(args.pitch_shift) or not -24 <= args.pitch_shift <= 24:
        parser.error('Pitch shift must be finite and between -24 and 24 semitones')
    recordings_root = ROOT / 'training' / 'recordings'
    output_root = ROOT / 'training' / 'output'
    manifest = checked_path(args.source_manifest, recordings_root)
    report = read_json(checked_path(args.adaptation_report, ROOT))
    output = checked_path(args.output, output_root)
    if report.get('status') != STATUS:
        raise ValueError('A successfully exported adaptation is required')
    if output.exists():
        raise FileExistsError('Choose a new comparison output directory')
    base = checked_path(args.base_bundle, ROOT)
    adapted = checked_path(args.adapted_bundle, ROOT)
    plugin = checked_path(args.plugin, ROOT)
    if not plugin.is_file() or plugin.suffix.lower() != '.vst3':
        raise ValueError('Specify the trusted local Beatrice VST3 binary')
    if any(output.is_relative_to(bundle) or bundle.is_relative_to(output) for bundle in (base, adapted)):
        raise ValueError('Use a comparison directory separate from the inference bundles')
    plain_toml, adapted_toml = model_pair(base, adapted, report)
    takes = selected_inputs(manifest, report, args.count)
    sys.path.insert(0, str(ROOT / 'src'))
    from engine_beatrice import BeatriceEngine
    plain = render(plain_toml, plugin, takes, args.pitch_shift, BeatriceEngine)
    corrected = render(adapted_toml, plugin, takes, args.pitch_shift, BeatriceEngine)
    gap = np.zeros(RATE // 2, dtype=np.float32)
    a, b = (np.concatenate([part for clip in clips for part in (clip, gap)][:-1])
            for clips in (plain, corrected))
    if a.shape != b.shape:
        raise RuntimeError('Comparison outputs must retain matching lengths')
    peak = max(stats(a)['peak'], stats(b)['peak'])
    gain = min(1., .98 / peak)
    wavs = {'A-basic.wav': wav_bytes(a, gain), 'B-adapted.wav': wav_bytes(b, gain)}
    result = dict(sample_rate=RATE, voice_id=0, pitch_shift_semitones=args.pitch_shift,
                  formant_shift_semitones=0.0, vq_neighbors=0, tail_protection=True,
                  source_split='heldout', clip_order=[row[0] for row in takes],
                  source_sha256=[row[1] for row in takes],
                  neutral_postroll_seconds=.25, clip_gap_seconds=.5,
                  shared_peak_ceiling_gain=gain, output_before_gain={'A': stats(a), 'B': stats(b)},
                  output_sha256={name: hashlib.sha256(payload).hexdigest() for name, payload in wavs.items()},
                  rendered_seconds=len(a) / RATE, sound_quality_verified=False)
    output.mkdir(parents=True)
    for name, payload in wavs.items():
        with (output / name).open('xb') as handle:
            handle.write(payload)
    with (output / 'comparison.json').open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    print(json.dumps(dict(clips=len(takes), seconds=round(len(a) / RATE, 2), output=str(output))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

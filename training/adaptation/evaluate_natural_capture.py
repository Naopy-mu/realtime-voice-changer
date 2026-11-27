"""Compare natural microphone takes with a separate adapted Beatrice model."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'src'))

from kokage_reference_trial import pcm16
from listening_compare import RATE, STATUS, checked_path, wav_bytes
from reference_metrics import analyze, compare_pairs
from source_head import BINS, no_links, read_json, relative_file, sha256


def candidate_model(bundle, report):
    tomls = list(bundle.glob('*.toml'))
    if len(tomls) != 1:
        raise ValueError('候補モデルにはTOMLが1つ必要です。')
    hashes = report['baseline_bundle_hashes']
    observed = {}
    for name in (*BINS, tomls[0].name):
        path = bundle / name
        no_links(path)
        if not path.is_file() or not 0 < path.stat().st_size <= 128 * 1024 * 1024:
            raise ValueError('候補モデルのファイルを確認してください。' + name)
        expected = report['experimental_bundle_phone_sha256'] if name == 'phone_extractor.bin' else hashes[name]
        observed[name] = sha256(path)
        if observed[name] != expected:
            raise ValueError('候補モデルと学習結果のハッシュが一致しません。' + name)
    return tomls[0], observed


def baseline_settings(path):
    saved = read_json(path)
    if saved.get('engine_type') != 'beatrice':
        raise ValueError('0.3.6のBeatrice設定を指定してください。')
    settings = dict(saved)
    install = Path(settings.get('beatrice_app_dir', path.parent)).resolve()
    for key in ('beatrice_model', 'beatrice_plugin'):
        settings[key] = str((install / saved[key]).resolve(strict=True))
        no_links(Path(settings[key]))
    if (install / 'engines/KoeSwitch-VSTHost/KoeSwitch-VSTHost.exe').is_file():
        settings['beatrice_app_dir'] = str(install)
    return settings


def read_takes(archive, manifest_path, sources, targets, report, split):
    entries = {row['id']: row for row in report['inputs']['entries']}
    identifiers = report['effective_split_ids'][split]
    expected_split = 'heldout' if split == 'heldout_ids' else 'train'
    takes = []
    for key in identifiers:
        row = sources[key]
        entry = entries[key]
        if (row['status'] != 'accepted' or row['split'] != expected_split
                or entry['split'] != expected_split or row['source']['sha256'] != entry['source_sha256']
                or row['target_sha256'] != entry['target_sha256']
                or row['target_sha256'] != targets[key]['prepared']['sha256']):
            raise ValueError('文IDまたは学習時の音声ペアが一致しません。' + key)
        clips = {}
        for track in ('source', 'converted'):
            recorded = row[track]
            path = relative_file(manifest_path.parent, recorded['path'])
            if path.stat().st_size > RATE * 30 * 2 + 4096:
                raise ValueError('録音のファイルが大きすぎます。' + key)
            clips[track] = pcm16(path.read_bytes(), recorded['sha256'])
        reference = targets[key]['source']
        member = archive.getinfo(reference['archive_member'])
        if member.file_size > RATE * 30 * 2 + 4096:
            raise ValueError('参照音声のファイルが大きすぎます。' + key)
        clips['reference'] = pcm16(archive.read(member), reference['sha256'])
        if clips['source'].shape != clips['converted'].shape:
            raise ValueError('同時録音した音声の長さが一致しません。' + key)
        takes.append(dict(id=key, **clips, source_sha256=row['source']['sha256'],
                          converted_sha256=row['converted']['sha256'], reference_sha256=reference['sha256'],
                          recorded_conversion=row['converted'].get('conversion', {})))
    return takes


def render(takes, settings):
    from engine_factory import create_engine

    factor = int(settings.get('block_factor', 1))
    engine = create_engine(settings, factor)
    results = []
    try:
        if engine.sample_rate != RATE:
            raise ValueError('比較には48 kHzのBeatriceモデルが必要です。')
        block = engine.chunk_size
        for take in takes:
            engine.reset()
            source = take['source']
            length = len(source) + RATE // 3
            padded = np.pad(source, (0, length - len(source) + (-length % block)))
            converted = np.concatenate([engine.process(padded[start:start + block])
                                        for start in range(0, len(padded), block)])[:length]
            if converted.shape != (length,) or not np.isfinite(converted).all() or not np.any(converted):
                raise RuntimeError('モデルの変換結果が無音か、形式が不正です。')
            results.append(converted)
    finally:
        engine.close()
    return results


def measure(audio, references, world):
    clips = [analyze(clip, world) for clip in audio]
    return compare_pairs(zip(clips, references, strict=True)), clips


def tune_candidate(takes, references, settings, world, baseline_metrics):
    """Use the predeclared validation subset for pitch and intonation selection."""
    trials = []
    for intensity in (1., .8, .6):
        initial = dict(settings, intonation_intensity=intensity)
        initial_metrics, individual = measure(render(takes, initial), references, world)
        errors = [candidate['pitch_midi_median'] - reference['pitch_midi_median']
                  for candidate, reference in zip(individual, references, strict=True)
                  if candidate['pitch_midi_median'] is not None and reference['pitch_midi_median'] is not None]
        if len(errors) < 3:
            trials.append(dict(intonation_intensity=intensity, eligible=False,
                               reason='Fewer than three validation clips have measurable voiced pitch',
                               initial_metrics=initial_metrics))
            continue
        delta = float(np.median(errors))
        tuned = dict(initial, pitch_shift=round(float(np.clip(float(initial['pitch_shift']) - delta, -24., 24.)), 2))
        if tuned['pitch_shift'] == initial['pitch_shift']:
            metrics = initial_metrics
        else:
            metrics, _ = measure(render(takes, tuned), references, world)
        pitch = metrics['median_absolute_median_pitch_error_st']
        spread = metrics['median_absolute_pitch_spread_error_st']
        voicing = metrics['median_voiced_fraction_change']
        jumps = metrics['median_large_voiced_jumps_change_per_second']
        baseline_voicing = baseline_metrics['median_voiced_fraction_change']
        baseline_jumps = baseline_metrics['median_large_voiced_jumps_change_per_second']
        voicing_guard = (voicing is not None and baseline_voicing is not None
                         and voicing >= baseline_voicing - .05)
        jump_guard = (jumps is not None and baseline_jumps is not None
                      and jumps <= baseline_jumps + .5)
        eligible = (metrics['pitch_pairs'] >= 3 and pitch is not None and spread is not None
                    and voicing_guard and jump_guard)
        score = pitch + .65 * spread if eligible else None
        trials.append(dict(settings=tuned, median_pitch_correction_st=-delta,
                           initial_metrics=initial_metrics, metrics=metrics,
                           voicing_guard_passed=voicing_guard, jump_guard_passed=jump_guard,
                           eligible=eligible, score=score))
        print(json.dumps(dict(stage='validation_trial', intonation=intensity,
                              pitch=tuned['pitch_shift'], score=score)), flush=True)
    usable = [trial for trial in trials if trial['eligible']]
    if not usable:
        raise ValueError('調整用の録音で有声音と声の高さの連続性を保てる候補設定が見つかりませんでした。')
    selected = min(usable, key=lambda trial: trial['score'])
    return selected['settings'], trials


def make_previews(output, audio, identifiers):
    gap = np.zeros(RATE // 2, dtype=np.float32)
    tracks = {}
    for name, clips in audio.items():
        parts = [part for clip in clips for part in (clip, gap)]
        tracks[name] = np.concatenate(parts[:-1])
    peak = max(float(np.max(np.abs(track))) for track in tracks.values())
    gain = min(1., .96 / peak)
    files = {}
    for name, track in tracks.items():
        payload = wav_bytes(track, gain)
        filename = name + '.wav'
        with (output / filename).open('xb') as handle:
            handle.write(payload)
        files[filename] = dict(sha256=hashlib.sha256(payload).hexdigest(),
                               duration_seconds=len(track) / RATE)
    return dict(clip_ids=identifiers, shared_peak_ceiling_gain=gain,
                gain_normalization='One gain shared by every track; no per-track loudness matching',
                clip_gap_seconds=.5, files=files)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source-manifest', 'target-manifest', 'target-archive', 'adaptation-report',
                 'baseline-settings', 'candidate-bundle', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--pyworld-site', type=Path)
    args = parser.parse_args(argv)
    started = time.monotonic()
    for name in ('source_manifest', 'target_manifest', 'target_archive', 'adaptation_report',
                 'baseline_settings', 'candidate_bundle'):
        setattr(args, name, checked_path(getattr(args, name), ROOT))
    output = checked_path(args.output, ROOT / 'training/output')
    if output.exists():
        raise FileExistsError('比較結果には新しい保存先を指定してください。')
    if args.pyworld_site:
        sys.path.append(str(args.pyworld_site.resolve(strict=True)))
    import pyworld

    source = read_json(args.source_manifest)
    target = read_json(args.target_manifest)
    report = read_json(args.adaptation_report)
    if (report.get('status') != STATUS
            or sha256(args.source_manifest) != report['inputs']['source_manifest_sha256']
            or sha256(args.target_manifest) != report['inputs']['target_manifest_sha256']):
        raise ValueError('学習が完了したモデルと、その学習に使った録音の検査記録を指定してください。')
    if sha256(args.target_archive) != source['target_archive_sha256'] or source['target_archive_sha256'] != target['source_archive']['sha256']:
        raise ValueError('木陰モノの元音声ZIPのハッシュが一致しません。')
    splits = report['effective_split_ids']
    sets = [set(splits[key]) for key in ('fit_ids', 'validation_ids', 'heldout_ids')]
    if (any(len(values) != len(splits[key]) for values, key in zip(sets, ('fit_ids', 'validation_ids', 'heldout_ids')))
            or sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]
            or len(sets[1]) < 3 or len(sets[2]) < 3):
        raise ValueError('学習・調整・最終比較の文の区分が正しくありません。')
    candidate_toml, candidate_hashes = candidate_model(args.candidate_bundle, report)
    baseline = baseline_settings(args.baseline_settings)
    baseline_path = Path(baseline['beatrice_model'])
    if candidate_toml.resolve() == baseline_path.resolve():
        raise ValueError('現在のモデルとは別の候補モデルを指定してください。')
    candidate = dict(baseline, beatrice_model=str(candidate_toml), beatrice_voice=0)
    if any(output.is_relative_to(bundle) or bundle.is_relative_to(output)
           for bundle in (args.candidate_bundle, baseline_path.parent)):
        raise ValueError('比較結果はモデルとは別の保存先にしてください。')
    sources = {row['id']: row for row in source['utterances']}
    targets = {row['id']: row for row in target['clips']}

    with zipfile.ZipFile(args.target_archive) as archive:
        validation = read_takes(archive, args.source_manifest, sources, targets, report, 'validation_ids')
        validation_reference = [analyze(take['reference'], pyworld) for take in validation]
        validation_baseline, _ = measure(render(validation, baseline), validation_reference, pyworld)
        selected, trials = tune_candidate(validation, validation_reference, candidate, pyworld, validation_baseline)
        heldout = read_takes(archive, args.source_manifest, sources, targets, report, 'heldout_ids')

    reference = [analyze(take['reference'], pyworld) for take in heldout]
    current_audio = render(heldout, baseline)
    candidate_audio = render(heldout, selected)
    tracks = dict(current_rendered=current_audio, candidate_rendered=candidate_audio,
                  recorded_converted=[take['converted'] for take in heldout],
                  source=[take['source'] for take in heldout])
    evaluations = {}
    per_clip = {take['id']: dict(reference=ref, source_sha256=take['source_sha256'],
        recorded_converted_sha256=take['converted_sha256'], reference_sha256=take['reference_sha256'],
        recorded_conversion=take['recorded_conversion']) for take, ref in zip(heldout, reference, strict=True)}
    for name, clips in tracks.items():
        summary, measured = measure(clips, reference, pyworld)
        evaluations[name] = summary
        for take, clip, ref in zip(heldout, measured, reference, strict=True):
            per_clip[take['id']][name] = dict(metrics=clip, compared_with_reference=compare_pairs([(clip, ref)]))

    preview = sorted(range(len(heldout)), key=lambda index: len(heldout[index]['source']))[:3]
    output.mkdir(parents=True)
    previews = make_previews(output, {
        'A-current': [current_audio[index] for index in preview],
        'B-candidate': [candidate_audio[index] for index in preview],
        'R-original': [heldout[index]['reference'] for index in preview],
    }, [heldout[index]['id'] for index in preview])
    baseline_hashes = {name: sha256(baseline_path.parent / name) for name in (*BINS, baseline_path.name)}
    result = dict(schema_version=1, status='comparison_ready_listening_required',
        baseline_settings=baseline, selected_candidate_settings=selected,
        candidate_bundle_sha256=candidate_hashes, baseline_bundle_sha256=baseline_hashes,
        source_manifest_sha256=sha256(args.source_manifest), adaptation_report_sha256=sha256(args.adaptation_report),
        validation_ids=[take['id'] for take in validation], heldout_ids=[take['id'] for take in heldout],
        selection_uses_final_heldout=False, validation_trials=trials,
        validation_baseline_metrics=validation_baseline,
        validation_guards=dict(reference='Current 0.3.6 rendered on the validation microphone takes',
                               maximum_voiced_fraction_decrease=.05,
                               maximum_large_jump_increase_per_second=.5),
        selection_metric='median absolute pitch error plus 0.65 times median absolute pitch spread error',
        heldout=evaluations, per_clip=per_clip, previews=previews, credit=target.get('credit'),
        voice_quality_verified=False, candidate_promoted=False, active_settings_written=False,
        rendering_scope='Offline factory conversion of the same natural microphone WAVs; no device streams',
        comparison_scope='Same-text active-frame summaries with original WAVs; waveforms are not time-aligned',
        elapsed_seconds=round(time.monotonic() - started, 3))
    with (output / 'comparison.json').open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(dict(status=result['status'], output=str(output), heldout=len(heldout),
                          selected_pitch=selected['pitch_shift'], selected_intonation=selected['intonation_intensity'])), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

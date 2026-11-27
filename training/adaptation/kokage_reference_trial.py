"""Calibrate and compare Beatrice against the original same-text 木陰モノ recordings."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import wave
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from listening_compare import RATE, ROOT, STATUS, checked_path, model_pair, stats, wav_bytes
from source_head import no_links, read_json, relative_file, sha256
from reference_metrics import analyze, compare_pairs


def pcm16(payload, expected_hash):
    if hashlib.sha256(payload).hexdigest() != expected_hash:
        raise ValueError("音声ファイルが学習時の記録と一致しません。")
    with wave.open(io.BytesIO(payload), 'rb') as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("48 kHzのモノラルPCM16音声が必要です。")
        samples = stream.getnframes()
        if not RATE // 2 <= samples <= RATE * 30:
            raise ValueError("音声の長さが想定の範囲外です。")
        audio = np.frombuffer(stream.readframes(samples), dtype='<i2').astype(np.float32) / 32768.
    if len(audio) != samples or not np.any(audio):
        raise ValueError("無音または不完全な音声ファイルです。")
    return audio


def read_pairs(ref_archive, target_index, sources, source_root, report, split):
    entries = {row['id']: row for row in report['inputs']['entries']}
    identifiers = report['effective_split_ids'][split]
    if len(set(identifiers)) != len(identifiers) or len(identifiers) < 4:
        raise ValueError("比較できる音声ペアが不足しています。")
    takes = []
    for key in sorted(identifiers):
        recorded = sources[key]['source']
        source = relative_file(source_root, recorded['path'])
        expected_split = 'heldout' if split == 'heldout_ids' else 'train'
        if (sources[key]['status'] != 'accepted'
                or sources[key]['split'] != expected_split or entries[key]['split'] != expected_split
                or recorded['sha256'] != entries[key]['source_sha256']
                or source.stat().st_size > 2 * RATE * 30 + 4096):
            raise ValueError("録音の検査記録が一致しません。")
        target = target_index[key]['source']
        member = ref_archive.getinfo(target['archive_member'])
        if member.file_size > 2 * RATE * 30 + 4096:
            raise ValueError("木陰モノの参照音声が大きすぎます。")
        takes.append((key, pcm16(source.read_bytes(), recorded['sha256']),
                      pcm16(ref_archive.read(member), target['sha256'])))
    return takes


def convert(takes, model, plugin, settings, factory):
    engine = factory(dict(settings, engine_type='beatrice', beatrice_model=str(model),
                          beatrice_plugin=str(plugin), beatrice_voice=0), 1)
    results = []
    try:
        if engine.sample_rate != RATE or engine.chunk_size != 624:
            raise RuntimeError("通常のBeatrice動作に必要な13 msブロックを開けません。")
        block = engine.chunk_size
        for _, source, _ in takes:
            engine.reset()
            keep = len(source) + RATE // 3
            audio = np.pad(source, (0, keep - len(source) + (-keep % block)))
            result = np.concatenate([engine.process(audio[i:i + block])
                                     for i in range(0, len(audio), block)])[:keep]
            if len(result) != keep or not np.isfinite(result).all() or not np.any(result):
                raise RuntimeError("変換音声が無音か、形式が正しくありません。")
            results.append(result)
    finally:
        engine.close()
    return results


def measure(rendered, reference_stats, world):
    measured = [analyze(samples, world) for samples in rendered]
    return compare_pairs(list(zip(measured, reference_stats, strict=True))), measured


def pitch_error(stats_now, stats_target):
    signed = [a['pitch_midi_median'] - b['pitch_midi_median']
              for a, b in zip(stats_now, stats_target, strict=True)
              if a['pitch_midi_median'] is not None and b['pitch_midi_median'] is not None]
    if len(signed) < 4:
        raise ValueError("設定比較に十分な有声音を検出できません。")
    return float(np.median(signed))


def select_intonation(validation, references, model, plugin, raw, create_engine, world):
    """Choose source pitch transformation from the setting-selection clips only."""
    candidates = []
    for intensity in (1., .8, .6):
        starting = dict(raw, intonation_intensity=intensity)
        first, individual = measure(
            convert(validation, model, plugin, starting, create_engine), references, world)
        delta = pitch_error(individual, references)
        candidates.append((starting, first))
        tuned = dict(starting, pitch_shift=round(float(np.clip(raw['pitch_shift'] - delta, -24, 24)), 2))
        if tuned['pitch_shift'] != starting['pitch_shift']:
            summary, _ = measure(
                convert(validation, model, plugin, tuned, create_engine), references, world)
            candidates.append((tuned, summary))

    reference_voicing = candidates[0][1]['median_voiced_fraction_change']
    reference_jumps = candidates[0][1]['median_large_voiced_jumps_change_per_second']
    audible_range = []
    trials = []
    for settings, results in candidates:
        enough_pitch = results['pitch_pairs'] >= len(validation) - 1
        jumps = results['median_large_voiced_jumps_change_per_second']
        similar_jumps = jumps is not None and abs(jumps) <= abs(reference_jumps) + 1.
        voiced = results['median_voiced_fraction_change']
        similar_voicing = voiced is not None and voiced >= reference_voicing - .06
        eligible = enough_pitch and similar_jumps and similar_voicing
        score = (results['median_absolute_median_pitch_error_st']
                 + .65 * results['median_absolute_pitch_spread_error_st']) if enough_pitch else None
        trial = dict(settings=settings, metrics=results, eligible=eligible, score=score)
        trials.append(trial)
        if eligible:
            audible_range.append(trial)
    if not audible_range:
        raise ValueError("安定した有声音を保てる抑揚設定が見つかりませんでした。")
    selected = min(audible_range, key=lambda row: row['score'])
    return selected['settings'], trials


def listening_track(takes):
    gap = np.zeros(RATE // 2, np.float32)
    parts = []
    for take in takes:
        # Keep low-level endings, trimming only leading/trailing quiet with margins.
        length = len(take) // 480 * 480
        rms = np.sqrt(np.mean(take[:length].reshape(-1, 480)**2, axis=1))
        active = np.flatnonzero(rms >= max(.0003, .03 * float(rms.max())))
        start = max(0, int(active[0])*480 - RATE//8) if len(active) else 0
        stop = min(len(take), (int(active[-1])+1)*480 + RATE//4) if len(active) else len(take)
        parts.extend((take[start:stop], gap))
    audio = np.concatenate(parts[:-1])
    active = audio[np.abs(audio) > .04 * np.max(np.abs(audio))]
    gain = min(.06 / stats(active)['rms'], .96 / stats(audio)['peak'])
    return wav_bytes(audio, gain), gain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source-manifest', 'target-manifest', 'target-archive', 'adaptation-report',
                 'base-bundle', 'adapted-bundle', 'saved-settings', 'pyworld-site', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    output = checked_path(args.output, ROOT / 'training/output')
    if output.exists():
        raise FileExistsError(output)
    sys.path.append(str(args.pyworld_site.resolve(strict=True)))
    import pyworld
    sys.path.insert(0, str(ROOT / 'src'))
    from engine_factory import create_engine

    report = read_json(args.adaptation_report)
    inputs = report['inputs']
    if (report['status'] != STATUS or sha256(args.source_manifest) != inputs['source_manifest_sha256']
            or sha256(args.target_manifest) != inputs['target_manifest_sha256']):
        raise ValueError("学習前に検査したマニフェストを指定してください。")
    source_manifest = read_json(args.source_manifest)
    target_manifest = read_json(args.target_manifest)
    no_links(args.target_archive)
    if sha256(args.target_archive) != source_manifest['target_archive_sha256']:
        raise ValueError("公式の木陰モノのーまるv5のZIPを指定してください。")
    sources = {r['id']:r for r in source_manifest['utterances']}
    targets = {r['id']:r for r in target_manifest['clips']}
    base, personal = model_pair(args.base_bundle, args.adapted_bundle, report)
    saved = read_json(args.saved_settings)
    plugin = (args.saved_settings.parent / saved['beatrice_plugin']).resolve(strict=True)
    current = {key:saved[key] for key in ('pitch_shift', 'formant_shift', 'vq_neighbors', 'tail_protection',
                                         'clarity_mode', 'keyboard_suppression', 'soften_treble')}
    current['intonation_intensity'] = saved.get('intonation_intensity', 1.)
    raw = dict(current, formant_shift=0., vq_neighbors=0, tail_protection=True,
               clarity_mode='off', keyboard_suppression=False, soften_treble=False)
    current_model_path = (args.saved_settings.parent / saved['beatrice_model']).resolve(strict=True)
    if current_model_path not in (base.resolve(), personal.resolve()):
        raise ValueError("現在のモデルが検査済みの木陰モノモデルと一致しません。")
    with zipfile.ZipFile(args.target_archive) as archive:
        validation = read_pairs(archive, targets, sources, args.source_manifest.parent, report, 'validation_ids')
        heldout = read_pairs(archive, targets, sources, args.source_manifest.parent, report, 'heldout_ids')
    if {k for k, _, _ in validation} & {k for k, _, _ in heldout}:
        raise ValueError("設定に使う文と最終比較文が重複しています。")

    validation_reference = [analyze(row[2], pyworld) for row in validation]
    calibrated, trials = select_intonation(validation, validation_reference, personal,
                                           plugin, raw, create_engine, pyworld)

    modes = {'A-current': (current_model_path, current),
             'B-basic-clean': (base, dict(raw, intonation_intensity=1.)),
             'C-reference-tuned': (personal, calibrated),
             'D-reference-tuned-keys': (personal, dict(calibrated, keyboard_suppression=True))}
    heldout_reference = [analyze(row[2], pyworld) for row in heldout]
    # Three short, intelligible passages in identical order for every listen.
    preview = sorted(range(len(heldout)), key=lambda i: len(heldout[i][1]))[:3]
    output.mkdir(parents=True)
    target_audio, gain = listening_track([heldout[i][2] for i in preview])
    (output / 'R-kokage-original.wav').write_bytes(target_audio)
    previews = dict(reference_gain=gain)
    evaluations = {}
    for name, (model, settings) in modes.items():
        converted = convert(heldout, model, plugin, settings, create_engine)
        evaluation, _ = measure(converted, heldout_reference, pyworld)
        evaluations[name] = dict(settings=settings, metrics=evaluation)
        payload, gain = listening_track([converted[i] for i in preview])
        (output / (name + '.wav')).write_bytes(payload)
        previews[name] = gain
    resynthesized = convert([(key, reference, reference) for key, _, reference in heldout],
                            base, plugin, dict(raw, pitch_shift=0., intonation_intensity=1.), create_engine)
    evaluation, _ = measure(resynthesized, heldout_reference, pyworld)
    payload, gain = listening_track([resynthesized[i] for i in preview])
    (output / 'E-kokage-resynthesized.wav').write_bytes(payload)
    previews['E-kokage-resynthesized'] = gain
    result = dict(reference='木陰モノ のーまるv5の元の48 kHz録音',
                  credit=target_manifest['credit'], validation_clips=len(validation),
                  heldout_clips=len(heldout), preview_ids=[heldout[i][0] for i in preview],
                  validation_trials=trials,
                  selected_settings=dict(calibrated, beatrice_model=str(personal.resolve()), beatrice_voice=0),
                  heldout=evaluations, preview_gain=previews,
                  original_voice_resynthesis_control=evaluation,
                  rendering_scope='offline same-text comparison, no hardware streams',
                  listening_confirmation_pending=True)
    (output / 'report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(validation=len(validation), heldout=len(heldout), pitch=calibrated['pitch_shift'])))


if __name__ == '__main__':
    main()

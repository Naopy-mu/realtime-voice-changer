"""Fetch pinned public-domain ITA texts and construct a paired recording plan."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import urllib.request

ROOT = Path(__file__).resolve().parent
TRAINING = ROOT.parent
REVISION = '994844bcac6925c900fd4ab45beab11b0b9ea7bd'
SOURCE = 'https://github.com/mmorise/ita-corpus'


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_text(data: bytes) -> dict[str, str]:
    result = {}
    for line in data.decode('utf-8-sig').splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r'(EMOTION100_\d{3}|RECITATION324_\d{3}):(.*)', line)
        if not match or not match[2].strip() or match[1] in result:
            raise ValueError('Unexpected or duplicate ITA transcript line')
        result[match[1]] = match[2].strip()
    return result


def build_plan(manifest: dict, texts: dict[str, str]) -> dict:
    clips = manifest['clips']
    if len(clips) != 424 or len({row['id'] for row in clips}) != 424:
        raise ValueError('Expected complete target corpus')
    if set(texts) != {row['id'] for row in clips}:
        raise ValueError('Transcript IDs differ from target audio')
    selected = []
    # Mix short conversational and longer phonetically balanced utterances.
    counts = {('train', 'EMOTION'): 8, ('train', 'RECITATION'): 16,
              ('heldout', 'EMOTION'): 2, ('heldout', 'RECITATION'): 6}
    for (split, category), count in counts.items():
        rows = [row for row in clips if row['split'] == split and row['id'].startswith(category)]
        rows.sort(key=lambda row: sha256(('source-recording-pilot-v1:' + row['id']).encode()))
        for row in rows[:count]:
            selected.append(row['id'])
    pilot_ids = sorted(selected)
    rows = []
    for row in clips:
        rows.append(dict(id=row['id'], text=texts[row['id']], split=row['split'],
                         pilot=row['id'] in selected,
                         target_path=row['prepared']['path'],
                         target_sha256=row['prepared']['sha256'],
                         target_duration_seconds=row['prepared']['metrics']['duration_seconds']))
    return dict(schema_version=1, source=SOURCE, revision=REVISION,
                license='Public domain / Unlicense (text only)',
                target_corpus_id=manifest['corpus_id'],
                target_archive_sha256=manifest['source_archive']['sha256'],
                split_policy='exact target split; heldout never enters training',
                pilot_ids=pilot_ids, utterances=rows)


def main():
    files = ('README.md', 'LICENCE.txt', 'emotion_transcript_utf8.txt',
             'recitation_transcript_utf8.txt', 'emotion_transcript_ruby_utf8.txt',
             'recitation_transcript_ruby_utf8.txt')
    cache = ROOT / 'ita-text'
    cache.mkdir(exist_ok=True)
    report = dict(source=SOURCE, revision=REVISION, files=[])
    texts = {}
    for name in files:
        url = f'https://raw.githubusercontent.com/mmorise/ita-corpus/{REVISION}/{name}'
        with urllib.request.urlopen(url, timeout=30) as response:
            payload = response.read(1024 * 1024 + 1)
        if len(payload) > 1024 * 1024:
            raise ValueError('Oversized ITA text')
        target = cache / name
        if target.exists() and target.read_bytes() != payload:
            raise FileExistsError('Changed cached official text')
        target.write_bytes(payload)
        report['files'].append(dict(path=name, url=url, sha256=sha256(payload), bytes=len(payload)))
        if name in ('emotion_transcript_utf8.txt', 'recitation_transcript_utf8.txt'):
            texts.update(parse_text(payload))
    manifest = json.loads((TRAINING / 'work/kokage-mono-ita-v5/manifest.json').read_text(encoding='utf-8'))
    plan = build_plan(manifest, texts)
    (ROOT / 'prompts.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (ROOT / 'ita-text-source.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(utterances=len(texts), pilot=len(plan['pilot_ids']), revision=REVISION)))


if __name__ == '__main__':
    main()

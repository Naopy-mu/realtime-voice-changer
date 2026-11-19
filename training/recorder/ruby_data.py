"""Load the readings annotated in the pinned ITA transcripts for display."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import re


RUBY_FILES = ('emotion_transcript_ruby_utf8.txt', 'recitation_transcript_ruby_utf8.txt')
RUBY_SPAN = re.compile(r'([0-9\u3400-\u4dbf\u4e00-\u9fff\u3005\u3006\u3007\u30f6]+)'
                       r'\(([\u3040-\u30ff]+)\)')
LOGGER = logging.getLogger(__name__)


def parse_ruby_sentence(text: str) -> list[tuple[str, str | None]]:
    """Keep punctuation and leave unannotated text unchanged."""
    spans = []
    cursor = 0
    for match in RUBY_SPAN.finditer(text):
        if match.start() > cursor:
            spans.append((text[cursor:match.start()], None))
        spans.append((match[1], match[2]))
        cursor = match.end()
    if cursor < len(text):
        spans.append((text[cursor:], None))
    return spans


def load_ruby_prompts(asset_root: Path) -> dict[str, list[tuple[str, str | None]]]:
    """Use only unique rows whose base text exactly matches the recording plan.

    The recorder can display the original prompt when a row or file is missing.
    These display annotations never change the prompt or its saved manifest.
    """
    asset_root = Path(asset_root)
    plan = json.loads((asset_root / 'prompts.json').read_text(encoding='utf-8'))
    expected = {row['id']: row['text'].split(',', 1)[0].strip() for row in plan['utterances']}
    by_id = {}
    seen = set()
    for file_name in RUBY_FILES:
        try:
            lines = (asset_root / 'ita-text' / file_name).read_text(encoding='utf-8-sig').splitlines()
        except (OSError, UnicodeError) as exc:
            LOGGER.warning('Furigana file unavailable (%s): %s', file_name, exc)
            continue
        for line in lines:
            if not line.strip():
                continue
            clip_id, separator, contents = line.partition(':')
            if not separator or clip_id not in expected:
                LOGGER.warning('Unexpected furigana entry in %s', file_name)
                continue
            if clip_id in seen:
                by_id.pop(clip_id, None)
                LOGGER.warning('Duplicate furigana entry: %s', clip_id)
                continue
            seen.add(clip_id)
            spans = parse_ruby_sentence(contents.split(',', 1)[0].strip())
            if ''.join(base for base, _ in spans) != expected[clip_id]:
                LOGGER.warning('Furigana text differs from the recording prompt: %s', clip_id)
                continue
            by_id[clip_id] = spans
    return by_id

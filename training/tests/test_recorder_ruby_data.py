from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import unittest


RECORDER = Path(__file__).resolve().parents[1] / 'recorder'
sys.path.insert(0, str(RECORDER))
from ruby_data import load_ruby_prompts, parse_ruby_sentence


class RecorderRubyDataTests(unittest.TestCase):
    def test_official_readings_cover_every_prompt_without_changing_the_sentence(self):
        plan = json.loads((RECORDER / 'prompts.json').read_text(encoding='utf-8'))
        expected = {row['id']: row['text'].split(',', 1)[0].strip() for row in plan['utterances']}
        annotations = load_ruby_prompts(RECORDER)
        self.assertEqual(set(annotations), set(expected))
        self.assertEqual(len(annotations), 424)
        kanji = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\u3005\u3006\u3007]')
        for prompt_id, spans in annotations.items():
            with self.subTest(prompt_id=prompt_id):
                self.assertEqual(''.join(base for base, _ in spans), expected[prompt_id])
                for base, reading in spans:
                    if kanji.search(base):
                        self.assertIsNotNone(reading)
        self.assertIn(('景勝', 'けいしょう'), annotations['EMOTION100_011'])
        self.assertIn(('我々', 'われわれ'), annotations['EMOTION100_034'])
        self.assertIn(('1877', 'せんはっぴゃくななじゅうなな'), annotations['RECITATION324_013'])

    def test_parse_keeps_okurigana_and_punctuation_beside_annotations(self):
        self.assertEqual(parse_ruby_sentence('例(たと)えば、川(かわ)へ。'),
                         [('例', 'たと'), ('えば、', None), ('川', 'かわ'), ('へ。', None)])
        self.assertEqual(parse_ruby_sentence('ひらがな。'), [('ひらがな。', None)])

    def test_corrupt_and_duplicate_annotations_are_omitted_without_losing_valid_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'prompts.json').write_text(json.dumps(dict(utterances=[
                dict(id='EMOTION100_001', text='川。'),
                dict(id='EMOTION100_002', text='池。'),
                dict(id='EMOTION100_003', text='海。'),
                dict(id='EMOTION100_004', text='山。'),
            ])), encoding='utf-8')
            transcripts = root / 'ita-text'
            transcripts.mkdir()
            (transcripts / 'emotion_transcript_ruby_utf8.txt').write_text(
                'EMOTION100_001:川(かわ)。,カワ。\n'
                'EMOTION100_002:湖(みずうみ)。,ミズウミ。\n'
                'EMOTION100_003:海(うみ)。,ウミ。\n'
                'EMOTION100_003:海(うみ)。,ウミ。\n'
                'EMOTION100_004:山(yama)。,ヤマ。\n', encoding='utf-8')
            with self.assertLogs('ruby_data', level='WARNING') as log:
                result = load_ruby_prompts(root)
            self.assertEqual(result, {'EMOTION100_001': [('川', 'かわ'), ('。', None)]})
            self.assertIn('recitation_transcript_ruby_utf8.txt', '\n'.join(log.output))

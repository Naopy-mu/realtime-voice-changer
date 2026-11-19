from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

RECORDER = Path(__file__).resolve().parents[1] / 'recorder'
sys.path.insert(0, str(RECORDER))
from core import RATE, RecordingSession, json_bytes, utc_now


class RecordingBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = json.loads((RECORDER / 'prompts.json').read_text(encoding='utf-8'))

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / 'recordings'
        self.parent = RecordingSession.create(self.root, self.plan, extended=True)
        self.samples = np.full(RATE // 4, .125, dtype=np.float32)

    def test_separate_batch_inherits_70_and_adds_unique_prompts(self):
        sources = {}
        for index, row in enumerate(self.parent.manifest['utterances']):
            saved = self.parent.save_take(row['id'], self.samples + index * .001, {})['source']
            sources[row['id']] = (saved['sha256'], (self.parent.folder / saved['path']).read_bytes())
        manifest_path = self.parent.folder / 'manifest.json'
        original = manifest_path.read_bytes()
        child = self.parent.create_additional()
        resumed = RecordingSession.resume(child.folder, self.root, self.plan)
        metadata = resumed.manifest['additional_batch']
        self.assertEqual(len(resumed.manifest['utterances']), 105)
        self.assertEqual(metadata['parent_session'], self.parent.folder.name)
        self.assertEqual(metadata['inherited_count'], 70)
        self.assertEqual((metadata['new_train'], metadata['new_heldout']), (30, 5))
        self.assertIsNotNone(resumed.next_prompt())
        self.assertIn(resumed.next_prompt()['id'], metadata['new_ids'])
        self.assertEqual(len(set(metadata['new_ids'])), 35)
        self.assertFalse(set(metadata['new_ids']).intersection(sources))
        self.assertEqual(manifest_path.read_bytes(), original)
        for row in resumed.manifest['utterances']:
            if row['status'] == 'accepted':
                stored = row['source']
                checksum, expected = sources[row['id']]
                self.assertEqual(stored['sha256'], checksum)
                self.assertEqual((resumed.folder / stored['path']).read_bytes(), expected)

    def test_corrupt_parent_refused_without_publishing_a_batch(self):
        row = self.parent.save_take(self.parent.next_prompt()['id'], self.samples, {})
        path = self.parent.folder / row['source']['path']
        path.write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            self.parent.create_additional()
        self.assertEqual(list(self.root.iterdir()), [self.parent.folder])

    def test_parent_update_prevents_publishing_and_cleans_staging(self):
        self.parent.save_take(self.parent.next_prompt()['id'], self.samples, {})
        manifest_path = self.parent.folder / 'manifest.json'
        original_write = RecordingSession._write

        def write_and_change_parent(session):
            original_write(session)
            update = json.loads(manifest_path.read_text(encoding='utf-8'))
            update['updated_utc'] = utc_now()
            manifest_path.write_bytes(json_bytes(update))

        with patch.object(RecordingSession, '_write', write_and_change_parent):
            with self.assertRaisesRegex(RuntimeError, '更新'):
                self.parent.create_additional()
        self.assertEqual(list(self.root.iterdir()), [self.parent.folder])

    def test_cap_for_remaining_prompts_and_refuse_exhaustion(self):
        self.parent.save_take(self.parent.next_prompt()['id'], self.samples, {})
        known = {row['id'] for row in self.parent.manifest['utterances']}
        missing = [next(row for row in self.plan['utterances'] if row['id'] not in known
                        and row['split'] == split) for split in ('train', 'heldout')]
        plan = dict(self.plan, utterances=[row for row in self.plan['utterances']
                    if row['id'] in known | {item['id'] for item in missing}])
        self.parent.plan = plan
        child = self.parent.create_additional()
        metadata = child.manifest['additional_batch']
        self.assertEqual((metadata['new_train'], metadata['new_heldout']), (1, 1))
        with self.assertRaisesRegex(ValueError, '未収録'):
            child.create_additional()
        self.assertEqual(set(self.root.iterdir()), {self.parent.folder, child.folder})


if __name__ == '__main__':
    unittest.main()

from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

RECORDER = Path(__file__).resolve().parents[1] / 'recorder'
sys.path.insert(0, str(RECORDER))
from core import RATE, RecordingSession, json_bytes, recording_mode, wav_bytes


class ConvertedRecordingSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = json.loads((RECORDER / 'prompts.json').read_text(encoding='utf-8'))

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / 'recordings'
        self.session = RecordingSession.create(self.root, self.plan, recording_mode='paired')
        self.manifest_path = self.session.folder / 'manifest.json'
        self.source = np.full(RATE // 4, .25, np.float32)
        self.converted = self.source * .5
        self.conversion = {'settings': {'beatrice_voice': 0}, 'processing': {'model_delay_estimate_ms': 37.5}}

    def save_pair(self, session=None):
        session = session or self.session
        return session.save_take(session.next_prompt()['id'], self.source, {'name': 'Test input'},
                                 converted_samples=self.converted, conversion=self.conversion)

    def test_paired_takes_resume_and_copy_only_paired_to_additional_session(self):
        pair = self.save_pair()
        self.assertEqual(self.session.recording_mode, 'paired')
        self.assertTrue(self.session.folder.name.startswith('paired-'))
        self.assertEqual(pair['source']['device']['name'], 'Test input')
        self.assertFalse(pair['converted']['sample_aligned'])
        self.assertEqual(pair['converted']['conversion'], self.conversion)
        self.assertEqual(pair['source']['format'], pair['converted']['format'])
        self.assertNotEqual(pair['source']['sha256'], pair['converted']['sha256'])
        self.assertEqual(pair['target_sha256'], next(row['target_sha256'] for row in self.plan['utterances']
                                                     if row['id'] == pair['id']))

        original = self.manifest_path.read_bytes()
        resumed = RecordingSession.resume(self.session.folder, self.root, self.plan)
        child = resumed.create_additional()
        rows = RecordingSession.resume(child.folder, self.root, self.plan).manifest['utterances']
        inherited = next(row for row in rows if row['id'] == pair['id'])
        self.assertEqual(inherited['converted']['conversion'], self.conversion)
        self.assertEqual(child.recording_mode, 'paired')
        self.assertTrue(all('converted' in row for row in rows if row['status'] == 'accepted'))
        for track in ('source', 'converted'):
            with self.subTest(track=track):
                parent_file = self.session.folder / pair[track]['path']
                child_file = child.folder / inherited[track]['path']
                self.assertEqual(child_file.read_bytes(), parent_file.read_bytes())
                self.assertEqual(inherited[track]['sha256'], pair[track]['sha256'])
        self.assertEqual(self.manifest_path.read_bytes(), original)

    def test_new_sessions_reject_wrong_track_type_without_writing_audio(self):
        with self.assertRaisesRegex(ValueError, '別の録音フォルダー'):
            self.session.save_take(self.session.next_prompt()['id'], self.source, {})
        raw_session = RecordingSession.create(self.root, self.plan)
        with self.assertRaisesRegex(ValueError, '別の録音フォルダー'):
            self.save_pair(raw_session)
        for session in (self.session, raw_session):
            self.assertEqual(list((session.folder / 'audio').iterdir()), [])
            self.assertEqual(session.next_prompt()['status'], 'pending')

    def test_legacy_raw_session_remains_appendable_and_paired_starts_empty(self):
        raw_session = RecordingSession.create(self.root, self.plan)
        raw_session.save_take(raw_session.next_prompt()['id'], self.source, {})
        legacy = dict(raw_session.manifest)
        legacy.pop('recording_mode')
        self.assertEqual(recording_mode(legacy), 'source')
        (raw_session.folder / 'manifest.json').write_bytes(json_bytes(legacy))
        resumed = RecordingSession.resume(raw_session.folder, self.root, self.plan)
        self.assertEqual(resumed.recording_mode, 'source')
        resumed.save_take(resumed.next_prompt()['id'], self.source, {})
        self.assertEqual(sum(row['status'] == 'accepted' for row in resumed.manifest['utterances']), 2)
        self.assertEqual(sum(row['status'] == 'accepted' for row in self.session.manifest['utterances']), 0)
        self.assertNotIn('additional_batch', self.session.manifest)

    def test_mixed_legacy_session_resumes_but_rejects_new_writes(self):
        self.save_pair()
        raw_session = RecordingSession.create(self.root, self.plan)
        raw = raw_session.save_take(raw_session.next_prompt()['id'], self.source, {})
        manifest = self.session.manifest
        manifest.pop('recording_mode')
        pending = next(row for row in manifest['utterances'] if row['status'] == 'pending')
        payload = (raw_session.folder / raw['source']['path']).read_bytes()
        relative = 'audio/legacy-raw.wav'
        (self.session.folder / relative).write_bytes(payload)
        pending.update(status='accepted', source=dict(raw['source'], path=relative))
        self.manifest_path.write_bytes(json_bytes(manifest))
        resumed = RecordingSession.resume(self.session.folder, self.root, self.plan)
        self.assertEqual(resumed.recording_mode, 'mixed')
        with self.assertRaisesRegex(ValueError, '混在'):
            self.save_pair(resumed)
        with self.assertRaisesRegex(ValueError, '混在'):
            resumed.create_additional()
        with self.assertRaisesRegex(ValueError, '混在'):
            resumed.extend()
        with self.assertRaisesRegex(ValueError, '混在'):
            resumed.skip(resumed.next_prompt()['id'])

    def test_declared_mode_cannot_hide_mixed_data(self):
        self.save_pair()
        self.session.manifest['recording_mode'] = 'source'
        self.manifest_path.write_bytes(json_bytes(self.session.manifest))
        with self.assertRaisesRegex(ValueError, '種類'):
            RecordingSession.resume(self.session.folder, self.root, self.plan)

    def test_resume_rejects_invalid_paired_frame_count_with_valid_checksum(self):
        pair = self.save_pair()
        payload, audio_format, _ = wav_bytes(np.pad(self.converted, (0, 1)))
        path = self.session.folder / pair['converted']['path']
        path.write_bytes(payload)
        pair['converted'].update(format=audio_format, sha256=hashlib.sha256(payload).hexdigest())
        self.manifest_path.write_bytes(json_bytes(self.session.manifest))
        with self.assertRaisesRegex(ValueError, '長さ'):
            RecordingSession.resume(self.session.folder, self.root, self.plan)

    def test_failed_commit_cleans_pair_and_retry_still_works(self):
        original = self.manifest_path.read_bytes()
        prompt = self.session.next_prompt()
        with patch.object(self.session, '_write', side_effect=OSError('injected failure')):
            with self.assertRaisesRegex(OSError, 'injected failure'):
                self.save_pair()
        self.assertEqual(self.manifest_path.read_bytes(), original)
        self.assertEqual(list((self.session.folder / 'audio').iterdir()), [])
        self.assertNotIn('source', prompt)
        self.assertNotIn('converted', prompt)
        self.assertEqual(self.save_pair()['id'], prompt['id'])

    def test_stale_window_cannot_overwrite_a_new_pair(self):
        stale = RecordingSession.resume(self.session.folder, self.root, self.plan)
        pair = self.save_pair()
        original = self.manifest_path.read_bytes()
        with self.assertRaisesRegex(RuntimeError, '更新'):
            self.save_pair(stale)
        self.assertEqual(stale.next_prompt()['id'], pair['id'])
        self.assertEqual(self.manifest_path.read_bytes(), original)
        self.assertEqual({path.name for path in (self.session.folder / 'audio').iterdir()},
                         {Path(pair[track]['path']).name for track in ('source', 'converted')})


if __name__ == '__main__':
    unittest.main()

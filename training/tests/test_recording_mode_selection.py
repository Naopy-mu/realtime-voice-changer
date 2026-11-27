"""Keep legacy source recordings and paired recording sessions separate on resume."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'recorder'))
import recorder
from converted_capture import conversion_summary


class RecordingModeSelectionTests(unittest.TestCase):
    @staticmethod
    def write_session(root, name, count, *, converted=0, mode=None, updated='2026-11-20T02:00:00Z'):
        folder = root / name
        folder.mkdir(parents=True)
        rows = [dict(id=str(index), status='accepted') for index in range(count)]
        for row in rows[:converted]:
            row['converted'] = dict(path='audio/test-converted.wav')
        manifest = dict(task='source-speaker-adaptation', utterances=rows, updated_utc=updated)
        if mode is not None:
            manifest['recording_mode'] = mode
        (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        return folder

    @staticmethod
    def resume(folder, root, plan):
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        return SimpleNamespace(folder=folder, manifest=manifest)

    def test_paired_restore_chooses_paired_takes_without_inheriting_larger_legacy_session(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_session(root, 'source-105', 105)
            first = self.write_session(root, 'paired-first', 1, converted=1, mode='paired')
            self.write_session(root, 'paired-mixed', 105, converted=1)
            self.write_session(root, 'paired-declared-wrong', 105, mode='paired')
            with patch.object(recorder.RecordingSession, 'resume', side_effect=self.resume):
                restored = recorder.latest_recording_session(root, {}, recording_mode='paired')
                self.assertEqual(restored.folder, first)

    def test_source_restore_accepts_legacy_raw_and_excludes_paired_and_mixed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.write_session(root, 'source-105', 105)
            self.write_session(root, 'source-mixed', 140, converted=35)
            self.write_session(root, 'source-paired', 140, converted=140, mode='paired')
            self.write_session(root, 'paired-other', 150, converted=150, mode='paired')
            with patch.object(recorder.RecordingSession, 'resume', side_effect=self.resume):
                self.assertEqual(recorder.latest_recording_session(root, {}).folder, source)
                self.assertEqual(recorder.latest_recording_session(root, {}, recording_mode='source').folder, source)

    def test_paired_lookup_has_no_raw_fallback_and_reads_separate_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_session(root, 'source-existing', 105)
            paired_root = root / 'paired'
            paired = self.write_session(paired_root, 'paired-user', 2, converted=2, mode='paired')
            with patch.object(recorder.RecordingSession, 'resume', side_effect=self.resume):
                self.assertIsNone(recorder.latest_recording_session(root, {}, recording_mode='paired'))
                self.assertEqual(recorder.latest_recording_session(paired_root, {}, recording_mode='paired').folder, paired)

    def test_conversion_summary_reports_current_settings(self):
        summary = conversion_summary(dict(beatrice_voice=0, beatrice_voice_name='kokage_mono',
            beatrice_model_name='train_00010000', beatrice_model='selected.toml', pitch_shift=11.46,
            formant_shift=0., intonation_intensity=.6, vq_neighbors=0, clarity_mode='off',
            keyboard_suppression=True, soften_treble=False, tail_protection=False))
        for text in ('木陰モノ', 'train_00010000', '+11.46半音', '60%', 'キーボード抑制 ON', 'サー音抑制 OFF'):
            self.assertIn(text, summary)


if __name__ == '__main__':
    unittest.main()

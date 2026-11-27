"""Session restoration tests use temporary metadata only; no device is opened."""
import json
from pathlib import Path
import queue
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

RECORDER = Path(__file__).resolve().parents[1] / 'recorder'
sys.path.insert(0, str(RECORDER))
import recorder


class Value:
    def __init__(self):
        self.value = ''
    def set(self, value):
        self.value = value
    def get(self):
        return self.value


class RecorderSessionsUITests(unittest.TestCase):
    def test_frozen_repo_build_uses_shared_root_standalone_stays_portable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            training = root / 'workspace/training'
            module = training / 'recorder'
            for marker in (module / 'core.py', module / 'prompts.json',
                           training / 'toolkit/start_source_recorder.ps1', root / 'workspace/src/main.py'):
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text('marker')
            program = module / 'dist/0.1.6/KoeSwitch-SourceRecorder/KoeSwitch-SourceRecorder.exe'
            self.assertEqual(recorder.default_recordings_root(program, True), training / 'recordings')
            standalone = root / 'extracted/KoeSwitch-SourceRecorder/KoeSwitch-SourceRecorder.exe'
            self.assertEqual(recorder.default_recordings_root(standalone, True), standalone.parent / 'recordings')

    def test_restore_prefers_saved70_then_new_inherited_branch_and_skips_broken(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            def metadata(name, accepted, total, updated):
                folder = root / name
                folder.mkdir()
                value = dict(task='source-speaker-adaptation', updated_utc=updated,
                             utterances=[dict(status='accepted' if i < accepted else 'pending') for i in range(total)])
                (folder / 'manifest.json').write_text(json.dumps(value))
                return folder
            complete = metadata('source-complete70', 70, 70, '2026-11-19T01:00:00Z')
            metadata('source-empty', 0, 32, '2026-11-19T05:00:00Z')
            metadata('source-pilot', 1, 32, None)
            def resume(folder, recordings_root, plan):
                if folder.name == 'source-broken':
                    raise ValueError('bad WAV hashes')
                return SimpleNamespace(folder=folder)
            with mock.patch.object(recorder.RecordingSession, 'resume', side_effect=resume):
                self.assertEqual(recorder.latest_recording_session(root, {}) .folder, complete)
                branch = metadata('source-additional', 70, 105, '2026-11-19T06:00:00Z')
                before = (complete / 'manifest.json').read_bytes()
                self.assertEqual(recorder.latest_recording_session(root, {}).folder, branch)
                metadata('source-broken', 105, 105, ['malformed', 'timestamp'])
                self.assertEqual(recorder.latest_recording_session(root, {}).folder, branch)
                self.assertEqual((complete / 'manifest.json').read_bytes(), before)

    def test_additional_progress_shows_inherited_and_new_counts(self):
        old = [dict(id=f'old-{i}', text='既存', status='accepted', split='train') for i in range(70)]
        new = [dict(id=f'new-{i}', text='新しい文,アタラシイブン', status='pending', split='train') for i in range(35)]
        session = SimpleNamespace(manifest=dict(utterances=old + new,
            additional_batch=dict(inherited_count=70, new_ids=[row['id'] for row in new])),
            next_prompt=lambda: new[0])
        self.assertEqual(recorder.session_progress(session),
                         dict(saved=70, total=105, inherited=70, new_total=35, new_saved=0))
        window = recorder.RecorderWindow.__new__(recorder.RecorderWindow)
        window.session = session
        window.record_converted = SimpleNamespace(get=lambda: False)
        window.progress, window.prompt_text, window.status = Value(), Value(), Value()
        shown = []
        window.prompt_view = SimpleNamespace(set_spans=shown.append)
        window.ruby_prompts = {}
        window._controls = lambda: None
        window._show_next()
        self.assertIn('これまで 70文', window.progress.get())
        self.assertIn('追加 0 / 35文', window.progress.get())
        self.assertIn('70 / 105文', window.progress.get())
        self.assertEqual(shown, [[('新しい文', None)]])

    def test_explicit_resume_can_select_another_root_without_rewriting_session(self):
        window = recorder.RecorderWindow.__new__(recorder.RecorderWindow)
        window.state, window.playing, window.preview = 'ready', False, None
        window.recordings_root = Path('unused/current')
        window.root = object()
        window.plan = {}
        window.events = queue.Queue()
        window.status = Value()
        window.stop_preview = lambda: None
        window._controls = lambda: None
        folder = Path(tempfile.gettempdir()) / 'user-explicit-recordings/source-70'
        session = SimpleNamespace(manifest=dict(utterances=[]), recording_mode='source')
        def inline_thread(*, target, **kwargs):
            return SimpleNamespace(start=target)
        with mock.patch.object(recorder.filedialog, 'askdirectory', return_value=str(folder)), mock.patch.object(recorder.RecordingSession, 'resume', return_value=session) as resume, mock.patch.object(recorder.threading, 'Thread', side_effect=inline_thread):
            window.resume()
        resume.assert_called_once_with(folder, folder.parent, {})
        event, value = window.events.get_nowait()
        self.assertEqual(event, 'session_loaded')
        self.assertIs(value['session'], session)


if __name__ == '__main__':
    unittest.main()

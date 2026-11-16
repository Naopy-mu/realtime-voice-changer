import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import setup_beatrice


class AssetInstallationTests(unittest.TestCase):
    def test_local_archives_are_verified_and_manifest_is_portable(self):
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary)
            plugin=base/'plugin.zip'
            model=base/'model.zip'
            with zipfile.ZipFile(plugin,'w') as archive:
                archive.writestr('plugin.vst3/Contents/x86_64-win/plugin.vst3',b'test fixture, not executable')
            with zipfile.ZipFile(model,'w') as archive:
                archive.writestr('model/model.toml','[model]\nversion="2.0.0-rc.0"\n')
                for name in setup_beatrice.BIN_FILES:
                    archive.writestr('model/'+name,b'\0'*2048)
            sources={key:('https://example.invalid/'+path.name,hashlib.sha256(path.read_bytes()).hexdigest().upper())
                     for key,path in [('plugin',plugin),('model',model)]}
            with patch.object(setup_beatrice,'FILES',sources):
                installed=setup_beatrice.install(base,archives={'plugin':plugin,'model':model})
                again=setup_beatrice.install(base)
            self.assertEqual(installed['plugin'],again['plugin'])
            data=json.loads((base/'external/beatrice/installation.json').read_text(encoding='utf-8'))
            self.assertFalse(Path(data['plugin']).is_absolute())
            self.assertFalse(Path(data['model']).is_absolute())
            self.assertTrue(Path(installed['model']).is_file())

    def test_bad_archive_hash_is_not_activated(self):
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary)
            invalid=base/'invalid.zip'
            invalid.write_bytes(b'not the official archive')
            with self.assertRaisesRegex(ValueError,'SHA256'):
                setup_beatrice.install(base,archives={'plugin':invalid})
            self.assertFalse((base/'external/beatrice/installation.json').exists())

    def test_zip_path_traversal_is_rejected_before_extraction(self):
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary)
            invalid=base/'invalid.zip'
            with zipfile.ZipFile(invalid,'w') as archive:
                archive.writestr('../outside.txt','unexpected')
            with self.assertRaisesRegex(ValueError,'不正'):
                setup_beatrice._extract(invalid,base/'install')
            self.assertFalse((base/'outside.txt').exists())

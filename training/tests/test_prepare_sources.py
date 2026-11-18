import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'toolkit'))
from prepare_sources import safe_path, verify, fetch_one


class PinnedSourceTests(unittest.TestCase):
    def test_paths_must_stay_inside_source_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ('../escape', '/escape', 'a/../../escape', r'a\escape',
                         'C:/escape', 'a//escape', 'a/./escape', 'a. /escape'):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    safe_path(root, name)
            self.assertEqual(safe_path(root, 'assets/model.pt'), root/'assets/model.pt')

    def test_both_lfs_sha256_and_git_blob_are_checked(self):
        blob = b'known upstream bytes'
        entry = dict(path='assets/model.pt', size=len(blob),
                     sha256=hashlib.sha256(blob).hexdigest())
        self.assertEqual(verify(blob, entry), entry['sha256'])
        entry.pop('sha256')
        entry['git_blob_id'] = hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()
        verify(blob, entry)
        with self.assertRaises(ValueError):
            verify(blob[:-1]+b'x', entry)
        with self.assertRaises(ValueError):
            verify(blob+b'x', entry)

    def test_cached_corrupt_asset_is_never_trusted_or_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'asset').write_bytes(b'bad')
            entry = dict(path='asset', size=3, sha256=hashlib.sha256(b'new').hexdigest())
            with self.assertRaises(ValueError):
                fetch_one(root, entry)
            self.assertEqual((root/'asset').read_bytes(), b'bad')


if __name__ == '__main__':
    unittest.main()

"""Safety and signal-preservation checks; no devices, network, or source corpus."""
import importlib.util
import io
import json
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch
import warnings
import wave
import zipfile

import numpy as np
from scipy.io import wavfile


MODULE_PATH = Path(__file__).resolve().parents[1] / "toolkit/prepare_corpus.py"
SPEC = importlib.util.spec_from_file_location("prepare_corpus", MODULE_PATH)
corpus = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(corpus)


def wav_bytes(rate=48000, channels=1, count=960):
    pcm = np.rint(0.12 * np.sin(2 * np.pi * 1000 * np.arange(count) / rate) * 32768).astype("<i2")
    stream = io.BytesIO()
    with wave.open(stream, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(np.repeat(pcm, channels).tobytes())
    return stream.getvalue()


class PrepareCorpusTests(unittest.TestCase):
    def setUp(self):
        # Scratch data stays below the explicitly authorized work directory.
        # Retained for review: these tests never recursively delete directories.
        corpus.WORK_ROOT.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix=".test-prepare-", dir=corpus.WORK_ROOT))

    def archive(self, name="input.zip", replacements=None, extra=()):
        replacements = replacements or {}
        path = self.root / name
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as handle:
            for clip_id in corpus.EXPECTED_IDS:
                handle.writestr(f"data/{clip_id}.wav", replacements.get(clip_id, wav_bytes()))
            handle.writestr("data/Readme.txt", "学習元音声の規約です。".encode("cp932"))
            for entry, data in extra:
                if isinstance(entry, str) and "\\" in entry:
                    # Windows ZipInfo normally rewrites '\\' on construction.
                    # Set it afterwards so the actual stored path is hostile.
                    raw = zipfile.ZipInfo("placeholder.txt")
                    raw.filename = raw.orig_filename = entry
                    entry = raw
                handle.writestr(entry, data)
        return path

    def test_rejects_unsafe_links_unexpected_audio_and_size(self):
        cases = [("../escape.txt", b"x"), ("data\\escape.txt", b"x"),
                 ("/absolute.txt", b"x"), ("data/EMOTION100_999.wav", wav_bytes())]
        link = zipfile.ZipInfo("data/link.txt")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        cases.append((link, b"../outside"))
        for index, entry in enumerate(cases):
            with self.subTest(entry=str(entry[0])):
                archive = self.archive(f"unsafe-{index}.zip", extra=[entry])
                output = self.root / f"unsafe-out-{index}"
                with self.assertRaises(corpus.CorpusError):
                    corpus.prepare_corpus(archive, output, None)
                self.assertFalse(output.exists())
        archive = self.archive("oversized.zip")
        with patch.object(corpus, "MAX_EXPANDED_BYTES", 1024):
            with self.assertRaisesRegex(corpus.CorpusError, "Oversized expanded"):
                corpus.prepare_corpus(archive, self.root / "size-out", None)
        self.assertFalse((self.root / "size-out").exists())

    def test_rejects_duplicate_paths_case_collisions_and_audio_ids(self):
        duplicate_entries = [("data/EMOTION100_001.wav", wav_bytes()),
                             ("DATA/EMOTION100_001.WAV", wav_bytes()),
                             ("elsewhere/EMOTION100_001.wav", wav_bytes())]
        for index, entry in enumerate(duplicate_entries):
            with self.subTest(entry=entry[0]):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    archive = self.archive(f"duplicate-{index}.zip", extra=[entry])
                with self.assertRaisesRegex(corpus.CorpusError, "Duplicate"):
                    corpus.prepare_corpus(archive, self.root / f"duplicate-out-{index}", None)

    def test_complete_split_rate_signal_and_notice_preservation(self):
        archive = self.archive()
        output = self.root / "prepared"
        report = corpus.prepare_corpus(archive, output, None)
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(report["complete"])
        self.assertEqual((report["train_count"], report["heldout_count"]), (404, 20))
        heldout = manifest["split"]["heldout_ids"]
        self.assertEqual(sum(x.startswith("EMOTION100_") for x in heldout), 5)
        self.assertEqual(sum(x.startswith("RECITATION324_") for x in heldout), 15)
        self.assertEqual(set(heldout), corpus.choose_heldout(reversed(corpus.EXPECTED_IDS)))
        self.assertEqual(len(list((output / "train/kokage_mono").glob("*.wav"))), 404)
        self.assertEqual(len(list((output / "heldout/kokage_mono").glob("*.wav"))), 20)
        self.assertEqual(report["flagged_clip_count"], 424)  # Short fixtures retained.
        self.assertEqual(report["audio_exclusions"], [])
        for clip in manifest["clips"]:
            path = output / clip["prepared"]["path"]
            with wave.open(str(path), "rb") as handle:
                self.assertEqual((handle.getframerate(), handle.getnchannels(), handle.getsampwidth()), (24000, 1, 2))
                self.assertEqual(handle.getnframes(), 480)
                signal = np.frombuffer(handle.readframes(480), dtype="<i2") / 32768
            self.assertGreater(np.max(np.abs(signal)), 0.115)
            self.assertLess(np.max(np.abs(signal)), 0.125)  # No normalization to full scale.
            self.assertEqual(corpus.file_sha256(path), clip["prepared"]["sha256"])
            self.assertEqual(clip["source"]["format"]["sample_rate"], 48000)
        notice = manifest["notices"][0]
        self.assertEqual(notice["source_encoding"], "cp932")
        self.assertEqual((output / notice["decoded_path"]).read_text(encoding="utf-8"), "学習元音声の規約です。")
        self.assertEqual(corpus.file_sha256(output / notice["original_path"]), notice["source_sha256"])
        with self.assertRaisesRegex(corpus.CorpusError, "already exists"):
            corpus.prepare_corpus(archive, output, None)

    def test_corrupt_nonfinite_wrong_format_missing_and_hash_inputs(self):
        floating = io.BytesIO()
        wavfile.write(floating, 48000, np.array([0, np.nan, np.inf], dtype=np.float32))
        invalid = [b"not a wav", wav_bytes()[:-20], wav_bytes(rate=24000),
                   wav_bytes(channels=2), floating.getvalue()]
        for index, data in enumerate(invalid):
            with self.subTest(index=index):
                archive = self.archive(f"corrupt-{index}.zip", {"EMOTION100_001": data})
                output = self.root / f"corrupt-out-{index}"
                with self.assertRaises(corpus.CorpusError):
                    corpus.prepare_corpus(archive, output, None)
                self.assertFalse(output.exists())
        missing = self.root / "missing.zip"
        with zipfile.ZipFile(missing, "w") as handle:
            handle.writestr("EMOTION100_001.wav", wav_bytes())
        with self.assertRaisesRegex(corpus.CorpusError, "Missing 423"):
            corpus.prepare_corpus(missing, self.root / "missing-out", None)
        with self.assertRaisesRegex(corpus.CorpusError, "SHA256 mismatch"):
            corpus.prepare_corpus(missing, self.root / "hash-out", "0" * 64)
        with self.assertRaises(corpus.CorpusError):
            corpus.metrics(np.array([np.nan]), 48000)


if __name__ == "__main__":
    unittest.main()

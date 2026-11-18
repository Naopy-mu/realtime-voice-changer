"""CPU-only validation of the private runner's real file and launch guards."""
import builtins
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import wave

TOOLKIT = Path(__file__).resolve().parents[1] / "toolkit"
sys.path.insert(0, str(TOOLKIT))
import run_training as runner
import preflight


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class TrainingRunnerTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        upstream = self.root / "upstream"
        (upstream / ".git").mkdir(parents=True)
        real_upstream = TOOLKIT.parent / "upstream-ready"
        source = upstream / "beatrice_trainer" / "__main__.py"
        source.parent.mkdir()
        shutil.copyfile(real_upstream / "beatrice_trainer" / "__main__.py", source)
        config = runner.read_json(real_upstream / "assets" / "default_config.json")
        write_json(upstream / "assets" / "default_config.json", config)
        for key in runner.ASSET_PATH_KEYS:
            target = upstream / config[key]
            if key.endswith("_dir"):
                target = target / "fixture.wav"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"source-asset-fixture")
        files = [{"path": p.relative_to(self.root).as_posix(),
                  "sha256": runner.sha256_file(p), "size": p.stat().st_size}
                 for p in sorted(upstream.rglob("*")) if p.is_file()]
        write_json(self.root / "upstream_source_report.json",
                   {"revision": runner.SOURCE_REVISION,
                    "source_sha256": runner.SOURCE_SHA256, "files": files})
        clips = []
        for index in range(424):
            split = "train" if index < 404 else "heldout"
            relative = f"{split}/kokage_mono/{index:03d}.wav"
            path = self.root / "data" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                audio.writeframes(struct.pack("<h", index + 1) * 256)
            clips.append({"id": f"clip_{index}", "split": split,
                          "source": {"sha256": hashlib.sha256(str(index).encode()).hexdigest()},
                          "prepared": {"path": relative, "sha256": runner.sha256_file(path),
                                       "format": {"sample_rate": 24000, "channels": 1,
                                                  "sample_width_bytes": 2, "frames": 256}}})
        self.manifest = {"schema_version": 1, "complete": True,
                         "corpus_id": "kokage-mono-ita-v5", "speaker_id": "kokage_mono",
                         "clips": clips}
        self.manifest_path = self.root / "data" / "manifest.json"
        write_json(self.manifest_path, self.manifest)

    def test_paths_and_tampered_source_are_refused(self):
        for path in ("../escape", "/escape", "a//b", "a/./b", "a/../b", "a/",
                     "C:/escape", r"a\b", "a. /b"):
            with self.subTest(path=path), self.assertRaises(runner.ValidationError):
                runner.safe_path(self.root, path)
        self.assertEqual(runner.verify_upstream(self.root)["source_sha256"], runner.SOURCE_SHA256)
        asset = self.root / "upstream" / "assets" / "test" / "fixture.wav"
        asset.write_bytes(b"tampered")
        with self.assertRaisesRegex(runner.ValidationError, "SHA256 mismatch"):
            runner.verify_upstream(self.root)

    def test_real_manifest_schema_audio_hashes_and_heldout_separation(self):
        self.assertEqual(runner.verify_dataset(self.root)["train_clips"], 404)
        heldout = self.manifest["clips"][-1]
        train = self.manifest["clips"][0]
        # Even a manifest whose replacement file hash and header are internally
        # consistent must fail if identical audio leaks across the split.
        shutil.copyfile(self.root / "data" / train["prepared"]["path"],
                        self.root / "data" / heldout["prepared"]["path"])
        heldout["prepared"]["sha256"] = train["prepared"]["sha256"]
        write_json(self.manifest_path, self.manifest)
        with self.assertRaisesRegex(runner.ValidationError, "both train and heldout"):
            runner.verify_dataset(self.root)

    def test_dataset_tampering_and_unlisted_training_audio_are_refused(self):
        extra = self.root / "data" / "train" / "kokage_mono" / "unlisted.wav"
        extra.write_bytes(b"extra")
        with self.assertRaisesRegex(runner.ValidationError, "Unexpected or missing"):
            runner.verify_dataset(self.root)
        extra.unlink()
        clip = self.root / "data" / self.manifest["clips"][0]["prepared"]["path"]
        clip.write_bytes(b"changed")
        with self.assertRaisesRegex(runner.ValidationError, "SHA256 mismatch"):
            runner.verify_dataset(self.root)

    def test_config_uses_official_assets_training_only_and_distinct_modes(self):
        main = runner.build_config(self.root, self.root / "output" / "main", runner.parse_args([]))
        smoke = runner.build_config(self.root, self.root / "output" / "smoke", runner.parse_args(["--smoke"]))
        self.assertEqual((main["n_steps"], main["batch_size"], main["num_workers"]), (10000, 4, 4))
        self.assertEqual(smoke["n_steps"], 20)
        self.assertEqual(Path(main["data_dir"]), self.root / "data" / "train")
        self.assertEqual(Path(main["in_test_wav_dir"]), self.root / "upstream" / "assets" / "test")
        self.assertTrue(all(Path(main[key]).is_absolute() for key in runner.ASSET_PATH_KEYS))

    def test_check_only_needs_no_torch_or_allocation_and_writes_nothing(self):
        before = {p.relative_to(self.root) for p in self.root.rglob("*")}
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name.split(".")[0] in ("torch", "torchaudio", "preflight"):
                raise AssertionError(f"check-only attempted to import {name}")
            return original_import(name, *args, **kwargs)

        with mock.patch.object(runner, "kit_root", return_value=self.root), \
                mock.patch("builtins.__import__", side_effect=guarded_import), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(runner.main(["--smoke", "--check-only"]), 0)
        self.assertEqual(json.loads(output.getvalue())["training_config"]["n_steps"], 20)
        self.assertEqual(before, {p.relative_to(self.root) for p in self.root.rglob("*")})

    def test_missing_allocation_refuses_actual_launch_without_creating_output(self):
        toolkit = self.root / "toolkit"
        toolkit.mkdir()
        for name in ("run_training.py", "preflight.py"):
            shutil.copyfile(TOOLKIT / name, toolkit / name)
        environment = os.environ.copy()
        for key in preflight.SCHEDULER_KEYS:
            environment.pop(key, None)
        result = subprocess.run([sys.executable, "-I", str(toolkit / "run_training.py"), "--smoke"],
                                capture_output=True, text=True, encoding="utf-8", env=environment, timeout=30)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("No scheduler allocation", result.stderr)
        self.assertFalse((self.root / "output").exists())

    def test_resume_requires_consistent_checkpoint_identity_and_total_steps(self):
        output = self.root / "output" / "main"
        config = runner.build_config(self.root, output, runner.parse_args([]))
        identity = {"dataset": runner.verify_dataset(self.root), "upstream": runner.verify_upstream(self.root)}
        output.mkdir(parents=True)
        with self.assertRaisesRegex(runner.ValidationError, "already exists"):
            runner.validate_output(output, False, identity, config, "main")
        (output / "checkpoint_latest.pt.gz").write_bytes(b"step20")
        (output / "checkpoint_train_00000020.pt.gz").write_bytes(b"step20")
        metadata = {"identity": identity, "mode": "main",
                    "training_hyperparameters": runner.comparable_config(config)}
        write_json(output / "runner_metadata.json", metadata)
        runner.validate_output(output, True, identity, config, "main")
        with self.assertRaisesRegex(runner.ValidationError, "identity differs"):
            runner.validate_output(output, True, {"different": True}, config, "main")
        with self.assertRaisesRegex(runner.ValidationError, "total target"):
            runner.validate_output(output, True, identity, dict(config, n_steps=20), "main")
        (output / "checkpoint_latest.pt.gz").write_bytes(b"stale")
        with self.assertRaisesRegex(runner.ValidationError, "Latest checkpoint differs"):
            runner.validate_output(output, True, identity, config, "main")

    def test_actual_local_environment_cannot_pass_cuda_preflight(self):
        # This exercises the real environment, without mocking torch/CUDA as
        # available. The Windows CPU application venv must never qualify.
        report = preflight.collect_report(self.root, allocation_confirmed=True)
        self.assertFalse(report["ok"])
        self.assertFalse(report["cuda_test"]["passed"])
        self.assertTrue(report["errors"])


if __name__ == "__main__":
    unittest.main()

"""Unit tests for scripts/rave_colab.py and the generated Colab notebook."""

from __future__ import annotations

import ast
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import rave_colab  # noqa: E402


class TestLockSettings(unittest.TestCase):
    def test_create_and_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "runs" / "exp.json"
            settings = {"architecture": "v2", "sampling_rate": 44100, "channels": "mono"}
            rave_colab.lock_settings(cfg, settings)
            self.assertTrue(cfg.exists())
            # Matching settings succeed
            rave_colab.lock_settings(cfg, settings)
            # Changed settings raise ValueError with diff
            with self.assertRaises(ValueError) as ctx:
                rave_colab.lock_settings(cfg, {**settings, "sampling_rate": 48000})
            self.assertIn("sampling_rate", str(ctx.exception))


class TestFindTrainingRuns(unittest.TestCase):
    def test_matches_ten_hex_hash_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            (runs / "drums_0123456789").mkdir()
            (runs / "drums_abcdef0123").mkdir()
            (runs / "drums_short").mkdir()
            (runs / "drums_0123456789_extra").mkdir()
            (runs / "other_0123456789").mkdir()

            found = [p.name for p in rave_colab.find_training_runs(runs, "drums")]
            self.assertEqual(found, ["drums_0123456789", "drums_abcdef0123"])


class TestPrepareDataset(unittest.TestCase):
    def test_raw_mode_copies_audio_and_links_partitions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            audio = base / "drive" / "audio" / "exp"
            audio.mkdir(parents=True)
            (audio / "kick.wav").write_bytes(b"RIFFfakewav")
            (audio / "notes.txt").write_text("ignore me")

            drive_root = base / "drive"
            local_root = base / "local"

            db_path = rave_colab.prepare_dataset(
                audio,
                drive_root,
                "exp_44100hz_1ch",
                channels=1,
                sampling_rate=44100,
                mode="raw",
                local_root=local_root,
            )
            self.assertTrue((db_path / "kick.wav").exists())
            self.assertFalse((db_path / "notes.txt").exists())
            self.assertTrue((db_path / ".ready").exists())
            self.assertTrue((db_path / "partitions").is_symlink())
            self.assertEqual(
                (db_path / "partitions").resolve(),
                (drive_root / "datasets" / "exp_44100hz_1ch_partitions").resolve(),
            )

    def test_preprocessed_mode_extracts_cached_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            drive_root = base / "drive"
            local_root = base / "local"
            ds_dir = drive_root / "datasets"
            ds_dir.mkdir(parents=True)

            # Create a fake preprocessed archive on Drive
            src_payload = base / "payload"
            src_payload.mkdir()
            (src_payload / "data.mdb").write_bytes(b"lmdb-placeholder")
            archive = ds_dir / "exp_44100hz_1ch.tar"
            with tarfile.open(archive, "w") as tar:
                tar.add(src_payload / "data.mdb", arcname="data.mdb")

            db_path = rave_colab.prepare_dataset(
                base / "unused_audio",
                drive_root,
                "exp_44100hz_1ch",
                channels=1,
                sampling_rate=44100,
                mode="preprocessed",
                local_root=local_root,
            )
            self.assertTrue((db_path / "data.mdb").exists())
            self.assertTrue((db_path / ".ready").exists())
            self.assertTrue((db_path / "partitions").is_symlink())


class TestCommandBuilders(unittest.TestCase):
    def test_build_train_cmd_defaults_and_overrides(self) -> None:
        cmd = rave_colab.build_train_cmd(
            name="synth",
            db_path="/tmp/db",
            out_path="/tmp/runs",
            architecture="v2",
            regularization="wasserstein",
            causal=True,
            noise=True,
            channels="midside",
            sampling_rate=48000,
            normalize="each",
            one_batch_per_file=True,
            batch=4,
            max_steps=500000,
            val_every=2500,
            precision="bf16-mixed",
            beta=0.1,
            ema=0.999,
            overrides=["CAPACITY=64"],
            resume="/tmp/runs/synth_0123456789/version_0/checkpoints/last.ckpt",
        )
        self.assertEqual(cmd[:2], ["rave", "train"])
        self.assertIn("--midside", cmd)
        self.assertNotIn("--channels", cmd)
        self.assertIn("SAMPLING_RATE=48000", cmd)
        self.assertIn("CAPACITY=64", cmd)
        self.assertIn("--normalize", cmd)
        self.assertIn("each", cmd)
        self.assertIn("--one_batch_per_file", cmd)
        self.assertIn("--beta", cmd)
        self.assertIn("--ema", cmd)
        self.assertIn("--precision", cmd)
        self.assertIn("bf16-mixed", cmd)
        self.assertIn("--resume", cmd)
        self.assertIn("--device", cmd)

    def test_build_train_cmd_no_sr_override_for_44100(self) -> None:
        cmd = rave_colab.build_train_cmd(
            name="mono_run",
            db_path="/tmp/db",
            out_path="/tmp/runs",
            sampling_rate=44100,
            channels="mono",
        )
        self.assertIn("--channels", cmd)
        self.assertFalse(any("SAMPLING_RATE=" in part for part in cmd))

    def test_build_export_cmd_modes(self) -> None:
        cmd_fid = rave_colab.build_export_cmd(
            run_path="/tmp/last.ckpt",
            out_path="/tmp/exports",
            name="model_step1000",
            streaming=True,
            db_path="/tmp/db",
            fidelity=0.95,
            max_chunks=1000,
        )
        self.assertIn("--streaming", cmd_fid)
        self.assertIn("--fidelity", cmd_fid)
        self.assertIn("--db_path", cmd_fid)
        self.assertIn("--max_chunks", cmd_fid)

        cmd_lat = rave_colab.build_export_cmd(
            run_path="/tmp/last.ckpt",
            out_path="/tmp/exports",
            name="model_step1000",
            latent_size=16,
            ema_weights=True,
        )
        self.assertIn("--latent_size", cmd_lat)
        self.assertIn("16", cmd_lat)
        self.assertNotIn("--fidelity", cmd_lat)
        self.assertIn("--ema_weights", cmd_lat)

        cmd_raw = rave_colab.build_export_cmd(
            run_path="/tmp/last.ckpt",
            out_path="/tmp/exports",
            name="model_step1000",
            db_path="/tmp/db",
            no_pca=True,
        )
        self.assertIn("--no_pca", cmd_raw)
        self.assertNotIn("--db_path", cmd_raw)


class TestGeneratedNotebook(unittest.TestCase):
    def test_notebook_structure_syntax_and_helper_sync(self) -> None:
        nb_path = ROOT / "notebooks" / "train_rave_colab.ipynb"
        self.assertTrue(nb_path.exists(), "notebook must be generated")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(nb["metadata"].get("accelerator"), "GPU")

        helper_src = (ROOT / "scripts" / "rave_colab.py").read_text(encoding="utf-8").strip("\n")
        found_helper_cell = False

        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            if src.startswith("%%writefile /content/rave_colab.py\n"):
                embedded = src.split("\n", 1)[1].strip("\n")
                self.assertEqual(
                    embedded,
                    helper_src,
                    "Embedded rave_colab.py is out of sync; re-run scripts/build_notebook.py",
                )
                found_helper_cell = True
                continue
            # Strip IPython line magics (e.g. %load_ext, %tensorboard) before AST check
            cleaned = "\n".join(
                line for line in src.splitlines() if not line.lstrip().startswith("%")
            )
            try:
                ast.parse(cleaned)
            except SyntaxError as exc:
                self.fail(f"SyntaxError in code cell {idx}: {exc}")

        self.assertTrue(found_helper_cell, "Helper %%writefile cell not found in notebook")


if __name__ == "__main__":
    unittest.main()

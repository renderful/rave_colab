"""Helpers for running RAVE 2.4 training on Google Colab.

Everything that must survive Colab disconnections (runs, checkpoints, preprocessed
dataset archives, train/val partitions, and locked experiment settings) is stored
on Google Drive. Datasets are staged on local Colab SSD for fast training I/O.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence

LOCAL_ROOT = Path("/content/rave_local")
PROGRESS_EVERY = 60  # seconds between throttled carriage-return progress updates

AUDIO_EXTENSIONS = {
    ".wav",
    ".aif",
    ".aiff",
    ".flac",
    ".mp3",
    ".ogg",
    ".opus",
    ".m4a",
    ".aac",
}


# ------------------------------------------------------------------ process --

def run(cmd: Sequence[object], progress_every: int = PROGRESS_EVERY) -> int:
    """Run a command, stream output with throttled progress bars, and handle SIGINT cleanly."""
    str_cmd = [str(c) for c in cmd]
    print("$ " + " ".join(shlex.quote(c) for c in str_cmd), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(
        str_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )
    assert proc.stdout is not None
    buf = ""
    last_progress = 0.0
    try:
        while True:
            chunk = os.read(proc.stdout.fileno(), 65536)
            if not chunk:
                break
            buf += chunk.decode(errors="replace")
            while True:
                idx = [i for i in (buf.find("\n"), buf.find("\r")) if i >= 0]
                if not idx:
                    break
                i = min(idx)
                line, sep, buf = buf[:i], buf[i], buf[i + 1 :]
                if sep == "\n":
                    print(line, flush=True)
                elif line.strip() and (time.time() - last_progress) > progress_every:
                    print(line, flush=True)
                    last_progress = time.time()
        if buf.strip():
            print(buf, flush=True)
    except KeyboardInterrupt:
        print("\nInterrupted: stopping process cleanly (this may take a moment)...", flush=True)
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
        raise
    return proc.wait()


def check(cmd: Sequence[object], **kwargs) -> None:
    """Run a command and raise RuntimeError on non-zero exit code."""
    code = run(cmd, **kwargs)
    if code != 0:
        raise RuntimeError(f"command failed (exit code {code}), see output above")


# ----------------------------------------------------------------- settings --

def lock_settings(path: str | Path, settings: Mapping[str, object]) -> None:
    """Persist immutable experiment settings to Drive and verify them on resume."""
    path = Path(path)
    if path.exists():
        saved = json.loads(path.read_text())
        diff = {k: (saved.get(k), v) for k, v in settings.items() if saved.get(k) != v}
        if diff:
            lines = "\n".join(
                f"  {k}: saved {old!r}, now {new!r}" for k, (old, new) in diff.items()
            )
            raise ValueError(
                f"These settings changed since this experiment was started ({path}):\n{lines}\n"
                "Restore them to resume training, or choose a new EXPERIMENT name to start fresh."
            )
        print(f"Settings match saved experiment config ({path.name}).")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(settings), indent=2))
        tmp.replace(path)
        print(f"New experiment: locked settings saved to {path}")


# ------------------------------------------------------------------ dataset --

def _copy_audio(src: str | Path, dst: str | Path) -> int:
    src_path = Path(src)
    dst_path = Path(dst)
    count = 0
    for f in sorted(src_path.rglob("*")):
        if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS:
            target = dst_path / f.relative_to(src_path)
            if not target.exists() or target.stat().st_size != f.stat().st_size:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, target)
            count += 1
    return count


def _link_partitions(local_db: Path, drive_partitions: Path) -> None:
    """Keep acids-dataset train/val partitions on Drive so resumes reuse the exact split."""
    drive_partitions.mkdir(parents=True, exist_ok=True)
    local_parts = local_db / "partitions"
    if local_parts.is_symlink():
        if local_parts.resolve() == drive_partitions.resolve():
            return
        local_parts.unlink()
    elif local_parts.exists():
        for f in local_parts.iterdir():
            dest = drive_partitions / f.name
            if not dest.exists():
                shutil.copy2(f, dest)
        shutil.rmtree(local_parts)
    local_parts.symlink_to(drive_partitions, target_is_directory=True)


def check_dataset_health(audio_dir: str | Path, max_files: int = 200) -> int:
    """Scan an audio folder with acids-dataset for clipping, DC offset, and silence."""
    audio_path = Path(audio_dir)
    if not audio_path.is_dir():
        raise FileNotFoundError(
            f"audio folder {audio_path} not found: upload your audio files to Google Drive first."
        )
    cmd = [
        "acids-dataset",
        "info",
        "--path",
        str(audio_path),
        "--health",
        "--nowrite_index",
    ]
    if max_files > 0:
        cmd += ["--health_max_files", str(max_files)]
    return run(cmd)


def prepare_dataset(
    audio_dir: str | Path,
    drive_root: str | Path,
    dataset_name: str,
    channels: int,
    sampling_rate: int,
    num_signal: int = 131072,
    mode: str = "preprocessed",
    local_root: Path = LOCAL_ROOT,
) -> Path:
    """Stage the dataset on fast local disk while persisting artifacts and splits on Drive.

    Modes:
    - "preprocessed": runs `rave preprocess` once, caches a single .tar archive on Drive,
      and extracts it to local SSD on subsequent Colab sessions. Recommended for long runs.
    - "raw": RAVE 2.4 on-the-fly raw audio loading. Copies audio files to local SSD (faster
      than Google Drive FUSE) and symlinks train/val partitions to Drive.
    """
    if mode not in ("preprocessed", "raw"):
        raise ValueError(f"unsupported dataset mode {mode!r}; choose 'preprocessed' or 'raw'")

    drive_ds = Path(drive_root) / "datasets"
    drive_partitions = drive_ds / f"{dataset_name}_partitions"

    if mode == "raw":
        local_audio = local_root / "audio" / dataset_name
        ready = local_audio / ".ready"
        if ready.exists():
            print(f"Raw audio already staged on local disk: {local_audio}")
        else:
            if not Path(audio_dir).is_dir():
                raise FileNotFoundError(
                    f"audio folder {audio_dir} not found: upload your audio files there."
                )
            print(f"Copying audio files from {audio_dir} to local disk...", flush=True)
            n = _copy_audio(audio_dir, local_audio)
            if n == 0:
                raise FileNotFoundError(f"no audio files found in {audio_dir}")
            print(f"Staged {n} audio file(s) for raw on-the-fly training.")
            ready.touch()
        _link_partitions(local_audio, drive_partitions)
        return local_audio

    archive = drive_ds / f"{dataset_name}.tar"
    local_db = local_root / "datasets" / dataset_name
    ready = local_db / ".ready"

    if ready.exists():
        print(f"Preprocessed dataset already available on local disk: {local_db}")
    elif archive.exists():
        size_gb = archive.stat().st_size / 1e9
        print(f"Copying preprocessed dataset archive from Drive ({size_gb:.2f} GB)...", flush=True)
        shutil.rmtree(local_db, ignore_errors=True)
        local_db.mkdir(parents=True, exist_ok=True)
        tmp = local_root / f"{dataset_name}.tar"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive, tmp)
        with tarfile.open(tmp) as tar:
            tar.extractall(local_db, filter="data")
        tmp.unlink()
        ready.touch()
    else:
        if not Path(audio_dir).is_dir():
            raise FileNotFoundError(
                f"audio folder {audio_dir} not found: upload your audio files there."
            )
        local_audio = local_root / "audio" / dataset_name
        print(f"Copying audio files from {audio_dir} to local disk...", flush=True)
        n = _copy_audio(audio_dir, local_audio)
        if n == 0:
            raise FileNotFoundError(f"no audio files found in {audio_dir}")
        print(f"Found {n} audio file(s). Running rave preprocess...", flush=True)
        shutil.rmtree(local_db, ignore_errors=True)
        check(
            [
                "rave",
                "preprocess",
                "--input_path",
                local_audio,
                "--output_path",
                local_db,
                "--channels",
                channels,
                "--sampling_rate",
                sampling_rate,
                "--num_signal",
                num_signal,
            ]
        )
        print("Archiving preprocessed dataset to Drive (only done once)...", flush=True)
        tmp = local_root / f"{dataset_name}.tar"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tmp, "w") as tar:
            for item in sorted(local_db.iterdir()):
                if item.name != "partitions":
                    tar.add(item, arcname=item.name)
        drive_ds.mkdir(parents=True, exist_ok=True)
        tmp_drive = archive.with_suffix(".tar.tmp")
        shutil.copyfile(tmp, tmp_drive)
        tmp_drive.replace(archive)  # atomic rename prevents half-written archives
        tmp.unlink()
        ready.touch()

    _link_partitions(local_db, drive_partitions)
    return local_db


# -------------------------------------------------------------- checkpoints --

_SCAN_SCRIPT = r"""
import json, os, sys, torch
from pathlib import Path

out = []
for root in sys.argv[1:]:
    for p in Path(root).rglob("*.ckpt"):
        try:
            c = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
            ft = c.get("finetune")
            gs = int(c.get("global_step", 0))
            step = int(ft["steps"]) if isinstance(ft, dict) and "steps" in ft else gs
            out.append({"path": str(p), "step": step, "mtime": os.path.getmtime(p)})
        except Exception as e:
            out.append({"path": str(p), "error": f"{type(e).__name__}: {e}"})
print("@@SCAN@@" + json.dumps(out))
"""


def scan_checkpoints(*roots: str | Path) -> list[dict]:
    """Read training steps of every readable .ckpt under roots, ignoring truncated files."""
    existing = [str(r) for r in roots if Path(r).exists()]
    if not existing:
        return []
    proc = subprocess.run(
        [sys.executable, "-c", _SCAN_SCRIPT, *existing],
        capture_output=True,
        text=True,
    )
    lines = [line for line in proc.stdout.splitlines() if line.startswith("@@SCAN@@")]
    if not lines:
        raise RuntimeError("could not scan checkpoints:\n" + proc.stderr[-3000:])
    found = json.loads(lines[-1][len("@@SCAN@@") :])
    for entry in found:
        if "error" in entry:
            print(f"  ignoring unreadable checkpoint {entry['path']} ({entry['error'][:120]})")
    return [entry for entry in found if "error" not in entry]


def latest_checkpoint(*roots: str | Path) -> dict | None:
    """Return the most advanced readable checkpoint (highest step, then newest mtime)."""
    ckpts = scan_checkpoints(*roots)
    if not ckpts:
        return None
    return max(ckpts, key=lambda c: (c["step"], c["mtime"]))


def find_training_runs(runs_dir: str | Path, name: str) -> list[Path]:
    """Find run folders created by `rave train --name <name>` (<name>_<10 hex chars>)."""
    pattern = re.compile(re.escape(name) + r"_[0-9a-f]{10}")
    runs_path = Path(runs_dir)
    if not runs_path.exists():
        return []
    return sorted(
        p for p in runs_path.iterdir() if p.is_dir() and pattern.fullmatch(p.name)
    )


# ------------------------------------------------------------- CLI builders --

def build_train_cmd(
    *,
    name: str,
    db_path: str | Path,
    out_path: str | Path,
    architecture: str = "v2",
    regularization: str = "default",
    causal: bool = False,
    noise: bool = False,
    no_encoder_freeze: bool = False,
    adv_at_start: bool = False,
    channels: str = "mono",
    sampling_rate: int = 44100,
    n_signal: int = 131072,
    augmentations: Iterable[str] = ("mute", "compress", "gain"),
    normalize: str = "none",
    one_batch_per_file: bool = False,
    batch: int = 8,
    max_steps: int = 3_000_000,
    val_every: int = 5000,
    save_every: int = 200_000,
    workers: int = 2,
    device: str = "cuda:0",
    precision: str = "32",
    beta: float | None = None,
    ema: float | None = None,
    overrides: Iterable[str] = (),
    resume: str | Path | None = None,
) -> list[str]:
    """Build a RAVE 2.4 `rave train` command with validated flags."""
    cmd: list[str] = [
        "rave",
        "train",
        "--name",
        name,
        "--db_path",
        str(db_path),
        "--out_path",
        str(out_path),
        "--config",
        architecture,
    ]
    if regularization and regularization != "default":
        cmd += ["--config", regularization]
    if causal:
        cmd += ["--config", "causal"]
    if noise:
        cmd += ["--config", "noise"]
    if no_encoder_freeze:
        cmd += ["--config", "no_encoder_freeze"]
    if adv_at_start:
        cmd += ["--config", "adv_at_start"]

    for aug in augmentations:
        aug = aug.strip()
        if aug:
            cmd += ["--augment", aug]

    if channels == "stereo":
        cmd += ["--stereo"]
    elif channels == "midside":
        cmd += ["--midside"]
    elif channels == "mono":
        cmd += ["--channels", "1"]
    else:
        raise ValueError(f"unsupported channels mode {channels!r}; use mono, stereo, or midside")

    if normalize and normalize != "none":
        cmd += ["--normalize", normalize]
    if one_batch_per_file:
        cmd += ["--one_batch_per_file"]

    override_list = [o.strip() for o in overrides if o.strip()]
    has_sr_override = any(o.startswith("SAMPLING_RATE=") for o in override_list)
    if sampling_rate != 44100 and not has_sr_override:
        override_list.insert(0, f"SAMPLING_RATE={sampling_rate}")
    for ov in override_list:
        cmd += ["--override", ov]

    if beta is not None:
        cmd += ["--beta", str(beta)]
    if ema is not None:
        cmd += ["--ema", str(ema)]

    cmd += [
        "--n_signal",
        str(n_signal),
        "--batch",
        str(batch),
        "--max_steps",
        str(max_steps),
        "--val_every",
        str(val_every),
        "--save_every",
        str(save_every),
        "--workers",
        str(workers),
        "--device",
        device,
        "--precision",
        precision,
    ]

    if resume is not None:
        cmd += ["--resume", str(resume)]

    return cmd


def build_export_cmd(
    *,
    run_path: str | Path,
    out_path: str | Path,
    name: str,
    streaming: bool = True,
    db_path: str | Path | None = None,
    fidelity: float = 0.95,
    latent_size: int | None = None,
    no_pca: bool = False,
    max_chunks: int = 2000,
    ema_weights: bool = False,
    device: str = "cuda:0",
) -> list[str]:
    """Build a RAVE 2.4 `rave export` command."""
    cmd: list[str] = [
        "rave",
        "export",
        "--run",
        str(run_path),
        "--name",
        name,
        "--out_path",
        str(out_path),
        "--device",
        device,
    ]
    if streaming:
        cmd += ["--streaming"]
    if ema_weights:
        cmd += ["--ema_weights"]
    if no_pca:
        cmd += ["--no_pca"]
    elif latent_size is not None and latent_size > 0:
        cmd += ["--latent_size", str(latent_size)]
    else:
        cmd += ["--fidelity", str(fidelity)]

    if db_path is not None and not no_pca:
        cmd += ["--db_path", str(db_path)]
        if max_chunks > 0:
            cmd += ["--max_chunks", str(max_chunks)]

    return cmd


# ------------------------------------------------------------- drive trash --

def purge_trashed_checkpoints(dry_run: bool = True) -> tuple[int, int]:
    """Permanently delete trashed RAVE *.ckpt files so Drive trash does not exhaust quota.

    Only touches trashed files named *.ckpt whose parent folder is named "checkpoints".
    Requires `authorize_drive_api()` to have been called in the Colab session.
    """
    from googleapiclient.discovery import build

    service = build("drive", "v3", cache_discovery=False)
    folder_names: dict[str, str | None] = {}
    freed = 0
    count = 0
    token = None

    while True:
        res = (
            service.files()
            .list(
                q="trashed = true and name contains '.ckpt'",
                spaces="drive",
                pageToken=token,
                fields="nextPageToken, files(id, name, size, parents)",
                pageSize=200,
            )
            .execute()
        )
        for item in res.get("files", []):
            if not item["name"].endswith(".ckpt"):
                continue
            parent_names = []
            for pid in item.get("parents", []):
                if pid not in folder_names:
                    try:
                        folder_names[pid] = (
                            service.files()
                            .get(fileId=pid, fields="name")
                            .execute()["name"]
                        )
                    except Exception:
                        folder_names[pid] = None
                parent_names.append(folder_names[pid])
            if "checkpoints" not in parent_names:
                continue
            size = int(item.get("size", 0))
            if not dry_run:
                service.files().delete(fileId=item["id"]).execute()
            freed += size
            count += 1
        token = res.get("nextPageToken")
        if token is None:
            break

    verb = "would free" if dry_run else "freed"
    print(f"{count} trashed RAVE checkpoint(s): {verb} {freed / 1e9:.2f} GB")
    return count, freed


def authorize_drive_api() -> None:
    from google.colab import auth

    auth.authenticate_user()


def start_trash_purger(every_minutes: int = 30) -> None:
    """Purge trashed RAVE checkpoints periodically on a daemon thread during training."""

    def _loop() -> None:
        while True:
            time.sleep(every_minutes * 60)
            try:
                purge_trashed_checkpoints(dry_run=False)
            except Exception as exc:
                print(f"[trash purge failed: {exc}]")

    threading.Thread(target=_loop, daemon=True).start()
    print(f"Trashed RAVE checkpoints will be purged every {every_minutes} minutes.")

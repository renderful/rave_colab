#!/usr/bin/env python3
"""Generate notebooks/train_rave_colab.ipynb from scripts/rave_colab.py.

Embedding scripts/rave_colab.py inside a `%%writefile /content/rave_colab.py` cell
keeps the generated Colab notebook 100% self-contained when opened directly via
`https://colab.research.google.com/github/...`.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HELPER_PATH = ROOT / "scripts" / "rave_colab.py"
OUT_PATH = ROOT / "notebooks" / "train_rave_colab.ipynb"


def _lines(text: str) -> list[str]:
    text = text.strip("\n")
    if not text:
        return []
    parts = text.splitlines(keepends=True)
    return parts


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _lines(text),
    }


def code_cell(text: str, *, form_view: bool = False) -> dict:
    meta: dict = {}
    if form_view:
        meta["cellView"] = "form"
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": meta,
        "outputs": [],
        "source": _lines(text),
    }


def build_notebook() -> dict:
    helper_src = HELPER_PATH.read_text(encoding="utf-8").strip("\n")

    cells = [
        md_cell(
            """
# Train a RAVE 2.4 model on Google Colab

Train a [RAVE 2.4](https://acids-rave.readthedocs.io/en/latest/whats_new/) neural audio model on your own audio corpus with full **Google Drive persistence** (survives Colab disconnections), **TensorBoard monitoring**, and **streaming `.ts` export** for [`nn~`](https://github.com/acids-ircam/nn_tilde) (Max/MSP, Pure Data), the RAVE VST, and Python (`torch.jit.load`).

### Quick start
1. Select a GPU runtime: **Runtime > Change runtime type > GPU** (T4, L4, or A100).
2. Upload your audio files (`.wav`, `.flac`, `.aiff`, `.mp3`, etc.) to Google Drive at `MyDrive/RAVE/audio/<EXPERIMENT>/`.
   - At least 1-3 hours of coherent audio is recommended. With less than an hour, keep data augmentations enabled.
3. Configure your experiment in the **Settings** cell below.
4. Click **Runtime > Run all**.

### Google Drive layout
```text
MyDrive/RAVE/
├── audio/<EXPERIMENT>/          # your raw audio corpus
├── datasets/                    # cached preprocessed .tar archive + train/val partitions
├── runs/<EXPERIMENT>_<hash>/    # checkpoints, TensorBoard logs, config.gin
├── runs/<EXPERIMENT>.json       # locked model & data settings for safe resume
└── exports/                     # exported TorchScript (.ts) models
```

> **Training duration:** A full `v2` model typically needs 1M-3M steps (phase 2 adversarial training starts at 1M steps for `v2`, or 200k steps for `wasserstein`). Plan across multiple Colab sessions.
            """
        ),
        md_cell(
            """
## Resuming after a Colab disconnect

Colab sessions disconnect periodically due to idle timeouts or compute limits. **Nothing is lost** because checkpoints, locked settings, preprocessed datasets, and train/validation splits live on Google Drive:

1. Reconnect to a GPU runtime.
2. Run **Runtime > Run all** with the **same settings**.
3. Training automatically resumes from the highest-step readable checkpoint (`VAL_EVERY` controls how frequently checkpoints are written).

Keep the browser tab open while training to minimize idle disconnects.
            """
        ),
        code_cell(
            """
#@title Settings
#@markdown ### Experiment & Paths
#@markdown Changing `EXPERIMENT` starts a brand-new model.
EXPERIMENT = "my_model" #@param {type:"string"}
DRIVE_ROOT = "/content/drive/MyDrive/RAVE" #@param {type:"string"}
#@markdown Optional custom audio folder on Drive (leave empty to use `DRIVE_ROOT/audio/EXPERIMENT`).
AUDIO_FOLDER = "" #@param {type:"string"}

#@markdown ### Dataset (locked once training starts)
#@markdown `preprocessed` caches a fast local database on Drive (recommended for long trainings). `raw` decodes audio on the fly (RAVE 2.4 quick start).
DATASET_MODE = "preprocessed" #@param ["preprocessed", "raw"]
SAMPLING_RATE = 44100 #@param {type:"integer"}
NUM_SIGNAL = 131072 #@param {type:"integer"}
NORMALIZE = "none" #@param ["none", "each", "dataset", "dataset_compress"]
ONE_BATCH_PER_FILE = False #@param {type:"boolean"}

#@markdown ### Model Architecture (locked once training starts)
ARCHITECTURE = "v2" #@param ["v2", "v2_small", "v1", "v3", "v4", "discrete", "v2_nopqmf", "v2_nopqmf_small"]
#@markdown `wasserstein` yields a smoother latent space and enters phase 2 sooner (200k steps vs 1M).
REGULARIZATION = "default" #@param ["default", "wasserstein", "spherical"]
#@markdown Causal convolutions reduce real-time latency at a slight quality cost.
CAUSAL = False #@param {type:"boolean"}
#@markdown Add noise synthesizer (helpful for noisy or percussive sounds).
NOISE = False #@param {type:"boolean"}
CHANNELS = "mono" #@param ["mono", "stereo", "midside"]
#@markdown Comma-separated acids-dataset augmentations. Always keep `mute` so silence maps to silence.
AUGMENTATIONS = "mute,compress,gain" #@param {type:"string"}

#@markdown ### Training Schedule (safe to adjust when resuming)
#@markdown On a 16 GB T4, lower `BATCH` (e.g. 4) if you hit CUDA OOM, or use `v2_small`.
BATCH = 8 #@param {type:"integer"}
MAX_STEPS = 3000000 #@param {type:"integer"}
#@markdown Validation & checkpoint interval (lower = less work lost on disconnect).
VAL_EVERY = 5000 #@param {type:"integer"}
SAVE_EVERY = 200000 #@param {type:"integer"}
#@markdown Use `bf16-mixed` on L4/A100 GPUs for faster training; keep `32` on T4.
PRECISION = "32" #@param ["32", "bf16-mixed"]
#@markdown Resumable RAVE 2.4 flags (can be toggled when resuming).
NO_ENCODER_FREEZE = False #@param {type:"boolean"}
ADV_AT_START = False #@param {type:"boolean"}
#@markdown Optional regularization weight (`--beta`) and EMA decay (`--ema`, e.g. `0.999`). Leave empty for defaults.
BETA = "" #@param {type:"string"}
EMA = "" #@param {type:"string"}
#@markdown Optional comma-separated gin overrides (e.g. `CAPACITY=64,RAVE.phase_1_duration=300000`).
GIN_OVERRIDES = "" #@param {type:"string"}

import os
import sys
from pathlib import Path

if "/content" not in sys.path:
    sys.path.insert(0, "/content")

assert EXPERIMENT and all(c.isalnum() or c in "-_" for c in EXPERIMENT), (
    "Use only letters, digits, '-' and '_' in EXPERIMENT."
)

AUDIO_FOLDER = AUDIO_FOLDER.strip() or f"{DRIVE_ROOT}/audio/{EXPERIMENT}"
RUNS_DIR = Path(DRIVE_ROOT) / "runs"
EXPORT_DIR = Path(DRIVE_ROOT) / "exports"
N_CHANNELS = 1 if CHANNELS == "mono" else 2
AUGMENT_LIST = [a.strip() for a in AUGMENTATIONS.split(",") if a.strip()]
OVERRIDE_LIST = [o.strip() for o in GIN_OVERRIDES.split(",") if o.strip()]
BETA_VAL = float(BETA.strip()) if BETA.strip() else None
EMA_VAL = float(EMA.strip()) if EMA.strip() else None

print(f"Experiment: {EXPERIMENT}")
print(f"Audio:      {AUDIO_FOLDER} (mode={DATASET_MODE}, {SAMPLING_RATE} Hz, {CHANNELS})")
print(f"Model:      {ARCHITECTURE} (reg={REGULARIZATION}, causal={CAUSAL}, noise={NOISE})")
print(f"Output:     {RUNS_DIR}")
            """,
            form_view=True,
        ),
        md_cell(
            """
## Setup
Run these cells on every new Colab session.
            """
        ),
        code_cell(
            """
#@title Check GPU and mount Google Drive
import subprocess

gpu = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
    capture_output=True,
    text=True,
)
if gpu.returncode != 0:
    raise RuntimeError(
        "No GPU detected. Go to Runtime > Change runtime type > select a GPU, then re-run."
    )
gpu_info = gpu.stdout.strip()
print("GPU:", gpu_info)
if "T4" in gpu_info and PRECISION == "bf16-mixed":
    print("NOTE: T4 GPUs lack native bf16 tensor cores; consider setting PRECISION='32'.")

from google.colab import drive
drive.mount("/content/drive")
            """,
            form_view=True,
        ),
        code_cell(
            """
#@title Install RAVE 2.4 and audio dependencies
#@markdown RAVE 2.4 is installed from GitHub (`@master` or `@v2.4`) until v2.4 is published to PyPI.
RAVE_SOURCE = "git+https://github.com/acids-ircam/RAVE@master" #@param {type:"string"}

import subprocess
import sys

subprocess.run(
    ["apt-get", "-qq", "update"],
    check=False,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
subprocess.run(
    ["apt-get", "-qq", "install", "-y", "ffmpeg", "sox", "libsox-dev"],
    check=False,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)

print(f"Installing {RAVE_SOURCE} ...")
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", RAVE_SOURCE],
    check=True,
)

# Ensure torchcodec matches Colab's installed PyTorch ABI
def _torchcodec_ok() -> bool:
    return (
        subprocess.run(
            [sys.executable, "-c", "from torchcodec.decoders import AudioDecoder"],
            capture_output=True,
        ).returncode
        == 0
    )

if not _torchcodec_ok():
    for version in ["0.8.*", "0.7.*", "0.6.*", "0.5.*", "0.4.*", "0.3.*", "0.2.*"]:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", f"torchcodec=={version}"],
            check=False,
            capture_output=True,
        )
        if _torchcodec_ok():
            print("Matched compatible torchcodec:", version)
            break
    else:
        print("WARNING: torchcodec failed to load against this torch build; audio decoding may fail.")

subprocess.run(["rave", "--help"], capture_output=True, check=True)
verify = subprocess.run(
    [
        sys.executable,
        "-c",
        (
            "import platform, torch, torchaudio, rave; "
            "print(f'Python {platform.python_version()} | torch {torch.__version__} | "
            "torchaudio {torchaudio.__version__} | RAVE {rave.__version__}')"
        ),
    ],
    capture_output=True,
    text=True,
    check=True,
)
print(verify.stdout.strip())
            """,
            form_view=True,
        ),
        md_cell(
            """
### Helper module
Writes `/content/rave_colab.py` (Drive persistence, local SSD dataset staging, checkpoint scanning, and Drive trash cleanup). No edits required.
            """
        ),
        code_cell("%%writefile /content/rave_colab.py\n" + helper_src),
        md_cell(
            """
### (Optional) Auto-purge trashed Drive checkpoints
Each validation replaces checkpoints of several hundred MB. On mounted Google Drive, overwritten files move to **Drive Trash**, which still counts against your storage quota and can fill a 15 GB Drive within hours.

With `AUTO_PURGE` enabled, only trashed `*.ckpt` files inside a `checkpoints` folder are permanently deleted now and every 30 minutes during training. Nothing else in your trash is touched.
            """
        ),
        code_cell(
            """
#@title Drive trash auto-purger
AUTO_PURGE = True #@param {type:"boolean"}

import importlib
import rave_colab
importlib.reload(rave_colab)

if AUTO_PURGE:
    rave_colab.authorize_drive_api()
    rave_colab.purge_trashed_checkpoints(dry_run=False)
    rave_colab.start_trash_purger(every_minutes=30)
else:
    print("Auto-purge disabled. Empty Google Drive trash manually if storage fills up.")
            """,
            form_view=True,
        ),
        md_cell(
            """
## Dataset
            """
        ),
        code_cell(
            """
#@title (Optional) Check dataset health with acids-dataset
#@markdown Flags clipping, DC offset, silent, and very quiet files before training.
RUN_HEALTH_CHECK = True #@param {type:"boolean"}
HEALTH_MAX_FILES = 200 #@param {type:"integer"}

import rave_colab

if RUN_HEALTH_CHECK:
    rave_colab.check_dataset_health(AUDIO_FOLDER, max_files=HEALTH_MAX_FILES)
else:
    print("Skipping health check.")
            """,
            form_view=True,
        ),
        code_cell(
            """
#@title Lock settings and prepare dataset
#@markdown Preprocesses audio once and archives it to `DRIVE_ROOT/datasets`, or stages raw audio locally (`DATASET_MODE="raw"`).
import rave_colab

rave_colab.lock_settings(
    RUNS_DIR / f"{EXPERIMENT}.json",
    {
        "architecture": ARCHITECTURE,
        "regularization": REGULARIZATION,
        "causal": CAUSAL,
        "noise": NOISE,
        "channels": CHANNELS,
        "sampling_rate": SAMPLING_RATE,
        "num_signal": NUM_SIGNAL,
        "normalize": NORMALIZE,
        "one_batch_per_file": ONE_BATCH_PER_FILE,
        "augmentations": AUGMENT_LIST,
        "dataset_mode": DATASET_MODE,
        "audio_folder": AUDIO_FOLDER,
    },
)

dataset_name = f"{EXPERIMENT}_{SAMPLING_RATE}hz_{N_CHANNELS}ch_{NUM_SIGNAL}"
DB_PATH = rave_colab.prepare_dataset(
    AUDIO_FOLDER,
    DRIVE_ROOT,
    dataset_name,
    channels=N_CHANNELS,
    sampling_rate=SAMPLING_RATE,
    num_signal=NUM_SIGNAL,
    mode=DATASET_MODE,
)
print("Ready dataset:", DB_PATH)
            """,
            form_view=True,
        ),
        md_cell(
            """
## Training
            """
        ),
        code_cell(
            """
#@title Monitor with TensorBoard
#@markdown Click TensorBoard's refresh icon to view updated curves and validation audio. See the [TensorBoard guide](https://acids-rave.readthedocs.io/en/latest/tensorboard_guide/).
RUNS_DIR.mkdir(parents=True, exist_ok=True)
%load_ext tensorboard
%tensorboard --logdir "$RUNS_DIR"
            """,
            form_view=True,
        ),
        code_cell(
            """
#@title Train (or resume)
#@markdown Runs until `MAX_STEPS`, interruption, or Colab disconnect. Re-run this cell to resume.
import rave_colab

runs = rave_colab.find_training_runs(RUNS_DIR, EXPERIMENT)
latest = rave_colab.latest_checkpoint(*runs)

resume_path = None
should_run = True
if latest is not None:
    print(f"Found checkpoint at step {latest['step']}: {latest['path']}")
    if latest["step"] >= MAX_STEPS:
        print(f"MAX_STEPS ({MAX_STEPS}) already reached. Increase MAX_STEPS to continue training.")
        should_run = False
    else:
        resume_path = latest["path"]
elif runs:
    print("Existing run folder has no readable checkpoint yet: starting from scratch.")
else:
    print("Starting a new RAVE 2.4 training run.")

if should_run:
    cmd = rave_colab.build_train_cmd(
        name=EXPERIMENT,
        db_path=DB_PATH,
        out_path=RUNS_DIR,
        architecture=ARCHITECTURE,
        regularization=REGULARIZATION,
        causal=CAUSAL,
        noise=NOISE,
        no_encoder_freeze=NO_ENCODER_FREEZE,
        adv_at_start=ADV_AT_START,
        channels=CHANNELS,
        sampling_rate=SAMPLING_RATE,
        n_signal=NUM_SIGNAL,
        augmentations=AUGMENT_LIST,
        normalize=NORMALIZE,
        one_batch_per_file=ONE_BATCH_PER_FILE,
        batch=BATCH,
        max_steps=MAX_STEPS,
        val_every=VAL_EVERY,
        save_every=SAVE_EVERY,
        workers=2,
        device="cuda:0",
        precision=PRECISION,
        beta=BETA_VAL,
        ema=EMA_VAL,
        overrides=OVERRIDE_LIST,
        resume=resume_path,
    )
    code = rave_colab.run(cmd)
    if code != 0:
        print(
            f"\\nTraining exited with code {code}. "
            "If you saw 'CUDA out of memory', lower BATCH or use v2_small. "
            "Otherwise re-run this cell to resume from the latest checkpoint."
        )
            """,
            form_view=True,
        ),
        md_cell(
            """
## Export (`.ts`)

Export the latest checkpoint to a TorchScript `.ts` file usable with `nn~` (Max/MSP, Pure Data), the RAVE VST, `rave generate`, and `torch.jit.load`.

In **RAVE 2.4**:
- Passing `--db_path` recomputes the latent PCA on the full dataset (instead of validation batches only).
- `--latent_size` explicitly fixes the number of exported latent dimensions (overriding `--fidelity`).
- `--no_pca` exports the raw latent space without PCA rotation.
- Exported models embed `config.gin` (so they can later be uncompiled with `rave uncompile`) and run `forward` through the full latent space.
            """
        ),
        code_cell(
            """
#@title Export latest checkpoint to streaming .ts
#@markdown Streaming mode is required for real-time use in `nn~` and the RAVE VST.
STREAMING = True #@param {type:"boolean"}
#@markdown Fraction of latent variance kept (used when `LATENT_SIZE == 0` and `NO_PCA == False`).
FIDELITY = 0.95 #@param {type:"number"}
#@markdown Explicit latent dimension count (`0` = automatic from `FIDELITY`).
LATENT_SIZE = 0 #@param {type:"integer"}
#@markdown Export raw latent space without PCA rotation.
NO_PCA = False #@param {type:"boolean"}
#@markdown Recompute latent PCA on dataset (`MAX_CHUNKS = 0` uses all chunks).
RECOMPUTE_PCA = True #@param {type:"boolean"}
MAX_CHUNKS = 2000 #@param {type:"integer"}
#@markdown Export EMA weights (only if trained with `EMA` enabled).
EMA_WEIGHTS = False #@param {type:"boolean"}
DOWNLOAD = True #@param {type:"boolean"}

import os
import rave_colab

EXPORT_DIR.mkdir(parents=True, exist_ok=True)
runs = rave_colab.find_training_runs(RUNS_DIR, EXPERIMENT)
latest = rave_colab.latest_checkpoint(*runs)
assert latest is not None, "No readable checkpoint found yet. Train at least until the first validation."

export_name = f"{EXPERIMENT}_step{latest['step']}"
print(f"Exporting step {latest['step']} from {latest['path']}")

cmd = rave_colab.build_export_cmd(
    run_path=latest["path"],
    out_path=EXPORT_DIR,
    name=export_name,
    streaming=STREAMING,
    db_path=DB_PATH if RECOMPUTE_PCA else None,
    fidelity=FIDELITY,
    latent_size=LATENT_SIZE if LATENT_SIZE > 0 else None,
    no_pca=NO_PCA,
    max_chunks=MAX_CHUNKS,
    ema_weights=EMA_WEIGHTS,
    device="cuda:0",
)
rave_colab.check(cmd)

matches = list(EXPORT_DIR.glob(f"{export_name}*.ts"))
assert matches, f"Expected exported .ts matching {export_name}*.ts in {EXPORT_DIR}"
exported = max(matches, key=os.path.getmtime)
print(f"Exported model: {exported} ({exported.stat().st_size / 1e6:.1f} MB)")

if DOWNLOAD:
    from google.colab import files
    files.download(str(exported))
            """,
            form_view=True,
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {
                "provenance": [],
                "gpuType": "T4",
                "collapsed_sections": [],
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {
                "name": "python",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    OUT_PATH.write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({len(notebook['cells'])} cells)")


if __name__ == "__main__":
    main()

# RAVE 2.4 on Google Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/renderful/rave_colab/blob/main/notebooks/train_rave_colab.ipynb)

Standalone Google Colab deployment setup for training and exporting **[RAVE 2.4](https://acids-rave.readthedocs.io/en/latest/whats_new/)** models from scratch with full Google Drive persistence.

## What's Included

- **[`notebooks/train_rave_colab.ipynb`](notebooks/train_rave_colab.ipynb)** — Self-contained Google Colab notebook covering:
  - GPU verification & Google Drive mount
  - RAVE 2.4 installation from GitHub (`acids-ircam/RAVE@master`) with `ffmpeg`/`sox` and automatic `torchcodec` ABI matching
  - Optional `acids-dataset` corpus health check (flags clipping, DC offset, silent/quiet files)
  - Fast local SSD dataset staging in **preprocessed** mode (cached as a single `.tar` on Drive) or **raw audio** mode (RAVE 2.4 on-the-fly loading), with Drive-persisted train/validation splits
  - Locked experiment settings (`runs/<EXPERIMENT>.json`) to prevent accidental config mismatches on resume
  - Automatic Google Drive trash purger for overwritten `.ckpt` files so free 15 GB Drives do not fill up
  - Inline TensorBoard monitoring
  - Automatic resume from the highest-step readable checkpoint after Colab disconnects
  - Streaming `.ts` export for `nn~` (Max/MSP, Pure Data), RAVE VST, and Python (`torch.jit.load`) with RAVE 2.4 PCA recomputation (`--db_path`), `--latent_size`, `--no_pca`, and `--ema_weights`
- **[`scripts/rave_colab.py`](scripts/rave_colab.py)** — Modular helper library (embedded automatically into the notebook so Colab needs no extra clone)
- **[`scripts/build_notebook.py`](scripts/build_notebook.py)** — Regenerates `notebooks/train_rave_colab.ipynb` whenever you edit `scripts/rave_colab.py` or notebook cells
- **[`scripts/deploy_github.sh`](scripts/deploy_github.sh)** — Rebuilds the notebook and stamps your GitHub `<owner>/<repo>` into the Open-in-Colab badge

## Deploy to Google Colab

### Option A: Launch from GitHub (recommended)

1. Create a GitHub repository and push this folder:
   ```bash
   git init -b main
   ./scripts/deploy_github.sh <your-github-username>/<your-repo-name> main
   git add -A
   git commit -m "Initial RAVE 2.4 Colab setup"
   gh repo create <your-github-username>/<your-repo-name> --public --source=. --push
   ```
   *(For a private repo, Colab also supports opening private GitHub notebooks once you grant GitHub OAuth access in Colab.)*
2. Click the **Open in Colab** badge above (or open the URL printed by `deploy_github.sh`).
3. In Colab: **Runtime > Change runtime type > GPU** (T4, L4, or A100).

### Option B: Direct upload to Colab

Upload [`notebooks/train_rave_colab.ipynb`](notebooks/train_rave_colab.ipynb) directly at [colab.research.google.com](https://colab.research.google.com) via **File > Upload notebook**. Because `rave_colab.py` is embedded in the notebook, it works standalone without GitHub.

## Google Drive Layout

Upload your training audio to `MyDrive/RAVE/audio/<EXPERIMENT>/` (`.wav`, `.flac`, `.aiff`, `.mp3`, `.ogg`, etc.), then click **Runtime > Run all**.

```text
MyDrive/RAVE/
├── audio/<EXPERIMENT>/          # raw input corpus
├── datasets/                    # cached preprocessed .tar archive + train/val partitions
├── runs/<EXPERIMENT>_<hash>/    # checkpoints, TensorBoard logs, config.gin
├── runs/<EXPERIMENT>.json       # locked model & data settings
└── exports/                     # exported TorchScript (.ts) models
```

## RAVE 2.4 Highlights Used Here

- **Updated CLI flags**: `--device cuda:0`, `--resume`, `--out_path`, `--normalize none|each|dataset|dataset_compress`, `--one_batch_per_file`, `--precision 32|bf16-mixed`
- **Dataset backend**: `acids-dataset` preprocessing (`rave preprocess`), health checks (`acids-dataset info --health`), and optional direct raw-audio training
- **Multichannel support**: `--channels 1`, `--stereo`, or `--midside`
- **Sampling rate override**: automatically passes `--override SAMPLING_RATE=<sr>` when training at non-default sample rates (e.g. `48000` Hz)
- **Architectures**: `v2`, `v2_small`, `v1`, `v3`, `v4` (experimental complex-STFT 2D model), `discrete`, `v2_nopqmf`, `v2_nopqmf_small`, plus `wasserstein` / `spherical` regularization and `causal` / `noise` / `no_encoder_freeze` / `adv_at_start` add-ons
- **Export improvements**: full-dataset PCA recomputation (`--db_path`), explicit `--latent_size`, `--no_pca`, and embedded `config.gin`

## GPU Sizing Tips on Colab

| Architecture | Approx. VRAM | Colab Notes |
| --- | --- | --- |
| `v2_small` | ~8 GB | Fast & comfortable on free T4 (`BATCH=8`, `PRECISION=32`) |
| `v2` (default) | ~16 GB | Works on T4 (`BATCH=4..8`, `PRECISION=32`) or L4/A100 (`PRECISION=bf16-mixed`) |
| `v3` | ~32 GB | Requires Colab A100 |
| `v4` (experimental) | ~16 GB | Complex-STFT 2D model; use `--streaming` at export |

## Development

After editing [`scripts/rave_colab.py`](scripts/rave_colab.py) or [`scripts/build_notebook.py`](scripts/build_notebook.py), rebuild the notebook and run the test suite:

```bash
python3 scripts/build_notebook.py
python3 -m unittest discover -s tests -v
```

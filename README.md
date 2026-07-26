# Privacy-Preserving 3-ROI rPPG

Code release accompanying an anonymous submission. This repository implements a
**privacy-preserving remote photoplethysmography (rPPG) heart-rate framework** that
never constructs or stores a representation of the complete face: the pulse is
estimated from **three skin-only regions of interest** (forehead + both cheeks,
stacked to 9 channels), located via YOLO5Face landmarks.

The 3-ROI input is **backbone-agnostic** — the same pipeline drives four generators
(EfficientPhys, TS-CAN, DeepPhys, PhysNet) — and supports within-domain evaluation,
cross-dataset evaluation on an external smartphone set, an ITA/Fitzpatrick skin-tone
breakdown, and a post-training quantization sweep for edge deployment.

Core training code is vendored in this repo (adapted from the
[rPPG-Toolbox](https://github.com/ubicomplab/rPPG-Toolbox)); no separate toolbox
install is required.

> **This repository contains code only.** It ships the preprocessing pipeline, model
> definitions, configs, and scripts needed to regenerate every reported result. It
> intentionally contains no paper text and no precomputed result tables or figures.

## Overview

| Component | What it does |
|---|---|
| 3-ROI landmark pipeline | Locates forehead + both cheeks per frame via YOLO5Face, stacks to a 9-channel clip; never assembles a full-face representation. |
| Backbones | EfficientPhys, TS-CAN, DeepPhys (TS-CAN with the temporal-shift module disabled), and PhysNet, each with a baseline and a multi-view (shared-encoder) variant. |
| Within-domain evaluation | Subject-disjoint train/val/test on the bundled public and private face-video datasets. |
| External evaluation | On-the-fly scoring on a smartphone-recorded set with device heart-rate labels only (no reference PPG). |
| Skin-tone analysis | Per-video Individual Typology Angle (ITA) estimation mapped to the Fitzpatrick scale, both in-domain and on the external set. |
| Classical baselines | POS / CHROM / ICA on the identical 3-ROI inputs, to isolate the contribution of learning. |
| HRV fidelity | Beat-to-beat peak detection on generated vs. reference pulses (SDNN / RMSSD), with physiological gating and ectopic-beat rejection. |
| Quantization | Weight-only, per-channel post-training quantization (32→2 bits, no calibration or fine-tuning), scored on every test set. |

## Install

```bash
pip install -r requirements.txt          # PyTorch, OpenCV, SciPy, pandas, yacs, ...
export REPO_ROOT=$PWD PYTHONPATH=$PWD
export DATA_ROOT=/path/to/datasets       # parent directory of the dataset folders
```

Configs and scripts read `${REPO_ROOT}` / `${DATA_ROOT}` (expanded at load time), so no
absolute paths are hard-coded; if unset they default to the repo root and `<repo>/data`.
The YOLO5Face weight required by the landmark 3-ROI pipeline is included at
`dataset/data_loader/face_detector/ckpts/Y5sF_WFRGB.pth`.

**No cluster is required.** Any `sbatch *.slurm` job under `scripts/` is a convenience
wrapper around a plain `python` command that can be run directly on any machine.

## Quick start — UBFC-rPPG (public, one command)

Runs the full `preprocess → train → test` pipeline using only the public UBFC-rPPG
dataset and OpenCV's bundled Haar detector — no private data, no cluster, GPU not
strictly required.

```bash
# Download UBFC-rPPG: https://sites.google.com/view/ybenezeth/ubfcrppg
#   Expected layout: <UBFC>/subject*/vid.avi + ground_truth.txt
# Set DATA_PATH (lines marked "<-- EDIT") in configs/UBFC_REPRO.yaml, then:
python main.py --config_file configs/UBFC_REPRO.yaml
```

Trains EfficientPhys on the 3-ROI (forehead + both cheeks → 9-channel) privacy
pipeline with a subject-disjoint 70/10/20 split, and prints test-set HR metrics. Set
`DEVICE: cpu` for CPU-only machines. The first run caches preprocessed clips under
`preprocessed/`; set `DO_PREPROCESS: False` to re-run without re-preprocessing.

## Layout

```
.
  main.py                  # train + test entry point
  config.py                # yacs config
  configs/                 # experiment yaml
  dataset/                 # data loaders + 3-ROI landmark preprocessing
    data_loader/face_detector/ckpts/Y5sF_WFRGB.pth   # vendored YOLO5Face weight
  neural_methods/          # backbones (EfficientPhys/TS-CAN/DeepPhys/PhysNet) + trainers + losses
  unsupervised_methods/    # classical POS/CHROM/ICA baselines + preprocessing helpers
  evaluation/              # metrics (MAE, RMSE, Pearson, SNR, ...)
  scripts/                 # preprocessing, evaluation, and job scripts
  paper/make_figures.py    # regenerates figures from the CSVs produced by the eval scripts
```

Not tracked (see `.gitignore`): raw datasets, `preprocessed/` caches, `runs/`
checkpoints, and job logs — all produced or downloaded locally.

## Data availability

The public UBFC-rPPG quick start above exercises the full pipeline without any private
data. Additional datasets used for the within-domain and external evaluations were
collected under participant consent / IRB and are not redistributable; the scripts
that use them are included for completeness but require the raw data to run.

## Dependencies

`requirements.txt` — PyTorch (CUDA), OpenCV, imageio[ffmpeg], SciPy, pandas,
matplotlib, yacs. Training uses 1–4 GPUs; evaluation runs on a single GPU or CPU.

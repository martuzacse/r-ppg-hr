# r-ppg-hr — Privacy-Preserving 3-ROI rPPG

Code to reproduce a **privacy-preserving remote-PPG heart-rate** framework that never
stores the full face: the pulse is estimated from **three skin-only regions of
interest** (forehead + both cheeks, stacked to 9 channels) located by YOLO5Face
landmarks. The same 3-ROI pipeline is **backbone-agnostic** — it drives EfficientPhys,
TS-CAN, DeepPhys, and PhysNet — and supports within-domain evaluation, cross-dataset
evaluation on an external smartphone (BG) set, ITA/Fitzpatrick skin-tone breakdowns, and
a post-training quantization sweep.

Core training code is **vendored in this repo** (adapted from
[rPPG-Toolbox](https://github.com/ubicomplab/rPPG-Toolbox)); no separate toolbox install.

> **This repository contains code only.** It ships the pipeline, model definitions,
> configs, and scripts needed to regenerate every result. It intentionally contains no
> paper text and no precomputed result tables/figures — those are produced by running
> the steps in **[`REPRODUCE.md`](REPRODUCE.md)**.

## Install

```bash
git clone https://github.com/martuzacse/r-ppg-hr.git && cd r-ppg-hr
pip install -r requirements.txt          # PyTorch, OpenCV, SciPy, pandas, yacs, ...
export REPO_ROOT=$PWD PYTHONPATH=$PWD
export DATA_ROOT=/path/to/datasets       # parent of UBFC_DATASET_2 / African_Dataset / BG_Project
```

Configs and scripts read `${REPO_ROOT}` / `${DATA_ROOT}` (expanded at load time), so no
absolute paths are hard-coded; if unset they default to the repo and `<repo>/data`. The
YOLO5Face weight required by the landmark 3-ROI pipeline is included at
`dataset/data_loader/face_detector/ckpts/Y5sF_WFRGB.pth`. **No cluster is required** — the
`sbatch *.slurm` jobs in `REPRODUCE.md` are conveniences that each wrap a plain `python`
command you can run directly.

## Quick start — UBFC-rPPG (public, one command)

Runs the full `preprocess → train → test` pipeline from a clean checkout using only
public UBFC-rPPG and OpenCV's bundled Haar detector — no cluster, no private data, no
GPU strictly required.

```bash
# Get UBFC-rPPG: https://sites.google.com/view/ybenezeth/ubfcrppg
#   Layout: <UBFC>/subject*/vid.avi + ground_truth.txt
# Set DATA_PATH (3 lines marked "<-- EDIT") in configs/UBFC_REPRO.yaml, then:
python main.py --config_file configs/UBFC_REPRO.yaml
```

Trains EfficientPhys on the 3-ROI (forehead + both cheeks → 9-channel) privacy pipeline,
subject-disjoint 70/10/20 split, and prints test-set HR metrics. Set `DEVICE: cpu` for
CPU-only machines. First run caches clips under `preprocessed/`; set `DO_PREPROCESS:
False` in all three splits to re-run without re-preprocessing.

## Full study

See **[`REPRODUCE.md`](REPRODUCE.md)** for the exact, self-contained commands that
regenerate every number and figure: the four backbones (baseline + multi-view),
within-domain (UBFC + African) and external (BG) evaluation, the ITA/Fitzpatrick
skin-tone analysis, HRV fidelity, the classical (POS/CHROM/ICA) baselines, and the
quantization sweep.

**Data availability.** UBFC-rPPG is public. The African and BG sets were collected under
participant consent / IRB and are not redistributable, so the steps using them require
the raw data; the public UBFC-rPPG quick start above reproduces the full pipeline without
them.

## Layout

```
r-ppg-hr/
  main.py                  # train + test entry point
  config.py                # yacs config
  configs/                 # experiment yaml
  dataset/                 # data loaders + 3-ROI landmark preprocessing
    data_loader/face_detector/ckpts/Y5sF_WFRGB.pth   # vendored YOLO5Face weight
  neural_methods/          # backbones (EfficientPhys/TS-CAN/DeepPhys/PhysNet) + trainers + losses
  unsupervised_methods/    # classical POS/CHROM/ICA baselines + preprocessing helpers
  evaluation/              # HR metrics (MAE, RMSE, Pearson, SNR, ...)
  scripts/                 # preprocessing, evaluation, SLURM job scripts
  paper/make_figures.py    # regenerates figures from the CSVs produced by the eval scripts
```

Not tracked (see `.gitignore`): raw datasets, `preprocessed/` caches, `runs/`
checkpoints, and job logs — all produced or downloaded locally.

## Dependencies

`requirements.txt` — PyTorch (CUDA), OpenCV, imageio[ffmpeg], SciPy, pandas, matplotlib,
yacs. Training uses SLURM (1–4× GPU); evaluation runs on a single GPU or CPU.

# Reproducing the Paper

This guide reproduces the paper's main study only: a **privacy-preserving
3-ROI rPPG framework** evaluated across **four backbones** (EfficientPhys, TS-CAN,
DeepPhys, PhysNet), each in a **baseline** and **multi-view** variant, on
**within-domain** (UBFC + African) and **external** (BG) test sets, plus a
**post-training quantization** sweep for edge deployment.

The repository contains much more exploratory code (blood-pressure, SpO₂,
Melanin-Adaptive Normalization, weight-averaged warm-start, many mixed-training
variants). None of that is needed for the paper; the canonical checkpoints and their
best-validation epochs are named inline in the steps below.

> **All reported numbers come from the eight checkpoints and the evaluation scripts
> named below.** Everything is subject-disjoint (train/valid/test never share a
> subject) and BG is never seen during training.

---

## Quick start (UBFC-rPPG, public — no cluster, no private data)

The fastest way to verify the framework end-to-end. Uses **only public UBFC-rPPG**
and OpenCV's bundled Haar-cascade detector — no YOLO weight, no African/BG data, no
SLURM. Verified to run `preprocess → train → test` from a clean checkout (CPU or GPU).

```bash
git clone https://github.com/martuzacse/r-ppg-hr.git && cd r-ppg-hr
pip install -r requirements.txt
# Download UBFC-rPPG: https://sites.google.com/view/ybenezeth/ubfcrppg
# Set DATA_PATH (3 lines marked "<-- EDIT") in configs/UBFC_REPRO.yaml, then:
python main.py --config_file configs/UBFC_REPRO.yaml
```

Trains EfficientPhys on the 3-ROI (forehead + both cheeks → 9-channel) privacy
pipeline, subject-disjoint 70/10/20 split, 30 epochs, and prints test HR
MAE/RMSE/Pearson/SNR. Set `DEVICE: cpu` for CPU-only machines. The rest of this
document reproduces the **full** paper study on the lab cluster.

---

## 0. Environment & paths

```bash
# from the repository root
export REPO_ROOT=$PWD
export DATA_ROOT=/path/to/datasets     # parent of UBFC_DATASET_2 / African_Dataset / BG_Project
export PYTHONPATH=$REPO_ROOT

python -m venv .venv && source .venv/bin/activate   # or conda create -n rppg python=3.10
pip install -r requirements.txt
```

Every config and script reads `${REPO_ROOT}` and `${DATA_ROOT}` (expanded at load
time), so no absolute paths are hard-coded — just export those two variables. If unset,
`REPO_ROOT` defaults to the repo and `DATA_ROOT` to `<repo>/data`. Core deps: PyTorch
(CUDA), OpenCV, imageio[ffmpeg], scipy, pandas, matplotlib, yacs.

**Compute — no cluster required.** Training used 1–4 GPUs; evaluation runs on a single
GPU or CPU. The `sbatch scripts/*.slurm` commands below are cluster conveniences — each
just sets job headers and then runs the plain `python …` call shown alongside it, so you
can run that `python` command directly on any machine. Set `DEVICE: cpu` in a config for
CPU-only.

**Data availability.** UBFC-rPPG is public (see the Quick Start link). The **African**
and **BG** sets were collected under participant consent / IRB and are **not
redistributable**; steps that use them are documented for completeness but need the raw
data. The public UBFC-rPPG Quick Start above exercises the entire preprocess → train →
test pipeline end-to-end without any private data or cluster.

---

## 1. Data & preprocessing

| Dataset | Role | Raw path |
|---|---|---|
| UBFC-rPPG | train/val/test | `${DATA_ROOT}/UBFC_DATASET_2` |
| African (MOV) | train/val/test | `${DATA_ROOT}/African_Dataset` |
| BG (iPhone) | **external test only** | `${DATA_ROOT}/BG_Project` |

All models share ONE preprocessed cache built by the YOLO5Face **landmark 3-ROI**
pipeline (`roi_mode=stack_three_landmarks`): forehead + both cheeks, each 72×72,
concatenated to **9 channels**, `DiffNormalized` labels, 180-frame clips.

```bash
# One-shot: parallel Y5F-landmark preprocessing (African + UBFC arrays),
# then build mixed file lists. Produces preprocessed/Mixed_UBFC_African_Y5F_3ROI_LM/
bash scripts/submit_y5f_3roi_lm_preprocess_and_train.sh
```

If the cache already exists, every training/eval config below has
`DO_PREPROCESS: False` and reads it directly.

---

## 2. Train the eight models

Each is one `main.py` call; `main.py` dispatches to the right trainer from the
config `MODEL.NAME` and the `USE_MULTIVIEW` flag. All are 4-GPU, warm-started,
hybrid loss (MSE + NegPearson + frequency). The best-validation epoch is printed
during training and is the one used in the evaluation commands below.

```bash
# --- baselines (9-channel single stream) ---
python main.py --config_file configs/MIXED_UBFC_AFRICAN_Y5F_3ROI_LM_HYBRID.yaml   # EfficientPhys
python main.py --config_file configs/TSCAN_BASELINE.yaml                          # TS-CAN
python main.py --config_file configs/DEEPPHYS_BASELINE.yaml                       # DeepPhys
python main.py --config_file configs/PHYSNET_BASELINE.yaml                        # PhysNet

# --- multi-view (shared encoder over the 3 ROIs + periodicity-consistency loss) ---
python main.py --config_file configs/MIXED_UBFC_AFRICAN_Y5F_3ROI_LM_MV_HYBRID_FAST.yaml  # EfficientPhys-MV
python main.py --config_file configs/TSCAN_MV.yaml                                # TS-CAN-MV
python main.py --config_file configs/DEEPPHYS_MV.yaml                             # DeepPhys-MV
python main.py --config_file configs/PHYSNET_MV.yaml                              # PhysNet-MV
```

The within-domain test MAE is printed at the end of each run (and saved to the
run's `saved_test_outputs/*.pickle`).

---

## 3. External evaluation on BG

BG has device-HR labels but no PPG, so it is scored on-the-fly (raw .MOV →
Y5F median 3-ROI → 9ch → standardize → chunk → backbone → FFT-HR). Use the
matching evaluator per backbone. `--backbone deepphys` disambiguates DeepPhys from
TS-CAN (identical parameter names, TSM is weightless).

```bash
D="Mixed-UBFC-African_..._RoiModestack_three_landmarks/PreTrainedModels"  # see epoch tags below

# EfficientPhys / TS-CAN / DeepPhys baselines
python scripts/validate_bg_landmark_3roi.py --ckpt runs/exp_y5f_3roi_lm_hybrid/$D/..._Epoch28.pth --tag median
python scripts/validate_bg_landmark_3roi.py --ckpt runs/exp_tscan_baseline/$D/TSCAN_baseline_Epoch27.pth --tag tscan_base --backbone tscan
python scripts/validate_bg_landmark_3roi.py --ckpt runs/exp_deepphys_baseline/$D/DeepPhys_baseline_Epoch29.pth --tag deepphys_base --backbone deepphys

# Multi-view variants
python scripts/validate_bg_multiview.py --ckpt runs/exp_y5f_3roi_lm_MV_hybrid_fast/$D/..._Epoch25.pth --tag mv
python scripts/validate_bg_multiview.py --ckpt runs/exp_tscan_mv/$D/TSCAN_baseline_Epoch25.pth --tag tscan_mv --backbone tscan
python scripts/validate_bg_multiview.py --ckpt runs/exp_deepphys_mv/$D/DeepPhys_baseline_Epoch28.pth --tag deepphys_mv --backbone deepphys

# PhysNet (auto-detects baseline vs MV)
python scripts/validate_bg_physnet.py --ckpt runs/exp_physnet_baseline/$D/PhysNet_baseline_Epoch29.pth --tag physnet_base
python scripts/validate_bg_physnet.py --ckpt runs/exp_physnet_mv/$D/PhysNet_mv_Epoch28.pth --tag physnet_mv
```

Each writes `preprocessed/BG_validation/bg_metrics_<tag>.txt` (MAE/RMSE/R²/Pearson)
and `bg_hr_results_<tag>.csv`; collate these per-backbone outputs into
`paper/results_main.csv`.

---

## 4. Skin-tone (ITA) analysis

```bash
python scripts/estimate_bg_skintone.py   # -> preprocessed/BG_validation/bg_skintone_ita.csv
```

Computes per-video ITA (skin tone) for the BG clips and maps it to the Fitzpatrick
scale; consumed by the external skin-tone breakdown in §5b.

---

## 5. Figures

```bash
python scripts/plot_gt_vs_rppg.py   # -> visualizations/gt_vs_rppg_grid.png
```

Per-backbone GT-PPG vs estimated-rPPG waveforms on one representative subject from
each of UBFC (light) / African (dark) / BG (external light).

---

## 5b. Fitzpatrick + video-type breakdowns

```bash
sbatch scripts/breakdown.slurm
```

Runs, in order: `estimate_indomain_skintone.py` (ITA→Fitzpatrick for the in-domain test
videos — needs raw pixels, since the standardized clips lose absolute color),
`eval_indomain_quant.py --bits 32 --no_aggregate` per backbone (fp32 per-video HR dump),
and `breakdown_results.py` (tabulates by Fitzpatrick, video type, and BG lighting/mode).
Note: for the three frame backbones `breakdown_results.py` reads the **saved toolbox
test pickles** (faithful to the reported test MAE); only PhysNet uses the recompute CSV.
Outputs `paper/breakdown_*.csv` and `paper/indomain_by_dataset.csv`.

## 6. Post-training quantization sweep (edge)

Weight-only symmetric per-channel PTQ at 32/16/8/6/4/3/2 bits (no calibration, no
fine-tuning), scored on **BG** and **in-domain** (per dataset).

```bash
sbatch scripts/quant_sweep.slurm          # BG,       all four baselines
sbatch scripts/indomain_quant.slurm       # in-domain (UBFC/African), all four
```

Writes `preprocessed/BG_validation/quant_sweep_<backbone>.csv` (BG) and
`indomain_quant_<backbone>.csv` (in-domain, per dataset): bits, size_MB, MAE,
ΔMAE_vs_fp32, RMSE, R², Pearson.

---

## 7. HRV (beat-to-beat timing) fidelity

Stricter than HR: detects systolic peaks on the generated pulse and GT PPG (with
physiological gating + ectopic-beat rejection) and compares SDNN/RMSSD. Runs from the
saved test pickles (frame backbones) + PhysNet inference — no re-training.

```bash
python scripts/hrv_metrics.py                 # all four backbones
```

Writes `paper/hrv_pervideo.csv` and `paper/hrv_summary.csv` (per-video and summary
SDNN/RMSSD for the generated pulse vs GT PPG).

## 8. Classical baselines on the 3-ROI inputs (POS / CHROM / ICA)

Hand-crafted chrominance/BSS methods on the identical privacy 3-ROI inputs, so the
comparison isolates the value of *learning*. These need RAW RGB, so a raw-input 3-ROI
cache is built first (`DATA_TYPE: ['Raw']`).

```bash
# UBFC (fast, CPU-ok): build raw cache then score
python main.py --config_file configs/UBFC_Y5F_3ROI_LM_RAW_PREPROCESS.yaml
python scripts/unsupervised_3roi_baseline.py \
    --filelist preprocessed/UBFC_Y5F_3ROI_LM/DataFileLists/UBFC-rPPG_..._DataTypeRaw_..._0.0_1.0.csv \
    --out paper/unsupervised_3roi_ubfc.csv
# UBFC + African together (heavier, GPU):
sbatch scripts/unsupervised_baseline.slurm
```

Each ROI is processed independently and the three per-ROI pulses fused (z-norm + average).
Writes `paper/unsupervised_3roi_*.csv` (HR MAE, SNR, MACC per method/dataset).
(Requires the NumPy-2.0 `np.mat`→`np.asmatrix` fix, already applied to the vendored
`POS_WANG.py`/`ICA_POH.py`.)

## 9. MMPD external benchmark (out-of-domain, dark-skin, tagged conditions)

MMPD (mobile; Fitzpatrick III–VI; tagged lighting/motion; with GT PPG) is the planned
external set for out-of-domain **signal fidelity** and **documented** dark-skin fairness.
A loader is included (`dataset/data_loader/MMPDLoader.py`, dispatched by `DATASET: MMPD`);
it applies the same 3-ROI landmark preprocessing and dumps a per-clip
`mmpd_conditions.csv` (skin tone, light, motion).

```bash
# 1. Download MMPD (subject*/*.mat): https://github.com/McJackTang/MMPD_rPPG_dataset
# 2. Set DATA_PATH and INFERENCE.MODEL_PATH (a checkpoint you trained in §2):
python main.py --config_file configs/MMPD_Y5F_3ROI_LM_ONLY_TEST.yaml
```

Reports HR MAE + SNR + MACC; join `mmpd_conditions.csv` for the Fitzpatrick / lighting
breakdowns. (Data download required; not runnable without it.)

---

## Canonical file map

| Purpose | File |
|---|---|
| Train/test entry point | `main.py` |
| 3-ROI landmark pipeline | `dataset/face_roi_landmarks.py`, `dataset/data_loader/face_detector/YOLO5Face.py` |
| Multi-view model / loss | `neural_methods/model/MultiView*.py`, `neural_methods/loss/MultiViewLoss.py` |
| Backbones | `neural_methods/model/{EfficientPhys,TS_CAN,PhysNet}.py` |
| BG evaluators | `scripts/validate_bg_landmark_3roi.py`, `validate_bg_multiview.py`, `validate_bg_physnet.py` |
| Skin tone | `scripts/estimate_bg_skintone.py` |
| Figures | `scripts/plot_gt_vs_rppg.py`, `paper/make_figures.py` |
| Quantization | `scripts/quantize_sweep.py`, `scripts/quant_sweep.slurm` |
| Collated results (generated) | `paper/results_main.csv` |

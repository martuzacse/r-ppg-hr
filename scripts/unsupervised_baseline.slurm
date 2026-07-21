#!/bin/bash
#SBATCH --job-name=unsup_3roi
#SBATCH --partition=ai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/bg_validation/unsupervised_baseline_%j.log
# Classical (POS/CHROM/ICA) rPPG baselines on the privacy 3-ROI inputs.
#
# Two stages:
#   1. Build RAW-input 3-ROI landmark caches for UBFC and African (POS/CHROM/ICA
#      need raw RGB, not the Standardized model cache). GPU speeds up YOLO5Face.
#   2. Run scripts/unsupervised_3roi_baseline.py on each cache's DataFileList and
#      write paper/unsupervised_3roi*.csv.
#
# UBFC alone (fast, CPU-ok) was already verified in-session; this job adds the
# heavier African set. Submit:  sbatch scripts/unsupervised_baseline.slurm
set -e
cd ${REPO_ROOT}
source ~/miniconda3/etc/profile.d/conda.sh
conda activate rppg
export PYTHONPATH=${REPO_ROOT}

LM=preprocessed/UBFC_Y5F_3ROI_LM/DataFileLists
AF=preprocessed/African_MOV_Y5F_3ROI_LM/DataFileLists
RAW='DataTypeRaw_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendY5F_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse_RoiModestack_three_landmarks'

# --- stage 1: build raw caches (skip if already present) ---
python main.py --config_file configs/UBFC_Y5F_3ROI_LM_RAW_PREPROCESS.yaml    || true
python main.py --config_file configs/African_MOV_Y5F_3ROI_LM_RAW_PREPROCESS.yaml || true

# --- stage 2: run baselines on each filelist, then merge ---
python scripts/unsupervised_3roi_baseline.py \
    --filelist "$LM/UBFC-rPPG_SizeW72_SizeH72_ClipLength180_${RAW}_0.0_1.0.csv" \
    --out paper/unsupervised_3roi_ubfc.csv

python scripts/unsupervised_3roi_baseline.py \
    --filelist "$AF/African-MOV_SizeW72_SizeH72_ClipLength180_${RAW}_0.0_1.0.csv" \
    --out paper/unsupervised_3roi_african.csv

echo "Done. See paper/unsupervised_3roi_*.csv"

#!/bin/bash
# Mixed UBFC + African MOV: build 70/15/15 file lists (preprocessed only) + 4-GPU train.
set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs preprocessed/Mixed_UBFC_African/DataFileLists runs/exp_mixed_ubfc_african

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

python -u scripts/build_mixed_ubfc_african_filelists.py

# Placeholder cache dir required by BaseLoader (clips live in UBFC/African caches).
MIXED_CACHE_SUB="Mixed-UBFC-African_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse"
mkdir -p "preprocessed/Mixed_UBFC_African/${MIXED_CACHE_SUB}"

CONFIG="configs/MIXED_UBFC_AFRICAN_EFFICIENTPHYS.yaml"
J_TRAIN=$(sbatch --parsable --export=ALL,CONFIG_FILE="$CONFIG" scripts/run_mixed_train_multigpu.slurm)
echo "Submitted mixed 4-GPU train+valid+test: job $J_TRAIN"
echo "Log: logs/mixed/imbalanced/mixed_train_4gpu_${J_TRAIN}.log"

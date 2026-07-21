#!/bin/bash
# Mixed UBFC+African generalization run (balanced + photometric + color jitter).
set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/mixed/generalize runs/exp_mixed_ubfc_african_generalize

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

python -u scripts/build_mixed_ubfc_african_balanced_filelists.py

MIXED_CACHE_SUB="Mixed-UBFC-African_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse"
mkdir -p "preprocessed/Mixed_UBFC_African/${MIXED_CACHE_SUB}"

CONFIG="configs/MIXED_UBFC_AFRICAN_GENERALIZE.yaml"
J=$(sbatch --parsable --export=ALL,CONFIG_FILE="$CONFIG" scripts/run_mixed_generalize_train.slurm)
echo "Submitted generalization train: job $J"
echo "Log: logs/mixed/generalize/mixed_generalize_train_4gpu_${J}.log"

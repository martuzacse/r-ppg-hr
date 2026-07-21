#!/bin/bash
#SBATCH --partition=ai
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --job-name=afr_dnn3roi_pre
#SBATCH --output=${REPO_ROOT}/logs/dnn_3roi_preprocess/african/afr_dnn3roi_pre_%A_%a.log
# DNN + 3-ROI preprocessing for African MOV+mp4.
# Usage:
#   sbatch --export=ALL,SPLIT=train --array=0-<N_train> scripts/run_dnn_3roi_african_preprocess_array.slurm
#   sbatch --export=ALL,SPLIT=valid --array=0-<N_valid> scripts/run_dnn_3roi_african_preprocess_array.slurm
#   sbatch --export=ALL,SPLIT=test  --array=0-<N_test>  scripts/run_dnn_3roi_african_preprocess_array.slurm

set -eo pipefail
: "${SPLIT:?Set SPLIT=train|valid|test when submitting}"

PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/dnn_3roi_preprocess/african

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

CONFIG="${CONFIG_FILE:-configs/African_MOV_DNN_3ROI_PREPROCESS.yaml}"

python -u scripts/preprocess_dnn_african_worker.py \
  --config_file "$CONFIG" \
  --split "$SPLIT" \
  --task_id "${SLURM_ARRAY_TASK_ID}" \
  --num_tasks "${SLURM_ARRAY_TASK_COUNT}"

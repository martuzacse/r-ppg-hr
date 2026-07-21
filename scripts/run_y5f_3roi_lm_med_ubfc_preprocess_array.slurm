#!/bin/bash
#SBATCH --partition=ai
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --job-name=ubfc_y5flmmed_pre
#SBATCH --output=${REPO_ROOT}/logs/y5f_3roi_lm_med_preprocess/ubfc/ubfc_y5flmmed_pre_%A_%a.log
# YOLO5Face landmark 3-ROI preprocessing for UBFC-rPPG.
# Usage: sbatch --array=0-41 scripts/run_y5f_3roi_lm_ubfc_preprocess_array.slurm

set -eo pipefail

PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/y5f_3roi_lm_med_preprocess/ubfc

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

CONFIG="${CONFIG_FILE:-configs/UBFC_Y5F_3ROI_LM_MED_PREPROCESS.yaml}"

python -u scripts/preprocess_dnn_ubfc_worker.py \
  --config_file "$CONFIG" \
  --task_id "${SLURM_ARRAY_TASK_ID}" \
  --num_tasks "${SLURM_ARRAY_TASK_COUNT}"

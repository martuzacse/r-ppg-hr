#!/bin/bash
#SBATCH --partition=ai
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
# One UBFC subject per array task (CPU; no GPU needed).
# Submit: sbatch --array=0-41 scripts/run_ubfc_preprocess_array.slurm
#SBATCH --job-name=ubfc_3roi_pre
#SBATCH --output=${REPO_ROOT}/logs/ubfc/3roi/preprocess/ubfc_pre_%A_%a.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/ubfc/3roi/preprocess

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

CONFIG="${CONFIG_FILE:-configs/UBFC_EFFICIENTPHYS_3ROI.yaml}"

python -u scripts/preprocess_ubfc_worker.py \
  --config_file "$CONFIG" \
  --task_id "${SLURM_ARRAY_TASK_ID}" \
  --num_tasks "${SLURM_ARRAY_TASK_COUNT}"

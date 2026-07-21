#!/bin/bash
#SBATCH --partition=ai
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
# One MOV clip per array task (CPU/ffmpeg; no GPU needed).
# Submit with SPLIT set, e.g.:
#   sbatch --export=ALL,SPLIT=train --array=0-39 scripts/run_african_preprocess_array.slurm
#SBATCH --job-name=african_pre
#SBATCH --output=${REPO_ROOT}/logs/african_mov/full_70_15_15/preprocess/african_pre_%A_%a.log

set -eo pipefail
: "${SPLIT:?Set SPLIT=train|valid|test when submitting}"

PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/african_mov/full_70_15_15/preprocess

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

CONFIG="${CONFIG_FILE:-configs/African_MOV_EFFICIENTPHYS_FULL.yaml}"

python -u scripts/preprocess_african_mov_worker.py \
  --config_file "$CONFIG" \
  --split "$SPLIT" \
  --task_id "${SLURM_ARRAY_TASK_ID}" \
  --num_tasks "${SLURM_ARRAY_TASK_COUNT}"

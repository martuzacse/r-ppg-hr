#!/bin/bash
#SBATCH --partition=ai
#SBATCH --cpus-per-task=6
#SBATCH --time=04:00:00
# One BG iPhone MOV per array task (CPU/ffmpeg; no GPU).
# Submit: sbatch --export=ALL,SPLIT=test --array=0-87 scripts/run_bg_preprocess_array.slurm
#SBATCH --job-name=bg_pre
#SBATCH --output=${REPO_ROOT}/logs/bg_iphone/preprocess/bg_pre_%A_%a.log

set -eo pipefail
: "${SPLIT:=test}"

PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/bg_iphone/preprocess

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

CONFIG="${CONFIG_FILE:-configs/BG_IPHONE_AFRICAN_FULL_MODEL_ONLY_TEST.yaml}"

python -u scripts/preprocess_bg_iphone_worker.py \
  --config_file "$CONFIG" \
  --split "$SPLIT" \
  --task_id "${SLURM_ARRAY_TASK_ID}" \
  --num_tasks "${SLURM_ARRAY_TASK_COUNT}"

#!/bin/bash
#SBATCH --partition=ai
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --job-name=african_merge
#SBATCH --output=${REPO_ROOT}/logs/african_mov/full_70_15_15/african_merge_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

CONFIG="${CONFIG_FILE:-configs/African_MOV_EFFICIENTPHYS_FULL_PARALLEL.yaml}"
python -u scripts/merge_african_file_lists.py \
  --config_file "$CONFIG"

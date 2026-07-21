#!/bin/bash
#SBATCH --partition=ai
#SBATCH --cpus-per-task=2
#SBATCH --time=00:15:00
#SBATCH --job-name=bg_merge
#SBATCH --output=${REPO_ROOT}/logs/bg_iphone/bg_merge_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/bg_iphone

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

CONFIG="${CONFIG_FILE:-configs/BG_IPHONE_AFRICAN_FULL_MODEL_ONLY_TEST.yaml}"
python -u scripts/merge_bg_file_list.py --config_file "$CONFIG"

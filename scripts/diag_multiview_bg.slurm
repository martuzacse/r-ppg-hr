#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --job-name=diag_mv
#SBATCH --output=${REPO_ROOT}/logs/bg_validation/diag_multiview_%j.log

set -eo pipefail
cd ${REPO_ROOT}
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${REPO_ROOT}:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0
echo "=== Multi-view consistency diagnostic (full 88 BG videos) ==="
echo "Started: $(date)"
python -u scripts/diagnose_multiview_bg.py --max_seconds 60
echo "Completed: $(date)"

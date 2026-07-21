#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --job-name=sig_quality
#SBATCH --output=${REPO_ROOT}/logs/bg_validation/signal_quality_%j.log
set -eo pipefail
cd ${REPO_ROOT}
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate rppg
export PYTHONPATH="${REPO_ROOT}:$PYTHONPATH"; export CUDA_VISIBLE_DEVICES=0
python -u scripts/signal_quality.py

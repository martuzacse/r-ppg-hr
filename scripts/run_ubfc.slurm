#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=48:00:00
#SBATCH --job-name=efficientphys_ubfc
#SBATCH --output=${REPO_ROOT}/logs/ubfc/efficientphys_ubfc_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs checkpoints preprocessed/UBFC runs

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg

export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"

python -u main.py --config_file configs/UBFC_UBFC_UBFC-rPPG_EFFICIENTPHYS.yaml

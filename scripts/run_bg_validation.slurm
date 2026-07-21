#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=4:00:00
#SBATCH --job-name=bg_val
#SBATCH --output=${REPO_ROOT}/logs/bg_validation/bg_val_slurm_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/bg_validation

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES=0

# CKPT and TAG passed via --export=ALL,CKPT=...,TAG=...
: "${TAG:=median}"
CKPT_ARG=""
if [ -n "${CKPT:-}" ]; then CKPT_ARG="--ckpt ${CKPT}"; fi

echo "TAG=${TAG}"
echo "CKPT=${CKPT:-<default in script>}"
python -u scripts/validate_bg_landmark_3roi.py --max_seconds 30 --n_plots 5 --tag "${TAG}" ${CKPT_ARG}

#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --job-name=ppg_refiner_pilot
#SBATCH --output=${REPO_ROOT}/logs/ppg_refiner/ppg_refiner_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/ppg_refiner runs/exp_ppg_refiner

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl}"

python -u scripts/train_ppg_refiner.py \
  --out_dir runs/exp_ppg_refiner \
  --pilot_per_domain 6 \
  --epochs 80 \
  --batch_size 64 \
  --device cuda

python -u scripts/eval_plot_ppg_refiner.py \
  --ckpt runs/exp_ppg_refiner/ppg_refiner.pth \
  --out_dir runs/exp_ppg_refiner \
  --device cuda

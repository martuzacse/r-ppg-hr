#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=72:00:00
#SBATCH --job-name=efficientphys_african_pilot
#SBATCH --output=${REPO_ROOT}/logs/efficientphys_african_pilot_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs preprocessed/African_MOV runs/exp_african_mov_pilot

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg

export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"

# Build manifests if missing (fast metadata scan only).
if [[ ! -f preprocessed/African_MOV/manifest_pilot_50.csv ]]; then
  python -u scripts/build_african_mov_manifest.py --pilot_n 50
fi

python -u main.py --config_file configs/African_MOV_EFFICIENTPHYS_PILOT.yaml

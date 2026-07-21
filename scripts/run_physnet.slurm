#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=10
#SBATCH --mem=80GB
#SBATCH --time=24:00:00
#SBATCH --job-name=physnet
#SBATCH --output=${REPO_ROOT}/logs/physnet/%x_%j.log
set -eo pipefail
cd ${REPO_ROOT}
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate rppg
export PYTHONPATH="${REPO_ROOT}:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"
export CUDA_VISIBLE_DEVICES=0,1
echo "=== PhysNet run: $CONFIG on $(hostname) at $(date) ==="
python -u main.py --config_file "$CONFIG"
echo "Completed: $(date)"

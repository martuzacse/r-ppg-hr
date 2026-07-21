#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=80GB
#SBATCH --time=24:00:00
#SBATCH --job-name=MV_train_mg
#SBATCH --output=${REPO_ROOT}/logs/y5f_3roi_lm_MV/mv_train_4gpu_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/y5f_3roi_lm_MV runs/exp_y5f_3roi_lm_MV_hybrid_mg
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"
export CUDA_VISIBLE_DEVICES=0,1,2,3
echo "=== Multi-View training on 4 GPUs (ai partition), warm-start from Epoch28 ==="
echo "Started: $(date) on $(hostname)"
python -u main.py --config_file configs/MIXED_UBFC_AFRICAN_Y5F_3ROI_LM_MV_HYBRID_MG.yaml
echo "Completed: $(date)"

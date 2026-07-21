#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=10
#SBATCH --mem=80GB
#SBATCH --time=24:00:00
#SBATCH --job-name=MV_fast
#SBATCH --output=${REPO_ROOT}/logs/y5f_3roi_lm_MV/mv_train_fast_%j.log
set -eo pipefail
cd ${REPO_ROOT}
mkdir -p logs/y5f_3roi_lm_MV runs/exp_y5f_3roi_lm_MV_hybrid_fast
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate rppg
export PYTHONPATH="${REPO_ROOT}:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"
export CUDA_VISIBLE_DEVICES=0,1
echo "=== MV training 2-GPU + 8 dataloader workers (I/O fix), warm-start Epoch28 ==="
echo "Started: $(date) on $(hostname)"
python -u main.py --config_file configs/MIXED_UBFC_AFRICAN_Y5F_3ROI_LM_MV_HYBRID_FAST.yaml
echo "Completed: $(date)"

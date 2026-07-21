#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --job-name=y5f_3roi_MAN_debug
#SBATCH --output=${REPO_ROOT}/logs/y5f_3roi_lm_MAN/man_train_debug_%j.log
#SBATCH --error=${REPO_ROOT}/logs/y5f_3roi_lm_MAN/man_train_debug_%j.err

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/y5f_3roi_lm_MAN runs/exp_y5f_3roi_lm_MAN_hybrid

echo "DEBUG: Starting MAN job setup at $(date)"
echo "DEBUG: Environment: $(env | grep -E 'CUDA|PATH|HOME')"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
echo "DEBUG: Conda init done"
conda activate rppg
echo "DEBUG: Conda environment activated: $CONDA_DEFAULT_ENV"

export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"
export CUDA_VISIBLE_DEVICES=0,1
echo "DEBUG: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "DEBUG: PYTHONPATH=$PYTHONPATH"

CONFIG="${CONFIG_FILE:-configs/MIXED_UBFC_AFRICAN_Y5F_3ROI_LM_MAN_HYBRID.yaml}"
echo "=== MAN ablation: 3-ROI landmark + Melanin-Adaptive Normalization: $CONFIG ==="
echo "DEBUG: About to run python main.py at $(date)"
python -u main.py --config_file "$CONFIG" 2>&1
JOB_RESULT=$?
echo "DEBUG: Job completed with result code $JOB_RESULT at $(date)"
exit $JOB_RESULT

#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=96:00:00
#SBATCH --job-name=mixed_3roi_tr
#SBATCH --output=${REPO_ROOT}/logs/mixed/3roi/mixed_3roi_train_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/mixed/3roi runs/exp_mixed_ubfc_african_mov_mp4_3roi

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"
export CUDA_VISIBLE_DEVICES=0,1,2,3

CONFIG="${CONFIG_FILE:-configs/MIXED_UBFC_AFRICAN_MOV_MP4_3ROI_FULL.yaml}"
echo "=== Train EfficientPhys 9ch 4-GPU (mixed HR 3-ROI) ==="
python -u main.py --config_file "$CONFIG"

echo "=== HR eval breakdowns ==="
PICKLE=$(find runs/exp_mixed_ubfc_african_mov_mp4_3roi -name '*saved_test_outputs*.pickle' 2>/dev/null | head -1)
if [[ -n "$PICKLE" ]]; then
  python -u scripts/eval_mixed_test_metrics.py --pickle "$PICKLE"
else
  echo "No test pickle found."
fi

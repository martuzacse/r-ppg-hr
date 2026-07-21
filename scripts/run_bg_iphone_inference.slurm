#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --job-name=bg_cross_test
#SBATCH --output=${REPO_ROOT}/logs/bg_iphone/bg_cross_test_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/bg_iphone runs/exp_bg_iphone_african_cross

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES=0

CONFIG="${CONFIG_FILE:-configs/BG_IPHONE_AFRICAN_FULL_MODEL_ONLY_TEST.yaml}"

echo "=== African full model inference on BG iPhone ==="
python -u main.py --config_file "$CONFIG"

PICKLE=$(ls -t runs/exp_bg_iphone_african_cross/BG-iPhone_*/saved_test_outputs/*_outputs.pickle 2>/dev/null | head -1)
if [[ -z "$PICKLE" ]]; then
  echo "ERROR: pickle not found under runs/exp_bg_iphone_african_cross/"
  exit 1
fi

echo "=== Excel HR evaluation ==="
python -u scripts/eval_bg_iphone_hr.py --pickle "$PICKLE"

#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --job-name=bg_afr_ft
#SBATCH --output=${REPO_ROOT}/logs/bg_iphone/finetune/bg_afr_finetune_4gpu_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/bg_iphone/finetune runs/exp_bg_iphone_african_finetune

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"
export CUDA_VISIBLE_DEVICES=0,1,2,3

CONFIG="${CONFIG_FILE:-configs/BG_IPHONE_AFRICAN_FINETUNE_70_15_15_PARALLEL.yaml}"
MANIFEST_TEST="${PROJECT_ROOT}/preprocessed/BG_iPhone/manifest_test_70_15_15.csv"

python -u main.py --config_file "$CONFIG"

PICKLE=$(ls -t runs/exp_bg_iphone_african_finetune/BG-iPhone_*/saved_test_outputs/*_outputs.pickle 2>/dev/null | head -1)
if [[ -z "$PICKLE" ]]; then
  echo "ERROR: test pickle not found"
  exit 1
fi

echo ""
echo "=== Test HR vs Excel (70/15/15 held-out subjects) ==="
python -u scripts/eval_bg_iphone_hr.py --pickle "$PICKLE" --manifest "$MANIFEST_TEST"

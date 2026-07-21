#!/usr/bin/env bash
# Inference on full BG iPhone manifest using mixed model (epoch 8) + Excel HR eval.
set -eo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs/bg_iphone runs/exp_bg_iphone_mixed_cross

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

CONFIG="${CONFIG_FILE:-configs/BG_IPHONE_MIXED_MOV_MP4_MODEL_ONLY_TEST.yaml}"
LOG="logs/bg_iphone/bg_mixed_cross_$(date +%Y%m%d_%H%M%S).log"

echo "Config: $CONFIG" | tee "$LOG"
python -u main.py --config_file "$CONFIG" 2>&1 | tee -a "$LOG"

PICKLE=$(ls -t runs/exp_bg_iphone_mixed_cross/BG-iPhone_*/saved_test_outputs/*_outputs.pickle 2>/dev/null | head -1)
if [[ -z "$PICKLE" ]]; then
  echo "ERROR: pickle not found" | tee -a "$LOG"
  exit 1
fi

echo "Pickle: $PICKLE" | tee -a "$LOG"
python -u scripts/eval_bg_iphone_hr.py --pickle "$PICKLE" 2>&1 | tee -a "$LOG"
echo "Full log: $LOG"

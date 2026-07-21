#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --job-name=bg_base_vs_v2
#SBATCH --output=${REPO_ROOT}/logs/bg_iphone/bg_baseline_vs_v2_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/bg_iphone runs/exp_bg_iphone_baseline runs/exp_bg_iphone_imbalance_v2

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES=0

run_one () {
  local NAME="$1" CONFIG="$2" RUNDIR="$3"
  echo ""
  echo "############################################################"
  echo "### BG external test: $NAME"
  echo "### config: $CONFIG"
  echo "############################################################"
  python -u main.py --config_file "$CONFIG"
  local PICKLE
  PICKLE=$(ls -t "$RUNDIR"/BG-iPhone_*/saved_test_outputs/*_outputs.pickle 2>/dev/null | head -1)
  if [[ -z "$PICKLE" ]]; then echo "ERROR: pickle not found for $NAME under $RUNDIR"; return 1; fi
  echo "=== [$NAME] Device-HR evaluation (pickle: $PICKLE) ==="
  python -u scripts/eval_bg_iphone_hr.py --pickle "$PICKLE"
}

run_one "BASELINE (mixed, no imbalance)" configs/BG_IPHONE_BASELINE_ONLY_TEST.yaml runs/exp_bg_iphone_baseline
run_one "IMBALANCE-V2 (source_hr + HR-peak + LAB-float)" configs/BG_IPHONE_IMBALANCE_V2_ONLY_TEST.yaml runs/exp_bg_iphone_imbalance_v2

echo ""
echo "=== DONE: both BG external tests complete ==="

#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --job-name=BG_HC_test
#SBATCH --output=${REPO_ROOT}/logs/bg_hc_test_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"
export CUDA_VISIBLE_DEVICES=0,1

echo "================================================================================"
echo "STEP 1: Test Baseline (3-ROI no MAN) on BG dataset (HC-preprocessed)"
echo "================================================================================"
echo "Started: $(date)"
python -u main.py --config_file configs/BG_test_baseline_HC.yaml
BASELINE_EXIT=$?
echo "Baseline test completed with exit code: $BASELINE_EXIT at $(date)"

echo; echo "================================================================================"
echo "STEP 2: Test MAN (3-ROI + Melanin-Adaptive Normalization) on BG dataset"
echo "================================================================================"
echo "Started: $(date)"
python -u main.py --config_file configs/BG_test_MAN_HC.yaml
MAN_EXIT=$?
echo "MAN test completed with exit code: $MAN_EXIT at $(date)"

echo; echo "================================================================================"
echo "SUMMARY"
echo "================================================================================"
echo "Baseline Test: Exit code $BASELINE_EXIT"
echo "MAN Test: Exit code $MAN_EXIT"
echo "All tasks completed at: $(date)"
echo "================================================================================"

exit $MAN_EXIT

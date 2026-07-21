#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --job-name=BG_preproc_test
#SBATCH --output=${REPO_ROOT}/logs/bg_preproc_test_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"
export CUDA_VISIBLE_DEVICES=0,1

echo "================================================================================"
echo "STEP 1: Preprocess BG data with Y5F 3-ROI landmarks"
echo "================================================================================"
echo "Started: $(date)"
python -u main.py --config_file configs/preprocess_BG_Y5F_3ROI.yaml
PREPROC_EXIT=$?
echo "Preprocessing completed with exit code: $PREPROC_EXIT"
echo "Completed: $(date)"

if [ $PREPROC_EXIT -ne 0 ]; then
  echo "ERROR: Preprocessing failed!"
  exit 1
fi

echo; echo "================================================================================"
echo "STEP 2: Test Baseline (3-ROI no MAN) on BG dataset"
echo "================================================================================"
echo "Started: $(date)"
python -u main.py --config_file configs/BG_test_baseline.yaml
BASELINE_EXIT=$?
echo "Baseline test completed with exit code: $BASELINE_EXIT"
echo "Completed: $(date)"

if [ $BASELINE_EXIT -ne 0 ]; then
  echo "WARNING: Baseline test failed, but continuing to MAN test"
fi

echo; echo "================================================================================"
echo "STEP 3: Test MAN (3-ROI + Melanin-Adaptive Normalization) on BG dataset"
echo "================================================================================"
echo "Started: $(date)"
python -u main.py --config_file configs/BG_test_MAN.yaml
MAN_EXIT=$?
echo "MAN test completed with exit code: $MAN_EXIT"
echo "Completed: $(date)"

echo; echo "================================================================================"
echo "SUMMARY"
echo "================================================================================"
echo "Preprocessing: Exit code $PREPROC_EXIT"
echo "Baseline Test: Exit code $BASELINE_EXIT"
echo "MAN Test: Exit code $MAN_EXIT"
echo "All tasks completed at: $(date)"
echo "================================================================================"

if [ $PREPROC_EXIT -eq 0 ] && [ $BASELINE_EXIT -eq 0 ] && [ $MAN_EXIT -eq 0 ]; then
  exit 0
else
  exit 1
fi

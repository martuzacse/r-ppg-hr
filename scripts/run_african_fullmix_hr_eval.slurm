#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --job-name=af_fullmix_hr
#SBATCH --output=${REPO_ROOT}/logs/african_fullmix_hr/fullmix_hr_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/african_fullmix_hr runs/exp_african_fullmix_hr_test

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES=0

CONFIG="${CONFIG_FILE:-configs/AFRICAN_FULL_MIX_HR_ONLY_TEST.yaml}"

echo "=== Full-mix epoch-28 on African test (MOV+mp4) ==="
python -u main.py --config_file "$CONFIG"

PICKLE=$(ls -t runs/exp_african_fullmix_hr_test/African-MOV_*/saved_test_outputs/*_outputs.pickle 2>/dev/null | head -1)
if [[ -z "$PICKLE" ]]; then
  echo "ERROR: pickle not found under runs/exp_african_fullmix_hr_test"
  exit 1
fi

echo "=== CMS HR breakdown (test 0.85-1.0) ==="
python -u scripts/eval_african_fullmix_hr.py --pickle "$PICKLE"

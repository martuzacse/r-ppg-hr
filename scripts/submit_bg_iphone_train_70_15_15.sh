#!/usr/bin/env bash
# Build 70/15/15 splits + file lists (reuse existing preprocess cache), then 4-GPU train+test.
set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/bg_iphone/train preprocessed/BG_iPhone/DataFileLists

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

python -u scripts/build_bg_iphone_manifest.py
python -u scripts/build_bg_iphone_splits.py
python -u scripts/build_bg_iphone_filelists.py

CONFIG="configs/BG_IPHONE_EFFICIENTPHYS_70_15_15_PARALLEL.yaml"
J_TRAIN=$(sbatch --parsable --export=ALL,CONFIG_FILE="$CONFIG" \
  scripts/run_bg_iphone_train_4gpu.slurm)
echo "BG iPhone 70/15/15 train+test+Excel HR eval: job ${J_TRAIN}"
echo "Log: logs/bg_iphone/train/bg_train_4gpu_${J_TRAIN}.log"

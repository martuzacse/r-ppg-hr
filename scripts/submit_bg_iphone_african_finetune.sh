#!/usr/bin/env bash
# African full checkpoint -> BG iPhone fine-tune; best epoch = lowest val Excel HR MAE.
set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/bg_iphone/finetune

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

python -u scripts/build_bg_iphone_manifest.py
python -u scripts/build_bg_iphone_splits.py
python -u scripts/build_bg_iphone_filelists.py

if [[ ! -f preprocessed/BG_iPhone/DataFileLists/bg_train_70_15_15.csv ]]; then
  echo "ERROR: missing preprocessed file lists. Run submit_bg_iphone_cross_test.sh first."
  exit 1
fi

CONFIG="configs/BG_IPHONE_AFRICAN_FINETUNE_70_15_15_PARALLEL.yaml"
J=$(sbatch --parsable --export=ALL,CONFIG_FILE="$CONFIG" \
  scripts/run_bg_iphone_finetune_train.slurm)
echo "BG African fine-tune (Excel HR val): job ${J}"
echo "Log: logs/bg_iphone/finetune/bg_afr_finetune_4gpu_${J}.log"

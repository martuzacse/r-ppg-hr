#!/usr/bin/env bash
# BG iPhone: build manifest, parallel SLURM preprocess (1 MOV/task), merge, inference + Excel HR eval.
set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/bg_iphone/preprocess preprocessed/BG_iPhone runs/exp_bg_iphone_african_cross

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

CONFIG="configs/BG_IPHONE_AFRICAN_FULL_MODEL_ONLY_TEST.yaml"

python -u scripts/build_bg_iphone_manifest.py

N_CLIPS=$(python -c "import csv; print(sum(1 for _ in csv.DictReader(open('preprocessed/BG_iPhone/manifest_all.csv'))))")
ARRAY_MAX=$((N_CLIPS - 1))
echo "BG iPhone clips: ${N_CLIPS} (GI folder = Glucose Intake in Excel)"

rm -rf preprocessed/BG_iPhone/DataFileLists/fragments

export CONFIG_FILE="$CONFIG"
J_PRE=$(sbatch --parsable \
  --export=ALL,SPLIT=test,CONFIG_FILE \
  --array=0-${ARRAY_MAX} \
  scripts/run_bg_preprocess_array.slurm)
echo "Preprocess array: job ${J_PRE} (tasks 0-${ARRAY_MAX}, 1 MOV each)"

J_MERGE=$(sbatch --parsable \
  --export=ALL,CONFIG_FILE="$CONFIG" \
  --dependency=afterok:${J_PRE} \
  scripts/run_bg_merge_filelist.slurm)
echo "Merge file list: job ${J_MERGE}"

J_TEST=$(sbatch --parsable \
  --export=ALL,CONFIG_FILE="$CONFIG" \
  --dependency=afterok:${J_MERGE} \
  scripts/run_bg_iphone_inference.slurm)
echo "Inference + eval: job ${J_TEST}"

echo ""
echo "Logs:"
echo "  preprocess: logs/bg_iphone/preprocess/bg_pre_${J_PRE}_*.log"
echo "  merge:      logs/bg_iphone/bg_merge_${J_MERGE}.log"
echo "  test:       logs/bg_iphone/bg_cross_test_${J_TEST}.log"

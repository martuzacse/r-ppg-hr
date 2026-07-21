#!/bin/bash
# Full African MOV dataset: 70/15/15 participant split, parallel preprocess + 4-GPU train.
set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs preprocessed/African_MOV runs/exp_african_mov_full

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

CONFIG_PRE="configs/African_MOV_EFFICIENTPHYS_FULL.yaml"
CONFIG_TRAIN="configs/African_MOV_EFFICIENTPHYS_FULL_PARALLEL.yaml"

if [[ ! -f preprocessed/African_MOV/manifest_all.csv ]]; then
  python -u scripts/build_african_mov_manifest.py
fi

eval "$(python scripts/count_african_mov_split.py --config_file "$CONFIG_PRE" --split all 2>/dev/null \
  | grep -E '^(train|valid|test)_(clips|participants)=' | sed 's/^/export /')"
echo "Split sizes: train=${train_clips} (${train_participants} subjects) valid=${valid_clips} test=${test_clips}"

# Fresh fragment CSVs for this split (do not merge with pilot fragments).
rm -rf preprocessed/African_MOV/DataFileLists/fragments

TRAIN_MAX=$((train_clips - 1))
VALID_MAX=$((valid_clips - 1))
TEST_MAX=$((test_clips - 1))

export CONFIG_FILE="$CONFIG_PRE"
J_TRAIN=$(sbatch --parsable --export=ALL,SPLIT=train,CONFIG_FILE \
  --array=0-${TRAIN_MAX} scripts/run_african_preprocess_array.slurm)
export CONFIG_FILE="$CONFIG_PRE"
J_VALID=$(sbatch --parsable --export=ALL,SPLIT=valid,CONFIG_FILE \
  --array=0-${VALID_MAX} scripts/run_african_preprocess_array.slurm)
export CONFIG_FILE="$CONFIG_PRE"
J_TEST=$(sbatch --parsable --export=ALL,SPLIT=test,CONFIG_FILE \
  --array=0-${TEST_MAX} scripts/run_african_preprocess_array.slurm)

echo "Preprocess arrays: train=$J_TRAIN (0-${TRAIN_MAX}) valid=$J_VALID test=$J_TEST"

J_MERGE=$(sbatch --parsable --export=ALL,CONFIG_FILE="$CONFIG_TRAIN" \
  --dependency=afterok:${J_TRAIN}:${J_VALID}:${J_TEST} \
  scripts/run_african_merge_filelists.slurm)
echo "Merge: $J_MERGE"

J_TRAIN_GPU=$(sbatch --parsable --export=ALL,CONFIG_FILE="$CONFIG_TRAIN" \
  --dependency=afterok:${J_MERGE} \
  scripts/run_african_train_multigpu.slurm)
echo "Train+valid+test (4 GPU, best epoch): $J_TRAIN_GPU"
echo "Logs: logs/african_pre_* logs/african_train_4gpu_${J_TRAIN_GPU}.log"

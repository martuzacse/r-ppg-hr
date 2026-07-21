#!/bin/bash
# Cancel sequential pilot (if running), then preprocess on many CPUs + train on 4 GPUs.
set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"

# Stop the slow single-node sequential job if still queued/running.
scancel -n efficientphys_african_pilot 2>/dev/null || true
scancel 912493 2>/dev/null || true

mkdir -p logs preprocessed/African_MOV

if [[ ! -f preprocessed/African_MOV/manifest_pilot_50.csv ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate rppg
  export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
  python -u scripts/build_african_mov_manifest.py --pilot_n 50
fi

# 40 + 5 + 5 array tasks across the cluster (one MOV per task).
J_TRAIN=$(sbatch --parsable --export=ALL,SPLIT=train --array=0-39 \
  scripts/run_african_preprocess_array.slurm)
J_VALID=$(sbatch --parsable --export=ALL,SPLIT=valid --array=0-4 \
  scripts/run_african_preprocess_array.slurm)
J_TEST=$(sbatch --parsable --export=ALL,SPLIT=test --array=0-4 \
  scripts/run_african_preprocess_array.slurm)

echo "Preprocess arrays: train=$J_TRAIN valid=$J_VALID test=$J_TEST"

J_MERGE=$(sbatch --parsable --dependency=afterok:${J_TRAIN}:${J_VALID}:${J_TEST} \
  scripts/run_african_merge_filelists.slurm)
echo "Merge: $J_MERGE"

J_TRAIN_GPU=$(sbatch --parsable --dependency=afterok:${J_MERGE} \
  scripts/run_african_train_multigpu.slurm)
echo "Train (4 GPU): $J_TRAIN_GPU"
echo "Monitor: tail -f logs/african_pre_train_${J_TRAIN}_*.log logs/african_train_4gpu_${J_TRAIN_GPU}.log"

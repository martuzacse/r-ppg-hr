#!/bin/bash
#SBATCH --partition=ai
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
# Preprocess African MOV + mp4 (manifest_all_videos.csv). Existing MOV clips are skipped.
# Submit per split, e.g.:
#   sbatch --export=ALL,SPLIT=train --array=0-319 scripts/run_african_preprocess_videos_array.slurm
#   sbatch --export=ALL,SPLIT=valid --array=0-49 scripts/run_african_preprocess_videos_array.slurm
#   sbatch --export=ALL,SPLIT=test --array=0-49 scripts/run_african_preprocess_videos_array.slurm
# Then merge fragments:
#   python scripts/merge_african_file_lists.py --config_file configs/African_MOV_EFFICIENTPHYS_ALL_VIDEOS.yaml
#SBATCH --job-name=afr_vid_pre
#SBATCH --output=${REPO_ROOT}/logs/african_mov/all_videos/preprocess/afr_vid_pre_%A_%a.log

set -eo pipefail
: "${SPLIT:?Set SPLIT=train|valid|test when submitting}"

PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/african_mov/all_videos/preprocess

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

CONFIG="${CONFIG_FILE:-configs/African_MOV_EFFICIENTPHYS_ALL_VIDEOS.yaml}"

python -u scripts/preprocess_african_mov_worker.py \
  --config_file "$CONFIG" \
  --split "$SPLIT" \
  --task_id "${SLURM_ARRAY_TASK_ID}" \
  --num_tasks "${SLURM_ARRAY_TASK_COUNT}"

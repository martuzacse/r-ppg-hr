#!/bin/bash
# Mixed UBFC + African MOV + mp4: manifest, preprocess mp4, file lists, train.
set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/african_mov/all_videos/preprocess logs/mixed/mov_mp4_ubfc

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

echo "=== 1. Build manifest (MOV + mp4) ==="
python -u scripts/build_african_mov_manifest.py

MANIFEST="preprocessed/African_MOV/manifest_all_videos.csv"
N=$(($(wc -l < "$MANIFEST") - 1))
echo "manifest_all_videos.csv rows: $N"

echo ""
echo "=== 2. Preprocess (submit SLURM arrays; MOV clips skip if cached) ==="
echo "Suggested (adjust array max if manifest size changes):"
echo "  sbatch --export=ALL,SPLIT=train --array=0-319 scripts/run_african_preprocess_videos_array.slurm"
echo "  sbatch --export=ALL,SPLIT=valid --array=0-49 scripts/run_african_preprocess_videos_array.slurm"
echo "  sbatch --export=ALL,SPLIT=test --array=0-49 scripts/run_african_preprocess_videos_array.slurm"
echo "After arrays finish, merge file lists:"
echo "  python scripts/merge_african_file_lists.py --config_file configs/African_MOV_EFFICIENTPHYS_ALL_VIDEOS.yaml"
echo ""
if [ "${SKIP_PREPROCESS_WAIT:-0}" != "1" ]; then
  read -r -p "Preprocess complete? Press Enter to build mixed file lists and submit train [skip with Ctrl-C]: " _
fi

echo "=== 3. Mixed file lists (UBFC + MOV + mp4; only cached clips) ==="
python -u scripts/build_mixed_ubfc_african_videos_filelists.py

echo "=== 4. Submit 4-GPU training ==="
CONFIG="configs/MIXED_UBFC_AFRICAN_MOV_MP4_GENERALIZE.yaml"
J=$(sbatch --parsable --export=ALL,CONFIG_FILE="$CONFIG" scripts/run_mixed_mov_mp4_ubfc_train.slurm)
echo "Submitted training job: $J"
echo "Log: logs/mixed/mov_mp4_ubfc/mixed_3src_train_4gpu_${J}.log"

#!/usr/bin/env bash
# Full retrain: African MOV+mp4 (524 videos) + UBFC.
# 1) Rebuild manifest  2) Parallel preprocess (SLURM arrays)  3) Merge + mixed CSVs + 4-GPU train
set -eo pipefail

PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/african_mov/all_videos/preprocess logs/mixed/mov_mp4_ubfc

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

for f in scripts/run_african_preprocess_videos_array.slurm \
         scripts/run_mixed_full_postprocess_and_train.slurm; do
  sed -i 's/\r$//' "$f"
done

echo "=== 1. Build manifest (MOV + mp4) ==="
python -u scripts/build_african_mov_manifest.py

MANIFEST="preprocessed/African_MOV/manifest_all_videos.csv"
N=$(($(wc -l < "$MANIFEST") - 1))
echo "manifest_all_videos.csv rows: $N"

readarray -t ARRAY_INFO < <(python - <<'PY'
import csv
from pathlib import Path
rows = list(csv.DictReader(Path("preprocessed/African_MOV/manifest_all_videos.csv").open()))
n = len(rows)
for name, lo, hi in [("train", 0.0, 0.7), ("valid", 0.7, 0.85), ("test", 0.85, 1.0)]:
    cnt = int(hi * n) - int(lo * n)
    print(f"{name} {max(0, cnt - 1)}")
PY
)
TRAIN_MAX="${ARRAY_INFO[0]#train }"
VALID_MAX="${ARRAY_INFO[1]#valid }"
TEST_MAX="${ARRAY_INFO[2]#test }"
echo "Array ranges: train=0-${TRAIN_MAX} valid=0-${VALID_MAX} test=0-${TEST_MAX}"

echo ""
echo "=== 2. Submit parallel preprocess (skips cached clips) ==="
J_TRAIN=$(sbatch --parsable --export=ALL,SPLIT=train --array="0-${TRAIN_MAX}" \
  scripts/run_african_preprocess_videos_array.slurm)
J_VALID=$(sbatch --parsable --export=ALL,SPLIT=valid --array="0-${VALID_MAX}" \
  scripts/run_african_preprocess_videos_array.slurm)
J_TEST=$(sbatch --parsable --export=ALL,SPLIT=test --array="0-${TEST_MAX}" \
  scripts/run_african_preprocess_videos_array.slurm)
echo "Preprocess train: ${J_TRAIN}  valid: ${J_VALID}  test: ${J_TEST}"

echo ""
echo "=== 3. Submit merge + mixed file lists + 4-GPU train (after preprocess) ==="
CONFIG="configs/MIXED_UBFC_AFRICAN_MOV_MP4_FULL_RETRAIN.yaml"
J_TRAIN_JOB=$(sbatch --parsable \
  --dependency="afterok:${J_TRAIN}:${J_VALID}:${J_TEST}" \
  --export=ALL,CONFIG_FILE="${CONFIG}" \
  scripts/run_mixed_full_postprocess_and_train.slurm)
echo "Postprocess+train job: ${J_TRAIN_JOB}"

echo ""
echo "Monitor:"
echo "  squeue -u \$USER"
echo "  tail -f logs/mixed/mov_mp4_ubfc/mixed_full_post_train_${J_TRAIN_JOB}.log"
echo "Outputs: runs/exp_mixed_ubfc_african_mov_mp4_full/"

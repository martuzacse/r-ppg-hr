#!/usr/bin/env bash
# Three-ROI 9ch mixed HR: preprocess African + UBFC, build filelists, 4-GPU train + HR eval.
set -eo pipefail

PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/african_mov/3roi/preprocess logs/ubfc/3roi/preprocess logs/mixed/3roi

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

for f in scripts/run_african_preprocess_videos_array.slurm \
         scripts/run_ubfc_preprocess_array.slurm \
         scripts/run_mixed_3roi_postprocess_and_train.slurm; do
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
echo "African array ranges: train=0-${TRAIN_MAX} valid=0-${VALID_MAX} test=0-${TEST_MAX}"

AFRICAN_CONFIG="configs/African_MOV_EFFICIENTPHYS_ALL_VIDEOS_3ROI.yaml"
UBFC_CONFIG="configs/UBFC_EFFICIENTPHYS_3ROI.yaml"
MIXED_CONFIG="configs/MIXED_UBFC_AFRICAN_MOV_MP4_3ROI_FULL.yaml"

echo ""
echo "=== 2. Submit African 3roi preprocess ==="
J_AFR_TRAIN=$(sbatch --parsable --export=ALL,SPLIT=train,CONFIG_FILE="${AFRICAN_CONFIG}" \
  --output=logs/african_mov/3roi/preprocess/afr_3roi_%A_%a.log \
  --array="0-${TRAIN_MAX}" scripts/run_african_preprocess_videos_array.slurm)
J_AFR_VALID=$(sbatch --parsable --export=ALL,SPLIT=valid,CONFIG_FILE="${AFRICAN_CONFIG}" \
  --output=logs/african_mov/3roi/preprocess/afr_3roi_%A_%a.log \
  --array="0-${VALID_MAX}" scripts/run_african_preprocess_videos_array.slurm)
J_AFR_TEST=$(sbatch --parsable --export=ALL,SPLIT=test,CONFIG_FILE="${AFRICAN_CONFIG}" \
  --output=logs/african_mov/3roi/preprocess/afr_3roi_%A_%a.log \
  --array="0-${TEST_MAX}" scripts/run_african_preprocess_videos_array.slurm)
echo "African preprocess: train=${J_AFR_TRAIN} valid=${J_AFR_VALID} test=${J_AFR_TEST}"

echo ""
echo "=== 3. Submit UBFC 3roi preprocess (42 subjects) ==="
J_UBFC=$(sbatch --parsable --export=ALL,CONFIG_FILE="${UBFC_CONFIG}" \
  --output=logs/ubfc/3roi/preprocess/ubfc_3roi_%A_%a.log \
  --array="0-41" scripts/run_ubfc_preprocess_array.slurm)
echo "UBFC preprocess: ${J_UBFC}"

echo ""
echo "=== 4. Submit merge + mixed filelists + 4-GPU train + HR eval ==="
J_TRAIN=$(sbatch --parsable \
  --dependency="afterok:${J_AFR_TRAIN}:${J_AFR_VALID}:${J_AFR_TEST}:${J_UBFC}" \
  --export=ALL,CONFIG_FILE="${MIXED_CONFIG}" \
  scripts/run_mixed_3roi_postprocess_and_train.slurm)
echo "Postprocess+train job: ${J_TRAIN}"

echo ""
echo "Monitor:"
echo "  squeue -u \$USER"
echo "  tail -f logs/mixed/3roi/mixed_3roi_post_train_${J_TRAIN}.log"
echo "Outputs: runs/exp_mixed_ubfc_african_mov_mp4_3roi/"

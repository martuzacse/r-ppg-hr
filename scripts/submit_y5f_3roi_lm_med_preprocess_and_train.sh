#!/usr/bin/env bash
# YOLO5Face landmark-based skin-only 3-ROI + Hybrid Loss: full pipeline.
# 1) Parallel Y5F-landmark preprocessing (SLURM arrays: African + UBFC)
# 2) After preprocessing: build mixed file lists + 4-GPU warm-started training
set -eo pipefail

PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/y5f_3roi_lm_med_preprocess/african \
         logs/y5f_3roi_lm_med_preprocess/ubfc \
         logs/y5f_3roi_lm_med_hybrid

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

MANIFEST="preprocessed/African_MOV/manifest_all_videos.csv"
if [ ! -f "$MANIFEST" ]; then
  echo "Building African manifest..."
  python -u scripts/build_african_mov_manifest.py
fi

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

UBFC_DATA="${DATA_ROOT}/UBFC_DATASET_2"
UBFC_N=$(ls -d "$UBFC_DATA"/subject* 2>/dev/null | wc -l)
UBFC_MAX=$((UBFC_N - 1))
echo "UBFC subjects: $UBFC_N (array 0-${UBFC_MAX})"

echo ""
echo "=== 1. Submit Y5F-landmark preprocessing (parallel SLURM arrays) ==="
J_AFR_TRAIN=$(sbatch --parsable --export=ALL,SPLIT=train --array="0-${TRAIN_MAX}" \
  scripts/run_y5f_3roi_lm_med_african_preprocess_array.slurm)
J_AFR_VALID=$(sbatch --parsable --export=ALL,SPLIT=valid --array="0-${VALID_MAX}" \
  scripts/run_y5f_3roi_lm_med_african_preprocess_array.slurm)
J_AFR_TEST=$(sbatch --parsable --export=ALL,SPLIT=test  --array="0-${TEST_MAX}" \
  scripts/run_y5f_3roi_lm_med_african_preprocess_array.slurm)
echo "  African Y5F-LM preprocess: train=$J_AFR_TRAIN valid=$J_AFR_VALID test=$J_AFR_TEST"

J_UBFC=$(sbatch --parsable --array="0-${UBFC_MAX}" \
  scripts/run_y5f_3roi_lm_med_ubfc_preprocess_array.slurm)
echo "  UBFC Y5F-LM preprocess: $J_UBFC"

echo ""
echo "=== 2. Submit 4-GPU training (after all preprocessing) ==="
DEPS="afterok:${J_AFR_TRAIN}:${J_AFR_VALID}:${J_AFR_TEST}:${J_UBFC}"
CONFIG="configs/MIXED_UBFC_AFRICAN_Y5F_3ROI_LM_MED_HYBRID.yaml"
J_TRAIN=$(sbatch --parsable \
  --dependency="$DEPS" \
  --export=ALL,CONFIG_FILE="$CONFIG" \
  scripts/run_y5f_3roi_lm_med_hybrid_train.slurm)
echo "  Training job: $J_TRAIN (depends on preprocessing)"

echo ""
echo "Monitor:"
echo "  squeue -u \$USER"
echo "  tail -f logs/y5f_3roi_lm_med_preprocess/african/afr_y5flmmed_pre_*.log"
echo "  tail -f logs/y5f_3roi_lm_med_hybrid/y5f_3roi_lm_med_train_4gpu_${J_TRAIN}.log"

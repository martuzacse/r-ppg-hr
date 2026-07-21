#!/usr/bin/env bash
# DNN + 3-ROI + Hybrid Loss: full pipeline.
#
# Step 0: Visualize ROI bounding boxes on sample frames (runs immediately).
# Step 1: Parallel DNN-3ROI preprocessing (SLURM arrays for African + UBFC).
# Step 2: After preprocessing: build mixed file lists + 8-GPU training.
#
# Usage:
#   cd ${REPO_ROOT}
#   bash scripts/submit_dnn_3roi_preprocess_and_train.sh
set -eo pipefail

PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/dnn_3roi_preprocess/african \
         logs/dnn_3roi_preprocess/ubfc \
         logs/dnn_3roi_hybrid \
         visualizations/roi_boxes

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# ── Step 0: ROI visualization (quick, runs in login shell) ─────────────────
echo "=== Step 0: Generating ROI bounding-box visualizations ==="
python -u scripts/visualize_roi_boxes.py
echo "Visualizations saved to: ${PROJECT_ROOT}/visualizations/roi_boxes/"
echo ""

# ── Ensure African manifest exists ─────────────────────────────────────────
MANIFEST="preprocessed/African_MOV/manifest_all_videos.csv"
if [ ! -f "$MANIFEST" ]; then
  echo "Building African manifest..."
  python -u scripts/build_african_mov_manifest.py
fi

# Compute per-split array sizes from manifest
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

# Count UBFC subjects
UBFC_DATA="${DATA_ROOT}/UBFC_DATASET_2"
if [ -d "$UBFC_DATA" ]; then
  UBFC_N=$(ls -d "$UBFC_DATA"/subject* 2>/dev/null | wc -l)
  UBFC_MAX=$((UBFC_N - 1))
  echo "UBFC subjects: $UBFC_N (array 0-${UBFC_MAX})"
else
  echo "WARNING: UBFC data not found at $UBFC_DATA"
  UBFC_MAX=41
fi

# ── Step 1: Submit DNN-3ROI preprocessing (parallel SLURM arrays) ──────────
echo ""
echo "=== Step 1: Submit DNN-3ROI preprocessing (parallel SLURM arrays) ==="

J_AFR_TRAIN=$(sbatch --parsable --export=ALL,SPLIT=train --array="0-${TRAIN_MAX}" \
  scripts/run_dnn_3roi_african_preprocess_array.slurm)
J_AFR_VALID=$(sbatch --parsable --export=ALL,SPLIT=valid --array="0-${VALID_MAX}" \
  scripts/run_dnn_3roi_african_preprocess_array.slurm)
J_AFR_TEST=$(sbatch --parsable --export=ALL,SPLIT=test  --array="0-${TEST_MAX}" \
  scripts/run_dnn_3roi_african_preprocess_array.slurm)
echo "  African 3-ROI preprocess: train=$J_AFR_TRAIN valid=$J_AFR_VALID test=$J_AFR_TEST"

J_UBFC=$(sbatch --parsable --array="0-${UBFC_MAX}" \
  scripts/run_dnn_3roi_ubfc_preprocess_array.slurm)
echo "  UBFC 3-ROI preprocess: $J_UBFC"

# ── Step 2: Training after all preprocessing ───────────────────────────────
echo ""
echo "=== Step 2: Submit 8-GPU training (after all preprocessing) ==="
DEPS="afterok:${J_AFR_TRAIN}:${J_AFR_VALID}:${J_AFR_TEST}:${J_UBFC}"
CONFIG="configs/MIXED_UBFC_AFRICAN_DNN_3ROI_HYBRID.yaml"
J_TRAIN=$(sbatch --parsable \
  --dependency="$DEPS" \
  --export=ALL,CONFIG_FILE="$CONFIG" \
  scripts/run_dnn_3roi_hybrid_train.slurm)
echo "  Training job: $J_TRAIN (depends on preprocessing completion)"

echo ""
echo "Monitor:"
echo "  squeue -u \$USER"
echo "  tail -f logs/dnn_3roi_preprocess/african/afr_dnn3roi_pre_*.log"
echo "  tail -f logs/dnn_3roi_hybrid/dnn_3roi_hybrid_train_8gpu_${J_TRAIN}.log"
echo ""
echo "Visualizations already saved to:"
echo "  ${PROJECT_ROOT}/visualizations/roi_boxes/"
echo ""
echo "After training, evaluate:"
echo "  python scripts/eval_mixed_test_metrics.py \\"
echo "    --pickle runs/exp_dnn_3roi_hybrid/.../saved_test_outputs/Mixed_dnn_3roi_hybrid_efficientphys_outputs.pickle \\"
echo "    --manifest preprocessed/African_MOV/manifest_all_videos.csv"

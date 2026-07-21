#!/usr/bin/env bash
# DNN Face Detection + Hybrid Loss: Full pipeline.
# 1) Parallel DNN preprocessing (SLURM arrays for African + UBFC)
# 2) After preprocessing completes: build mixed file lists + 4-GPU training
set -eo pipefail

PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/dnn_preprocess/african logs/dnn_preprocess/ubfc logs/dnn_hybrid

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# Ensure manifests exist
MANIFEST="preprocessed/African_MOV/manifest_all_videos.csv"
if [ ! -f "$MANIFEST" ]; then
  echo "Building African manifest..."
  python -u scripts/build_african_mov_manifest.py
fi

# Count subjects per split from manifest
N=$(($(wc -l < "$MANIFEST") - 1))
echo "African manifest rows: $N"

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
UBFC_DATA="data/UBFC-rPPG/DATASET_2"
if [ -d "$UBFC_DATA" ]; then
  UBFC_N=$(ls -d "$UBFC_DATA"/subject* 2>/dev/null | wc -l)
  UBFC_MAX=$((UBFC_N - 1))
  echo "UBFC subjects: $UBFC_N (array 0-${UBFC_MAX})"
else
  echo "WARNING: UBFC data not found at $UBFC_DATA"
  UBFC_MAX=41
fi

echo ""
echo "=== 1. Submit DNN preprocessing (parallel SLURM arrays) ==="

# African MOV+mp4
J_AFR_TRAIN=$(sbatch --parsable --export=ALL,SPLIT=train --array="0-${TRAIN_MAX}" \
  scripts/run_dnn_african_preprocess_array.slurm)
J_AFR_VALID=$(sbatch --parsable --export=ALL,SPLIT=valid --array="0-${VALID_MAX}" \
  scripts/run_dnn_african_preprocess_array.slurm)
J_AFR_TEST=$(sbatch --parsable --export=ALL,SPLIT=test --array="0-${TEST_MAX}" \
  scripts/run_dnn_african_preprocess_array.slurm)
echo "  African preprocess: train=$J_AFR_TRAIN valid=$J_AFR_VALID test=$J_AFR_TEST"

# UBFC
J_UBFC=$(sbatch --parsable --array="0-${UBFC_MAX}" \
  scripts/run_dnn_ubfc_preprocess_array.slurm)
echo "  UBFC preprocess: $J_UBFC"

echo ""
echo "=== 2. Submit training (after all preprocessing) ==="
DEPS="afterok:${J_AFR_TRAIN}:${J_AFR_VALID}:${J_AFR_TEST}:${J_UBFC}"
CONFIG="configs/MIXED_UBFC_AFRICAN_DNN_HYBRID.yaml"
J_TRAIN=$(sbatch --parsable \
  --dependency="$DEPS" \
  --export=ALL,CONFIG_FILE="$CONFIG" \
  scripts/run_dnn_hybrid_train.slurm)
echo "  Training job: $J_TRAIN (after preprocessing)"

echo ""
echo "Monitor:"
echo "  squeue -u \$USER"
echo "  tail -f logs/dnn_preprocess/african/afr_dnn_pre_*.log"
echo "  tail -f logs/dnn_hybrid/dnn_hybrid_train_4gpu_${J_TRAIN}.log"
echo ""
echo "After training, evaluate:"
echo "  python scripts/eval_mixed_test_metrics.py \\"
echo "    --pickle runs/exp_dnn_hybrid/.../saved_test_outputs/Mixed_dnn_hybrid_efficientphys_outputs.pickle \\"
echo "    --manifest preprocessed/African_MOV/manifest_all_videos.csv"

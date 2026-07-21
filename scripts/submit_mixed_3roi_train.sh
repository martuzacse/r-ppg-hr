#!/usr/bin/env bash
# Retrain mixed HR 3-ROI only (preprocess + file lists must already exist).
set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/mixed/3roi

sed -i 's/\r$//' scripts/run_mixed_3roi_train_only.slurm

CONFIG="configs/MIXED_UBFC_AFRICAN_MOV_MP4_3ROI_FULL.yaml"
J=$(sbatch --parsable --export=ALL,CONFIG_FILE="${CONFIG}" \
  scripts/run_mixed_3roi_train_only.slurm)
echo "Mixed 3-ROI train job: ${J}"
echo "Monitor: tail -f logs/mixed/3roi/mixed_3roi_train_${J}.log"

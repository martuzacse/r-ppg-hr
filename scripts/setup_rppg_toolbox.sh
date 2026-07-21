#!/usr/bin/env bash
# Install Python deps for the self-contained rPPG project.
set -euo pipefail

PROJECT="${REPO_ROOT}"
ENV_NAME="${ENV_NAME:-rppg}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"
pip install --upgrade pip
pip install -r "${PROJECT}/requirements.txt"
mkdir -p "${PROJECT}/preprocessed/UBFC" "${PROJECT}/logs" "${PROJECT}/runs"

echo "Ready. Run: sbatch ${PROJECT}/scripts/run_ubfc.slurm"

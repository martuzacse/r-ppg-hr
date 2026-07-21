#!/usr/bin/env bash
# Download the partial anonymous0paper/EfficientPhys repo (reference only).
set -euo pipefail

DEST="${REPO_ROOT}/efficientphys_upstream"
BASE="https://raw.githubusercontent.com/anonymous0paper/EfficientPhys/main"
FILES=(
  README.md data_generator.py eval_only_loop.py model.py post_process.py
  train_txt.py ts_transfomer_2d.py ts_transfomer_2d_noTSM.py
)

mkdir -p "${DEST}"
for f in "${FILES[@]}"; do
  echo "Fetching ${f}"
  curl -fsSL "${BASE}/${f}" -o "${DEST}/${f}"
done

echo "Saved to ${DEST}"
echo "Note: utils.py, ppg_loss.py, filelists/, and weights are NOT in the public repo."
echo "Use rPPG-Toolbox for a runnable pipeline (see ../README.md)."

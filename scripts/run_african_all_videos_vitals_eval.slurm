#!/bin/bash
#SBATCH --partition=ai
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --job-name=av_vitals_eval
#SBATCH --output=${REPO_ROOT}/logs/african_vitals_all_videos/eval_%x_%j.log

set -eo pipefail
: "${VITAL_NAME:?Set VITAL_NAME=SPO2|BP_SYS|BP_DIA}"
: "${CONFIG_FILE:?Set CONFIG_FILE to parallel train yaml}"

PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

case "$VITAL_NAME" in
  SPO2) VITAL=spo2; POOL=median; MANIFEST=manifest_all_videos.csv ;;
  BP_SYS) VITAL=systolic; POOL=mean; MANIFEST=manifest_all_videos_bp.csv ;;
  BP_DIA) VITAL=diastolic; POOL=mean; MANIFEST=manifest_all_videos_bp.csv ;;
  *) echo "Unknown VITAL_NAME=$VITAL_NAME"; exit 1 ;;
esac

LOG_PATH=$(grep -A2 '^LOG:' "$CONFIG_FILE" | grep 'PATH:' | awk '{print $2}')

PICKLE=$(ls -t "${LOG_PATH}"/African-MOV_*/saved_test_outputs/*_outputs.pickle 2>/dev/null | head -1)
if [[ -z "$PICKLE" ]]; then
  echo "ERROR: no test pickle under ${LOG_PATH}"
  exit 1
fi

MANIFEST_PATH="${PROJECT_ROOT}/preprocessed/African_MOV/${MANIFEST}"
echo "=== ${VITAL_NAME} JSON vitals eval (MOV+mp4 test split) ==="
echo "Pickle: $PICKLE"
python -u scripts/eval_african_json_vitals.py \
  --pickle "$PICKLE" \
  --manifest "$MANIFEST_PATH" \
  --vital "$VITAL" \
  --pool "$POOL" \
  --test_begin 0.85 \
  --test_end 1.0

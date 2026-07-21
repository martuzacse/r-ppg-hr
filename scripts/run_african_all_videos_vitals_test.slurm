#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --job-name=av_vitals_test
#SBATCH --output=${REPO_ROOT}/logs/african_vitals_all_videos/test_%x_%j.log

set -eo pipefail
: "${VITAL_NAME:?Set VITAL_NAME=SPO2|BP_SYS|BP_DIA}"
: "${MODEL_PATH:?Set MODEL_PATH to best-epoch .pth}"

PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES=0

case "$VITAL_NAME" in
  SPO2) CONFIG="${PROJECT_ROOT}/configs/African_AllVideos_SPO2_EFFICIENTPHYS_FULL_PARALLEL.yaml" ;;
  BP_SYS) CONFIG="${PROJECT_ROOT}/configs/African_AllVideos_BP_SYS_EFFICIENTPHYS_FULL_PARALLEL.yaml" ;;
  BP_DIA) CONFIG="${PROJECT_ROOT}/configs/African_AllVideos_BP_DIA_EFFICIENTPHYS_FULL_PARALLEL.yaml" ;;
  *) echo "Unknown VITAL_NAME=$VITAL_NAME"; exit 1 ;;
esac

export CONFIG_FILE="$CONFIG"
export INFERENCE_MODEL_PATH="$MODEL_PATH"

echo "=== ${VITAL_NAME} only_test (best checkpoint) ==="
echo "Model: $MODEL_PATH"
python -u scripts/run_african_vitals_only_test.py \
  --config_file "$CONFIG" \
  --model_path "$MODEL_PATH"

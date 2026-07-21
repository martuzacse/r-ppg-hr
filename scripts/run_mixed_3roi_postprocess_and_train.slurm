#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=96:00:00
#SBATCH --job-name=mixed_3roi_tr
#SBATCH --output=${REPO_ROOT}/logs/mixed/3roi/mixed_3roi_post_train_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/mixed/3roi runs/exp_mixed_ubfc_african_mov_mp4_3roi

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"
export CUDA_VISIBLE_DEVICES=0,1,2,3

echo "=== Merge UBFC 3roi preprocess fragments ==="
python -u scripts/merge_ubfc_file_lists.py \
  --config_file configs/UBFC_EFFICIENTPHYS_3ROI.yaml

echo "=== Merge African 3roi preprocess fragments ==="
python -u scripts/merge_african_file_lists.py \
  --config_file configs/African_MOV_EFFICIENTPHYS_ALL_VIDEOS_3ROI.yaml

echo "=== Rebuild mixed file lists (3roi caches) ==="
python -u scripts/build_mixed_ubfc_african_videos_filelists.py \
  --out_dir preprocessed/Mixed_UBFC_African_3roi/DataFileLists_videos \
  --african-cache preprocessed/African_MOV_3roi/African-MOV_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse_RoiModestack_three \
  --ubfc-all-csv preprocessed/UBFC_3roi/DataFileLists/UBFC-rPPG_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse_RoiModestack_three_0.0_1.0.csv

echo "=== Train EfficientPhys 9ch 4-GPU (from scratch) ==="
CONFIG="${CONFIG_FILE:-configs/MIXED_UBFC_AFRICAN_MOV_MP4_3ROI_FULL.yaml}"
python -u main.py --config_file "$CONFIG"

echo "=== HR eval breakdowns ==="
PICKLE=$(find runs/exp_mixed_ubfc_african_mov_mp4_3roi -name '*saved_test_outputs*.pickle' 2>/dev/null | head -1)
if [[ -n "$PICKLE" ]]; then
  python -u scripts/eval_mixed_test_metrics.py --pickle "$PICKLE"
else
  echo "No test pickle found; run eval manually after training."
fi

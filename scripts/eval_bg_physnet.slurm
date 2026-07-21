#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --job-name=BG_physnet
#SBATCH --output=${REPO_ROOT}/logs/bg_validation/bg_eval_physnet_%j.log
set -eo pipefail
cd ${REPO_ROOT}
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate rppg
export PYTHONPATH="${REPO_ROOT}:$PYTHONPATH"; export CUDA_VISIBLE_DEVICES=0
echo "== PhysNet baseline =="; python -u scripts/validate_bg_physnet.py --ckpt "runs/exp_physnet_baseline/Mixed-UBFC-African_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendY5F_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse_RoiModestack_three_landmarks/PreTrainedModels/PhysNet_baseline_Epoch29.pth" --tag physnet_base --max_seconds 60
echo "== PhysNet MV =="; python -u scripts/validate_bg_physnet.py --ckpt "runs/exp_physnet_mv/Mixed-UBFC-African_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendY5F_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse_RoiModestack_three_landmarks/PreTrainedModels/PhysNet_mv_Epoch28.pth" --tag physnet_mv --max_seconds 60

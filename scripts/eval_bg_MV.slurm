#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --job-name=BG_MV_eval
#SBATCH --output=${REPO_ROOT}/logs/bg_validation/bg_eval_MV_%j.log
set -eo pipefail
cd ${REPO_ROOT}
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate rppg
export PYTHONPATH="${REPO_ROOT}:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0
CKPT="runs/exp_y5f_3roi_lm_MV_hybrid_fast/Mixed-UBFC-African_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendY5F_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse_RoiModestack_three_landmarks/PreTrainedModels/Mixed_y5f_3roi_lm_MV_hybrid_efficientphys_Epoch25.pth"
echo "===== [1/2] MV, NO TTA ====="; date
python -u scripts/validate_bg_multiview.py --ckpt "$CKPT" --tag mv --max_seconds 60
echo "===== [2/2] MV + TTA (10 steps, lr 1e-3) ====="; date
python -u scripts/validate_bg_multiview.py --ckpt "$CKPT" --tag mv_tta --tta --tta_steps 10 --tta_lr 1e-3 --max_seconds 60
echo "DONE"; date

#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --job-name=BG_MAN_val
#SBATCH --output=${REPO_ROOT}/logs/bg_validation/bg_val_MAN_%j.log

set -eo pipefail
cd ${REPO_ROOT}
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${REPO_ROOT}:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0

MAN_CKPT="${REPO_ROOT}/runs/exp_y5f_3roi_lm_MAN_hybrid/Mixed-UBFC-African_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendY5F_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse_RoiModestack_three_landmarks/PreTrainedModels/Mixed_y5f_3roi_lm_MAN_hybrid_efficientphys_Epoch26.pth"

echo "=== BG External Validation: MAN model (identical median-ROI mechanism as baseline) ==="
echo "Started: $(date)"
python -u scripts/validate_bg_landmark_3roi.py \
    --ckpt "$MAN_CKPT" \
    --tag "MAN_median" \
    --hr_method fft \
    --max_seconds 60 \
    --n_plots 4
echo "Completed: $(date)"

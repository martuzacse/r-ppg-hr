#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --job-name=BG_tscan_base
#SBATCH --output=${REPO_ROOT}/logs/bg_validation/bg_eval_tscan_base_%j.log
set -eo pipefail
cd ${REPO_ROOT}
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate rppg
export PYTHONPATH="${REPO_ROOT}:$PYTHONPATH"; export CUDA_VISIBLE_DEVICES=0
python -u scripts/validate_bg_landmark_3roi.py --ckpt "runs/exp_tscan_baseline/Mixed-UBFC-African_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendY5F_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse_RoiModestack_three_landmarks/PreTrainedModels/TSCAN_baseline_Epoch27.pth" --tag tscan_base --max_seconds 60 --n_plots 1

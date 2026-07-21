#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --job-name=indomain_quant
#SBATCH --output=${REPO_ROOT}/logs/bg_validation/indomain_quant_%j.log
set -eo pipefail
cd ${REPO_ROOT}
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate rppg
export PYTHONPATH="${REPO_ROOT}:$PYTHONPATH"; export CUDA_VISIBLE_DEVICES=0

D="Mixed-UBFC-African_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendY5F_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse_RoiModestack_three_landmarks/PreTrainedModels"
BITS="32,16,8,6,4,3,2"

echo "===== EfficientPhys ====="
python -u scripts/eval_indomain_quant.py --backbone efficientphys \
  --ckpt "runs/exp_y5f_3roi_lm_hybrid/$D/Mixed_y5f_3roi_lm_hybrid_efficientphys_Epoch28.pth" \
  --bits "$BITS" --tag efficientphys

echo "===== TS-CAN ====="
python -u scripts/eval_indomain_quant.py --backbone tscan \
  --ckpt "runs/exp_tscan_baseline/$D/TSCAN_baseline_Epoch27.pth" \
  --bits "$BITS" --tag tscan

echo "===== DeepPhys ====="
python -u scripts/eval_indomain_quant.py --backbone deepphys \
  --ckpt "runs/exp_deepphys_baseline/$D/DeepPhys_baseline_Epoch29.pth" \
  --bits "$BITS" --tag deepphys

echo "===== PhysNet ====="
python -u scripts/eval_indomain_quant.py --backbone physnet \
  --ckpt "runs/exp_physnet_baseline/$D/PhysNet_baseline_Epoch29.pth" \
  --bits "$BITS" --tag physnet

echo "===== ALL IN-DOMAIN QUANT DONE ====="

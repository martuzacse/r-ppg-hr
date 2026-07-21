#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --job-name=breakdown
#SBATCH --output=${REPO_ROOT}/logs/bg_validation/breakdown_%j.log
set -eo pipefail
cd ${REPO_ROOT}
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate rppg
export PYTHONPATH="${REPO_ROOT}:$PYTHONPATH"; export CUDA_VISIBLE_DEVICES=0

D="Mixed-UBFC-African_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendY5F_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse_RoiModestack_three_landmarks/PreTrainedModels"

echo "===== 1. In-domain skin tone (ITA -> Fitzpatrick) ====="
python -u scripts/estimate_indomain_skintone.py

echo "===== 2. fp32 per-video HR dump (all 4 backbones) ====="
python -u scripts/eval_indomain_quant.py --backbone efficientphys --bits 32 --no_aggregate \
  --ckpt "runs/exp_y5f_3roi_lm_hybrid/$D/Mixed_y5f_3roi_lm_hybrid_efficientphys_Epoch28.pth" --tag efficientphys
python -u scripts/eval_indomain_quant.py --backbone tscan --bits 32 --no_aggregate \
  --ckpt "runs/exp_tscan_baseline/$D/TSCAN_baseline_Epoch27.pth" --tag tscan
python -u scripts/eval_indomain_quant.py --backbone deepphys --bits 32 --no_aggregate \
  --ckpt "runs/exp_deepphys_baseline/$D/DeepPhys_baseline_Epoch29.pth" --tag deepphys
python -u scripts/eval_indomain_quant.py --backbone physnet --bits 32 --no_aggregate \
  --ckpt "runs/exp_physnet_baseline/$D/PhysNet_baseline_Epoch29.pth" --tag physnet

echo "===== 3. Tabulate by Fitzpatrick + video type ====="
python -u scripts/breakdown_results.py

echo "===== BREAKDOWN DONE ====="

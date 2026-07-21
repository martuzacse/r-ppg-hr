#!/bin/bash
# Hybrid Loss V2: MSE + NegPearson + FrequencyDomain loss experiment.
# Uses existing preprocessed mixed data (DataFileLists_videos/).
set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/hybrid_loss_v2 runs/exp_hybrid_loss_v2

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# Verify data file lists exist
for split in train valid test; do
  CSV="preprocessed/Mixed_UBFC_African/DataFileLists_videos/mixed_${split}.csv"
  if [ ! -f "$CSV" ]; then
    echo "ERROR: Missing $CSV — run build_mixed_ubfc_african_videos_filelists.py first."
    exit 1
  fi
  N=$(($(wc -l < "$CSV") - 1))
  echo "  ${split}: ${N} clips"
done

# Verify pretrained checkpoint exists
CKPT="runs/exp_african_mov_full/African-MOV_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse/PreTrainedModels/African_MOV_full_efficientphys_Epoch22.pth"
if [ ! -f "$CKPT" ]; then
  echo "ERROR: Missing pretrained checkpoint: $CKPT"
  exit 1
fi
echo "  warm-start: African epoch 22 ✓"

echo ""
echo "=== Submitting Hybrid Loss V2 training (4 GPUs) ==="
CONFIG="configs/MIXED_UBFC_AFRICAN_HYBRID_LOSS_V2.yaml"
J=$(sbatch --parsable --export=ALL,CONFIG_FILE="$CONFIG" scripts/run_hybrid_loss_v2_train.slurm)
echo "Submitted training job: $J"
echo "Log: logs/hybrid_loss_v2/hybrid_v2_train_4gpu_${J}.log"
echo ""
echo "Monitor:"
echo "  squeue -u \$USER"
echo "  tail -f logs/hybrid_loss_v2/hybrid_v2_train_4gpu_${J}.log"
echo ""
echo "After training, evaluate:"
echo "  python scripts/eval_mixed_test_metrics.py \\"
echo "    --pickle runs/exp_hybrid_loss_v2/.../saved_test_outputs/Mixed_hybrid_loss_v2_efficientphys_outputs.pickle \\"
echo "    --manifest preprocessed/African_MOV/manifest_all_videos.csv"

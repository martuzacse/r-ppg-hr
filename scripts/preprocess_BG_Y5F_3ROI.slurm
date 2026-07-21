#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --job-name=preprocess_BG
#SBATCH --output=${REPO_ROOT}/logs/preprocess_bg_y5f_3roi_%j.log

cd ${REPO_ROOT}
source ~/miniconda3/etc/profile.d/conda.sh
conda activate rppg
export PYTHONPATH=${REPO_ROOT}:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=0

echo "=== Preprocessing BG data with Y5F 3-ROI landmarks ===" 
python -u main.py --config_file configs/preprocess_BG_Y5F_3ROI.yaml

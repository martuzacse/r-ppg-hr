#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --job-name=BG_base_eval
#SBATCH --output=${REPO_ROOT}/logs/bg_eval_base_%j.log

cd ${REPO_ROOT}
source ~/miniconda3/etc/profile.d/conda.sh
conda activate rppg
export PYTHONPATH=${REPO_ROOT}:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=0,1

echo "=== BG External Validation (Baseline) ===" 
python -u main.py --config_file configs/Baseline_BG_eval.yaml

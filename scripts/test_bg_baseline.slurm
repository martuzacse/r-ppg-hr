#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --job-name=BG_test_base
#SBATCH --output=${REPO_ROOT}/logs/bg_test_baseline_%j.log

cd ${REPO_ROOT}
source ~/miniconda3/etc/profile.d/conda.sh
conda activate rppg
export PYTHONPATH=${REPO_ROOT}:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=0,1

python -u main.py --config_file configs/BG_test_baseline.yaml

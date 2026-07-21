#!/bin/bash
#SBATCH --job-name=african_box_sync
#SBATCH --output=${REPO_ROOT}/logs/african/box_sync_%j.out
#SBATCH --error=${REPO_ROOT}/logs/african/box_sync_%j.err
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G

set -euo pipefail
REPO=${REPO_ROOT}
cd "$REPO"
mkdir -p logs/african

export RCLONE_CONFIG="${RCLONE_CONFIG:-$HOME/.config/rclone/rclone.conf}"
export BOX_REMOTE="${BOX_REMOTE:-box:African_Dataset}"

bash scripts/sync_african_missing_from_box.sh

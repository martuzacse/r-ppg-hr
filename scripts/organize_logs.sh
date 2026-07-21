#!/bin/bash
# Move flat logs/*.log into experiment subfolders (safe: mv only, no deletes).
set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
LOG_ROOT="${PROJECT_ROOT}/logs"
cd "$LOG_ROOT"

move_glob() {
  local dest="$1"
  shift
  mkdir -p "$dest"
  local moved=0
  for pattern in "$@"; do
    for f in $pattern; do
      [[ -e "$f" ]] || continue
      mv -n "$f" "$dest/"
      moved=$((moved + 1))
    done
  done
  echo "  -> $dest ($moved files)"
}

echo "Organizing logs under ${LOG_ROOT}"

move_glob "african_mov/pilot_50/preprocess_slurm_913028" "african_pre_913028_*.log"
move_glob "african_mov/pilot_50/preprocess_slurm_913029" "african_pre_913029_*.log"
move_glob "african_mov/pilot_50/preprocess_slurm_913030" "african_pre_913030_*.log"
move_glob "african_mov/pilot_50" "african_merge_913031.log" "african_train_4gpu_913032.log"

move_glob "african_mov/full_70_15_15/preprocess_slurm_913565" "african_pre_913565_*.log"
move_glob "african_mov/full_70_15_15/preprocess_slurm_913566" "african_pre_913566_*.log"
move_glob "african_mov/full_70_15_15/preprocess_slurm_913567" "african_pre_913567_*.log"
move_glob "african_mov/full_70_15_15" "african_merge_913568.log" "african_train_4gpu_913569.log"

move_glob "ubfc" "efficientphys_ubfc_*.log"
move_glob "cross_dataset" "ubfc_african_cross_*.log" "ubfc_african_cross_test.log"

move_glob "mixed/imbalanced" "mixed_train_4gpu_*.log"
move_glob "mixed/balanced" "mixed_balanced_train_4gpu_*.log"

move_glob "african_mov/full_70_15_15/preprocess" "african_pre_*.log"
move_glob "archive/misc" "efficientphys_african_pilot_*.log" "african_pre_912*.log"
# Catch any remaining .log in logs root
remaining=$(find . -maxdepth 1 -name '*.log' | wc -l)
if [[ "$remaining" -gt 0 ]]; then
  move_glob "archive/misc" *.log
fi

echo "Done. Remaining top-level logs: $(find . -maxdepth 1 -name '*.log' | wc -l)"
find . -type d | head -40

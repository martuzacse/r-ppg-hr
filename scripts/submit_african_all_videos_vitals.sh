#!/bin/bash
# African MOV+mp4 vitals (SpO2, BP sys/dia): 70/15/15 split, SLURM preprocess + 4-GPU train + JSON eval.
set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"

VITAL="${1:-all}"
if [[ "$VITAL" != "spo2" && "$VITAL" != "bp_sys" && "$VITAL" != "bp_dia" && "$VITAL" != "all" ]]; then
  echo "Usage: $0 [spo2|bp_sys|bp_dia|all]"
  exit 1
fi

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

python -u scripts/build_african_mov_manifest.py
python -u scripts/write_african_all_videos_vitals_configs.py

log_subdir() {
  case "$1" in
    SPO2) echo "spo2" ;;
    BP_SYS) echo "bp_sys" ;;
    BP_DIA) echo "bp_dia" ;;
  esac
}

vital_arg() {
  case "$1" in
    SPO2) echo "spo2" ;;
    BP_SYS) echo "systolic" ;;
    BP_DIA) echo "diastolic" ;;
  esac
}

pool_arg() {
  case "$1" in
    SPO2) echo "median" ;;
    BP_SYS|BP_DIA) echo "mean" ;;
  esac
}

bp_manifest() {
  case "$1" in
    SPO2) echo "manifest_all_videos.csv" ;;
    BP_SYS|BP_DIA) echo "manifest_all_videos_bp.csv" ;;
  esac
}

submit_one() {
  local name="$1"
  local log_dir="${PROJECT_ROOT}/logs/african_vitals_all_videos/$(log_subdir "$name")"
  local config_pre="${PROJECT_ROOT}/configs/African_AllVideos_${name}_EFFICIENTPHYS_FULL.yaml"
  local config_train="${PROJECT_ROOT}/configs/African_AllVideos_${name}_EFFICIENTPHYS_FULL_PARALLEL.yaml"
  local cached
  case "$name" in
    SPO2) cached="${PROJECT_ROOT}/preprocessed/African_AllVideos_SpO2" ;;
    BP_SYS) cached="${PROJECT_ROOT}/preprocessed/African_AllVideos_BP_sys" ;;
    BP_DIA) cached="${PROJECT_ROOT}/preprocessed/African_AllVideos_BP_dia" ;;
  esac

  mkdir -p "$log_dir" "$cached" "${PROJECT_ROOT}/runs"

  eval "$(python scripts/count_african_mov_split.py --config_file "$config_pre" --split all 2>/dev/null \
    | grep -E '^(train|valid|test)_(clips|participants)=' | sed 's/^/export /')"
  echo "[$name] Split: train=${train_clips} valid=${valid_clips} test=${test_clips}"

  rm -rf "${cached}/DataFileLists/fragments"

  TRAIN_MAX=$((train_clips - 1))
  VALID_MAX=$((valid_clips - 1))
  TEST_MAX=$((test_clips - 1))

  export CONFIG_FILE="$config_pre"
  J_TRAIN=$(sbatch --parsable --export=ALL,SPLIT=train,CONFIG_FILE \
    --output="${log_dir}/pre_%A_%a.log" \
    --array=0-${TRAIN_MAX} scripts/run_african_preprocess_array.slurm)
  J_VALID=$(sbatch --parsable --export=ALL,SPLIT=valid,CONFIG_FILE \
    --output="${log_dir}/pre_%A_%a.log" \
    --array=0-${VALID_MAX} scripts/run_african_preprocess_array.slurm)
  J_TEST=$(sbatch --parsable --export=ALL,SPLIT=test,CONFIG_FILE \
    --output="${log_dir}/pre_%A_%a.log" \
    --array=0-${TEST_MAX} scripts/run_african_preprocess_array.slurm)

  echo "[$name] Preprocess: train=$J_TRAIN valid=$J_VALID test=$J_TEST"

  J_MERGE=$(sbatch --parsable --export=ALL,CONFIG_FILE="$config_train" \
    --output="${log_dir}/merge_%j.log" \
    --dependency=afterok:${J_TRAIN}:${J_VALID}:${J_TEST} \
    scripts/run_african_merge_filelists.slurm)

  J_TRAIN_GPU=$(sbatch --parsable --export=ALL,CONFIG_FILE="$config_train" \
    --output="${log_dir}/train_4gpu_%j.log" \
    --dependency=afterok:${J_MERGE} \
    scripts/run_african_train_multigpu.slurm)

  J_EVAL=$(sbatch --parsable --export=ALL,VITAL_NAME="$name",CONFIG_FILE="$config_train" \
    --output="${log_dir}/eval_%j.log" \
    --dependency=afterok:${J_TRAIN_GPU} \
    scripts/run_african_all_videos_vitals_eval.slurm)

  echo "[$name] Merge=$J_MERGE Train=$J_TRAIN_GPU Eval=$J_EVAL"
}

case "$VITAL" in
  spo2) submit_one SPO2 ;;
  bp_sys) submit_one BP_SYS ;;
  bp_dia) submit_one BP_DIA ;;
  all)
    submit_one SPO2
    submit_one BP_SYS
    submit_one BP_DIA
    ;;
esac

echo "Done. Logs: logs/african_vitals_all_videos/"

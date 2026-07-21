#!/bin/bash
# Re-run only_test + JSON eval for vitals after train crashed on Bland-Altman plot.
set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"

VITAL="${1:-all}"
RUN_DIR="${PROJECT_ROOT}/runs"
LOG_BASE="${PROJECT_ROOT}/logs/african_vitals_all_videos"

SPO2_MODEL="${RUN_DIR}/exp_african_all_videos_spo2/African-MOV_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_DataAugNone_LabelTypeRaw_Crop_faceTrue_BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse/PreTrainedModels/African_all_videos_spo2_efficientphys_Epoch8.pth"
BP_SYS_MODEL="${RUN_DIR}/exp_african_all_videos_bp_sys/African-MOV_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_DataAugNone_LabelTypeRaw_Crop_faceTrue_BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse/PreTrainedModels/African_all_videos_bp_sys_efficientphys_Epoch21.pth"
BP_DIA_MODEL="${RUN_DIR}/exp_african_all_videos_bp_dia/African-MOV_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_DataAugNone_LabelTypeRaw_Crop_faceTrue_BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse/PreTrainedModels/African_all_videos_bp_dia_efficientphys_Epoch1.pth"

submit_one() {
  local name="$1"
  local model="$2"
  local log_dir="${LOG_BASE}/$(echo "$name" | tr '[:upper:]' '[:lower:]' | sed 's/_//')"
  case "$name" in
    SPO2) log_dir="${LOG_BASE}/spo2" ;;
    BP_SYS) log_dir="${LOG_BASE}/bp_sys" ;;
    BP_DIA) log_dir="${LOG_BASE}/bp_dia" ;;
  esac
  local config="${PROJECT_ROOT}/configs/African_AllVideos_${name}_EFFICIENTPHYS_FULL_PARALLEL.yaml"
  mkdir -p "$log_dir"

  J_TEST=$(sbatch --parsable \
    --export=ALL,VITAL_NAME="$name",MODEL_PATH="$model" \
    --output="${log_dir}/retest_%j.log" \
    scripts/run_african_all_videos_vitals_test.slurm)

  J_EVAL=$(sbatch --parsable \
    --export=ALL,VITAL_NAME="$name",CONFIG_FILE="$config" \
    --output="${log_dir}/eval_%j.log" \
    --dependency=afterok:${J_TEST} \
    scripts/run_african_all_videos_vitals_eval.slurm)

  echo "[$name] retest=$J_TEST eval=$J_EVAL"
}

case "$VITAL" in
  spo2) submit_one SPO2 "$SPO2_MODEL" ;;
  bp_sys) submit_one BP_SYS "$BP_SYS_MODEL" ;;
  bp_dia) submit_one BP_DIA "$BP_DIA_MODEL" ;;
  all)
    submit_one SPO2 "$SPO2_MODEL"
    submit_one BP_SYS "$BP_SYS_MODEL"
    submit_one BP_DIA "$BP_DIA_MODEL"
    ;;
  *) echo "Usage: $0 [spo2|bp_sys|bp_dia|all]"; exit 1 ;;
esac

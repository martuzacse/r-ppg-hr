#!/usr/bin/env python3
"""Generate 6 YAML configs for African MOV+mp4 vitals with 3-ROI 9-channel input."""

import os

PROJECT = os.path.expandvars("${REPO_ROOT}")
DATA_ROOT = os.path.expandvars("${DATA_ROOT}/African_Dataset")
MANIFEST_ALL = f"{PROJECT}/preprocessed/African_MOV/manifest_all_videos.csv"
MANIFEST_BP = f"{PROJECT}/preprocessed/African_MOV/manifest_all_videos_bp.csv"

VITALS = [
    {
        "name": "SPO2",
        "title": "SpO2",
        "model": "African_all_videos_spo2_3roi_efficientphys",
        "manifest": MANIFEST_ALL,
        "cached": f"{PROJECT}/preprocessed/African_AllVideos_SpO2_3roi",
        "log": f"{PROJECT}/runs/exp_african_all_videos_spo2_3roi",
        "vital_label": "spo2",
    },
    {
        "name": "BP_SYS",
        "title": "BP systolic",
        "model": "African_all_videos_bp_sys_3roi_efficientphys",
        "manifest": MANIFEST_BP,
        "cached": f"{PROJECT}/preprocessed/African_AllVideos_BP_sys_3roi",
        "log": f"{PROJECT}/runs/exp_african_all_videos_bp_sys_3roi",
        "vital_label": "bp_systolic",
    },
    {
        "name": "BP_DIA",
        "title": "BP diastolic",
        "model": "African_all_videos_bp_dia_3roi_efficientphys",
        "manifest": MANIFEST_BP,
        "cached": f"{PROJECT}/preprocessed/African_AllVideos_BP_dia_3roi",
        "log": f"{PROJECT}/runs/exp_african_all_videos_bp_dia_3roi",
        "vital_label": "bp_diastolic",
    },
]

PREPROCESS_BLOCK = """      TARGET_VIDEO_FPS: 30
      DATA_TYPE: ['Standardized']
      DATA_AUG: ['None']
      LABEL_TYPE: Raw
      VITAL_LABEL: {vital_label}
      BP_AGGREGATION: mean_before_after
      DO_CHUNK: True
      CHUNK_LENGTH: 180
      USE_PSUEDO_PPG_LABEL: False
      CROP_FACE:
        DO_CROP_FACE: True
        BACKEND: 'HC'
        USE_LARGE_FACE_BOX: True
        LARGE_BOX_COEF: 1.5
        ROI_MODE: stack_three
        DETECTION:
          DO_DYNAMIC_DETECTION: False
          DYNAMIC_DETECTION_FREQUENCY: 30
          USE_MEDIAN_FACE_BOX: False
      RESIZE:
        H: 72
        W: 72"""


def data_block(do_preprocess, begin, end, manifest, cached, vital_label):
    return f"""    FS: 30
    DATASET: African-MOV
    DO_PREPROCESS: {str(do_preprocess)}
    DATA_FORMAT: NDCHW
    DATA_PATH: "{DATA_ROOT}"
    MANIFEST_PATH: "{manifest}"
    CACHED_PATH: "{cached}"
    EXP_DATA_NAME: ""
    BEGIN: {begin}
    END: {end}
    PREPROCESS:
{PREPROCESS_BLOCK.format(vital_label=vital_label)}"""


def write_config(vital, parallel):
    suffix = "3ROI_PARALLEL" if parallel else "3ROI"
    out = os.path.join(PROJECT, "configs", f"African_AllVideos_{vital['name']}_EFFICIENTPHYS_{suffix}.yaml")
    ngpu = 4 if parallel else 1
    do_pre = "False" if parallel else "True"
    title = vital["title"]
    model = vital["model"]
    manifest = vital["manifest"]
    cached = vital["cached"]
    log = vital["log"]
    vl = vital["vital_label"]
    test_metrics = "['MAE', 'RMSE', 'MAPE', 'Pearson', 'SNR']" if parallel else "['MAE', 'RMSE', 'MAPE', 'Pearson', 'SNR', 'BA']"

    content = f"""# African MOV+mp4 {title} — 3-ROI 9ch, participant 70/15/15.
BASE: ['']
TOOLBOX_MODE: "train_and_test"
TRAIN:
  BATCH_SIZE: 4
  EPOCHS: 30
  LR: 9e-3
  MODEL_FILE_NAME: {model}
  PLOT_LOSSES_AND_LR: True
  DATA:
{data_block(do_pre, 0.0, 0.7, manifest, cached, vl)}
VALID:
  DATA:
{data_block(do_pre, 0.7, 0.85, manifest, cached, vl)}
TEST:
  METRICS: {test_metrics}
  USE_LAST_EPOCH: False
  DATA:
{data_block(do_pre, 0.85, 1.0, manifest, cached, vl)}
DEVICE: cuda:0
NUM_OF_GPU_TRAIN: {ngpu}
LOG:
  PATH: {log}
MODEL:
  DROP_RATE: 0.2
  NAME: EfficientPhys
  EFFICIENTPHYS:
    FRAME_DEPTH: 10
    IN_CHANNELS: 9
INFERENCE:
  BATCH_SIZE: 4
  EVALUATION_METHOD: "FFT"
  EVALUATION_WINDOW:
    USE_SMALLER_WINDOW: False
    WINDOW_SIZE: 10
  MODEL_PATH: ""
"""
    with open(out, "w") as f:
        f.write(content)
    print(f"Wrote {out}")


def main():
    for v in VITALS:
        write_config(v, parallel=False)
        write_config(v, parallel=True)


if __name__ == "__main__":
    main()

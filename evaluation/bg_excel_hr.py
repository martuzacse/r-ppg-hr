"""Excel HR (bpm) metrics for BG iPhone fine-tune validation and testing."""

import csv

import numpy as np

from evaluation.metrics import _reform_data_from_dict
from evaluation.post_process import calculate_metric_per_video


def load_hr_manifest(manifest_path):
    """Map clip index -> Excel HR (bpm) for that subject+session."""
    hr_map = {}
    with open(manifest_path, newline="") as f:
        for row in csv.DictReader(f):
            hr_map[row["index"]] = float(row["hr_bpm"])
    return hr_map


def predict_hr_bpm(waveform, fs=30, diff_flag=True):
    """FFT HR (bpm) from a 1D BVP waveform."""
    pred = np.asarray(waveform, dtype=np.float64).reshape(-1)
    _, pred_hr, _, _ = calculate_metric_per_video(
        pred, pred, diff_flag=diff_flag, fs=fs, hr_method="FFT"
    )
    return float(pred_hr)


def excel_hr_mae_from_predictions(predictions, hr_map, fs=30, diff_flag=True):
    """
    predictions: {clip_index: {chunk_sort_index: 1D array/tensor}}
    hr_map: clip_index -> Excel HR (bpm)
    """
    gt_list, pred_list = [], []
    for clip_id in sorted(predictions.keys()):
        if clip_id not in hr_map:
            continue
        waveform = _reform_data_from_dict(predictions[clip_id])
        pred_hr = predict_hr_bpm(waveform, fs=fs, diff_flag=diff_flag)
        gt_list.append(hr_map[clip_id])
        pred_list.append(pred_hr)

    if not gt_list:
        return float("inf")

    gt = np.asarray(gt_list, dtype=np.float64)
    pred = np.asarray(pred_list, dtype=np.float64)
    return float(np.mean(np.abs(pred - gt)))

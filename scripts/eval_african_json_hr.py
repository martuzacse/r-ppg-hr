#!/usr/bin/env python3
"""Evaluate test predictions against HR from JSON recordings.CMS (wearable)."""

import argparse
import json
import os
import pickle
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dataset.data_loader.AfricanMOVLoader import AfricanMOVLoader
from evaluation.metrics import _reform_data_from_dict
from evaluation.post_process import (
    _calculate_SNR,
    _detrend,
    calculate_metric_per_video,
)
from scipy.signal import butter, filtfilt


def read_participant_meta(json_path):
    with open(json_path) as f:
        meta = json.load(f)
    return meta.get("participant", {})


def read_fitzpatrick(json_path):
    """Fitzpatrick scale from JSON participant metadata (1–6)."""
    fitz = read_participant_meta(json_path).get("fitzpatrick", "")
    return str(fitz).strip() if fitz not in (None, "") else "unknown"


def read_cms_hr(json_path, method="median"):
    """HR (bpm) from recordings.CMS rows: [time_ms, ppg, hr, spo2]."""
    with open(json_path) as f:
        meta = json.load(f)
    cms = meta["scenarios"][0]["recordings"]["CMS"]
    rows = cms[1:] if cms and cms[0][0] == "time" else cms
    hr = np.array([float(r[2]) for r in rows], dtype=np.float64)
    if method == "median":
        return float(np.median(hr))
    if method == "mean":
        return float(np.mean(hr))
    vals, counts = np.unique(hr, return_counts=True)
    return float(vals[np.argmax(counts)])


def preprocess_bvp_for_hr(predictions, diff_flag, fs):
    """Match calculate_metric_per_video preprocessing before FFT/SNR."""
    if diff_flag:
        predictions = _detrend(np.cumsum(predictions), 100)
    else:
        predictions = _detrend(predictions, 100)
    b, a = butter(1, [0.6 / fs * 2, 3.3 / fs * 2], btype="bandpass")
    return filtfilt(b, a, np.double(predictions))


def snr_vs_cms_hr(predictions, cms_hr_bpm, diff_flag, fs):
    """SNR using JSON CMS HR (bpm) as harmonic reference (rPPG-Toolbox definition)."""
    signal = preprocess_bvp_for_hr(predictions, diff_flag, fs)
    return float(_calculate_SNR(signal, cms_hr_bpm, fs=fs))


def hr_metrics(gt, pred):
    gt = np.asarray(gt, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - gt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = float(np.mean(np.abs(err / gt)) * 100)
    pearson = float(np.corrcoef(gt, pred)[0, 1]) if len(gt) > 1 else float("nan")
    ss_res = float(np.sum((gt - pred) ** 2))
    ss_tot = float(np.sum((gt - np.mean(gt)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "Pearson": pearson, "R2": r2}


def std_error(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    return float(np.std(values, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")


def print_metrics_block(title, gt, pred, snr_list):
    gt = np.asarray(gt, dtype=float)
    pred = np.asarray(pred, dtype=float)
    metrics = hr_metrics(gt, pred)
    metrics["SNR"] = float(np.mean(snr_list))
    n = len(gt)
    abs_err = np.abs(pred - gt)
    signed_err = pred - gt
    rel_err_pct = np.abs(signed_err / gt) * 100
    print(title)
    print(f"  N subjects: {n}")
    if n == 0:
        print()
        return
    print(f"  MAE:      {metrics['MAE']:.4f} +/- {std_error(abs_err):.4f} (bpm)")
    print(f"  RMSE:     {metrics['RMSE']:.4f} +/- {std_error(signed_err):.4f} (bpm)")
    print(f"  MAPE:     {metrics['MAPE']:.4f} +/- {std_error(rel_err_pct):.4f} (%)")
    if n > 1:
        print(f"  Pearson:  {metrics['Pearson']:.6f}")
    else:
        print(f"  Pearson:  n/a (need n>=2)")
    print(f"  SNR:      {metrics['SNR']:.4f} +/- {std_error(snr_list):.4f} (dB)")
    if n > 1:
        print(f"  R2:       {metrics['R2']:.6f}")
    else:
        print(f"  R2:       n/a (need n>=2)")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pickle", required=True, help="saved_test_outputs .pickle")
    parser.add_argument(
        "--manifest",
        default=os.path.join(PROJECT_ROOT, "preprocessed/African_MOV/manifest_all.csv"),
    )
    parser.add_argument("--test_begin", type=float, default=0.85)
    parser.add_argument("--test_end", type=float, default=1.0)
    parser.add_argument(
        "--cms_agg",
        choices=["median", "mean", "mode"],
        default="median",
        help="Aggregate CMS HR time series to one value per session",
    )
    args = parser.parse_args()

    entries = AfricanMOVLoader._entries_from_manifest(args.manifest)
    loader = AfricanMOVLoader.__new__(AfricanMOVLoader)
    test_entries = loader.split_raw_data(entries, args.test_begin, args.test_end)
    index_to_json = {e["index"]: e["json_path"] for e in test_entries}

    with open(args.pickle, "rb") as f:
        data = pickle.load(f)

    predictions = data["predictions"]
    labels = data["labels"]
    fs = int(data.get("fs", 30))
    diff_flag = data.get("label_type", "") == "DiffNormalized"

    cms_hr, pred_hr, bio_fft_hr, snr_list, subjects, fitz_list = [], [], [], [], [], []
    for subj in sorted(predictions.keys(), key=str):
        if subj not in index_to_json:
            print(f"Warning: {subj} not in test manifest split, skipping")
            continue
        json_path = index_to_json[subj]
        pred = _reform_data_from_dict(predictions[subj])
        label = _reform_data_from_dict(labels[subj])
        bio_hr, pr_hr, _, _ = calculate_metric_per_video(
            pred, label, diff_flag=diff_flag, fs=fs, hr_method="FFT"
        )
        cms = read_cms_hr(json_path, args.cms_agg)
        subjects.append(subj)
        cms_hr.append(cms)
        pred_hr.append(pr_hr)
        bio_fft_hr.append(bio_hr)
        snr_list.append(snr_vs_cms_hr(pred, cms, diff_flag, fs))
        fitz_list.append(read_fitzpatrick(json_path))

    n = len(subjects)
    print(f"Test subjects: {n}")
    print(f"Ground truth: JSON recordings.CMS HR ({args.cms_agg})")
    print(f"Prediction:   FFT HR from model BVP")
    print(f"Split:        manifest test_begin={args.test_begin} test_end={args.test_end}")
    print()
    print_metrics_block("=== Overall ===", cms_hr, pred_hr, snr_list)

    by_fitz = {}
    for fitz in fitz_list:
        by_fitz.setdefault(fitz, {"gt": [], "pred": [], "snr": [], "rows": []})
    for s, fitz, c, b, p, snr in zip(subjects, fitz_list, cms_hr, bio_fft_hr, pred_hr, snr_list):
        by_fitz[fitz]["gt"].append(c)
        by_fitz[fitz]["pred"].append(p)
        by_fitz[fitz]["snr"].append(snr)
        by_fitz[fitz]["rows"].append((s, c, b, p, snr))

    print("=== By Fitzpatrick scale ===")
    for fitz in sorted(by_fitz.keys(), key=lambda x: (x == "unknown", x)):
        g = by_fitz[fitz]
        print_metrics_block(f"Fitzpatrick {fitz}", g["gt"], g["pred"], g["snr"])

    print(f"{'Fitz':>4} {'Subject':<48} {'CMS':>6} {'Pred':>7} {'Err':>7} {'SNR':>7}")
    for s, fitz, c, p, snr in zip(subjects, fitz_list, cms_hr, pred_hr, snr_list):
        print(f"{fitz:>4} {s[-48:]:<48} {c:6.1f} {p:7.2f} {p-c:+7.2f} {snr:7.2f}")


if __name__ == "__main__":
    main()

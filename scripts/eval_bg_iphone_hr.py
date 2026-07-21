#!/usr/bin/env python3
"""Evaluate BG iPhone test pickle against Excel HR (bpm) ground truth."""

import argparse
import csv
import os
import pickle
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from evaluation.metrics import _reform_data_from_dict
from evaluation.post_process import _calculate_SNR, _detrend, calculate_metric_per_video
from scipy.signal import butter, filtfilt


def preprocess_bvp_for_hr(predictions, diff_flag, fs):
    if diff_flag:
        predictions = _detrend(np.cumsum(predictions), 100)
    else:
        predictions = _detrend(predictions, 100)
    b, a = butter(1, [0.6 / fs * 2, 3.3 / fs * 2], btype="bandpass")
    return filtfilt(b, a, np.double(predictions))


def snr_vs_hr_ref(predictions, hr_bpm, diff_flag, fs):
    signal = preprocess_bvp_for_hr(predictions, diff_flag, fs)
    return float(_calculate_SNR(signal, hr_bpm, fs=fs))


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


def print_block(title, gt, pred, snr_list):
    gt = np.asarray(gt, dtype=float)
    pred = np.asarray(pred, dtype=float)
    m = hr_metrics(gt, pred)
    m["SNR"] = float(np.mean(snr_list))
    n = len(gt)
    print(title)
    print(f"  N:       {n}")
    if n == 0:
        print()
        return m
    print(f"  MAE:     {m['MAE']:.4f} +/- {std_error(np.abs(pred - gt)):.4f} (bpm)")
    print(f"  RMSE:    {m['RMSE']:.4f} +/- {std_error(pred - gt):.4f} (bpm)")
    print(f"  MAPE:    {m['MAPE']:.4f} +/- {std_error(np.abs((pred - gt) / gt) * 100):.4f} (%)")
    if n > 1:
        print(f"  Pearson: {m['Pearson']:.6f}")
        print(f"  SNR:     {m['SNR']:.4f} +/- {std_error(snr_list):.4f} (dB)")
        print(f"  R2:      {m['R2']:.6f}")
    print()
    return m


def load_manifest(manifest_path):
    rows = {}
    with open(manifest_path, newline="") as f:
        for row in csv.DictReader(f):
            rows[row["index"]] = row
    return rows


def aggregate_session_preds(index_to_row, clip_gt, clip_pred):
    """Mean predicted HR per participant+session (high/low videos share Excel HR)."""
    buckets = {}
    for idx, gt in clip_gt.items():
        row = index_to_row[idx]
        key = (row["participant"], row["session"])
        buckets.setdefault(key, {"gt": float(gt), "pred": []})
        buckets[key]["pred"].append(clip_pred[idx])
    gt_list, pred_list = [], []
    for key in sorted(buckets.keys()):
        gt_list.append(buckets[key]["gt"])
        pred_list.append(float(np.mean(buckets[key]["pred"])))
    return gt_list, pred_list


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pickle", required=True)
    parser.add_argument(
        "--manifest",
        default=os.path.join(PROJECT_ROOT, "preprocessed/BG_iPhone/manifest_all.csv"),
    )
    args = parser.parse_args()

    index_to_row = load_manifest(args.manifest)
    with open(args.pickle, "rb") as f:
        data = pickle.load(f)

    predictions = data["predictions"]
    fs = int(data.get("fs", 30))
    diff_flag = data.get("label_type", "") == "DiffNormalized"

    clip_gt, clip_pred, snr_list = {}, {}, []
    by_session = {"Fasting": {"gt": [], "pred": [], "snr": []}, "GI": {"gt": [], "pred": [], "snr": []}}
    by_light = {"high": {"gt": [], "pred": [], "snr": []}, "low": {"gt": [], "pred": [], "snr": []}}

    for subj in sorted(predictions.keys(), key=str):
        if subj not in index_to_row:
            print(f"Warning: {subj} not in manifest, skipping")
            continue
        row = index_to_row[subj]
        gt_hr = float(row["hr_bpm"])
        pred = _reform_data_from_dict(predictions[subj])
        _, pred_hr, _, _ = calculate_metric_per_video(
            pred, pred, diff_flag=diff_flag, fs=fs, hr_method="FFT"
        )
        clip_gt[subj] = gt_hr
        clip_pred[subj] = pred_hr
        snr = snr_vs_hr_ref(pred, gt_hr, diff_flag, fs)
        snr_list.append(snr)

        sess = row["session"]
        if sess in by_session:
            by_session[sess]["gt"].append(gt_hr)
            by_session[sess]["pred"].append(pred_hr)
            by_session[sess]["snr"].append(snr)
        light = row.get("lighting", "unknown")
        if light in by_light:
            by_light[light]["gt"].append(gt_hr)
            by_light[light]["pred"].append(pred_hr)
            by_light[light]["snr"].append(snr)

    print("BG iPhone — HR evaluation (Excel ground truth)")
    print(f"Pickle:   {args.pickle}")
    print(f"Manifest: {args.manifest}")
    print(f"Clips:    {len(clip_gt)}")
    print("Ground truth: Excel HR (bpm) per subject+session (pulse oximeter)")
    print()

    print_block(
        "=== Per video (each MOV vs session HR) ===",
        list(clip_gt.values()),
        list(clip_pred.values()),
        snr_list,
    )

    sess_gt, sess_pred = aggregate_session_preds(index_to_row, clip_gt, clip_pred)
    sess_snr = [
        snr_vs_hr_ref(
            _reform_data_from_dict(predictions[idx]),
            clip_gt[idx],
            diff_flag,
            fs,
        )
        for idx in sorted(clip_gt.keys())
    ]
    print_block(
        "=== Per subject+session (mean of high/low preds) ===",
        sess_gt,
        sess_pred,
        sess_snr[: len(sess_gt)],
    )

    for label, bucket in [("Fasting", by_session["Fasting"]), ("Glucose Intake (GI folder)", by_session["GI"])]:
        print_block(f"=== Session: {label} ===", bucket["gt"], bucket["pred"], bucket["snr"])

    for label, bucket in [("high", by_light["high"]), ("low", by_light["low"])]:
        if bucket["gt"]:
            print_block(
                f"=== Lighting condition: {label} (Excel Video_clips / manifest) ===",
                bucket["gt"],
                bucket["pred"],
                bucket["snr"],
            )

    print(f"{'Subject':<12} {'Sess':<8} {'Light':<6} {'GT':>6} {'Pred':>7} {'Err':>7}")
    for idx in sorted(clip_gt.keys()):
        row = index_to_row[idx]
        gt, pr = clip_gt[idx], clip_pred[idx]
        print(
            f"{row['participant']:<12} {row['session']:<8} {row.get('lighting','?'):<6} "
            f"{gt:6.1f} {pr:7.2f} {pr - gt:+7.2f}"
        )


if __name__ == "__main__":
    main()

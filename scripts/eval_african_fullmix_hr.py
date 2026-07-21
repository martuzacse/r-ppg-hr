#!/usr/bin/env python3
"""Full-mix EfficientPhys HR eval on African test split only (CMS HR GT)."""

import argparse
import csv
import json
import os
import pickle
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dataset.data_loader.AfricanMOVLoader import AfricanMOVLoader
from evaluation.metrics import _reform_data_from_dict
from evaluation.post_process import _calculate_SNR, _detrend, calculate_metric_per_video
from scipy.signal import butter, filtfilt

MANIFEST_DEFAULT = os.path.join(
    PROJECT_ROOT, "preprocessed/African_MOV/manifest_all_videos.csv"
)


def read_cms_hr(json_path, method="median"):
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


def read_fitzpatrick(json_path):
    with open(json_path) as f:
        meta = json.load(f)
    fitz = meta.get("participant", {}).get("fitzpatrick", "")
    return str(fitz).strip() if fitz not in (None, "") else "unknown"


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


def print_block(title, gt, pred, snr_list, gt_label):
    gt = np.asarray(gt, dtype=float)
    pred = np.asarray(pred, dtype=float)
    m = hr_metrics(gt, pred)
    m["SNR"] = float(np.mean(snr_list)) if snr_list else float("nan")
    n = len(gt)
    print(title)
    print(f"  Ground truth: {gt_label}")
    print(f"  N clips:      {n}")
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
    else:
        print("  Pearson / R2: n/a (need n>=2)")
    print()
    return m


def load_manifest_meta(manifest_path):
    index_to_json = {}
    index_to_kind = {}
    with open(manifest_path, newline="") as f:
        for row in csv.DictReader(f):
            index_to_json[row["index"]] = row["json_path"]
            index_to_kind[row["index"]] = (row.get("video_kind") or "unknown").strip().lower()
    return index_to_json, index_to_kind


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pickle", required=True)
    parser.add_argument("--manifest", default=MANIFEST_DEFAULT)
    parser.add_argument("--test_begin", type=float, default=0.85)
    parser.add_argument("--test_end", type=float, default=1.0)
    parser.add_argument("--cms_agg", default="median", choices=["median", "mean", "mode"])
    args = parser.parse_args()

    entries = AfricanMOVLoader._entries_from_manifest(args.manifest)
    loader = AfricanMOVLoader.__new__(AfricanMOVLoader)
    test_entries = loader.split_raw_data(entries, args.test_begin, args.test_end)
    test_indices = {e["index"] for e in test_entries}
    index_to_json, index_to_kind = load_manifest_meta(args.manifest)

    with open(args.pickle, "rb") as f:
        data = pickle.load(f)

    predictions = data["predictions"]
    fs = int(data.get("fs", 30))
    diff_flag = data.get("label_type", "") == "DiffNormalized"
    gt_label = f"JSON CMS HR ({args.cms_agg})"

    all_b = {"gt": [], "pred": [], "snr": []}
    mov_b = {"gt": [], "pred": [], "snr": []}
    mp4_b = {"gt": [], "pred": [], "snr": []}
    by_fitz = {}

    for subj in sorted(predictions.keys(), key=str):
        if subj not in test_indices:
            continue
        if not subj.startswith("MU_"):
            continue
        json_path = index_to_json.get(subj)
        if not json_path:
            print(f"Warning: no json for {subj}")
            continue
        pred = _reform_data_from_dict(predictions[subj])
        _, pred_hr, _, _ = calculate_metric_per_video(
            pred, pred, diff_flag=diff_flag, fs=fs, hr_method="FFT"
        )
        cms = read_cms_hr(json_path, args.cms_agg)
        snr = snr_vs_hr_ref(pred, cms, diff_flag, fs)
        kind = index_to_kind.get(subj, "unknown")
        fitz = read_fitzpatrick(json_path)

        all_b["gt"].append(cms)
        all_b["pred"].append(pred_hr)
        all_b["snr"].append(snr)
        if kind == "mov":
            mov_b["gt"].append(cms)
            mov_b["pred"].append(pred_hr)
            mov_b["snr"].append(snr)
        elif kind == "mp4":
            mp4_b["gt"].append(cms)
            mp4_b["pred"].append(pred_hr)
            mp4_b["snr"].append(snr)
        by_fitz.setdefault(fitz, {"gt": [], "pred": [], "snr": []})
        by_fitz[fitz]["gt"].append(cms)
        by_fitz[fitz]["pred"].append(pred_hr)
        by_fitz[fitz]["snr"].append(snr)

    print("Full-mix model — African test split only (participant 70/15/15)")
    print(f"Pickle:   {args.pickle}")
    print(f"Manifest: {args.manifest}")
    print(f"Split:    test_begin={args.test_begin} test_end={args.test_end}")
    print(f"Clips in pickle (all): {len(predictions)}")
    print()

    print_block(
        "=== African test — all clips (MOV + mp4) ===",
        all_b["gt"],
        all_b["pred"],
        all_b["snr"],
        gt_label,
    )
    if mov_b["gt"]:
        print_block(
            "=== African test — MOV (video_kind=mov) ===",
            mov_b["gt"],
            mov_b["pred"],
            mov_b["snr"],
            gt_label,
        )
    if mp4_b["gt"]:
        print_block(
            "=== African test — mp4 (video_kind=mp4) ===",
            mp4_b["gt"],
            mp4_b["pred"],
            mp4_b["snr"],
            gt_label,
        )
    print("=== African test — by Fitzpatrick ===")
    for fitz in sorted(by_fitz.keys(), key=lambda x: (x == "unknown", x)):
        g = by_fitz[fitz]
        print_block(f"Fitzpatrick {fitz}", g["gt"], g["pred"], g["snr"], gt_label)


if __name__ == "__main__":
    main()

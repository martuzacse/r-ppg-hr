#!/usr/bin/env python3
"""Mixed-model test metrics: by dataset (UBFC vs African) and Fitzpatrick (African, JSON CMS HR)."""

import argparse
import csv
import json
import os
import pickle
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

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
    m["SNR"] = float(np.mean(snr_list))
    n = len(gt)
    print(title)
    print(f"  Ground truth: {gt_label}")
    print(f"  N subjects:   {n}")
    if n == 0:
        print()
        return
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


def load_manifest_index_json(manifest_path):
    index_to_json = {}
    with open(manifest_path, newline="") as f:
        for row in csv.DictReader(f):
            index_to_json[row["index"]] = row["json_path"]
    return index_to_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pickle", required=True)
    parser.add_argument("--manifest", default=MANIFEST_DEFAULT)
    parser.add_argument("--cms_agg", default="median", choices=["median", "mean", "mode"])
    args = parser.parse_args()

    index_to_json = load_manifest_index_json(args.manifest)
    with open(args.pickle, "rb") as f:
        data = pickle.load(f)

    predictions = data["predictions"]
    labels = data["labels"]
    fs = int(data.get("fs", 30))
    diff_flag = data.get("label_type", "") == "DiffNormalized"

    buckets = {
        "african_cms": {"gt": [], "pred": [], "snr": [], "fitz": []},
        "african_mov_cms": {"gt": [], "pred": [], "snr": []},
        "african_mp4_cms": {"gt": [], "pred": [], "snr": []},
        "ubfc_label": {"gt": [], "pred": [], "snr": []},
    }
    by_fitz = {}

    for subj in sorted(predictions.keys(), key=str):
        pred = _reform_data_from_dict(predictions[subj])
        label = _reform_data_from_dict(labels[subj])
        label_hr, pred_hr, _, _ = calculate_metric_per_video(
            pred, label, diff_flag=diff_flag, fs=fs, hr_method="FFT"
        )

        if subj.startswith("MU_"):
            if subj not in index_to_json:
                print(f"Warning: no manifest/json for {subj}")
                continue
            json_path = index_to_json[subj]
            cms = read_cms_hr(json_path, args.cms_agg)
            fitz = read_fitzpatrick(json_path)
            buckets["african_cms"]["gt"].append(cms)
            buckets["african_cms"]["pred"].append(pred_hr)
            buckets["african_cms"]["snr"].append(snr_vs_hr_ref(pred, cms, diff_flag, fs))
            buckets["african_cms"]["fitz"].append(fitz)
            cam_key = "african_mov_cms" if "_IMG_" in subj else "african_mp4_cms"
            buckets[cam_key]["gt"].append(cms)
            buckets[cam_key]["pred"].append(pred_hr)
            buckets[cam_key]["snr"].append(buckets["african_cms"]["snr"][-1])
            by_fitz.setdefault(fitz, {"gt": [], "pred": [], "snr": []})
            by_fitz[fitz]["gt"].append(cms)
            by_fitz[fitz]["pred"].append(pred_hr)
            by_fitz[fitz]["snr"].append(buckets["african_cms"]["snr"][-1])
        elif subj.startswith("subject"):
            buckets["ubfc_label"]["gt"].append(label_hr)
            buckets["ubfc_label"]["pred"].append(pred_hr)
            buckets["ubfc_label"]["snr"].append(snr_vs_hr_ref(pred, label_hr, diff_flag, fs))
        else:
            print(f"Warning: unknown subject id {subj}")

    print("Mixed UBFC+African test evaluation (best-epoch model pickle)")
    print(f"Pickle: {args.pickle}")
    print(f"Total subjects in pickle: {len(predictions)}")
    print()

    # Combined: African uses CMS, UBFC uses label FFT (heterogeneous GT — report separately too)
    all_gt = buckets["african_cms"]["gt"] + buckets["ubfc_label"]["gt"]
    all_pred = buckets["african_cms"]["pred"] + buckets["ubfc_label"]["pred"]
    all_snr = buckets["african_cms"]["snr"] + buckets["ubfc_label"]["snr"]
    print_block(
        "=== All test subjects (African: CMS HR; UBFC: PPG label FFT) ===",
        all_gt,
        all_pred,
        all_snr,
        "African=JSON CMS median; UBFC=preprocessed PPG FFT",
    )

    print_block(
        "=== African test — all cameras (JSON CMS HR) ===",
        buckets["african_cms"]["gt"],
        buckets["african_cms"]["pred"],
        buckets["african_cms"]["snr"],
        f"JSON recordings.CMS HR ({args.cms_agg})",
    )

    if buckets["african_mov_cms"]["gt"]:
        print_block(
            "=== African MOV camera (JSON CMS HR) ===",
            buckets["african_mov_cms"]["gt"],
            buckets["african_mov_cms"]["pred"],
            buckets["african_mov_cms"]["snr"],
            f"JSON CMS HR ({args.cms_agg})",
        )
    if buckets["african_mp4_cms"]["gt"]:
        print_block(
            "=== African mp4 camera (JSON CMS HR) ===",
            buckets["african_mp4_cms"]["gt"],
            buckets["african_mp4_cms"]["pred"],
            buckets["african_mp4_cms"]["snr"],
            f"JSON CMS HR ({args.cms_agg})",
        )

    print_block(
        "=== UBFC-rPPG test (PPG label FFT) ===",
        buckets["ubfc_label"]["gt"],
        buckets["ubfc_label"]["pred"],
        buckets["ubfc_label"]["snr"],
        "UBFC ground_truth.txt → preprocessed label → FFT HR",
    )

    print("=== African test — by Fitzpatrick (JSON CMS HR) ===")
    for fitz in sorted(by_fitz.keys(), key=lambda x: (x == "unknown", x)):
        g = by_fitz[fitz]
        print_block(f"Fitzpatrick {fitz}", g["gt"], g["pred"], g["snr"], "JSON CMS HR")


if __name__ == "__main__":
    main()

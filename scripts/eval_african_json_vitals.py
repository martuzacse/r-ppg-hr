#!/usr/bin/env python3
"""Evaluate African MOV test predictions against JSON vitals (SpO2, BP)."""

import argparse
import json
import os
import pickle
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dataset.data_loader.AfricanMOVLoader import AfricanMOVLoader
from dataset.vitals.african_json_vitals import (
    aggregate_cms_series,
    read_bp_mean,
    read_cms_spo2,
)
from evaluation.metrics import _reform_data_from_dict


def read_fitzpatrick(json_path):
    with open(json_path) as f:
        meta = json.load(f)
    fitz = meta.get("participant", {}).get("fitzpatrick", "")
    return str(fitz).strip() if fitz not in (None, "") else "unknown"


def vital_metrics(gt, pred):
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


def pool_prediction(pred, method="median"):
    pred = np.asarray(pred, dtype=float).reshape(-1)
    if method == "median":
        return float(np.median(pred))
    if method == "mean":
        return float(np.mean(pred))
    raise ValueError(f"Unknown pool method: {method}")


def ground_truth_for_vital(json_path, vital, agg):
    if vital == "spo2":
        spo2, _ = read_cms_spo2(json_path)
        return aggregate_cms_series(spo2, agg)
    if vital in ("systolic", "diastolic"):
        bp = read_bp_mean(json_path)
        if bp is None:
            return float("nan")
        return bp[0] if vital == "systolic" else bp[1]
    raise ValueError(f"Unknown vital: {vital}")


def print_metrics_block(title, gt, pred, unit):
    gt = np.asarray(gt, dtype=float)
    pred = np.asarray(pred, dtype=float)
    metrics = vital_metrics(gt, pred)
    n = len(gt)
    abs_err = np.abs(pred - gt)
    signed_err = pred - gt
    rel_err_pct = np.abs(signed_err / gt) * 100
    print(title)
    print(f"  N subjects: {n}")
    if n == 0:
        print()
        return
    print(f"  MAE:      {metrics['MAE']:.4f} +/- {std_error(abs_err):.4f} ({unit})")
    print(f"  RMSE:     {metrics['RMSE']:.4f} +/- {std_error(signed_err):.4f} ({unit})")
    print(f"  MAPE:     {metrics['MAPE']:.4f} +/- {std_error(rel_err_pct):.4f} (%)")
    if n > 1:
        print(f"  Pearson:  {metrics['Pearson']:.6f}")
        print(f"  R2:       {metrics['R2']:.6f}")
    else:
        print("  Pearson:  n/a (need n>=2)")
        print("  R2:       n/a (need n>=2)")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pickle", required=True, help="saved_test_outputs .pickle")
    parser.add_argument(
        "--manifest",
        default=os.path.join(
            PROJECT_ROOT, "preprocessed/African_MOV/manifest_all_videos.csv"
        ),
    )
    parser.add_argument("--test_begin", type=float, default=0.85)
    parser.add_argument("--test_end", type=float, default=1.0)
    parser.add_argument(
        "--vital",
        choices=["spo2", "systolic", "diastolic"],
        required=True,
    )
    parser.add_argument(
        "--agg",
        choices=["median", "mean", "mode"],
        default="median",
        help="Aggregate CMS SpO2 time series to session GT (ignored for BP)",
    )
    parser.add_argument(
        "--pool",
        choices=["median", "mean"],
        default="median",
        help="Pool model output waveform to one scalar per clip",
    )
    args = parser.parse_args()

    unit = "%" if args.vital == "spo2" else "mmHg"

    entries = AfricanMOVLoader._entries_from_manifest(args.manifest)
    loader = AfricanMOVLoader.__new__(AfricanMOVLoader)
    test_entries = loader.split_raw_data(entries, args.test_begin, args.test_end)
    index_to_json = {e["index"]: e["json_path"] for e in test_entries}
    index_to_kind = {
        e["index"]: (e.get("video_kind") or "unknown").strip().lower()
        for e in test_entries
    }

    with open(args.pickle, "rb") as f:
        data = pickle.load(f)

    predictions = data["predictions"]
    gt_list, pred_list, subjects, fitz_list, kind_list = [], [], [], [], []

    for subj in sorted(predictions.keys(), key=str):
        if subj not in index_to_json:
            print(f"Warning: {subj} not in test manifest split, skipping")
            continue
        json_path = index_to_json[subj]
        gt = ground_truth_for_vital(json_path, args.vital, args.agg)
        if np.isnan(gt):
            print(f"Warning: {subj} missing GT, skipping")
            continue
        pred_wave = _reform_data_from_dict(predictions[subj])
        pred = pool_prediction(pred_wave, args.pool)
        subjects.append(subj)
        gt_list.append(gt)
        pred_list.append(pred)
        fitz_list.append(read_fitzpatrick(json_path))
        kind_list.append(index_to_kind.get(subj, "unknown"))

    gt_name = {
        "spo2": f"JSON CMS SpO2 ({args.agg})",
        "systolic": "JSON mean(BPbefore, BPafter) systolic",
        "diastolic": "JSON mean(BPbefore, BPafter) diastolic",
    }[args.vital]

    print(f"Test subjects: {len(subjects)}")
    print(f"Ground truth: {gt_name}")
    print(f"Prediction:   {args.pool} of model output waveform")
    print(f"Split:        manifest test_begin={args.test_begin} test_end={args.test_end}")
    print()
    print_metrics_block("=== Overall ===", gt_list, pred_list, unit)

    by_kind = {}
    for kind in kind_list:
        by_kind.setdefault(kind, {"gt": [], "pred": []})
    for kind, g, p in zip(kind_list, gt_list, pred_list):
        by_kind[kind]["gt"].append(g)
        by_kind[kind]["pred"].append(p)
    print("=== By video format (manifest video_kind) ===")
    for kind in sorted(by_kind.keys()):
        g = by_kind[kind]
        print_metrics_block(f"video_kind={kind}", g["gt"], g["pred"], unit)

    by_fitz = {}
    for fitz in fitz_list:
        by_fitz.setdefault(fitz, {"gt": [], "pred": []})
    for fitz, g, p in zip(fitz_list, gt_list, pred_list):
        by_fitz[fitz]["gt"].append(g)
        by_fitz[fitz]["pred"].append(p)

    print("=== By Fitzpatrick scale ===")
    for fitz in sorted(by_fitz.keys(), key=lambda x: (x == "unknown", x)):
        g = by_fitz[fitz]
        print_metrics_block(f"Fitzpatrick {fitz}", g["gt"], g["pred"], unit)

    print(f"{'Fitz':>4} {'Subject':<48} {'GT':>8} {'Pred':>8} {'Err':>8}")
    for s, fitz, g, p in zip(subjects, fitz_list, gt_list, pred_list):
        print(f"{fitz:>4} {s[-48:]:<48} {g:8.2f} {p:8.2f} {p-g:+8.2f}")


if __name__ == "__main__":
    main()

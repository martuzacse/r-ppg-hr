#!/usr/bin/env python3
"""Re-evaluate BG clips with harmonic-aware FFT HR vs standard FFT.

Runs the median landmark 3-ROI model, computes both HR estimators on the same
filtered rPPG, compares to device HR, and reports recovery on previously poor clips.

Usage:
  python scripts/reval_bg_harmonic_hr.py
  python scripts/reval_bg_harmonic_hr.py --limit 10
  python scripts/reval_bg_harmonic_hr.py --plot_subject Subject_14
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, filtfilt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.post_process import (
    _calculate_fft_hr,
    _calculate_harmonic_fft_hr,
    _detrend,
)
from scripts.validate_bg_landmark_3roi import (
    CHUNK,
    FS,
    MANIFEST,
    OUT_DIR,
    crop_nine,
    infer_clip,
    load_model,
    median_landmark_regions,
    read_bg_video,
)
from dataset.data_loader.BaseLoader import BaseLoader
from dataset.data_loader.face_detector.YOLO5Face import YOLO5Face

MED_CKPT = os.path.join(
    PROJECT_ROOT,
    "runs/exp_y5f_3roi_lm_med_hybrid/Mixed-UBFC-African_SizeW72_SizeH72_ClipLength180_"
    "DataTypeStandardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendY5F_"
    "Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxTrue_"
    "RoiModestack_three_landmarks/PreTrainedModels/"
    "Mixed_y5f_3roi_lm_med_hybrid_efficientphys_Epoch28.pth",
)
PLOT_DIR = os.path.join(PROJECT_ROOT, "visualizations/bg_validation")
GOOD_THR = 10.0
PRIOR_CSV = os.path.join(OUT_DIR, "bg_hr_results_medtrain.csv")


def filter_rppg(rppg):
    sig = _detrend(np.cumsum(rppg), 100)
    b, a = butter(1, [0.6 / FS * 2, 3.3 / FS * 2], btype="bandpass")
    return filtfilt(b, a, np.double(sig))


def hr_from_filtered(sig):
    return (
        float(_calculate_fft_hr(sig, fs=FS)),
        float(_calculate_harmonic_fft_hr(sig, fs=FS)),
    )


def process_video(path, detector, model, device, max_frames):
    frames = read_bg_video(path, max_out_frames=max_frames)
    regions, det_rate = median_landmark_regions(frames, detector, sample_every=15)
    if regions is None:
        return None
    nine = crop_nine(frames, regions)
    nine = BaseLoader.standardized_data(nine.astype(np.float64))
    n_chunks = nine.shape[0] // CHUNK
    if n_chunks == 0:
        return None
    preds = [
        infer_clip(model, nine[i * CHUNK : (i + 1) * CHUNK], device)
        for i in range(n_chunks)
    ]
    rppg = np.concatenate(preds)
    filt = filter_rppg(rppg)
    hr_fft, hr_harm = hr_from_filtered(filt)
    return {
        "hr_fft": hr_fft,
        "hr_harmonic": hr_harm,
        "filt": filt,
        "det_rate": det_rate,
        "n_frames": len(frames),
    }


def summarize(df, est_col, label):
    gt = df["gt_hr"].values.astype(float)
    est = df[est_col].values.astype(float)
    err = np.abs(est - gt)
    good = err <= GOOD_THR
    ss_res = np.sum((gt - est) ** 2)
    ss_tot = np.sum((gt - np.mean(gt)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    pearson = float(np.corrcoef(gt, est)[0, 1]) if len(gt) > 1 else float("nan")
    return {
        "label": label,
        "n": len(df),
        "mae_all": float(err.mean()),
        "mae_good": float(err[good].mean()) if good.any() else float("nan"),
        "pct_good": 100.0 * good.mean(),
        "n_good": int(good.sum()),
        "n_poor": int((~good).sum()),
        "pearson": pearson,
        "r2": r2,
    }


def plot_subject14(rows, out_path):
    s14 = [r for r in rows if r["subject"] == "Subject_14"]
    if not s14:
        return
    fig, axes = plt.subplots(len(s14), 1, figsize=(11, 2.6 * len(s14)))
    if len(s14) == 1:
        axes = [axes]
    secs = 10
    for ax, r in zip(axes, s14):
        seg = r["filt"][: secs * FS]
        seg = (seg - seg.mean()) / (seg.std() + 1e-8)
        t = np.arange(len(seg)) / FS
        ax.plot(t, seg, "r-", lw=1.5)
        ax.set_title(
            f"{r['tag']}  |  GT={r['gt_hr']:.0f}  "
            f"FFT={r['est_fft']:.1f} ({r['err_fft']:.1f})  "
            f"Harmonic={r['est_harmonic']:.1f} ({r['err_harmonic']:.1f})",
            fontsize=9,
            loc="left",
        )
        ax.set_xlim(0, secs)
        ax.grid(alpha=0.3)
        ax.set_ylabel("norm rPPG")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Subject_14 — rPPG waveforms (median model)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_seconds", type=int, default=60)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only_poor", action="store_true", help="process only prior poor clips (>|10| bpm)")
    ap.add_argument("--ckpt", default=MED_CKPT)
    ap.add_argument("--plot_subject", default="Subject_14")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Checkpoint: {args.ckpt}")

    model = load_model(device, args.ckpt)
    detector = YOLO5Face("Y5F", device=str(device))
    df = pd.read_csv(MANIFEST)
    if args.only_poor and os.path.isfile(PRIOR_CSV):
        prior_tags = pd.read_csv(PRIOR_CSV)
        poor_tags = set(prior_tags.loc[prior_tags["abs_err"] > GOOD_THR, "tag"])
        df["tag"] = df.apply(
            lambda r: f"{r['Subject']}_{r['Mode']}_{r['Lighting condition']}".replace(" ", ""),
            axis=1,
        )
        df = df[df["tag"].isin(poor_tags)].reset_index(drop=True)
        print(f"Filtering to {len(df)} previously poor clips")
    if args.limit > 0:
        df = df.head(args.limit)
    max_frames = args.max_seconds * FS

    prior = None
    if os.path.isfile(PRIOR_CSV):
        prior = pd.read_csv(PRIOR_CSV).set_index("tag")

    rows = []
    for i, r in df.iterrows():
        tag = f"{r['Subject']}_{r['Mode']}_{r['Lighting condition']}".replace(" ", "")
        gt = float(r["HR (bpm)"])
        try:
            out = process_video(r["Video path"], detector, model, device, max_frames)
        except Exception as exc:
            print(f"[{i+1}/{len(df)}] {tag}: FAILED ({exc})")
            continue
        if out is None:
            print(f"[{i+1}/{len(df)}] {tag}: no face/clips")
            continue
        row = {
            "tag": tag,
            "subject": r["Subject"],
            "mode": r["Mode"],
            "lighting": r["Lighting condition"],
            "gt_hr": gt,
            "est_fft": round(out["hr_fft"], 2),
            "est_harmonic": round(out["hr_harmonic"], 2),
            "err_fft": round(abs(out["hr_fft"] - gt), 2),
            "err_harmonic": round(abs(out["hr_harmonic"] - gt), 2),
            "det_rate": round(out["det_rate"], 2),
            "prior_est": float(prior.loc[tag, "est_hr"]) if prior is not None and tag in prior.index else float("nan"),
            "prior_err": float(prior.loc[tag, "abs_err"]) if prior is not None and tag in prior.index else float("nan"),
            "filt": out["filt"],
        }
        rows.append(row)
        print(
            f"[{i+1}/{len(df)}] {tag}: GT={gt:.0f}  "
            f"FFT={out['hr_fft']:.1f}  Harmonic={out['hr_harmonic']:.1f}"
        )

    res = pd.DataFrame([{k: v for k, v in r.items() if k != "filt"} for r in rows])
    out_csv = os.path.join(OUT_DIR, "bg_hr_results_medtrain_harmonic.csv")
    res.to_csv(out_csv, index=False)

    print("\n===== BG harmonic re-evaluation (median model) =====")
    for s in (
        summarize(res, "est_fft", "Standard FFT"),
        summarize(res, "est_harmonic", "Harmonic FFT"),
    ):
        print(
            f"{s['label']:14s}  N={s['n']}  MAE={s['mae_all']:.2f}  "
            f"good={s['n_good']}/{s['n']} ({s['pct_good']:.1f}%)  "
            f"robust_MAE={s['mae_good']:.2f}  Pearson={s['pearson']:.3f}  R²={s['r2']:.3f}"
        )

    if prior is not None:
        poor_prior = res[res["prior_err"] > GOOD_THR].copy()
        print(f"\n===== Recovery on {len(poor_prior)} previously poor clips (median FFT) =====")
        poor_prior["recovered"] = poor_prior["err_harmonic"] <= GOOD_THR
        print(
            poor_prior[
                [
                    "tag",
                    "gt_hr",
                    "prior_est",
                    "est_fft",
                    "est_harmonic",
                    "prior_err",
                    "err_fft",
                    "err_harmonic",
                    "recovered",
                ]
            ].to_string(index=False)
        )
        n_rec = int(poor_prior["recovered"].sum())
        print(f"\nRecovered: {n_rec}/{len(poor_prior)} poor clips now ≤{GOOD_THR:.0f} bpm with harmonic HR")

    plot_path = os.path.join(PLOT_DIR, "bg_subject14_rppg_harmonic_compare.png")
    plot_rows = [r for r in rows if r["subject"] == args.plot_subject]
    if plot_rows:
        plot_subject14(plot_rows, plot_path)
        print(f"\nSaved plot: {plot_path}")
    print(f"Saved CSV: {out_csv}")


if __name__ == "__main__":
    main()

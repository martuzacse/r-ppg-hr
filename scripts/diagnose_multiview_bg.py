#!/usr/bin/env python3
"""De-risking diagnostic for Multi-View Periodicity-Consistent rPPG (AAAI method A+B).

CORE HYPOTHESIS UNDER TEST:
  The 3 privacy ROIs (forehead, left cheek, right cheek) are independent noisy
  observations of the SAME cardiac pulse, so their recovered HR should agree; and
  cross-ROI frequency DISAGREEMENT should flag the exact clips where HR is wrong.
  If true -> a label-free multi-view-consistency objective is a valid test-time
  adaptation signal for out-of-domain (dark-skin/iPhone) generalization.

  This uses TRAINING-FREE classical rPPG (CHROM) per ROI, so it isolates the
  hypothesis from any learned model. For each BG video we compute:
    - HR per ROI (CHROM -> FFT)
    - cross-ROI spread  = max pairwise |HR_i - HR_j|   (the "disagreement" signal)
    - fused HR          = median of the 3 ROI HRs
    - |fused HR - GT|   = error
  Then we test whether spread predicts error (AUC of "is this clip bad?"),
  and whether low-spread clips are much more accurate than high-spread clips.

Usage:
  python scripts/diagnose_multiview_bg.py [--limit N] [--max_seconds 60]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scipy.signal import butter, filtfilt

from dataset.data_loader.face_detector.YOLO5Face import YOLO5Face
from evaluation.post_process import _calculate_fft_hr, _detrend
# reuse the exact video reading + median-ROI cropping used by the validated pipeline
from scripts.validate_bg_landmark_3roi import (
    read_bg_video, median_landmark_regions, crop_nine, FS, CHUNK,
)

MANIFEST = os.path.join(PROJECT_ROOT, "preprocessed/BG_validation/bg_manifest.csv")
OUT_DIR = os.path.join(PROJECT_ROOT, "preprocessed/BG_validation")


def chrom_hr(roi_rgb):
    """CHROM (de Haan & Jeanne 2013) rPPG on one ROI -> HR (bpm).

    roi_rgb: (T,H,W,3) float. Spatial-mean to (T,3), CHROM projection,
    bandpass, FFT HR. Training-free.
    """
    rgb = roi_rgb.reshape(roi_rgb.shape[0], -1, 3).mean(axis=1)  # (T,3) spatial mean
    if rgb.shape[0] < FS * 4:
        return None
    # temporal normalization per channel
    mean = rgb.mean(axis=0, keepdims=True) + 1e-8
    rn, gn, bn = (rgb / mean).T
    xs = 3 * rn - 2 * gn
    ys = 1.5 * rn + gn - 1.5 * bn
    b, a = butter(3, [0.6 / FS * 2, 3.3 / FS * 2], btype="bandpass")
    xf = filtfilt(b, a, xs)
    yf = filtfilt(b, a, ys)
    alpha = np.std(xf) / (np.std(yf) + 1e-8)
    s = xf - alpha * yf
    s = _detrend(s, 100)
    return float(_calculate_fft_hr(s, fs=FS))


def process(path, detector, max_frames):
    frames = read_bg_video(path, target_fps=FS, max_out_frames=max_frames)
    regions, det_rate = median_landmark_regions(frames, detector, sample_every=15)
    if regions is None:
        return None
    nine = crop_nine(frames, regions).astype(np.float64)  # (T,72,72,9)
    # split back into the 3 ROIs (channels 0-2 forehead, 3-5 lcheek, 6-8 rcheek)
    hrs = []
    for c in (0, 3, 6):
        hr = chrom_hr(nine[:, :, :, c:c + 3])
        if hr is None:
            return None
        hrs.append(hr)
    hrs = np.array(hrs)
    spread = float(hrs.max() - hrs.min())          # cross-ROI disagreement
    fused = float(np.median(hrs))                   # robust fused HR
    return hrs, spread, fused, det_rate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_seconds", type=int, default=60)
    args = ap.parse_args()

    import torch
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    detector = YOLO5Face("Y5F", device=dev)
    print(f"Detector on {dev}")

    df = pd.read_csv(MANIFEST)
    if args.limit > 0:
        df = df.head(args.limit)
    max_frames = args.max_seconds * FS

    rows = []
    for i, r in df.iterrows():
        gt = float(r["HR (bpm)"])
        tag = f"{r['Subject']}_{r['Mode']}_{r['Lighting condition']}".replace(" ", "")
        try:
            out = process(r["Video path"], detector, max_frames)
        except Exception as e:
            print(f"[{i+1}/{len(df)}] {tag}: FAILED ({e})")
            continue
        if out is None:
            print(f"[{i+1}/{len(df)}] {tag}: no face")
            continue
        hrs, spread, fused, det = out
        err = abs(fused - gt)
        rows.append(dict(tag=tag, gt=gt, hr_f=hrs[0], hr_lc=hrs[1], hr_rc=hrs[2],
                         spread=round(spread, 2), fused=round(fused, 2),
                         err=round(err, 2), det=round(det, 2)))
        print(f"[{i+1}/{len(df)}] {tag}: GT={gt:.0f} ROIs=[{hrs[0]:.0f},{hrs[1]:.0f},"
              f"{hrs[2]:.0f}] spread={spread:.0f} fused={fused:.0f} |err|={err:.0f}")

    res = pd.DataFrame(rows)
    csv = os.path.join(OUT_DIR, "diag_multiview.csv")
    res.to_csv(csv, index=False)

    # ---- Hypothesis test ----
    spread = res["spread"].values
    err = res["err"].values
    bad = (err > 10).astype(int)          # "wrong" clips (half/double-HR failures)
    print("\n" + "=" * 68)
    print("MULTI-VIEW CONSISTENCY HYPOTHESIS TEST")
    print("=" * 68)
    print(f"N videos                     : {len(res)}")
    print(f"corr(spread, |err|)          : {np.corrcoef(spread, err)[0,1]:+.3f}")
    # AUC: does spread rank the bad clips above the good ones?
    if bad.sum() and (1 - bad).sum():
        pos = spread[bad == 1]; neg = spread[bad == 0]
        auc = np.mean([ (p > n) + 0.5 * (p == n) for p in pos for n in neg ])
        print(f"AUC(spread flags bad clip)   : {auc:.3f}   (0.5=useless, 1.0=perfect)")
    med = np.median(spread)
    lo, hi = err[spread <= med], err[spread > med]
    print(f"MAE | low  cross-ROI spread   : {lo.mean():.2f} bpm  (n={len(lo)})")
    print(f"MAE | high cross-ROI spread   : {hi.mean():.2f} bpm  (n={len(hi)})")
    print(f"\nInterpretation: if AUC>~0.7 and low-spread MAE << high-spread MAE,")
    print(f"the multi-view objective is a valid label-free TTA signal -> BUILD IT.")
    print(f"Saved: {csv}")


if __name__ == "__main__":
    main()

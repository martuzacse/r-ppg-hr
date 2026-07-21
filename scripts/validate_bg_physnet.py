#!/usr/bin/env python3
"""BG external validation for PhysNet backbone (baseline 9ch OR Multi-View).

Mirrors validate_bg_multiview.py but for the PhysNet (3D-CNN) backbone, to build
the backbone-agnostic 2x2 table (EfficientPhys/PhysNet x baseline/multi-view).
Auto-detects baseline vs multi-view from the checkpoint's parameter names.

PhysNet I/O is simpler than EfficientPhys: input (N,C,T,H,W) -> waveform (N,T),
no frame-append / torch.diff. Reuses the validated raw-video -> median-3ROI -> 9ch
pipeline from validate_bg_landmark_3roi.py.

Usage:
  python scripts/validate_bg_physnet.py --ckpt <PhysNet .pth> --tag physnet_base
  python scripts/validate_bg_physnet.py --ckpt <MVPhysNet .pth> --tag physnet_mv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from neural_methods.model.PhysNet import PhysNet
from neural_methods.model.MultiViewPhysNet import MultiViewPhysNet
from dataset.data_loader.BaseLoader import BaseLoader
from dataset.data_loader.face_detector.YOLO5Face import YOLO5Face
from scripts.validate_bg_landmark_3roi import (
    read_bg_video, median_landmark_regions, crop_nine, estimate_hr, FS, CHUNK,
)

MANIFEST = os.path.join(PROJECT_ROOT, "preprocessed/BG_validation/bg_manifest.csv")
OUT_DIR = os.path.join(PROJECT_ROOT, "preprocessed/BG_validation")


def load_model(device, ckpt):
    sd = torch.load(ckpt, map_location=device, weights_only=False)
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    is_mv = any(k.startswith("encoder.") or k == "fuse_logits" for k in sd)
    if is_mv:
        model = MultiViewPhysNet(frames=CHUNK)
        print("Multi-View PhysNet checkpoint detected")
    else:
        model = PhysNet(frames=CHUNK, in_channels=9)
        print("Baseline PhysNet (9ch) checkpoint detected")
    model.load_state_dict(sd)
    return model.to(device).eval()


@torch.no_grad()
def infer(model, chunks, device):
    preds = []
    for c in chunks:                                   # c: (T,72,72,9)
        x = np.transpose(c, (3, 0, 1, 2))[None]        # (1,9,T,72,72)
        x = torch.from_numpy(x.astype(np.float32)).to(device)
        y = model(x)                                   # fused-only default -> (1,T)
        preds.append(y.cpu().numpy().reshape(-1))
    return np.concatenate(preds) if preds else None


def process(path, detector, model, device, max_frames):
    frames = read_bg_video(path, target_fps=FS, max_out_frames=max_frames)
    regions, det = median_landmark_regions(frames, detector, sample_every=15)
    if regions is None:
        return None
    nine = BaseLoader.standardized_data(crop_nine(frames, regions).astype(np.float64))
    n = nine.shape[0] // CHUNK
    if n == 0:
        return None
    rppg = infer(model, [nine[i*CHUNK:(i+1)*CHUNK] for i in range(n)], device)
    if rppg is None:
        return None
    hr, _ = estimate_hr(rppg, hr_method="fft")
    return float(hr), det


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="physnet")
    ap.add_argument("--max_seconds", type=int, default=60)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  ckpt: {args.ckpt}")
    model = load_model(device, args.ckpt)
    detector = YOLO5Face("Y5F", device=("cuda:0" if torch.cuda.is_available() else "cpu"))

    df = pd.read_csv(MANIFEST)
    if args.limit > 0:
        df = df.head(args.limit)
    max_frames = args.max_seconds * FS

    rows = []
    for i, r in df.iterrows():
        gt = float(r["HR (bpm)"])
        tag = f"{r['Subject']}_{r['Mode']}_{r['Lighting condition']}".replace(" ", "")
        try:
            out = process(r["Video path"], detector, model, device, max_frames)
        except Exception as e:
            print(f"[{i+1}/{len(df)}] {tag}: FAILED ({e})"); continue
        if out is None:
            print(f"[{i+1}/{len(df)}] {tag}: no face/clips"); continue
        hr, det = out
        rows.append(dict(tag=tag, subject=r["Subject"], gt_hr=gt, est_hr=round(hr, 2),
                         abs_err=round(abs(hr - gt), 2), det=round(det, 2)))
        print(f"[{i+1}/{len(df)}] {tag}: GT={gt:.0f} EST={hr:.1f} |err|={abs(hr-gt):.1f}")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT_DIR, f"bg_hr_results_{args.tag}.csv"), index=False)
    gt = res["gt_hr"].values; est = res["est_hr"].values
    mae = np.mean(np.abs(est-gt)); rmse = np.sqrt(np.mean((est-gt)**2))
    ss_res = np.sum((gt-est)**2); ss_tot = np.sum((gt-gt.mean())**2)
    r2 = 1-ss_res/ss_tot if ss_tot>0 else float("nan"); pear = np.corrcoef(gt,est)[0,1]
    good = int((np.abs(est-gt)<=10).sum())
    print(f"\n===== BG EXTERNAL VALIDATION (PhysNet, tag={args.tag}) =====")
    print(f"videos={len(res)}  MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.3f}  "
          f"Pearson={pear:.3f}  good(<=10)={good}/{len(res)}  robustMAE={np.median(np.abs(est-gt)):.2f}")
    with open(os.path.join(OUT_DIR, f"bg_metrics_{args.tag}.txt"), "w") as f:
        f.write(f"videos={len(res)}\nMAE={mae:.3f}\nRMSE={rmse:.3f}\nR2={r2:.3f}\n"
                f"Pearson={pear:.3f}\ngood={good}\nrobustMAE={np.median(np.abs(est-gt)):.3f}\n")
    print(f"Saved: bg_metrics_{args.tag}.txt")


if __name__ == "__main__":
    main()

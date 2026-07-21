#!/usr/bin/env python3
"""Estimate objective skin tone (ITA, Individual Typology Angle) per BG subject.

ITA = arctan((L* - 50) / b*) * 180/pi  in CIELAB, the standard objective skin-tone
measure (Chardon et al.). Higher ITA = lighter skin. Computed from forehead skin
pixels (one representative video per participant). Enables a real skin-tone-binned
fairness table instead of assuming BG is uniformly dark.

Bins (Del Bino / Chardon):
  ITA>55 very light | 41-55 light | 28-41 intermediate | 10-28 tan | -30-10 brown | <-30 dark
"""

import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dataset.data_loader.face_detector.YOLO5Face import YOLO5Face
from dataset.face_roi import crop_region
from scripts.validate_bg_landmark_3roi import read_bg_video, median_landmark_regions

MANIFEST = os.path.join(PROJECT_ROOT, "preprocessed/BG_iPhone/manifest_all.csv")
OUT = os.path.join(PROJECT_ROOT, "preprocessed/BG_validation/bg_skintone_ita.csv")


def rgb_to_ita(rgb01):
    """mean linear-ish sRGB [0,1] (R,G,B) -> ITA degrees via CIELAB (D65)."""
    def inv(c):
        return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = inv(rgb01)
    # sRGB -> XYZ (D65)
    X = r*0.4124 + g*0.3576 + b*0.1805
    Y = r*0.2126 + g*0.7152 + b*0.0722
    Z = r*0.0193 + g*0.1192 + b*0.9505
    Xn, Yn, Zn = 0.95047, 1.0, 1.08883
    def f(t):
        return np.where(t > 0.008856, np.cbrt(t), 7.787*t + 16/116)
    fx, fy, fz = f(X/Xn), f(Y/Yn), f(Z/Zn)
    L = 116*fy - 16
    bstar = 200*(fy - fz)
    return float(np.degrees(np.arctan2(L - 50, bstar))), float(L), float(bstar)


def skin_rgb(frames, regions, sample_every=10):
    """Mean RGB over the forehead ROI across sampled frames (skin-dominant region)."""
    px = []
    for i in range(0, len(frames), sample_every):
        patch = crop_region(frames[i], regions["forehead"])
        px.append(patch.reshape(-1, 3))
    px = np.concatenate(px, 0).astype(np.float64)
    # drop over/under-exposed pixels
    keep = (px.max(1) < 250) & (px.min(1) > 15)
    if keep.sum() > 50:
        px = px[keep]
    return px.mean(0) / 255.0


def main():
    import torch
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    detector = YOLO5Face("Y5F", device=dev)
    df = pd.read_csv(MANIFEST)
    rows = []
    for participant, grp in df.groupby("participant"):
        r = grp.iloc[0]
        try:
            frames = read_bg_video(r["mov_path"], max_out_frames=90)  # ~3s
            regions, det = median_landmark_regions(frames, detector, sample_every=10)
            if regions is None:
                print(f"{participant}: no face"); continue
            rgb = skin_rgb(frames, regions)
            ita, L, b = rgb_to_ita(rgb)
            rows.append(dict(participant=participant, ITA=round(ita, 1),
                             Lstar=round(L, 1), bstar=round(b, 1),
                             R=round(rgb[0]*255), G=round(rgb[1]*255), B=round(rgb[2]*255)))
            print(f"{participant}: ITA={ita:.1f}  L*={L:.1f} b*={b:.1f}  RGB=({rgb[0]*255:.0f},{rgb[1]*255:.0f},{rgb[2]*255:.0f})")
        except Exception as e:
            print(f"{participant}: FAILED ({e})")
    out = pd.DataFrame(rows)
    def tone(i):
        return ("very_light" if i > 55 else "light" if i > 41 else "intermediate" if i > 28
                else "tan" if i > 10 else "brown" if i > -30 else "dark")
    out["tone"] = out["ITA"].map(tone)
    out.to_csv(OUT, index=False)
    print("\n=== ITA distribution across BG subjects ===")
    print(out["tone"].value_counts().to_string())
    print(f"ITA range: [{out.ITA.min():.1f}, {out.ITA.max():.1f}]  median {out.ITA.median():.1f}")
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()

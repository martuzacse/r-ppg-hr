#!/usr/bin/env python3
"""Objective skin tone (ITA -> Fitzpatrick) for the in-domain TEST videos
(African MOV + African mp4 + UBFC), so results can be tabulated by Fitzpatrick
skin type. Mirrors estimate_bg_skintone.py but resolves the in-domain test set.

ITA -> Fitzpatrick (Kinyanjui et al. / Del Bino):
  I: ITA>55 | II: 41-55 | III: 28-41 | IV: 10-28 | V: -30..10 | VI: <-30
"""

import os
import re
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dataset.data_loader.face_detector.YOLO5Face import YOLO5Face
from scripts.validate_bg_landmark_3roi import read_bg_video, median_landmark_regions
from scripts.estimate_bg_skintone import rgb_to_ita, skin_rgb

AFR_MANIFEST = os.path.join(PROJECT_ROOT, "preprocessed/African_MOV/manifest_all_videos.csv")
TEST_LIST = os.path.join(
    PROJECT_ROOT,
    "preprocessed/Mixed_UBFC_African_Y5F_3ROI_LM/DataFileLists_videos/mixed_test.csv")
UBFC_ROOT = os.path.expandvars("${DATA_ROOT}/UBFC_DATASET_2")
OUT = os.path.join(PROJECT_ROOT, "preprocessed/BG_validation/indomain_skintone_ita.csv")
_VIDRE = re.compile(r"(.+)_input(\d+)\.npy$")


def fitzpatrick(ita):
    return ("I" if ita > 55 else "II" if ita > 41 else "III" if ita > 28
            else "IV" if ita > 10 else "V" if ita > -30 else "VI")


def test_videoids():
    df = pd.read_csv(TEST_LIST)
    col = df.columns[0]
    ids = {}  # videoid -> dataset
    for p in df[col].astype(str):
        b = os.path.basename(p.strip())
        m = _VIDRE.match(b)
        if not m:
            continue
        ids[m.group(1)] = "UBFC" if "UBFC" in p else "African"
    return ids


def resolve_path(vid, dataset, afr_map):
    if dataset == "UBFC":
        for fn in ("vid.avi", "vid.mp4"):
            p = os.path.join(UBFC_ROOT, vid, fn)
            if os.path.exists(p):
                return p, "webcam"
        return None, "webcam"
    row = afr_map.get(vid)
    if row is None:
        return None, "unknown"
    kind = str(row.get("video_kind", "mov")).lower()
    return row.get("video_path") or row.get("mov_path"), ("mp4" if kind == "mp4" else "mov")


def main():
    import torch
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    detector = YOLO5Face("Y5F", device=dev)
    afr = pd.read_csv(AFR_MANIFEST)
    afr_map = {r["index"]: r for _, r in afr.iterrows()}
    ids = test_videoids()
    print(f"Test videos to score: {len(ids)}")

    rows = []
    for i, (vid, ds) in enumerate(sorted(ids.items())):
        path, vtype = resolve_path(vid, ds, afr_map)
        if not path or not os.path.exists(path):
            print(f"[{i+1}/{len(ids)}] {vid}: path missing ({path})"); continue
        try:
            frames = read_bg_video(path, max_out_frames=90)
            regions, _ = median_landmark_regions(frames, detector, sample_every=10)
            if regions is None:
                print(f"[{i+1}/{len(ids)}] {vid}: no face"); continue
            rgb = skin_rgb(frames, regions)
            ita, L, b = rgb_to_ita(rgb)
            rows.append(dict(videoid=vid, dataset=ds, video_type=vtype,
                             ITA=round(ita, 1), Lstar=round(L, 1), bstar=round(b, 1),
                             fitzpatrick=fitzpatrick(ita)))
            print(f"[{i+1}/{len(ids)}] {vid[:28]:30s} {ds:7s} {vtype:6s} ITA={ita:6.1f} -> {fitzpatrick(ita)}")
        except Exception as e:
            print(f"[{i+1}/{len(ids)}] {vid}: FAILED ({e})")

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f"\nSaved: {OUT}")
    print("\n=== Fitzpatrick distribution (in-domain test) ===")
    print(out.groupby(["dataset", "fitzpatrick"]).size().to_string())
    print("\n=== video_type distribution ===")
    print(out["video_type"].value_counts().to_string())


if __name__ == "__main__":
    main()

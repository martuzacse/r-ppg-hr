#!/usr/bin/env python3
"""Visualize YOLO5Face landmark-based skin-only ROIs (forehead + both cheeks).

Compares against the old bounding-box-fraction method. Saves annotated frames +
cropped ROI patches so we can confirm the regions land on skin only.

Usage:
    cd ${REPO_ROOT}
    python scripts/visualize_landmark_rois.py
"""

import csv
import os
import sys

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dataset.data_loader.face_detector.YOLO5Face import YOLO5Face
from dataset.face_roi_landmarks import regions_from_landmarks
from dataset.video_io import read_video_rgb_fps

UBFC_ROOT = os.path.expandvars("${DATA_ROOT}/UBFC_DATASET_2")
MANIFEST  = os.path.join(PROJECT_ROOT, "preprocessed/African_MOV/manifest_all_videos.csv")
OUT_DIR   = os.path.join(PROJECT_ROOT, "visualizations/landmark_rois")
FRAME_INDICES = [0, 30, 90]

COL = {
    "forehead":    (0, 200, 0),
    "left_cheek":  (0, 140, 255),
    "right_cheek": (0, 0, 220),
}
LM_NAMES = ["eye", "eye", "nose", "mouth", "mouth"]


def grab_frames(video_path, indices):
    max_idx = max(indices) + 1
    try:
        frames = read_video_rgb_fps(video_path, target_fps=30.0, max_frames=max_idx)
    except Exception as e:
        print(f"  [WARN] {video_path}: {e}")
        return []
    total = len(frames)
    out = []
    for idx in indices:
        a = min(idx, total - 1)
        out.append((a, cv2.cvtColor(frames[a], cv2.COLOR_RGB2BGR)))
    return out


def process_video(video_path, tag, detector, out_dir):
    frames = grab_frames(video_path, FRAME_INDICES)
    if not frames:
        return

    for fidx, bgr in frames:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        box, lms = detector.detect_face_landmarks(rgb)
        h_f, w_f = bgr.shape[:2]

        if lms is None:
            print(f"  frame{fidx}: NO FACE")
            continue

        regions = regions_from_landmarks(lms, h_f, w_f, face_box=box)
        if regions is None:
            print(f"  frame{fidx}: degenerate landmarks")
            continue

        # Annotated full frame: box + landmarks + ROI rectangles
        vis = bgr.copy()
        if box is not None:
            cv2.rectangle(vis, (box[0], box[1]), (box[2], box[3]), (255, 255, 0), 2)
        for (px, py), nm in zip(lms, LM_NAMES):
            cv2.circle(vis, (px, py), 3, (255, 0, 255), -1)
        for name, rect in regions.items():
            rx, ry, rw, rh = rect
            cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), COL[name], 2)

        # Cropped ROI patches (what would feed the network), 144x144
        panels = []
        for name in ("forehead", "left_cheek", "right_cheek"):
            rx, ry, rw, rh = regions[name]
            patch = bgr[ry:ry + rh, rx:rx + rw]
            if patch.size == 0:
                patch = np.zeros((144, 144, 3), np.uint8)
            patch = cv2.resize(patch, (144, 144))
            cv2.putText(patch, name, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COL[name], 1, cv2.LINE_AA)
            panels.append(patch)
        strip = np.concatenate(panels, axis=1)

        # Resize annotated to match strip width
        target_w = strip.shape[1]
        scale = target_w / vis.shape[1]
        vis_r = cv2.resize(vis, (target_w, int(vis.shape[0] * scale)))
        composite = np.vstack([vis_r, strip])

        safe = tag.replace("/", "_").replace(" ", "_")[:48]
        fn = os.path.join(out_dir, f"{safe}_f{fidx:03d}.png")
        cv2.imwrite(fn, composite)
        print(f"  saved {fn}")


def collect_ubfc(n=4):
    subj = sorted(d for d in os.listdir(UBFC_ROOT)
                  if d.startswith("subject") and os.path.isdir(os.path.join(UBFC_ROOT, d)))
    if not subj:
        return []
    idxs = [int(i * (len(subj) - 1) / (n - 1)) for i in range(n)] if n > 1 else [0]
    out = []
    for i in idxs:
        v = os.path.join(UBFC_ROOT, subj[i], "vid.avi")
        if os.path.isfile(v):
            out.append((v, f"UBFC_{subj[i]}"))
    return out


def collect_african(n=4):
    if not os.path.isfile(MANIFEST):
        return []
    rows = []
    with open(MANIFEST, newline="") as f:
        for r in csv.DictReader(f):
            v = (r.get("video_path") or r.get("mov_path") or "").strip()
            if v and os.path.isfile(v):
                rows.append((v, r.get("index", "afr")))
    if not rows:
        return []
    idxs = [int(i * (len(rows) - 1) / (n - 1)) for i in range(n)] if n > 1 else [0]
    return [(rows[i][0], f"African_{rows[i][1]}") for i in idxs]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    detector = YOLO5Face("Y5F", device="cpu")
    print(f"YOLO5Face loaded (CPU). Output -> {OUT_DIR}\n")

    samples = collect_ubfc(4) + collect_african(4)
    if not samples:
        print("[ERROR] no samples"); sys.exit(1)

    for v, tag in samples:
        print(f"[{tag}] {v}")
        process_video(v, tag, detector, OUT_DIR)

    print(f"\nDone -> {OUT_DIR}")


if __name__ == "__main__":
    main()

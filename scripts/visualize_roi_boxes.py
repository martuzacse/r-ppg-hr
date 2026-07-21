#!/usr/bin/env python3
"""Visualize DNN face detection + 3-ROI bounding boxes on sample frames.

Draws the full face box and the three sub-region boxes (forehead, left cheek,
right cheek) on representative frames from both UBFC and African datasets,
then saves annotated images to visualizations/roi_boxes/.

Usage:
    cd ${REPO_ROOT}
    python scripts/visualize_roi_boxes.py
"""

import csv
import os
import sys

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dataset.data_loader.face_detector.DNNFaceDetector import DNNFaceDetector
from dataset.face_roi import regions_from_face_box
from dataset.video_io import read_video_rgb_fps

# ── Paths ──────────────────────────────────────────────────────────────────
UBFC_ROOT = os.path.expandvars("${DATA_ROOT}/UBFC_DATASET_2")
MANIFEST   = os.path.join(PROJECT_ROOT, "preprocessed/African_MOV/manifest_all_videos.csv")
OUT_DIR    = os.path.join(PROJECT_ROOT, "visualizations/roi_boxes")

# Frames to extract per video (0-indexed)
FRAME_INDICES = [0, 30, 90]

# Box colours (BGR)
COL_FACE      = (255, 255,   0)   # cyan  – full face box
COL_FOREHEAD  = (  0, 200,   0)   # green – forehead
COL_LEFT_CHK  = (  0, 140, 255)   # orange – left cheek
COL_RIGHT_CHK = (  0,   0, 220)   # red   – right cheek
THICKNESS     = 3

LABEL_CFG = {
    "Face box":    (COL_FACE,     (0.05, 0.06)),
    "Forehead":    (COL_FOREHEAD, (0.05, 0.12)),
    "Left cheek":  (COL_LEFT_CHK, (0.05, 0.18)),
    "Right cheek": (COL_RIGHT_CHK,(0.05, 0.24)),
}


def draw_annotations(frame: np.ndarray, face_box, regions: dict) -> np.ndarray:
    """Draw face box and ROI boxes on a copy of frame."""
    vis = frame.copy()
    x, y, w, h = [int(v) for v in face_box]
    cv2.rectangle(vis, (x, y), (x + w, y + h), COL_FACE, THICKNESS)

    roi_colours = {
        "forehead":    COL_FOREHEAD,
        "left_cheek":  COL_LEFT_CHK,
        "right_cheek": COL_RIGHT_CHK,
    }
    for key, colour in roi_colours.items():
        rx, ry, rw, rh = regions[key]
        cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), colour, THICKNESS)

    # Legend
    fh, fw = vis.shape[:2]
    font   = cv2.FONT_HERSHEY_SIMPLEX
    scale  = max(0.5, fw / 800)
    thick  = max(1, int(scale * 2))
    for label, (colour, (rx_frac, ry_frac)) in LABEL_CFG.items():
        lx = int(rx_frac * fw)
        ly = int(ry_frac * fh)
        cv2.rectangle(vis, (lx, ly - 14), (lx + 18, ly + 2), colour, -1)
        cv2.putText(vis, label, (lx + 24, ly), font, scale, (255, 255, 255), thick, cv2.LINE_AA)

    return vis


def grab_frames(video_path: str, indices: list) -> list:
    """Read specific frame indices from a video file.

    Uses imageio/ffmpeg backend (avoids cv2.VideoCapture segfaults on this cluster).
    Returns list of (frame_index, bgr_frame) tuples.
    """
    max_idx = max(indices) + 1
    try:
        # Read only up to the highest requested frame to save memory
        all_frames = read_video_rgb_fps(video_path, target_fps=30.0, max_frames=max_idx)
    except Exception as e:
        print(f"  [WARN] Could not read {video_path}: {e}")
        return []
    total = len(all_frames)
    result = []
    for idx in indices:
        actual = min(idx, total - 1)
        rgb = all_frames[actual]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        result.append((actual, bgr))
    return result


def process_video(video_path: str, tag: str, detector: DNNFaceDetector, out_dir: str):
    """Detect ROIs on sample frames and save annotated images."""
    frames = grab_frames(video_path, FRAME_INDICES)
    if not frames:
        return

    for frame_idx, bgr in frames:
        # detector expects RGB; bgr was already converted in grab_frames
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h_f, w_f = bgr.shape[:2]

        # Face detection
        box = detector.detect(rgb)
        if box is None:
            # Fallback: use 60 % centre crop
            cx, cy = w_f // 2, h_f // 2
            sz = int(min(h_f, w_f) * 0.6)
            box = [cx - sz // 2, cy - sz // 2, sz, sz]
            note = "(fallback centre crop)"
        else:
            note = "(DNN detected)"

        # Expand box by 1.5× (same as preprocessing)
        bx, by, bw, bh = box
        bx = max(0, int(bx - 0.25 * bw))
        by = max(0, int(by - 0.25 * bh))
        bw = int(1.5 * bw)
        bh = int(1.5 * bh)
        box_expanded = [bx, by, bw, bh]

        regions = regions_from_face_box(bx, by, bw, bh, frame_h=h_f, frame_w=w_f)

        annotated = draw_annotations(bgr, box_expanded, regions)

        # Also create a 3-panel strip showing each cropped ROI at 128×128
        panels = []
        labels_panel = ["forehead", "left_cheek", "right_cheek"]
        for key in labels_panel:
            rx, ry, rw, rh = regions[key]
            patch = bgr[ry : ry + rh, rx : rx + rw]
            if patch.size == 0:
                patch = np.zeros((128, 128, 3), dtype=np.uint8)
            patch = cv2.resize(patch, (128, 128))
            cv2.putText(patch, key.replace("_", " "), (4, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(patch)

        strip = np.concatenate(panels, axis=1)  # 128 × 384

        # Resize annotated frame to fixed width for readability
        target_w = 640
        scale    = target_w / annotated.shape[1]
        ann_small = cv2.resize(annotated, (target_w, int(annotated.shape[0] * scale)))

        # Pad strip to match annotated width
        strip_padded = cv2.copyMakeBorder(
            strip,
            top=0, bottom=0,
            left=(target_w - strip.shape[1]) // 2,
            right=(target_w - strip.shape[1] + 1) // 2,
            borderType=cv2.BORDER_CONSTANT, value=(30, 30, 30))

        composite = np.vstack([ann_small, strip_padded])

        safe_tag = tag.replace("/", "_").replace(" ", "_")
        fname    = f"{safe_tag}_frame{frame_idx:04d}.png"
        out_path = os.path.join(out_dir, fname)
        cv2.imwrite(out_path, composite)
        print(f"  saved {out_path}  {note}")


def collect_ubfc_samples(n: int = 4) -> list[tuple[str, str]]:
    """Return (video_path, tag) for the first n UBFC subjects."""
    samples = []
    subj_dirs = sorted(
        d for d in os.listdir(UBFC_ROOT)
        if d.startswith("subject") and os.path.isdir(os.path.join(UBFC_ROOT, d))
    )
    # Pick spread: first, ~25 %, ~50 %, last
    pick_n  = min(n, len(subj_dirs))
    indices = [int(i * (len(subj_dirs) - 1) / (pick_n - 1)) for i in range(pick_n)] if pick_n > 1 else [0]
    for idx in indices:
        sd   = subj_dirs[idx]
        vpath = os.path.join(UBFC_ROOT, sd, "vid.avi")
        if os.path.isfile(vpath):
            samples.append((vpath, f"UBFC_{sd}"))
    return samples


def collect_african_samples(n: int = 4) -> list[tuple[str, str]]:
    """Return (video_path, tag) for n African participants from the manifest."""
    if not os.path.isfile(MANIFEST):
        print(f"[WARN] African manifest not found: {MANIFEST}")
        return []

    rows = []
    with open(MANIFEST, newline="") as f:
        for row in csv.DictReader(f):
            vpath = (row.get("video_path") or row.get("mov_path") or "").strip()
            if vpath and os.path.isfile(vpath):
                rows.append((vpath, row.get("index", "afr")))

    if not rows:
        return []

    # Spread across the list
    pick_n  = min(n, len(rows))
    indices = [int(i * (len(rows) - 1) / (pick_n - 1)) for i in range(pick_n)] if pick_n > 1 else [0]
    return [(rows[i][0], f"African_{rows[i][1]}") for i in indices]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    detector = DNNFaceDetector(conf_threshold=0.5)
    print(f"DNN face detector loaded. Output → {OUT_DIR}\n")

    ubfc_samples    = collect_ubfc_samples(n=4)
    african_samples = collect_african_samples(n=4)
    all_samples     = ubfc_samples + african_samples

    if not all_samples:
        print("[ERROR] No video samples found. Check dataset paths.")
        sys.exit(1)

    print(f"Processing {len(all_samples)} videos × {len(FRAME_INDICES)} frames each "
          f"= {len(all_samples) * len(FRAME_INDICES)} images\n")

    for video_path, tag in all_samples:
        print(f"[{tag}] {video_path}")
        process_video(video_path, tag, detector, OUT_DIR)

    print(f"\nDone.  {len(all_samples) * len(FRAME_INDICES)} annotated frames saved to:\n  {OUT_DIR}")


if __name__ == "__main__":
    main()

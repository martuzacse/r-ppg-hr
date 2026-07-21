#!/usr/bin/env python3
"""Visualize processed full-face frames as they appear in model training.

Loads raw videos, applies DNN face detection + cropping + resizing (same pipeline
as training), and saves the standardized 72×72 frames that the model actually sees.

Usage:
    cd ${REPO_ROOT}
    python scripts/visualize_processed_fullface.py
"""

import os
import sys

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dataset.data_loader.face_detector.DNNFaceDetector import DNNFaceDetector
from dataset.video_io import read_video_rgb_fps

# ── Paths ──────────────────────────────────────────────────────────────────
UBFC_ROOT = os.path.expandvars("${DATA_ROOT}/UBFC_DATASET_2")
MANIFEST   = os.path.join(PROJECT_ROOT, "preprocessed/African_MOV/manifest_all_videos.csv")
OUT_DIR    = os.path.join(PROJECT_ROOT, "visualizations/fullface_processed")

# Frame indices to extract (0, 30, 90 frames into video)
FRAME_INDICES = [0, 30, 90]

# Preprocessing config (matches MIXED_UBFC_AFRICAN_DNN_HYBRID.yaml)
TARGET_SIZE = 72  # After resize
LARGE_BOX_COEF = 1.5
STANDARDIZED = True


def standardized_data(data):
    """Z-score standardization (matches BaseLoader.standardized_data)."""
    data = data - np.mean(data)
    data = data / (np.std(data) + 1e-7)
    data[np.isnan(data)] = 0
    return data


def resize_frame(frame, width, height):
    """Bilinear resize (matches BaseLoader pipeline)."""
    from skimage.transform import resize
    out = resize(
        frame,
        (height, width),
        order=1,
        preserve_range=True,
        anti_aliasing=True,
    )
    return out.astype(frame.dtype)


def process_frame(bgr_frame, detector, frame_idx=None):
    """Process a single frame exactly as in training pipeline.

    Returns: (processed_72x72, face_box, detection_note)
    """
    h_f, w_f = bgr_frame.shape[:2]

    # Convert to RGB for detection
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

    # Face detection (DNN backend)
    box = detector.detect(rgb)
    if box is None:
        # Fallback: center crop
        from dataset.video_io import center_face_box
        box = center_face_box(h_f, w_f, larger_box_coef=1.0)
        note = "(fallback centre)"
    else:
        note = "(DNN detected)"

    # Expand box by 1.5× (same as config: LARGE_BOX_COEF: 1.5)
    x, y, w, h = [int(v) for v in box]
    x = max(0, int(x - 0.25 * w))
    y = max(0, int(y - 0.25 * h))
    w = int(1.5 * w)
    h = int(1.5 * h)

    # Crop face region
    x_end = min(x + w, w_f)
    y_end = min(y + h, h_f)
    cropped = bgr_frame[max(0, y):y_end, max(0, x):x_end]

    if cropped.size == 0:
        # Fallback if crop failed
        cropped = bgr_frame

    # Resize to 72×72
    resized = resize_frame(cropped, TARGET_SIZE, TARGET_SIZE)

    # Standardize (Z-score normalization, per config: DATA_TYPE: Standardized)
    if STANDARDIZED:
        resized_std = standardized_data(resized.astype(np.float32))
    else:
        resized_std = resized.astype(np.float32)

    # Keep as float32 for visualization (will rescale for display)
    return resized_std, (x, y, w, h), note


def grab_frames(video_path, indices):
    """Read specific frame indices from video."""
    max_idx = max(indices) + 1
    try:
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


def process_video(video_path, tag, detector, out_dir):
    """Process video frames through full pipeline, save results."""
    frames = grab_frames(video_path, FRAME_INDICES)
    if not frames:
        return

    for frame_idx, bgr in frames:
        # Process through pipeline
        processed, face_box, note = process_frame(bgr, detector, frame_idx)

        # Create visualization: original + face box overlay + processed side-by-side
        h_orig, w_orig = bgr.shape[:2]

        # Left panel: original with face box
        vis_orig = bgr.copy()
        bx, by, bw, bh = face_box
        cv2.rectangle(vis_orig, (bx, by), (bx + bw, by + bh), (0, 255, 255), 3)
        cv2.putText(vis_orig, f"Frame {frame_idx}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(vis_orig, note, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

        # Right panel: processed 72×72 (enlarged for visibility)
        # Rescale from standardized float to uint8 for display
        processed_viz = np.clip(processed * 50 + 128, 0, 255).astype(np.uint8)
        processed_large = cv2.resize(processed_viz, (200, 200), interpolation=cv2.INTER_NEAREST)

        # Resize original for aspect ratio matching
        aspect = min(w_orig / h_orig, 2.0)  # Cap aspect ratio
        target_w = int(200 * aspect)
        vis_orig_resized = cv2.resize(vis_orig, (target_w, 200))

        # Combine horizontally
        total_w = target_w + 200 + 20
        composite = np.zeros((200, total_w, 3), dtype=np.uint8)
        composite[:, :target_w] = vis_orig_resized
        composite[:, target_w + 20:] = processed_large

        # Labels
        cv2.putText(composite, "Original (DNN box)", (10, 190),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(composite, "Processed 72x72", (target_w + 30, 190),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        safe_tag = tag.replace("/", "_").replace(" ", "_")
        fname = f"{safe_tag}_frame{frame_idx:04d}.png"
        out_path = os.path.join(out_dir, fname)
        cv2.imwrite(out_path, composite)
        print(f"  saved {out_path}  {note}")


def collect_ubfc_samples(n=4):
    """Return (video_path, tag) for spread of UBFC subjects."""
    import glob
    samples = []
    subj_dirs = sorted(
        d for d in os.listdir(UBFC_ROOT)
        if d.startswith("subject") and os.path.isdir(os.path.join(UBFC_ROOT, d))
    )
    pick_n = min(n, len(subj_dirs))
    indices = [int(i * (len(subj_dirs) - 1) / (pick_n - 1)) for i in range(pick_n)] if pick_n > 1 else [0]
    for idx in indices:
        sd = subj_dirs[idx]
        vpath = os.path.join(UBFC_ROOT, sd, "vid.avi")
        if os.path.isfile(vpath):
            samples.append((vpath, f"UBFC_{sd}"))
    return samples


def collect_african_samples(n=4):
    """Return (video_path, tag) for spread of African participants."""
    import csv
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

    pick_n = min(n, len(rows))
    indices = [int(i * (len(rows) - 1) / (pick_n - 1)) for i in range(pick_n)] if pick_n > 1 else [0]
    return [(rows[i][0], f"African_{rows[i][1]}") for i in indices]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    detector = DNNFaceDetector(conf_threshold=0.5)
    print(f"DNN face detector loaded. Output → {OUT_DIR}\n")

    ubfc_samples = collect_ubfc_samples(n=4)
    african_samples = collect_african_samples(n=4)
    all_samples = ubfc_samples + african_samples

    if not all_samples:
        print("[ERROR] No video samples found.")
        sys.exit(1)

    print(f"Processing {len(all_samples)} videos × {len(FRAME_INDICES)} frames each\n")

    for video_path, tag in all_samples:
        print(f"[{tag}] {video_path}")
        process_video(video_path, tag, detector, OUT_DIR)

    print(f"\nDone. {len(all_samples) * len(FRAME_INDICES)} visualizations saved to:\n  {OUT_DIR}")
    print("\nEach image shows:")
    print("  LEFT:  Original frame with DNN face detection box (cyan)")
    print("  RIGHT: Processed 72×72 frame (standardized) — what the model sees")


if __name__ == "__main__":
    main()

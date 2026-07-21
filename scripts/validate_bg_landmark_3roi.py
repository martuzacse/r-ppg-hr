#!/usr/bin/env python3
"""External validation of the Landmark 3-ROI model (job 947613) on the BG dataset.

BG dataset has iPhone .MOV videos + device HR (bpm) ground truth (no PPG).
Pipeline per video (identical to training preprocessing):
  read frames @30fps -> YOLO5Face landmark 3-ROI crop (9ch, 72x72) -> standardize
  -> chunk(180) -> EfficientPhys inference -> rPPG -> FFT HR.
Then compare estimated HR vs ground-truth HR (MAE, R2, Pearson) + save rPPG plots.

Usage:
  python scripts/validate_bg_landmark_3roi.py [--max_seconds 60] [--n_plots 4]
"""

import argparse
import os
import sys

import cv2
import imageio
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dataset.data_loader.BaseLoader import BaseLoader
from dataset.data_loader.face_detector.YOLO5Face import YOLO5Face
from dataset.face_roi_landmarks import regions_from_landmarks
from dataset.face_roi import crop_region
from dataset.video_io import resize_frame
from evaluation.post_process import _calculate_fft_hr, _calculate_harmonic_fft_hr, _detrend
from scipy.signal import butter, filtfilt

CKPT = os.path.join(
    PROJECT_ROOT,
    "runs/exp_y5f_3roi_lm_hybrid/Mixed-UBFC-African_SizeW72_SizeH72_ClipLength180_"
    "DataTypeStandardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendY5F_"
    "Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse_"
    "RoiModestack_three_landmarks/PreTrainedModels/Mixed_y5f_3roi_lm_hybrid_efficientphys_Epoch28.pth",
)
MANIFEST = os.path.join(PROJECT_ROOT, "preprocessed/BG_validation/bg_manifest.csv")
OUT_DIR = os.path.join(PROJECT_ROOT, "preprocessed/BG_validation")
PLOT_DIR = os.path.join(PROJECT_ROOT, "visualizations/bg_validation")

FS = 30
CHUNK = 180
FRAME_DEPTH = 10


def read_bg_video(path, target_fps=FS, max_out_frames=900, max_dim=960):
    """Read an iPhone .MOV via imageio (handles rotation flag correctly),
    resample native fps -> target_fps, downscale large frames, cap length.
    Returns (T, H, W, 3) uint8 RGB.
    """
    # Decode directly at target_fps (ffmpeg drops frames during decode -> much
    # faster than reading all native 60fps frames). imageio handles the rotation
    # flag correctly, unlike the manual raw-reshape reader.
    try:
        rd = imageio.get_reader(path, "ffmpeg", fps=target_fps)
    except Exception:
        rd = imageio.get_reader(path, "ffmpeg")
    out = []
    for fr in rd:
        fr = np.asarray(fr, dtype=np.uint8)[..., :3]
        h, w = fr.shape[:2]
        if max(h, w) > max_dim:
            s = max_dim / max(h, w)
            fr = cv2.resize(fr, (int(w * s), int(h * s)))
        out.append(fr)
        if len(out) >= max_out_frames:
            break
    rd.close()
    if not out:
        raise ValueError(f"No frames read from {path}")
    return np.stack(out)


def load_model(device, ckpt=None, use_man=None, backbone=None):
    from neural_methods.model.EfficientPhys import EfficientPhys
    sd = torch.load(ckpt or CKPT, map_location=device)
    # strip DataParallel "module." prefix
    sd = { (k[7:] if k.startswith("module.") else k): v for k, v in sd.items() }
    # TS-CAN and DeepPhys share param names (TSM is weightless), so the caller must
    # pass backbone='deepphys' to disambiguate; else auto-detect the appearance branch.
    is_tscan_family = backbone in ("tscan", "deepphys") or \
        any("apperance_conv" in k or "motion_bn" in k for k in sd)
    if is_tscan_family:
        from neural_methods.model.TS_CAN import TSCAN
        use_tsm = (backbone != "deepphys")
        model = TSCAN(in_channels=9, frame_depth=FRAME_DEPTH, img_size=72,
                      use_tsm=use_tsm).to(device)
        model.load_state_dict(sd); model.eval()
        print(f"{'DeepPhys' if not use_tsm else 'TS-CAN'} baseline checkpoint loaded")
        return model
    # Auto-detect Melanin-Adaptive Normalization (MAN heads stored as "man.*").
    if use_man is None:
        use_man = any(k.startswith("man.") for k in sd)
    model = EfficientPhys(
        in_channels=9, frame_depth=FRAME_DEPTH, img_size=72, use_man=use_man
    ).to(device)
    model.load_state_dict(sd)
    model.eval()
    if use_man:
        print("Melanin-Adaptive Normalization (MAN): ENABLED for this checkpoint")
    return model


def infer_clip(model, clip_thwc, device):
    """clip_thwc: (180,72,72,9) standardized float -> (180,) rPPG."""
    x = np.transpose(clip_thwc, (0, 3, 1, 2)).astype(np.float32)  # (D,C,H,W)
    x = torch.from_numpy(x).to(device)
    base_len = FRAME_DEPTH  # single GPU/device
    n = (x.shape[0] // base_len) * base_len
    x = x[:n]
    last = x[-1:].repeat(1, 1, 1, 1)  # append 1 frame (num_of_gpu=1) for torch.diff
    x = torch.cat((x, last), 0)
    with torch.no_grad():
        out = model(x).cpu().numpy().reshape(-1)
    return out[:n]


def estimate_hr(rppg, hr_method="fft"):
    """Diff-normalized rPPG -> HR (bpm), matching evaluation.post_process."""
    sig = _detrend(np.cumsum(rppg), 100)
    b, a = butter(1, [0.6 / FS * 2, 3.3 / FS * 2], btype="bandpass")
    sig = filtfilt(b, a, np.double(sig))
    if hr_method == "harmonic":
        return _calculate_harmonic_fft_hr(sig, fs=FS), sig
    return _calculate_fft_hr(sig, fs=FS), sig


def median_landmark_regions(frames, detector, sample_every=15):
    """Detect landmark ROIs on frames sampled across the clip and return the
    MEDIAN [x,y,w,h] per region. Robust to a bad single frame (e.g. motion at
    the start) and stable over time (no per-frame position jumps). Returns
    (regions_dict, detection_rate) or (None, 0.0) if no face ever found.
    """
    h, w = frames.shape[1], frames.shape[2]
    acc = {"forehead": [], "left_cheek": [], "right_cheek": []}
    n_try = 0
    for i in range(0, len(frames), sample_every):
        n_try += 1
        box, lms = detector.detect_face_landmarks(frames[i][:, :, :3].astype(np.uint8))
        if lms is None:
            continue
        r = regions_from_landmarks(lms, h, w, face_box=box)
        if r is None:
            continue
        for k in acc:
            acc[k].append(r[k])
    if not acc["forehead"]:
        return None, 0.0
    med = {k: list(np.median(np.asarray(v), axis=0).astype(int)) for k, v in acc.items()}
    det_rate = len(acc["forehead"]) / max(1, n_try)
    return med, det_rate


def crop_nine(frames, regions, width=72, height=72):
    """Crop the 3 ROIs from every frame using fixed regions -> (T,72,72,9)."""
    T = frames.shape[0]
    out = np.zeros((T, height, width, 9), dtype=frames.dtype)
    for i in range(T):
        rois = []
        for key in ("forehead", "left_cheek", "right_cheek"):
            patch = crop_region(frames[i], regions[key])
            rois.append(resize_frame(patch, width, height))
        out[i] = np.concatenate(rois, axis=-1)
    return out


def process_video(path, detector, model, device, max_frames, hr_method="fft"):
    frames = read_bg_video(path, target_fps=FS, max_out_frames=max_frames)
    regions, det_rate = median_landmark_regions(frames, detector, sample_every=15)
    if regions is None:
        return None, None, 0.0
    nine = crop_nine(frames, regions)
    nine = BaseLoader.standardized_data(nine.astype(np.float64))  # global z-score (as training)
    n_chunks = nine.shape[0] // CHUNK
    if n_chunks == 0:
        return None, None, det_rate
    preds = [infer_clip(model, nine[i * CHUNK:(i + 1) * CHUNK], device) for i in range(n_chunks)]
    rppg = np.concatenate(preds)
    hr, filt = estimate_hr(rppg, hr_method=hr_method)
    return hr, filt, det_rate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_seconds", type=int, default=60)
    ap.add_argument("--n_plots", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="process only first N videos (smoke test)")
    ap.add_argument("--ckpt", type=str, default=CKPT, help="model checkpoint to validate")
    ap.add_argument("--tag", type=str, default="median", help="output filename suffix")
    ap.add_argument("--hr_method", choices=["fft", "harmonic"], default="fft")
    ap.add_argument("--backbone", default=None, help="tscan|deepphys|None(auto/effphys)")
    args = ap.parse_args()

    os.makedirs(PLOT_DIR, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Checkpoint: {args.ckpt}")
    model = load_model(device, args.ckpt, backbone=args.backbone)
    detector = YOLO5Face("Y5F", device=("cuda:0" if torch.cuda.is_available() else "cpu"))
    print("Model + detector loaded")

    df = pd.read_csv(MANIFEST)
    if args.limit > 0:
        df = df.head(args.limit)
    max_frames = args.max_seconds * FS

    rows = []
    plot_cache = []
    for i, r in df.iterrows():
        path = r["Video path"]
        gt = float(r["HR (bpm)"])
        tag = f"{r['Subject']}_{r['Mode']}_{r['Lighting condition']}".replace(" ", "")
        try:
            hr, filt, det_rate = process_video(path, detector, model, device, max_frames, hr_method=args.hr_method)
        except Exception as e:
            print(f"[{i+1}/{len(df)}] {tag}: FAILED ({e})")
            continue
        if hr is None:
            print(f"[{i+1}/{len(df)}] {tag}: no face/clips")
            continue
        rows.append({"tag": tag, "subject": r["Subject"], "mode": r["Mode"],
                     "lighting": r["Lighting condition"], "gt_hr": gt,
                     "est_hr": round(float(hr), 2), "abs_err": round(abs(hr - gt), 2),
                     "det_rate": round(det_rate, 2)})
        plot_cache.append((tag, filt, gt, hr))
        print(f"[{i+1}/{len(df)}] {tag}: GT={gt:.0f} EST={hr:.1f} |err|={abs(hr-gt):.1f} det={det_rate:.2f}")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT_DIR, f"bg_hr_results_{args.tag}.csv"), index=False)

    # Metrics
    gt = res["gt_hr"].values.astype(float)
    est = res["est_hr"].values.astype(float)
    mae = np.mean(np.abs(est - gt))
    rmse = np.sqrt(np.mean((est - gt) ** 2))
    ss_res = np.sum((gt - est) ** 2)
    ss_tot = np.sum((gt - np.mean(gt)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    pearson = np.corrcoef(gt, est)[0, 1]
    print("\n===== BG EXTERNAL VALIDATION (Landmark 3-ROI, job 947613) =====")
    print(f"videos evaluated: {len(res)}")
    print(f"MAE     : {mae:.3f} bpm")
    print(f"RMSE    : {rmse:.3f} bpm")
    print(f"R2      : {r2:.3f}")
    print(f"Pearson : {pearson:.3f}")

    with open(os.path.join(OUT_DIR, f"bg_metrics_{args.tag}.txt"), "w") as f:
        f.write(f"videos={len(res)}\nMAE={mae:.3f}\nRMSE={rmse:.3f}\nR2={r2:.3f}\nPearson={pearson:.3f}\n")

    # Plots: pick n_plots spread across the error distribution (best, median, etc.)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = sorted(range(len(plot_cache)), key=lambda k: abs(plot_cache[k][3] - plot_cache[k][2]))
    picks = [order[int(p * (len(order) - 1))] for p in np.linspace(0, 0.6, args.n_plots)]
    secs = 10
    fig, axes = plt.subplots(len(picks), 1, figsize=(11, 2.4 * len(picks)))
    if len(picks) == 1:
        axes = [axes]
    for ax, idx in zip(axes, picks):
        tag, filt, g, h = plot_cache[idx]
        seg = filt[:secs * FS]
        seg = (seg - seg.mean()) / (seg.std() + 1e-8)
        t = np.arange(len(seg)) / FS
        ax.plot(t, seg, "r-", lw=1.6, label=f"Estimated rPPG (est HR={h:.1f})")
        ax.set_title(f"{tag}   |   GT HR={g:.0f} bpm,  Est HR={h:.1f} bpm,  |err|={abs(h-g):.1f}",
                     fontsize=10, loc="left")
        ax.set_ylabel("norm amp"); ax.set_xlim(0, secs); ax.grid(alpha=0.3); ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("BG external validation — estimated rPPG (Landmark 3-ROI, job 947613)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(PLOT_DIR, f"bg_estimated_rppg_{args.tag}.png"), dpi=130)
    print(f"\nSaved: {OUT_DIR}/bg_hr_results_{args.tag}.csv")
    print(f"Saved: {PLOT_DIR}/bg_estimated_rppg_{args.tag}.png")


if __name__ == "__main__":
    main()

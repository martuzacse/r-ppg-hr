#!/usr/bin/env python3
"""BG external validation for Multi-View EfficientPhys, with optional Test-Time
Adaptation (AAAI method A+B).

Reuses the validated on-the-fly BG pipeline (raw .MOV -> Y5F median 3-ROI ->
9ch -> standardize -> chunk) from validate_bg_landmark_3roi.py. Adds:
  * multi-view model loading (fused output for HR)
  * --tta: per-video, label-free test-time adaptation that minimizes ONLY the
    multi-view periodicity-consistency + harmonic losses over a tiny param set
    (encoder input-BN affine + fusion weights), then reads HR off the adapted
    fused waveform. No HR labels are used at test time.

Usage:
  python scripts/validate_bg_multiview.py --ckpt <mv.pth> --tag mv        # no TTA
  python scripts/validate_bg_multiview.py --ckpt <mv.pth> --tag mv_tta --tta \
      --tta_steps 10 --tta_lr 1e-3
"""

import argparse
import copy
import os
import sys

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from neural_methods.model.MultiViewEfficientPhys import MultiViewEfficientPhys
from neural_methods.loss.MultiViewLoss import MultiViewConsistencyLoss
from dataset.data_loader.BaseLoader import BaseLoader
from dataset.data_loader.face_detector.YOLO5Face import YOLO5Face
from scripts.validate_bg_landmark_3roi import (
    read_bg_video, median_landmark_regions, crop_nine, estimate_hr, FS, CHUNK, FRAME_DEPTH,
)

MANIFEST = os.path.join(PROJECT_ROOT, "preprocessed/BG_validation/bg_manifest.csv")
OUT_DIR = os.path.join(PROJECT_ROOT, "preprocessed/BG_validation")


def load_mv_model(device, ckpt, backbone=None):
    sd = torch.load(ckpt, map_location=device, weights_only=False)
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    # TS-CAN and DeepPhys share param names; caller passes backbone='deepphys' to
    # disambiguate, else auto-detect the appearance branch (TS-CAN).
    is_tscan_family = backbone in ("tscan", "deepphys") or \
        any("apperance_conv" in k or "motion_bn" in k for k in sd)
    if is_tscan_family:
        from neural_methods.model.MultiViewTSCAN import MultiViewTSCAN
        use_tsm = (backbone != "deepphys")
        model = MultiViewTSCAN(frame_depth=FRAME_DEPTH, img_size=72, use_tsm=use_tsm).to(device)
        print(f"Multi-View {'DeepPhys' if not use_tsm else 'TS-CAN'} checkpoint loaded")
    else:
        model = MultiViewEfficientPhys(frame_depth=FRAME_DEPTH, img_size=72).to(device)
    model.load_state_dict(sd)
    model.eval()
    return model


def _chunk_to_input(chunk_thwc, device):
    """(180,72,72,9) standardized -> (181,9,72,72) with 1 appended frame (num_gpu=1)."""
    x = np.transpose(chunk_thwc, (0, 3, 1, 2)).astype(np.float32)  # (D,C,H,W)
    x = torch.from_numpy(x).to(device)
    n = (x.shape[0] // FRAME_DEPTH) * FRAME_DEPTH
    x = x[:n]
    x = torch.cat((x, x[-1:]), 0)   # append 1 frame for torch.diff (single device)
    return x, n


def tta_adapt(model, chunks, device, steps=10, lr=1e-3,
              w_freq=1.0, w_phase=0.5, w_harm=0.5):
    """Return a copy of `model` adapted to this video's chunks by minimizing the
    label-free multi-view consistency loss over BN-affine + fusion weights only."""
    adapted = copy.deepcopy(model)
    adapted.eval()                                  # BN running stats, dropout off
    for p in adapted.parameters():
        p.requires_grad_(False)
    tune = [adapted.encoder.batch_norm.weight, adapted.encoder.batch_norm.bias,
            adapted.fuse_logits]
    for p in tune:
        p.requires_grad_(True)
    opt = torch.optim.Adam(tune, lr=lr)
    crit = MultiViewConsistencyLoss(fs=FS, w_freq=w_freq, w_phase=w_phase, w_harm=w_harm)
    prepped = [_chunk_to_input(c, device) for c in chunks]
    for _ in range(steps):
        opt.zero_grad()
        losses = []
        for x, n in prepped:
            fused, views = adapted(x, return_views=True)
            trim = (fused.shape[0] // CHUNK) * CHUNK
            if trim == 0:
                continue
            rw = [v[:trim].view(-1, CHUNK) for v in views]
            fw = fused[:trim].view(-1, CHUNK)
            l, _ = crit(rw, fused=fw)
            losses.append(l)
        if not losses:
            break
        loss = torch.stack(losses).mean()
        loss.backward()
        opt.step()
    return adapted


@torch.no_grad()
def infer_fused(model, chunks, device):
    preds = []
    for c in chunks:
        x, n = _chunk_to_input(c, device)
        fused = model(x)              # fused-only default
        preds.append(fused[:n].cpu().numpy().reshape(-1))
    return np.concatenate(preds) if preds else None


def process(path, detector, model, device, max_frames, args):
    frames = read_bg_video(path, target_fps=FS, max_out_frames=max_frames)
    regions, det = median_landmark_regions(frames, detector, sample_every=15)
    if regions is None:
        return None
    nine = crop_nine(frames, regions).astype(np.float64)
    nine = BaseLoader.standardized_data(nine)
    n_chunks = nine.shape[0] // CHUNK
    if n_chunks == 0:
        return None
    chunks = [nine[i * CHUNK:(i + 1) * CHUNK] for i in range(n_chunks)]
    m = model
    if args.tta:
        m = tta_adapt(model, chunks, device, steps=args.tta_steps, lr=args.tta_lr,
                      w_freq=args.w_freq, w_phase=args.w_phase, w_harm=args.w_harm)
    rppg = infer_fused(m, chunks, device)
    if rppg is None:
        return None
    hr, _ = estimate_hr(rppg, hr_method=args.hr_method)
    return float(hr), det


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="mv")
    ap.add_argument("--max_seconds", type=int, default=60)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--hr_method", choices=["fft", "harmonic"], default="fft")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--tta_steps", type=int, default=10)
    ap.add_argument("--tta_lr", type=float, default=1e-3)
    ap.add_argument("--backbone", default=None, help="tscan|deepphys|None(auto/effphys-MV)")
    ap.add_argument("--w_freq", type=float, default=1.0)
    ap.add_argument("--w_phase", type=float, default=0.5)
    ap.add_argument("--w_harm", type=float, default=0.5)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  ckpt: {args.ckpt}  TTA: {args.tta}")
    model = load_mv_model(device, args.ckpt, backbone=args.backbone)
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
            out = process(r["Video path"], detector, model, device, max_frames, args)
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
    mae = np.mean(np.abs(est - gt)); rmse = np.sqrt(np.mean((est - gt) ** 2))
    ss_res = np.sum((gt - est) ** 2); ss_tot = np.sum((gt - gt.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    pear = np.corrcoef(gt, est)[0, 1]
    good = int((np.abs(est - gt) <= 10).sum())
    print("\n===== BG EXTERNAL VALIDATION (Multi-View{}) =====".format(" + TTA" if args.tta else ""))
    print(f"videos={len(res)}  MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.3f}  "
          f"Pearson={pear:.3f}  good(<=10)={good}/{len(res)}  robustMAE={np.median(np.abs(est-gt)):.2f}")
    with open(os.path.join(OUT_DIR, f"bg_metrics_{args.tag}.txt"), "w") as f:
        f.write(f"videos={len(res)}\nMAE={mae:.3f}\nRMSE={rmse:.3f}\nR2={r2:.3f}\n"
                f"Pearson={pear:.3f}\ngood={good}\nrobustMAE={np.median(np.abs(est-gt)):.3f}\n")
    print(f"Saved: bg_metrics_{args.tag}.txt")


if __name__ == "__main__":
    main()

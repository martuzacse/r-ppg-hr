#!/usr/bin/env python3
"""Post-training weight quantization sweep for edge deployment.

Evaluates each trained baseline backbone (EfficientPhys / TS-CAN / DeepPhys /
PhysNet) on the BG external set at bit-widths 32, 16, 8, 6, 4, 3, 2, measuring how
far weights can be compressed before cross-dataset HR accuracy degrades.

Method: symmetric per-output-channel weight-only fake quantization applied to all
Conv/Linear weights (BatchNorm + activations kept in fp32). 32-bit = fp32 reference,
16-bit = fp16 cast. This is standard PTQ (no calibration data, no fine-tuning) and
is the realistic knob for on-device (mobile/edge) deployment.

Videos are preprocessed ONCE (the expensive YOLO5Face + crop stage) and cached as
9-channel standardized 180-frame chunks; only the cheap forward pass is repeated
per bit-width.

Usage:
  python scripts/quantize_sweep.py --backbone efficientphys --ckpt <fp32.pth> \
      --bits 32,16,8,6,4,3,2 --tag efficientphys
"""

import argparse
import copy
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dataset.data_loader.BaseLoader import BaseLoader
from dataset.data_loader.face_detector.YOLO5Face import YOLO5Face
from scripts.validate_bg_landmark_3roi import (
    read_bg_video, median_landmark_regions, crop_nine, estimate_hr,
    infer_clip, load_model as load_frame_model, FS, CHUNK,
)

MANIFEST = os.path.join(PROJECT_ROOT, "preprocessed/BG_validation/bg_manifest.csv")
OUT_DIR = os.path.join(PROJECT_ROOT, "preprocessed/BG_validation")
FRAME_BACKBONES = ("efficientphys", "tscan", "deepphys")


# ---------------------------------------------------------------- quantization
def fake_quant_weight(w, bits):
    """Symmetric per-output-channel weight fake-quant to `bits`.
    bits>=32 -> identity (fp32). bits==16 -> fp16 round-trip.
    """
    if bits >= 32:
        return w
    if bits == 16:
        return w.half().float()
    qmax = (1 << (bits - 1)) - 1          # e.g. 8b->127, 4b->7, 2b->1 (ternary)
    qmax = max(qmax, 1)
    flat = w.reshape(w.shape[0], -1)
    scale = flat.abs().amax(dim=1, keepdim=True) / qmax
    scale = torch.clamp(scale, min=1e-12)
    q = torch.clamp(torch.round(flat / scale), -qmax, qmax)
    return (q * scale).reshape(w.shape)


def quantize_model(model, bits):
    """Return a deep copy with all Conv/Linear weights fake-quantized to `bits`."""
    qm = copy.deepcopy(model)
    with torch.no_grad():
        for m in qm.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)):
                m.weight.copy_(fake_quant_weight(m.weight.data, bits))
    return qm


def model_size_mb(model, bits):
    """Theoretical stored size: Conv/Linear weights at `bits`, everything else fp32."""
    quant_bits, other_bits = 0, 0
    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)):
            quant_bits += m.weight.numel() * (32 if bits >= 32 else bits)
            if m.bias is not None:
                other_bits += m.bias.numel() * 32
    # params not in quantized layers (BN etc.)
    quant_ids = {id(m.weight) for m in model.modules()
                 if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear))}
    for p in model.parameters():
        if id(p) not in quant_ids:
            other_bits += p.numel() * 32
    return (quant_bits + other_bits) / 8 / 1e6


# ------------------------------------------------------------------- inference
def infer_physnet(model, chunks, device):
    preds = []
    with torch.no_grad():
        for c in chunks:
            x = np.transpose(c, (3, 0, 1, 2))[None].astype(np.float32)
            y = model(torch.from_numpy(x).to(device))
            preds.append(y.cpu().numpy().reshape(-1))
    return np.concatenate(preds)


def eval_hr(model, cached, backbone, device):
    """cached: list of (gt_hr, chunks). Returns arrays (gt, est)."""
    gts, ests = [], []
    for gt, chunks in cached:
        if backbone == "physnet":
            rppg = infer_physnet(model, chunks, device)
        else:
            rppg = np.concatenate([infer_clip(model, c, device) for c in chunks])
        hr, _ = estimate_hr(rppg, hr_method="fft")
        gts.append(gt); ests.append(float(hr))
    return np.asarray(gts), np.asarray(ests)


def metrics(gt, est):
    mae = float(np.mean(np.abs(est - gt)))
    rmse = float(np.sqrt(np.mean((est - gt) ** 2)))
    ss_res = np.sum((gt - est) ** 2); ss_tot = np.sum((gt - gt.mean()) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    pear = float(np.corrcoef(gt, est)[0, 1])
    good = int((np.abs(est - gt) <= 10).sum())
    return dict(MAE=round(mae, 3), RMSE=round(rmse, 3), R2=round(r2, 3),
                Pearson=round(pear, 3), good=good, n=len(gt))


# ------------------------------------------------------------------------ main
def build_cache(df, detector, max_frames):
    """Preprocess every BG video ONCE -> [(gt_hr, [chunk,...]), ...]."""
    cached = []
    for i, r in df.iterrows():
        gt = float(r["HR (bpm)"])
        tag = f"{r['Subject']}_{r['Mode']}_{r['Lighting condition']}".replace(" ", "")
        try:
            frames = read_bg_video(r["Video path"], target_fps=FS, max_out_frames=max_frames)
            regions, det = median_landmark_regions(frames, detector, sample_every=15)
            if regions is None:
                print(f"[{i+1}/{len(df)}] {tag}: no face"); continue
            nine = BaseLoader.standardized_data(crop_nine(frames, regions).astype(np.float64))
            n = nine.shape[0] // CHUNK
            if n == 0:
                print(f"[{i+1}/{len(df)}] {tag}: no full clip"); continue
            chunks = [nine[k * CHUNK:(k + 1) * CHUNK] for k in range(n)]
            cached.append((gt, chunks))
            print(f"[{i+1}/{len(df)}] {tag}: cached {n} clip(s) det={det:.2f}")
        except Exception as e:
            print(f"[{i+1}/{len(df)}] {tag}: FAILED ({e})")
    return cached


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True,
                    choices=["efficientphys", "tscan", "deepphys", "physnet"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bits", default="32,16,8,6,4,3,2")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--max_seconds", type=int, default=60)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    tag = args.tag or args.backbone
    bits_list = [int(b) for b in args.bits.split(",")]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  backbone: {args.backbone}  ckpt: {args.ckpt}")

    # fp32 model
    if args.backbone == "physnet":
        from scripts.validate_bg_physnet import load_model as load_pn
        fp_model = load_pn(device, args.ckpt)
    else:
        fp_model = load_frame_model(device, args.ckpt, backbone=args.backbone)
    fp_model.eval()

    detector = YOLO5Face("Y5F", device=("cuda:0" if torch.cuda.is_available() else "cpu"))
    df = pd.read_csv(MANIFEST)
    if args.limit > 0:
        df = df.head(args.limit)
    print(f"Preprocessing {len(df)} BG videos once (cache)...")
    cached = build_cache(df, detector, args.max_seconds * FS)
    print(f"Cached {len(cached)} videos.\n")

    rows = []
    base_mae = None
    for b in bits_list:
        qmodel = quantize_model(fp_model, b) if b < 32 else fp_model
        gt, est = eval_hr(qmodel, cached, args.backbone, device)
        m = metrics(gt, est)
        m["bits"] = b
        m["size_MB"] = round(model_size_mb(fp_model, b), 3)
        if b == 32:
            base_mae = m["MAE"]
        m["dMAE_vs_fp32"] = round(m["MAE"] - base_mae, 3) if base_mae is not None else None
        rows.append(m)
        print(f"[{args.backbone} @ {b:2d}-bit]  MAE={m['MAE']:.3f}  RMSE={m['RMSE']:.3f}  "
              f"R2={m['R2']:.3f}  good={m['good']}/{m['n']}  size={m['size_MB']:.2f}MB  "
              f"dMAE={m['dMAE_vs_fp32']}")
        if b < 32:
            del qmodel; torch.cuda.empty_cache()

    out = pd.DataFrame(rows)[["bits", "size_MB", "MAE", "dMAE_vs_fp32", "RMSE",
                              "R2", "Pearson", "good", "n"]]
    csv_path = os.path.join(OUT_DIR, f"quant_sweep_{tag}.csv")
    out.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

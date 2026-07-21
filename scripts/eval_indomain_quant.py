#!/usr/bin/env python3
"""In-domain (UBFC + African) test evaluation, per-dataset, with a quantization
sweep — the within-domain analogue of quantize_sweep.py (which does BG).

Replicates the rPPG-Toolbox test metric EXACTLY: for each test video, chunk
predictions are concatenated in order and one HR is computed per video via
calculate_metric_per_video (FFT, diff-flag cumsum, Butterworth 0.6-3.3 Hz). Videos
are split into UBFC (light) and African (dark) subsets so per-dataset MAE/RMSE/
Pearson/R2 are reported. At 32-bit this reproduces the headline in-domain numbers;
lower bit-widths give the on-device accuracy/size trade-off per dataset.

Method (same as quantize_sweep.py): symmetric per-output-channel weight-only PTQ on
all Conv/Linear weights; 32=fp32 ref, 16=fp16.

Usage:
  python scripts/eval_indomain_quant.py --backbone efficientphys \
      --ckpt <fp32.pth> --bits 32,16,8,6,4,3,2 --tag efficientphys
"""

import argparse
import os
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.post_process import calculate_metric_per_video
from scripts.validate_bg_landmark_3roi import infer_clip, load_model as load_frame_model, FS
from scripts.quantize_sweep import quantize_model, model_size_mb, infer_physnet

TEST_LIST = os.path.join(
    PROJECT_ROOT,
    "preprocessed/Mixed_UBFC_African_Y5F_3ROI_LM/DataFileLists_videos/mixed_test.csv")
OUT_DIR = os.path.join(PROJECT_ROOT, "preprocessed/BG_validation")
_VIDRE = re.compile(r"(.+)_input(\d+)\.npy$")


def group_videos(csv_path):
    """-> {dataset: {videoid: [(chunk_idx, input_path, label_path), ...]}}."""
    df = pd.read_csv(csv_path)
    col = df.columns[0]
    videos = defaultdict(lambda: defaultdict(list))
    for p in df[col].astype(str):
        p = p.strip()
        b = os.path.basename(p)
        m = _VIDRE.match(b)
        if not m:
            continue
        vid, idx = m.group(1), int(m.group(2))
        ds = "UBFC" if "UBFC" in p else "African"
        videos[ds][vid].append((idx, p, p.replace("_input", "_label")))
    for ds in videos:
        for vid in videos[ds]:
            videos[ds][vid].sort(key=lambda t: t[0])
    return videos


def infer_video(model, chunks_in, backbone, device):
    """chunks_in: list of (180,72,72,9) -> concatenated prediction waveform."""
    if backbone == "physnet":
        return infer_physnet(model, chunks_in, device)
    return np.concatenate([infer_clip(model, c, device) for c in chunks_in])


def metrics(gt, est):
    gt, est = np.asarray(gt), np.asarray(est)
    mae = float(np.mean(np.abs(est - gt)))
    rmse = float(np.sqrt(np.mean((est - gt) ** 2)))
    ss_res = np.sum((gt - est) ** 2); ss_tot = np.sum((gt - gt.mean()) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    pear = float(np.corrcoef(gt, est)[0, 1]) if len(gt) > 1 else float("nan")
    return dict(MAE=round(mae, 3), RMSE=round(rmse, 3), R2=round(r2, 3),
                Pearson=round(pear, 3), n_videos=len(gt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True,
                    choices=["efficientphys", "tscan", "deepphys", "physnet"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bits", default="32,16,8,6,4,3,2")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no_aggregate", action="store_true",
                    help="skip writing indomain_quant_<tag>.csv (per-video dump only)")
    args = ap.parse_args()
    tag = args.tag or args.backbone
    bits_list = [int(b) for b in args.bits.split(",")]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  backbone: {args.backbone}  ckpt: {args.ckpt}")

    if args.backbone == "physnet":
        from scripts.validate_bg_physnet import load_model as load_pn
        fp_model = load_pn(device, args.ckpt)
    else:
        fp_model = load_frame_model(device, args.ckpt, backbone=args.backbone)
    fp_model.eval()

    # Pre-build one quantized model per bit-width (small nets; keeps clips loaded once).
    qmodels = {b: (fp_model if b >= 32 else quantize_model(fp_model, b)) for b in bits_list}
    sizes = {b: round(model_size_mb(fp_model, b), 3) for b in bits_list}

    videos = group_videos(TEST_LIST)
    n_ub = len(videos["UBFC"]); n_af = len(videos["African"])
    print(f"Test videos: UBFC={n_ub}  African={n_af}")

    # collectors[(bits, dataset)] = ([gt_hr...], [pred_hr...])
    coll = {(b, ds): ([], []) for b in bits_list for ds in ("UBFC", "African")}
    pervideo = []  # fp32 per-video rows for Fitzpatrick / video-type breakdown

    for ds in ("UBFC", "African"):
        for vi, (vid, items) in enumerate(sorted(videos[ds].items())):
            chunks_in, chunks_lb = [], []
            for _, ip, lp in items:
                chunks_in.append(np.load(ip))            # (180,72,72,9)
                chunks_lb.append(np.load(lp).reshape(-1))
            label_sig = np.concatenate(chunks_lb)
            for b in bits_list:
                with torch.no_grad():
                    pred = infer_video(qmodels[b], chunks_in, args.backbone, device)
                L = min(len(pred), len(label_sig))
                hr_label, hr_pred, _, _ = calculate_metric_per_video(
                    pred[:L], label_sig[:L], fs=FS, diff_flag=True, hr_method="FFT")
                coll[(b, ds)][0].append(hr_label)
                coll[(b, ds)][1].append(hr_pred)
                if b == 32:
                    pervideo.append(dict(backbone=args.backbone, videoid=vid, dataset=ds,
                                         gt_hr=round(hr_label, 2), pred_hr=round(hr_pred, 2),
                                         abs_err=round(abs(hr_pred - hr_label), 2)))
            if (vi + 1) % 20 == 0 or vi + 1 == len(videos[ds]):
                print(f"  {ds}: {vi+1}/{len(videos[ds])} videos done")

    if pervideo:
        pv_path = os.path.join(OUT_DIR, f"indomain_pervideo_{tag}.csv")
        pd.DataFrame(pervideo).to_csv(pv_path, index=False)
        print(f"Saved per-video: {pv_path}")

    rows = []
    base = {}
    for b in bits_list:
        for ds in ("UBFC", "African"):
            gt, est = coll[(b, ds)]
            m = metrics(gt, est); m["bits"] = b; m["dataset"] = ds
            m["size_MB"] = sizes[b]
            if b == 32:
                base[ds] = m["MAE"]
            m["dMAE_vs_fp32"] = round(m["MAE"] - base.get(ds, m["MAE"]), 3)
            rows.append(m)
        # combined (all videos, weighted) for cross-check vs headline
        gt = coll[(b, "UBFC")][0] + coll[(b, "African")][0]
        est = coll[(b, "UBFC")][1] + coll[(b, "African")][1]
        mc = metrics(gt, est); mc["bits"] = b; mc["dataset"] = "ALL"; mc["size_MB"] = sizes[b]
        if b == 32:
            base["ALL"] = mc["MAE"]
        mc["dMAE_vs_fp32"] = round(mc["MAE"] - base["ALL"], 3)
        rows.append(mc)
        print(f"[{args.backbone} @ {b:2d}b] "
              f"UBFC MAE={dict((r['dataset'],r['MAE']) for r in rows if r['bits']==b)['UBFC']:.3f}  "
              f"African MAE={dict((r['dataset'],r['MAE']) for r in rows if r['bits']==b)['African']:.3f}  "
              f"ALL MAE={mc['MAE']:.3f}  size={sizes[b]:.2f}MB")

    out = pd.DataFrame(rows)[["bits", "dataset", "size_MB", "MAE", "dMAE_vs_fp32",
                              "RMSE", "R2", "Pearson", "n_videos"]]
    if not args.no_aggregate:
        csv_path = os.path.join(OUT_DIR, f"indomain_quant_{tag}.csv")
        out.to_csv(csv_path, index=False)
        print(f"\nSaved: {csv_path}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

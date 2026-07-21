#!/usr/bin/env python3
"""rPPG SIGNAL-fidelity metrics (the paper's primary quantity): how well the
generated pulse waveform matches ground-truth PPG, independent of the downstream
HR read-out.

Per within-domain test video (UBFC + African, which have GT PPG), we report:
  * SNR (dB)  : frequency-domain pulse signal-to-noise ratio
  * MACC      : maximum amplitude of cross-correlation to GT PPG (0-1), a
                sign-invariant waveform-morphology score (handles pulse inversion)
Both come from evaluation.post_process.calculate_metric_per_video.

Sources: saved toolbox test pickles for the frame backbones (faithful); direct
per-video inference for PhysNet (no saved pickle, no frame-diff boundary issue).
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.post_process import calculate_metric_per_video
import scripts.breakdown_results as B
from scripts.eval_indomain_quant import group_videos, infer_video

OUT = os.path.join(PROJECT_ROOT, "paper/signal_quality.csv")


def from_pickle(cfg):
    pk = B.find_pickle(cfg["run"], cfg["pat"])
    d = pickle.load(open(pk, "rb"))
    pred, lab = d["predictions"], d["labels"]
    snr, macc = [], []
    for vid in pred:
        p = B.reform(pred[vid]); l = B.reform(lab[vid]); L = min(len(p), len(l))
        _, _, S, mc = calculate_metric_per_video(p[:L], l[:L], fs=d.get("fs", 30),
                                                 diff_flag=True, hr_method="FFT")
        snr.append(S); macc.append(mc)
    return snr, macc


def from_inference(backbone, ckpt):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if backbone == "physnet":
        from scripts.validate_bg_physnet import load_model as load_pn
        model = load_pn(device, ckpt)
    else:
        from scripts.validate_bg_landmark_3roi import load_model as load_fr
        model = load_fr(device, ckpt, backbone=backbone)
    model.eval()
    videos = group_videos(os.path.join(
        PROJECT_ROOT, "preprocessed/Mixed_UBFC_African_Y5F_3ROI_LM/"
        "DataFileLists_videos/mixed_test.csv"))
    snr, macc = [], []
    for ds in ("UBFC", "African"):
        for vid, items in sorted(videos[ds].items()):
            ci = [np.load(ip) for _, ip, _ in items]
            lb = np.concatenate([np.load(lp).reshape(-1) for _, _, lp in items])
            with torch.no_grad():
                pr = infer_video(model, ci, backbone, device)
            L = min(len(pr), len(lb))
            _, _, S, mc = calculate_metric_per_video(pr[:L], lb[:L], fs=30,
                                                     diff_flag=True, hr_method="FFT")
            snr.append(S); macc.append(mc)
    return snr, macc


def main():
    D = ("Mixed-UBFC-African_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_"
         "DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendY5F_Large_boxTrue_"
         "Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse_"
         "RoiModestack_three_landmarks/PreTrainedModels")
    physnet_ckpt = os.path.join(PROJECT_ROOT, "runs/exp_physnet_baseline", D,
                                "PhysNet_baseline_Epoch29.pth")
    rows = []
    for bk, cfg in B.BACKBONES.items():
        if cfg["pat"] and B.find_pickle(cfg["run"], cfg["pat"]):
            snr, macc = from_pickle(cfg)
        elif bk == "PhysNet":
            snr, macc = from_inference("physnet", physnet_ckpt)
        else:
            print("skip", bk); continue
        rows.append(dict(backbone=bk, SNR_dB=round(float(np.mean(snr)), 2),
                         MACC=round(float(np.mean(macc)), 3), n=len(snr)))
        print(f"{bk:14s} SNR={np.mean(snr):5.2f} dB  MACC={np.mean(macc):.3f}  n={len(snr)}")
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("Saved:", OUT)


if __name__ == "__main__":
    main()

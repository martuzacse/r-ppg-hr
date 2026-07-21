#!/usr/bin/env python3
"""Hero Figure 1: fidelity of the GENERATED rPPG pulse.

For the best generator (PhysNet), on one light (UBFC) and one dark (African) test
subject, show that the generated waveform matches ground-truth PPG in both:
  * morphology  (time domain, top row)  -> annotate MACC
  * rate        (power spectrum, bottom) -> annotate est vs GT HR

Clean, large panels; generated = blue, GT PPG = gray. Vector PDF + PNG.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, welch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.post_process import _detrend, _calculate_fft_hr, _compute_macc
from scripts.eval_indomain_quant import group_videos, infer_video

FS = 30
OUT = os.path.join(PROJECT_ROOT, "paper/figs/fig_waveforms")
GEN, GT = "#2a78d6", "#8a8a86"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"

# representative subjects (typical, not cherry-picked extremes)
PICK = {"UBFC": "subject12", "African": "MU_024e3cba3a9946ddbb712b9c43e9b8f9_s1_IMG_1454"}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "font.family": "DejaVu Sans",
})


def pulse(sig):
    """DiffNormalized -> filtered, z-normed pulse waveform."""
    s = _detrend(np.cumsum(sig), 100)
    b, a = butter(1, [0.6 / FS * 2, 3.3 / FS * 2], btype="bandpass")
    s = filtfilt(b, a, np.double(s))
    return (s - s.mean()) / (s.std() + 1e-8)


def load_ppysnet():
    import torch
    from scripts.validate_bg_physnet import load_model
    D = ("Mixed-UBFC-African_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_"
         "DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendY5F_Large_boxTrue_"
         "Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse_"
         "RoiModestack_three_landmarks/PreTrainedModels")
    ck = os.path.join(PROJECT_ROOT, "runs/exp_physnet_baseline", D, "PhysNet_baseline_Epoch29.pth")
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return load_model(dev, ck), dev


def get_waveforms(model, dev, items):
    """items: [(idx, input_path, label_path)] -> (gen_pulse, gt_pulse) raw diff signals."""
    ci = [np.load(ip) for _, ip, _ in items]
    lb = np.concatenate([np.load(lp).reshape(-1) for _, _, lp in items])
    import torch
    with torch.no_grad():
        gen = infer_video(model, ci, "physnet", dev)
    L = min(len(gen), len(lb))
    return gen[:L], lb[:L]


def main():
    model, dev = load_ppysnet()
    videos = group_videos(os.path.join(
        PROJECT_ROOT, "preprocessed/Mixed_UBFC_African_Y5F_3ROI_LM/"
        "DataFileLists_videos/mixed_test.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 4.5))
    cols = [("UBFC", "UBFC — light skin (Fitz. II–III)"),
            ("African", "African — dark skin (Fitz. III–VI)")]
    secs = 8
    leg_handles = None
    for j, (ds, title) in enumerate(cols):
        vid = PICK[ds]
        if vid not in videos[ds]:
            vid = sorted(videos[ds])[0]
        gen_raw, gt_raw = get_waveforms(model, dev, videos[ds][vid])
        macc = _compute_macc(_detrend(np.cumsum(gen_raw), 100),
                             _detrend(np.cumsum(gt_raw), 100))
        g, t = pulse(gen_raw), pulse(gt_raw)
        hr_g, hr_t = _calculate_fft_hr(g, fs=FS), _calculate_fft_hr(t, fs=FS)

        # --- time (morphology) ---
        ax = axes[0][j]
        n = secs * FS
        tt = np.arange(n) / FS
        ax.plot(tt, t[:n], color=GT, lw=2.6, label="Ground-truth PPG", zorder=1)
        ax.plot(tt, g[:n], color=GEN, lw=1.6, label="Generated rPPG", zorder=2)
        ax.set_title(title, fontsize=9.5, color=INK)
        ax.set_xlim(0, secs); ax.set_yticks([])
        ax.text(0.02, 0.04, f"MACC = {macc:.2f}", transform=ax.transAxes, fontsize=8.5,
                color=INK, va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GRID, lw=0.6))
        if leg_handles is None:
            leg_handles = list(ax.get_lines()[:2])  # plotted order: GT (gray), then generated (blue)
        if j == 0:
            ax.set_ylabel("waveform\n(norm.)", fontsize=8.5)

        # --- frequency (rate) ---
        ax = axes[1][j]
        for sig, c, lw, z in ((t, GT, 2.6, 1), (g, GEN, 1.6, 2)):
            f, p = welch(sig, fs=FS, nperseg=min(256, len(sig)))
            band = (f >= 0.5) & (f <= 4.0)
            ax.plot(f[band] * 60, p[band] / p[band].max(), color=c, lw=lw, zorder=z)
        ax.axvline(hr_t, color=GT, ls=":", lw=1.2)
        ax.axvline(hr_g, color=GEN, ls="--", lw=1.2)
        ax.set_xlim(30, 180); ax.set_yticks([])
        ax.set_xlabel("heart rate (bpm)", fontsize=8.5)
        ax.text(0.98, 0.92, f"HR: gen {hr_g:.0f}  |  GT {hr_t:.0f}", transform=ax.transAxes,
                fontsize=8.5, color=INK, ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GRID, lw=0.6))
        if j == 0:
            ax.set_ylabel("power spectrum\n(norm.)", fontsize=8.5)
        ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)

    fig.legend(leg_handles, ["Ground-truth PPG", "Generated rPPG (PhysNet, 3-ROI)"],
               frameon=False, fontsize=9, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.005), handlelength=1.6, columnspacing=1.6)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}.{ext}")
    print("saved", OUT + ".pdf/.png")


if __name__ == "__main__":
    main()

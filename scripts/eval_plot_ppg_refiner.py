#!/usr/bin/env python3
"""Evaluate PPG refiner on held-out pilot subjects; plot rPPG vs recon vs GT."""

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from evaluation.post_process import _calculate_SNR, calculate_metric_per_video
from neural_methods.model.PPGRefiner import PPGRefiner1D
from scripts.ppg_refiner_utils import (
    AFRICAN_PICKLE,
    UBFC_CROSS_PICKLE,
    load_all_subjects,
    split_subjects_balanced,
    window_subject,
)


def load_checkpoint(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    base = ckpt.get("base_channels", 32)
    gen = PPGRefiner1D(base_channels=base).to(device)
    gen.load_state_dict(ckpt["generator"])
    gen.eval()
    return gen, ckpt


@torch.no_grad()
def refine_windows(gen, pairs, device):
    """Run refiner on list of (pred_z, label_z) window pairs."""
    recons, preds_z, labels_z = [], [], []
    for p, g in pairs:
        tin = torch.tensor(p, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
        out = gen(tin).squeeze().cpu().numpy()
        recons.append(out)
        preds_z.append(p)
        labels_z.append(g)
    return labels_z, preds_z, recons


@torch.no_grad()
def refine_subject(gen, pred_signal, label_signal, window_len, device):
    """Windowed z-score inference; stitch recon windows."""
    pairs = window_subject(pred_signal, label_signal, window_len, zscore_windows=True)
    if not pairs:
        return np.array([]), np.array([]), np.array([])
    labels_z, preds_z, recons = refine_windows(gen, pairs, device)
    return (
        np.concatenate(labels_z),
        np.concatenate(preds_z),
        np.concatenate(recons),
    )


def pick_window_indices(n_windows, n_panels):
    """Spread n_panels indices across available windows."""
    if n_windows <= 0:
        return []
    if n_panels >= n_windows:
        return list(range(n_windows))
    if n_panels == 1:
        return [n_windows // 2]
    return [int(round(i * (n_windows - 1) / (n_panels - 1))) for i in range(n_panels)]


def short_label(subj, max_len=36):
    s = str(subj)
    return s[-max_len:] if len(s) > max_len else s


def hr_and_snr(pred, label, diff_flag, fs):
    gt_hr, pred_hr, _, _ = calculate_metric_per_video(
        pred, label, diff_flag=diff_flag, fs=fs, hr_method="FFT"
    )
    snr = float(_calculate_SNR(pred, gt_hr, fs=fs))
    return float(gt_hr), float(pred_hr), snr


def _plot_waveform_panel(ax, t, gt, est, recon, title, fs, show_legend=False):
    ax.plot(t, gt, color="#1f77b4", lw=1.8, label="Ground truth PPG")
    ax.plot(t, est, color="#d62728", lw=1.8, alpha=0.9, label="Estimated rPPG")
    ax.plot(t, recon, color="#2ca02c", lw=1.8, alpha=0.9, label="Reconstructed PPG")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_ylabel("Amplitude", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(True, alpha=0.35)
    if show_legend:
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)


def _plot_spectrum_panel(ax, gt, est, recon, fs, hr_gt=None):
    def spectrum(sig):
        sig = sig - np.mean(sig)
        freqs = np.fft.rfftfreq(len(sig), d=1.0 / fs)
        return freqs, np.abs(np.fft.rfft(sig))

    for sig, color, lbl in [
        (gt, "#1f77b4", "GT"),
        (est, "#d62728", "rPPG"),
        (recon, "#2ca02c", "Recon"),
    ]:
        f, m = spectrum(sig)
        ax.plot(f, m, color=color, lw=1.5, alpha=0.9, label=lbl)
    ax.set_xlim(0.5, 2.5)
    ax.set_xlabel("Frequency (Hz)", fontsize=9)
    ax.set_ylabel("|FFT|", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(True, alpha=0.35)
    if hr_gt is not None:
        ax.axvline(hr_gt / 60.0, color="#1f77b4", ls="--", lw=1.0, alpha=0.6)
    ax.legend(loc="upper right", fontsize=7)


def plot_subject_segment_panels(
    out_dir,
    subj,
    domain,
    pairs,
    recons,
    window_indices,
    fs,
    window_len,
    metrics_row=None,
):
    """Multi-panel figure: one 6 s window per panel (no stitch artifacts)."""
    safe = subj.replace("/", "_")[:80]
    n = len(window_indices)
    ncols = 2
    nrows = (n + ncols - 1) // ncols

    # --- Waveform grid ---
    fig_w, axes_w = plt.subplots(nrows, ncols, figsize=(14, 3.2 * nrows), squeeze=False)
    t_win = np.arange(window_len) / fs
    for i, widx in enumerate(window_indices):
        r, c = divmod(i, ncols)
        ax = axes_w[r][c]
        g, p = pairs[widx]
        rec = recons[widx]
        t0 = widx * window_len / fs
        title = f"Window {widx}  ({t0:.0f}–{t0 + window_len/fs:.0f} s)"
        _plot_waveform_panel(
            ax, t_win, g, p, rec, title, fs, show_legend=(i == 0)
        )
    for j in range(n, nrows * ncols):
        r, c = divmod(j, ncols)
        axes_w[r][c].axis("off")

    hr_note = ""
    if metrics_row:
        hr_note = (
            f"  |  GT HR={metrics_row['gt_hr']:.0f} bpm  "
            f"est={metrics_row['estimate_hr']:.0f}  recon={metrics_row['reconstructed_hr']:.0f}"
        )
    fig_w.suptitle(
        f"{domain.upper()} — {short_label(subj)}{hr_note}",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig_w.tight_layout()
    path_w = os.path.join(out_dir, f"{safe}_waveform_segments.png")
    fig_w.savefig(path_w, dpi=160, bbox_inches="tight")
    plt.close(fig_w)

    # --- Spectrum grid (same windows) ---
    fig_s, axes_s = plt.subplots(nrows, ncols, figsize=(14, 3.0 * nrows), squeeze=False)
    hr_gt = metrics_row["gt_hr"] / 60.0 if metrics_row else None
    for i, widx in enumerate(window_indices):
        r, c = divmod(i, ncols)
        ax = axes_s[r][c]
        g, p = pairs[widx]
        rec = recons[widx]
        t0 = widx * window_len / fs
        ax.set_title(f"Spectrum — window {widx} ({t0:.0f} s)", fontsize=10)
        _plot_spectrum_panel(ax, g, p, rec, fs, hr_gt=hr_gt)
    for j in range(n, nrows * ncols):
        r, c = divmod(j, ncols)
        axes_s[r][c].axis("off")
    fig_s.suptitle(f"{domain.upper()} — {short_label(subj)} — pulse band (0.5–2.5 Hz)", fontsize=12, y=1.01)
    fig_s.tight_layout()
    path_s = os.path.join(out_dir, f"{safe}_spectrum_segments.png")
    fig_s.savefig(path_s, dpi=160, bbox_inches="tight")
    plt.close(fig_s)

    # --- Individual segment PNGs (one window each, large) ---
    paths_ind = []
    for widx in window_indices:
        g, p = pairs[widx]
        rec = recons[widx]
        t0 = widx * window_len / fs
        fig, axes = plt.subplots(1, 2, figsize=(14, 3.5))
        _plot_waveform_panel(
            axes[0],
            t_win,
            g,
            p,
            rec,
            f"Waveform  {t0:.0f}–{t0 + window_len/fs:.0f} s",
            fs,
            show_legend=True,
        )
        axes[1].set_title("Spectrum (pulse band)", fontsize=10)
        _plot_spectrum_panel(axes[1], g, p, rec, fs, hr_gt=hr_gt)
        fig.suptitle(f"{domain} | {short_label(subj)} | segment {widx}", fontsize=11, y=1.02)
        fig.tight_layout()
        pth = os.path.join(out_dir, f"{safe}_seg{widx:02d}.png")
        fig.savefig(pth, dpi=160, bbox_inches="tight")
        plt.close(fig)
        paths_ind.append(pth)

    return path_w, path_s, paths_ind


def plot_domain_comparison(out_dir, examples, fs, window_len):
    """One figure: 2 African + 2 UBFC, single window each."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    t_win = np.arange(window_len) / fs
    for ax, ex in zip(axes.flatten(), examples):
        g, p, rec = ex["gt"], ex["est"], ex["recon"]
        _plot_waveform_panel(
            ax,
            t_win,
            g,
            p,
            rec,
            f"{ex['domain'].upper()} — {short_label(ex['subj'])} (win {ex['widx']})",
            fs,
            show_legend=True,
        )
    fig.suptitle(
        "PPG refiner pilot — 6 s snapshots (GT vs rPPG vs reconstructed)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    path = os.path.join(out_dir, "comparison_african_vs_ubfc_4panels.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def summarize_domain(rows, domain):
    sub = [r for r in rows if r["domain"] == domain]
    if not sub:
        return {}
    out = {"domain": domain, "n": len(sub)}
    for stage in ("estimate", "reconstructed"):
        err = [abs(r[f"{stage}_hr"] - r["gt_hr"]) for r in sub]
        out[f"{stage}_hr_mae"] = float(np.mean(err))
        out[f"{stage}_snr_mean"] = float(np.mean([r[f"{stage}_snr"] for r in sub]))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        default=os.path.join(PROJECT_ROOT, "runs/exp_ppg_refiner/ppg_refiner.pth"),
    )
    parser.add_argument("--african_pickle", default=AFRICAN_PICKLE)
    parser.add_argument("--ubfc_pickle", default=UBFC_CROSS_PICKLE)
    parser.add_argument("--out_dir", default=os.path.join(PROJECT_ROOT, "runs/exp_ppg_refiner"))
    parser.add_argument("--pilot_per_domain", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--n_segments",
        type=int,
        default=4,
        help="Number of 6 s windows to plot per subject (spread across session)",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    gen, ckpt = load_checkpoint(args.ckpt, device)
    window_len = int(ckpt.get("window_len", 180))

    split_path = os.path.join(args.out_dir, "split.json")
    if os.path.isfile(split_path):
        with open(split_path) as f:
            split = json.load(f)
        pilot_ids = split["pilot"]
    else:
        subjects_all = load_all_subjects(args.african_pickle, args.ubfc_pickle)
        _, pilot_ids = split_subjects_balanced(
            subjects_all, pilot_per_domain=args.pilot_per_domain, seed=args.seed
        )

    subjects = load_all_subjects(args.african_pickle, args.ubfc_pickle)
    plot_dir = os.path.join(args.out_dir, "plots")
    seg_dir = os.path.join(plot_dir, "segments")
    os.makedirs(seg_dir, exist_ok=True)

    rows = []
    comparison_examples = []
    for subj in pilot_ids:
        info = subjects[subj]
        pred_raw = info["pred"]
        label_raw = info["label"]
        fs = info["fs"]
        diff_flag = info["diff_flag"]
        domain = info["domain"]

        pairs = window_subject(pred_raw, label_raw, window_len, zscore_windows=True)
        if not pairs:
            print(f"Skip {subj}: too short for window_len={window_len}")
            continue
        labels_z, preds_z, recons = refine_windows(gen, pairs, device)
        gt_z = np.concatenate(labels_z)
        est_z = np.concatenate(preds_z)
        recon_z = np.concatenate(recons)

        gt_hr_e, est_hr, est_snr = hr_and_snr(est_z, gt_z, diff_flag, fs)
        _, rec_hr, rec_snr = hr_and_snr(recon_z, gt_z, diff_flag, fs)

        metrics_row = {
            "gt_hr": gt_hr_e,
            "estimate_hr": est_hr,
            "reconstructed_hr": rec_hr,
        }
        win_idxs = pick_window_indices(len(pairs), args.n_segments)
        path_w, path_s, paths_ind = plot_subject_segment_panels(
            seg_dir,
            subj,
            domain,
            pairs,
            recons,
            win_idxs,
            fs,
            window_len,
            metrics_row=metrics_row,
        )
        print(f"  plots: {os.path.basename(path_w)}, {os.path.basename(path_s)}")
        for p in paths_ind:
            print(f"         {os.path.basename(p)}")

        if len(comparison_examples) < 2 and domain == "african":
            w = win_idxs[len(win_idxs) // 2]
            comparison_examples.append(
                {
                    "subj": subj,
                    "domain": domain,
                    "widx": w,
                    "gt": pairs[w][1],
                    "est": pairs[w][0],
                    "recon": recons[w],
                }
            )
        if len([e for e in comparison_examples if e["domain"] == "ubfc"]) < 2 and domain == "ubfc":
            w = win_idxs[len(win_idxs) // 2]
            comparison_examples.append(
                {
                    "subj": subj,
                    "domain": domain,
                    "widx": w,
                    "gt": pairs[w][1],
                    "est": pairs[w][0],
                    "recon": recons[w],
                }
            )

        rows.append(
            {
                "subject": subj,
                "domain": domain,
                "gt_hr": gt_hr_e,
                "estimate_hr": est_hr,
                "reconstructed_hr": rec_hr,
                "estimate_hr_err": abs(est_hr - gt_hr_e),
                "reconstructed_hr_err": abs(rec_hr - gt_hr_e),
                "estimate_snr": est_snr,
                "reconstructed_snr": rec_snr,
            }
        )
        print(
            f"{domain:6} {subj[-40:]:40}  GT={gt_hr_e:5.1f}  "
            f"est={est_hr:5.1f} ({est_hr-gt_hr_e:+5.1f})  "
            f"rec={rec_hr:5.1f} ({rec_hr-gt_hr_e:+5.1f})  "
            f"SNR est={est_snr:5.2f} rec={rec_snr:5.2f}"
        )

    df = pd.DataFrame(rows)
    csv_path = os.path.join(args.out_dir, "metrics_before_after.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved {csv_path}")

    summary_lines = ["# PPG Refiner Pilot — Mixed African + UBFC\n"]
    for domain in ("african", "ubfc"):
        s = summarize_domain(rows, domain)
        if not s:
            continue
        summary_lines.append(f"## {domain.upper()} (N={s['n']})\n")
        summary_lines.append(
            f"- HR MAE (estimate): {s['estimate_hr_mae']:.2f} bpm\n"
            f"- HR MAE (reconstructed): {s['reconstructed_hr_mae']:.2f} bpm\n"
            f"- SNR mean (estimate): {s['estimate_snr_mean']:.2f} dB\n"
            f"- SNR mean (reconstructed): {s['reconstructed_snr_mean']:.2f} dB\n"
        )
    if rows:
        all_est_mae = np.mean([r["estimate_hr_err"] for r in rows])
        all_rec_mae = np.mean([r["reconstructed_hr_err"] for r in rows])
        summary_lines.append("## Overall\n")
        summary_lines.append(
            f"- HR MAE (estimate): {all_est_mae:.2f} bpm\n"
            f"- HR MAE (reconstructed): {all_rec_mae:.2f} bpm\n"
        )
    md_path = os.path.join(args.out_dir, "metrics_summary.md")
    with open(md_path, "w") as f:
        f.writelines(summary_lines)
    print(f"Saved {md_path}")

    if len(comparison_examples) >= 4:
        comparison_examples = comparison_examples[:4]
        cmp_path = plot_domain_comparison(seg_dir, comparison_examples, fs=30, window_len=window_len)
        print(f"Saved {cmp_path}")
    print(f"\nReadable plots under: {seg_dir}/")
    print("  *_waveform_segments.png  — 4x 6 s windows per subject")
    print("  *_spectrum_segments.png  — FFT per window (0.5–2.5 Hz)")
    print("  *_segNN.png              — one large figure per window")


if __name__ == "__main__":
    main()

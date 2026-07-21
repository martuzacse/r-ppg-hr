#!/usr/bin/env python3
"""Plot ground-truth vs predicted BVP (pulse) for all test subjects."""

import argparse
import os
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

DEFAULT_PICKLE = os.path.join(
    PROJECT_ROOT,
    "runs/exp_ubfc/UBFC-rPPG_SizeW72_SizeH72_ClipLength180_DataType"
    "Standardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendHC_"
    "Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse/"
    "saved_test_outputs/UBFC_UBFC_efficientphys_outputs.pickle",
)


def concat_subject_signals(pred_dict, label_dict):
    """Concatenate clip-wise predictions in clip order."""
    clip_ids = sorted(pred_dict.keys(), key=lambda x: int(x))
    pred = torch.cat([pred_dict[i] for i in clip_ids], dim=0).cpu().numpy().flatten()
    label = torch.cat([label_dict[i] for i in clip_ids], dim=0).cpu().numpy().flatten()
    return label, pred, clip_ids


def plot_subject(ax, gt, pred, fs, subject_id, show_legend=False):
    t = np.arange(len(gt)) / fs
    ax.plot(t, gt, color="#1f77b4", linewidth=0.9, alpha=0.9, label="Ground truth BVP")
    ax.plot(t, pred, color="#d62728", linewidth=0.9, alpha=0.85, label="Predicted BVP")
    ax.set_title(subject_id, fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (diff-normalized)")
    ax.grid(True, alpha=0.3)
    if show_legend:
        ax.legend(loc="upper right", fontsize=8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pickle", default=DEFAULT_PICKLE, help="Path to outputs.pickle")
    parser.add_argument(
        "--out_dir",
        default=os.path.join(PROJECT_ROOT, "runs/exp_ubfc/bvp_plots"),
        help="Directory for saved figures",
    )
    args = parser.parse_args()

    with open(args.pickle, "rb") as f:
        data = pickle.load(f)

    predictions = data["predictions"]
    labels = data["labels"]
    fs = int(data.get("fs", 30))
    label_type = data.get("label_type", "unknown")

    os.makedirs(args.out_dir, exist_ok=True)
    subjects = sorted(predictions.keys(), key=str)

    # --- Per-subject figures ---
    for subj in subjects:
        gt, pred, _ = concat_subject_signals(predictions[subj], labels[subj])
        duration = len(gt) / fs

        fig, ax = plt.subplots(figsize=(12, 3.5))
        plot_subject(ax, gt, pred, fs, subj, show_legend=True)
        fig.suptitle(
            f"BVP comparison — {subj}  |  label type: {label_type}  |  {duration:.1f} s",
            fontsize=12,
            y=1.02,
        )
        fig.tight_layout()
        out_path = os.path.join(args.out_dir, f"{subj}_bvp_gt_vs_pred.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}")

    # --- Combined overview (all test subjects) ---
    n = len(subjects)
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.8 * n), sharex=False)
    if n == 1:
        axes = [axes]
    for ax, subj in zip(axes, subjects):
        gt, pred, _ = concat_subject_signals(predictions[subj], labels[subj])
        plot_subject(ax, gt, pred, fs, subj, show_legend=(subj == subjects[0]))

    fig.suptitle(
        f"Test subjects: ground truth vs predicted BVP ({label_type}, fs={fs} Hz)",
        fontsize=13,
        y=1.01,
    )
    fig.tight_layout()
    overview_path = os.path.join(args.out_dir, "all_test_subjects_bvp_gt_vs_pred.png")
    fig.savefig(overview_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {overview_path}")


if __name__ == "__main__":
    main()

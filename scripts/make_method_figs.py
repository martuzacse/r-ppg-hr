#!/usr/bin/env python3
"""Method schematics (vector PDF + PNG) -> paper/figs/:
  fig_pipeline     : privacy-preserving 3-ROI preprocessing flow
  fig_architecture : baseline generator + multi-view shared-encoder variant

Schematic only (no real faces): a stylized face with the three skin ROIs, clean
boxes/arrows in the paper palette.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Ellipse

FIGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper/figs")
os.makedirs(FIGS, exist_ok=True)
BLUE, AQUA, YEL, GRN = "#2a78d6", "#1baf7a", "#eda100", "#008300"
INK, MUTED, LINE, FILL = "#0b0b0b", "#52514e", "#9a9a95", "#eef3fb"
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 150,
                     "savefig.bbox": "tight"})


def box(ax, x, y, w, h, text, fc=FILL, ec=BLUE, fs=8, tc=INK, lw=1.3, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc, zorder=3, weight=("bold" if bold else "normal"))


def arrow(ax, x0, y0, x1, y1, color=MUTED, lw=1.6, style="-|>"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style,
                                 mutation_scale=12, color=color, lw=lw, zorder=1))


def face(ax, cx, cy, s=0.5, roi=True):
    """Stylized face with 3 skin ROIs highlighted."""
    ax.add_patch(Ellipse((cx, cy), s * 1.15, s * 1.5, fc="#f3ede6", ec=MUTED, lw=1.2, zorder=2))
    # eyes / nose / mouth (non-ROI, faint)
    for dx in (-0.22, 0.22):
        ax.add_patch(Ellipse((cx + dx * s, cy + 0.18 * s), 0.12 * s, 0.06 * s, fc=MUTED, ec="none", zorder=3))
    ax.plot([cx, cx], [cy + 0.05 * s, cy - 0.12 * s], color=MUTED, lw=1, zorder=3)
    ax.plot([cx - 0.15 * s, cx + 0.15 * s], [cy - 0.28 * s, cy - 0.28 * s], color=MUTED, lw=1, zorder=3)
    if roi:
        # forehead + 2 cheeks
        ax.add_patch(Rectangle((cx - 0.24 * s, cy + 0.34 * s), 0.48 * s, 0.20 * s,
                     fc=BLUE, ec="white", alpha=0.85, zorder=4))
        ax.add_patch(Rectangle((cx - 0.40 * s, cy - 0.22 * s), 0.20 * s, 0.22 * s,
                     fc=AQUA, ec="white", alpha=0.85, zorder=4))
        ax.add_patch(Rectangle((cx + 0.20 * s, cy - 0.22 * s), 0.20 * s, 0.22 * s,
                     fc=YEL, ec="white", alpha=0.85, zorder=4))


# ------------------------------------------------------------- pipeline figure
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(9.2, 2.7)); ax.set_xlim(0, 100); ax.set_ylim(0, 30)
    ax.axis("off")
    y = 11
    # 1 video
    box(ax, 2, y, 13, 9, "Facial video\n$C_t\\in\\mathbb{R}^{H\\times W\\times3}$\n30 fps", ec=MUTED)
    # 2 landmarks (face)
    face(ax, 25, y + 4.5, s=8, roi=False)
    ax.text(25, y - 2.5, "YOLO5Face\nlandmarks", ha="center", va="top", fontsize=8, color=INK)
    # 3 ROIs (face highlighted)
    face(ax, 42, y + 4.5, s=8, roi=True)
    ax.text(42, y - 2.5, "3 skin ROIs\n(median box)", ha="center", va="top", fontsize=8, color=INK)
    # 4 crops -> 9ch stack
    for i, c in enumerate((BLUE, AQUA, YEL)):
        ax.add_patch(Rectangle((57 + i * 1.6, y + 6.5 - i * 1.2), 6, 6, fc=c, ec="white", lw=1.2, alpha=0.9, zorder=3))
    ax.text(61.5, y - 2.5, "3$\\times$72$\\times$72\n$\\to$ 9 channels", ha="center", va="top", fontsize=8, color=INK)
    # 5 normalize
    box(ax, 72, y, 15, 9, "Diff-normalize\n+ standardize\n(Eq. 2–3)", ec=GRN, fc="#eafaf0")
    # 6 clip -> generator
    box(ax, 90, y, 9, 9, "180-frame\nclip $X$", ec=MUTED)
    for x0, x1 in ((15, 17.5), (33, 34.5), (50, 56.5), (66, 71.5), (87, 89.5)):
        arrow(ax, x0, y + 4.5, x1, y + 4.5)
    ax.text(50, 28.5, "Privacy-preserving 3-ROI preprocessing (the face is never stored; only forehead + both cheeks)",
            ha="center", fontsize=9.5, color=INK, weight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"fig_pipeline.{ext}"))
    plt.close(fig); print("saved fig_pipeline")


# --------------------------------------------------------- architecture figure
def wave(ax, cx, cy, w=6, h=3, color=BLUE):
    t = np.linspace(0, 4 * np.pi, 100)
    ax.plot(cx + np.linspace(-w / 2, w / 2, 100), cy + (h / 2) * np.sin(t) * np.exp(-0.02 * t),
            color=color, lw=1.4, zorder=3)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(9.2, 5.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 58)
    ax.axis("off")
    # ---- (a) baseline ----
    ax.text(3, 55, "(a) Baseline generator", fontsize=10, color=INK, weight="bold")
    box(ax, 4, 44, 12, 8, "9-ch clip\n$X$", ec=MUTED)
    box(ax, 24, 43.5, 26, 9, "rPPG generator $g_\\theta$\n{EfficientPhys, TS-CAN,\nDeepPhys, PhysNet}", ec=BLUE, fc=FILL, bold=False)
    box(ax, 60, 44, 14, 8, "pulse $\\hat{s}=g_\\theta(X)$", ec=GRN, fc="#eafaf0")
    wave(ax, 84, 48, color=BLUE)
    ax.text(84, 43.5, "generated rPPG", ha="center", fontsize=7.5, color=MUTED)
    arrow(ax, 16, 48, 23.5, 48); arrow(ax, 50, 48, 59.5, 48); arrow(ax, 74, 48, 79, 48)

    # ---- (b) multi-view ----
    ax.text(3, 37, "(b) Multi-view variant (shared encoder + periodicity consistency)", fontsize=10, color=INK, weight="bold")
    rois = [("forehead", BLUE, 30, "f"), ("left cheek", AQUA, 20, "\\ell"), ("right cheek", YEL, 10, "r")]
    # consistency-loss enclosure around the three per-ROI waveforms (drawn first, behind)
    ax.add_patch(FancyBboxPatch((41.5, 7.0), 12.5, 29.0, boxstyle="round,pad=0.1,rounding_size=0.6",
                                fc="#fdeeee", ec="#e34948", lw=1.2, ls=(0, (4, 2)), zorder=1))
    ax.text(47.7, 8.7, "$\\mathcal{L}_{\\mathrm{MV}}$ (Eq. 8)", ha="center", fontsize=7.8, color="#e34948", weight="bold")
    for name, c, yy, sub in rois:
        ax.add_patch(Rectangle((5, yy), 6, 6, fc=c, ec="white", lw=1.2, alpha=0.9, zorder=3))
        ax.text(8, yy - 1.4, name, ha="center", fontsize=6.8, color=MUTED)
        box(ax, 21, yy - 0.5, 17, 7, "shared encoder\n$E_\\phi$", ec=BLUE, fc=FILL, fs=7.5)
        arrow(ax, 11, yy + 3, 20.5, yy + 3, color=c)
        arrow(ax, 38, yy + 3, 42.5, yy + 3)
        wave(ax, 48, yy + 3.2, w=7, color=c)
        ax.text(44.2, yy + 5.3, f"$\\hat{{s}}_{{{sub}}}$", ha="left", fontsize=7.5, color=INK)
    # fusion
    box(ax, 60, 18, 13, 8, "softmax\nfusion $w$", ec=GRN, fc="#eafaf0", fs=7.5)
    for _, c, yy, _ in rois:
        arrow(ax, 54, yy + 3, 59.5, 22, color=c)
    box(ax, 80, 18.5, 16, 7, "fused pulse\n$\\hat{s}=\\sum_r w_r \\hat{s}_r$", ec=GRN, fc="#eafaf0", fs=7.5)
    arrow(ax, 73, 22, 79.5, 22)
    ax.text(50, 3.5, "the three ROIs observe the same pulse $\\Rightarrow$ their waveforms must agree in frequency/phase (label-free)",
            ha="center", fontsize=7.6, color=MUTED)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"fig_architecture.{ext}"))
    plt.close(fig); print("saved fig_architecture")


if __name__ == "__main__":
    fig_pipeline()
    fig_architecture()
    print("done ->", FIGS)

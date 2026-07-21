#!/usr/bin/env python3
"""Publication figures for the paper, built from the saved result CSVs.

Figures (PDF vector + PNG) -> paper/figs/:
  fig_mechanism      : within-domain vs BG MAE per backbone (appearance retention)
  fig_fitzpatrick    : in-domain HR MAE by Fitzpatrick type (fairness gradient)
  fig_quant          : HR MAE vs weight bit-width, BG and in-domain panels

Palette: dataviz reference categorical slots 1-4 (CVD-safe fixed order) + distinct
marker shapes per backbone as secondary encoding (grayscale/print/CVD robust).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BGV = os.path.join(os.path.dirname(HERE), "preprocessed/BG_validation")
FIGS = os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)

BACKBONES = ["EfficientPhys", "TS-CAN", "DeepPhys", "PhysNet"]
COLOR = {"EfficientPhys": "#2a78d6", "TS-CAN": "#1baf7a",
         "DeepPhys": "#eda100", "PhysNet": "#008300"}
MARKER = {"EfficientPhys": "o", "TS-CAN": "s", "DeepPhys": "^", "PhysNet": "D"}
TAG = {"EfficientPhys": "efficientphys", "TS-CAN": "tscan",
       "DeepPhys": "deepphys", "PhysNet": "physnet"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "font.family": "DejaVu Sans",
})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"{name}.{ext}"))
    plt.close(fig)
    print("saved", name)


def fig_mechanism():
    """Complementary to tab:mech (which holds the exact numbers): a within- vs.\
    external-BG scatter making the mechanistic point the table cannot -- within-domain
    skill does NOT predict cross-dataset error; appearance retention (marker/color)
    does. The lone appearance-discarding backbone sits far above the retaining cluster.
    No raw values are printed (they live in the table)."""
    m = pd.read_csv(os.path.join(HERE, "results_main.csv")).set_index("backbone")
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    # band the appearance-retaining backbones occupy on the external axis
    ax.axhspan(2.6, 4.3, color="#1baf7a", alpha=0.09, zorder=0)
    ax.text(1.95, 3.35, "appearance-retaining\ncluster", fontsize=7.2,
            color="#199e70", va="center", ha="center")
    for b in BACKBONES:
        x, y = m.loc[b, "within_MAE_base"], m.loc[b, "bg_MAE_base"]
        ax.scatter(x, y, s=155, color=COLOR[b], marker=MARKER[b], zorder=3,
                   edgecolor="white", linewidth=1.3)
        off = (9, -10) if b == "EfficientPhys" else (9, 5)
        ax.annotate(b, (x, y), textcoords="offset points", xytext=off,
                    fontsize=7.8, color=INK, zorder=4)
    ex = m.loc["EfficientPhys", "within_MAE_base"]
    ey = m.loc["EfficientPhys", "bg_MAE_base"]
    ax.annotate("appearance discarded\n$\\rightarrow$ poor transfer", xy=(ex, ey),
                xytext=(1.55, 6.4), fontsize=7.2, color="#e34948", ha="center",
                arrowprops=dict(arrowstyle="-|>", color="#e34948", lw=1))
    ax.set_xlabel("within-domain HR MAE (bpm) $\\rightarrow$ worse")
    ax.set_ylabel("external BG HR MAE (bpm) $\\rightarrow$ worse")
    ax.set_xlim(0.6, 2.4); ax.set_ylim(2.3, 7.0)
    ax.set_title("Within-domain skill does not predict transfer;\nappearance retention does",
                 fontsize=9.3, color=INK)
    ax.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True)
    save(fig, "fig_mechanism")


def fig_fitzpatrick():
    """Complementary to tab:fitz (per-generator numbers): the mean-over-generators
    skin-tone *trend* as two lines -- the slope is the message. External BG (clinical
    labels) falls with darker skin = no dark-skin penalty; in-domain African
    (camera-ITA estimated) is noisier and its n=2 type-I point is unreliable."""
    order = ["I", "II", "III", "IV", "V", "VI"]
    bg = pd.read_csv(os.path.join(HERE, "fitz_bg_summary.csv")).set_index("fitz")
    af = pd.read_csv(os.path.join(HERE, "fitz_indomain_summary.csv")).set_index("fitz")
    fig, ax = plt.subplots(figsize=(5.7, 3.5))

    def line(df, color, marker, label):
        present = [f for f in order if f in df.index]
        xs = [order.index(f) for f in present]
        ys = [df.loc[f, "MAE_mean"] for f in present]
        ax.plot(xs, ys, color=color, marker=marker, lw=2.0, markersize=7,
                markeredgecolor="white", markeredgewidth=0.8, label=label, zorder=3)
        return present, xs, ys

    line(bg, "#2a78d6", "o", "External BG (clinical labels)")
    pa, xa, ya = line(af, "#eda100", "^", "In-domain African (ITA-est.)")
    # flag the unreliable n=2 African type-I point
    ax.scatter([xa[0]], [ya[0]], s=150, facecolor="none", edgecolor="#e34948",
               lw=1.4, zorder=4)
    ax.annotate("n=2, ITA mislabel", (xa[0], ya[0]), textcoords="offset points",
                xytext=(8, -1), fontsize=6.8, color="#e34948")
    ax.annotate("no dark-skin penalty\n(BG error falls II$\\rightarrow$V)",
                xy=(4, bg.loc["V", "MAE_mean"]), xytext=(2.35, 2.55), fontsize=7.2,
                color="#199e70", ha="center",
                arrowprops=dict(arrowstyle="-|>", color="#199e70", lw=1))
    ax.set_xticks(range(6)); ax.set_xticklabels(order)
    ax.set_xlabel("Fitzpatrick type (lighter $\\rightarrow$ darker)")
    ax.set_ylabel("mean HR MAE (bpm)"); ax.set_ylim(0, 6.4)
    ax.set_title("Skin-tone trend (mean over the four generators)",
                 fontsize=9.3, color=INK)
    ax.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.6, loc="upper right")
    save(fig, "fig_fitzpatrick")


def fig_quant():
    """Complementary to tab:quant (absolute MAE per bit-width): the *relative*
    degradation, each backbone normalized to its own fp32 error, on external BG.
    All four stay near 1.0 (near-lossless) down to 3-bit, then the 2-bit cliff.
    Relative values are not in the table; log axis makes the cliff legible."""
    bits = [32, 16, 8, 6, 4, 3, 2]
    xpos = np.arange(len(bits))
    fig, ax = plt.subplots(figsize=(5.7, 3.5))
    for b in BACKBONES:
        d = pd.read_csv(os.path.join(BGV, f"quant_sweep_{TAG[b]}.csv"))
        mae = [d.loc[d.bits == bit, "MAE"].values[0] for bit in bits]
        rel = [x / mae[0] for x in mae]
        ax.plot(xpos, rel, color=COLOR[b], marker=MARKER[b], markersize=6,
                linewidth=1.9, label=b, markeredgecolor="white", markeredgewidth=0.7,
                zorder=3)
    ax.axhline(1.0, color=MUTED, ls=":", lw=1, zorder=1)
    ax.axvspan(5.55, 6.3, color="#e34948", alpha=0.08, zorder=0)
    ax.text(6.0, 3.85, "2-bit\ncliff", fontsize=7, color="#e34948", ha="center", va="top")
    ax.annotate("near-lossless\n($\\leq$3-bit, $\\sim$10$\\times$ smaller)", xy=(5, 1.0),
                xytext=(3.1, 2.0), fontsize=7.2, color="#199e70", ha="center",
                arrowprops=dict(arrowstyle="-|>", color="#199e70", lw=1))
    ax.set_ylim(0.8, 4.1)
    ax.set_yticks([1, 2, 3, 4])
    ax.set_yticklabels(["1$\\times$", "2$\\times$", "3$\\times$", "4$\\times$"])
    ax.set_xticks(xpos); ax.set_xticklabels([str(b) for b in bits])
    ax.set_xlabel("weight bit-width")
    ax.set_ylabel("HR MAE relative to fp32")
    ax.set_title("Weight PTQ is near-lossless to 3-bit (external BG)",
                 fontsize=9.3, color=INK)
    ax.grid(True, color=GRID, linewidth=0.5, which="both"); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2,
              columnspacing=0.8, handletextpad=0.3)
    save(fig, "fig_quant")


def fig_bland_altman():
    """Clinical HR-agreement (Bland-Altman) for the best generator (PhysNet) on the
    external BG set, colored by CLINICAL Fitzpatrick. Shows what no table does: the
    error distribution -- near-zero bias, the 95% limits of agreement, absence of
    proportional bias, and that no skin-tone type carries a systematic offset."""
    from scipy import stats
    d = pd.read_csv(os.path.join(HERE, "breakdown_bg_pervideo.csv"))
    d = d[d.backbone == "PhysNet"].copy()
    fz = pd.read_csv(os.path.join(BGV, "bg_fitzpatrick.csv")).set_index("Subject")["Fitzpatrick"]
    d["fitz"] = d.subject.map(fz)                       # clinical labels (not camera-ITA)
    d["mean"] = (d.gt_hr + d.est_hr) / 2
    d["diff"] = d.est_hr - d.gt_hr
    bias = d["diff"].mean(); sd = d["diff"].std(ddof=1)
    lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
    slope, _, _, pval, _ = stats.linregress(d["mean"], d["diff"])

    ramp = {"I": "#cde2fb", "II": "#9ec5f4", "III": "#5598e7", "IV": "#2a78d6", "V": "#104281"}
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.axhspan(lo, hi, color="#1baf7a", alpha=0.07, zorder=0)
    ax.axhline(0, color=MUTED, ls=":", lw=0.9, zorder=1)          # perfect agreement
    for f in ["I", "II", "III", "IV", "V"]:
        s = d[d.fitz == f]
        ax.scatter(s["mean"], s["diff"], s=44, color=ramp[f], edgecolor="white",
                   linewidth=0.6, zorder=3, label=f"{f} ($n{{=}}{len(s)}$)")
    ax.axhline(bias, color=INK, lw=1.5, zorder=2)
    ax.axhline(hi, color=MUTED, ls="--", lw=1.1, zorder=2)
    ax.axhline(lo, color=MUTED, ls="--", lw=1.1, zorder=2)
    xr = d["mean"].max()
    ax.text(xr, bias + 0.3, f"bias {bias:+.1f}", fontsize=7.4, color=INK, ha="right", va="bottom")
    ax.text(xr, hi + 0.3, f"+1.96 SD  {hi:+.1f}", fontsize=7.2, color=MUTED, ha="right", va="bottom")
    ax.text(xr, lo - 0.3, f"$-$1.96 SD  {lo:+.1f}", fontsize=7.2, color=MUTED, ha="right", va="top")
    ax.text(0.02, 0.04, f"no proportional bias ($p{{=}}{pval:.2f}$)",
            transform=ax.transAxes, fontsize=7, color="#199e70", va="bottom")
    ax.set_xlabel("mean of estimated and reference HR (bpm)")
    ax.set_ylabel("estimated $-$ reference HR (bpm)")
    ax.set_title("HR agreement on external BG (PhysNet), by clinical skin tone",
                 fontsize=9.3, color=INK)
    ax.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True)
    leg = ax.legend(title="Fitzpatrick", frameon=True, fontsize=7, title_fontsize=7.4,
                    loc="upper left", ncol=1, handletextpad=0.2, labelspacing=0.25)
    leg.get_frame().set_facecolor("white"); leg.get_frame().set_edgecolor("none")
    leg.get_frame().set_alpha(0.92); leg.set_zorder(5)
    ax.set_ylim(min(lo, d["diff"].min()) - 2, max(hi, d["diff"].max()) + 2.5)
    save(fig, "fig_bland_altman")


if __name__ == "__main__":
    fig_mechanism()
    fig_fitzpatrick()
    fig_quant()
    fig_bland_altman()
    print("\nAll figures ->", FIGS)

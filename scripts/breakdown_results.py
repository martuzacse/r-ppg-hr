#!/usr/bin/env python3
"""Tabulate HR error by Fitzpatrick skin type and by video type, for the paper.

In-domain: per-video HR (pred vs GT) recomputed from each backbone's saved fp32 test
pickle (exact toolbox metric: concat chunks -> FFT, diff-flag), joined with
indomain_skintone_ita.csv (Fitzpatrick + video_type: mov/mp4/webcam).

BG (external): per-video abs error from bg_hr_results_<tag>.csv joined with
bg_skintone_ita.csv (Fitzpatrick) and the manifest's lighting/mode.

Outputs paper-ready CSVs under paper/ and prints markdown tables.
"""

import glob
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.post_process import calculate_metric_per_video

BGV = os.path.join(PROJECT_ROOT, "preprocessed/BG_validation")
PAPER = os.path.join(PROJECT_ROOT, "paper")

# backbone -> dict(run dir, saved-pickle glob, per-video-csv tag, bg_results tag)
# For the three frame backbones we use the toolbox's SAVED test predictions (pickle),
# which are faithful to the reported headline MAE (the toolbox processes a video's
# chunks together; a per-chunk re-inference introduces frame-diff boundary error).
# PhysNet has no saved pickle and no frame-diff, so its recompute CSV is faithful.
BACKBONES = {
    "EfficientPhys": dict(run="exp_y5f_3roi_lm_hybrid", pat="*efficientphys_outputs.pickle",
                          pv="efficientphys", bg="median"),
    "TS-CAN":        dict(run="exp_tscan_baseline", pat="TSCAN_baseline_outputs.pickle",
                          pv="tscan", bg="tscan_base"),
    "DeepPhys":      dict(run="exp_deepphys_baseline", pat="DeepPhys_baseline_outputs.pickle",
                          pv="deepphys", bg="deepphys_base"),
    "PhysNet":       dict(run="exp_physnet_baseline", pat=None,
                          pv="physnet", bg="physnet_base"),
}
FITZ_ORDER = ["I", "II", "III", "IV", "V", "VI"]


def fitzpatrick(ita):
    return ("I" if ita > 55 else "II" if ita > 41 else "III" if ita > 28
            else "IV" if ita > 10 else "V" if ita > -30 else "VI")


def reform(chunk_dict):
    return np.concatenate([np.asarray(chunk_dict[k]).reshape(-1) for k in sorted(chunk_dict)])


def find_pickle(run_dir, pat):
    m = glob.glob(os.path.join(PROJECT_ROOT, "runs", run_dir, "*", "saved_test_outputs", pat))
    return m[0] if m else None


def indomain_per_video():
    """-> DataFrame [backbone, videoid, gt_hr, pred_hr, abs_err]. Faithful source per
    backbone: saved toolbox pickle for frame backbones, recompute CSV for PhysNet."""
    import pickle
    frames = []
    for bk, cfg in BACKBONES.items():
        pk = find_pickle(cfg["run"], cfg["pat"]) if cfg["pat"] else None
        if pk:
            d = pickle.load(open(pk, "rb"))
            pred, lab = d["predictions"], d["labels"]
            rows = []
            for vid in pred:
                p = reform(pred[vid]); l = reform(lab[vid]); L = min(len(p), len(l))
                hr_l, hr_p, _, _ = calculate_metric_per_video(
                    p[:L], l[:L], fs=d.get("fs", 30), diff_flag=True, hr_method="FFT")
                rows.append(dict(backbone=bk, videoid=vid, gt_hr=hr_l, pred_hr=hr_p,
                                 abs_err=abs(hr_p - hr_l)))
            frames.append(pd.DataFrame(rows))
        else:
            f = os.path.join(BGV, f"indomain_pervideo_{cfg['pv']}.csv")
            if not os.path.exists(f):
                print(f"WARN: no source for {bk}"); continue
            r = pd.read_csv(f); r["backbone"] = bk
            frames.append(r[["backbone", "videoid", "gt_hr", "pred_hr", "abs_err"]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["backbone", "videoid", "gt_hr", "pred_hr", "abs_err"])


def agg(df, by):
    g = df.groupby(by)["abs_err"].agg(["mean", "std", "count"]).reset_index()
    g = g.rename(columns={"mean": "MAE", "std": "SD", "count": "n_videos"})
    g["MAE"] = g["MAE"].round(2); g["SD"] = g["SD"].round(2)
    return g


def md(df, cols):
    hdr = "| " + " | ".join(cols) + " |\n| " + " | ".join(["---"] * len(cols)) + " |\n"
    body = "".join("| " + " | ".join(str(r[c]) for c in cols) + " |\n" for _, r in df.iterrows())
    return hdr + body


def main():
    os.makedirs(PAPER, exist_ok=True)

    # ---------------- in-domain ----------------
    ita_path = os.path.join(BGV, "indomain_skintone_ita.csv")
    idf = indomain_per_video()
    print(f"In-domain per-video rows: {len(idf)} ({idf.backbone.nunique()} backbones x videos)")
    if os.path.exists(ita_path):
        sk = pd.read_csv(ita_path)[["videoid", "dataset", "video_type", "fitzpatrick"]]
        idf = idf.merge(sk, on="videoid", how="left")
    else:
        print(f"WARN: {ita_path} missing -> Fitzpatrick unavailable; video_type from key")
        idf["dataset"] = np.where(idf.videoid.str.startswith("subject"), "UBFC", "African")
        idf["video_type"] = np.where(idf.videoid.str.startswith("subject"), "webcam",
                             np.where(idf.videoid.str.contains("IMG_"), "mov", "mp4"))
        idf["fitzpatrick"] = np.nan

    idf.to_csv(os.path.join(PAPER, "breakdown_indomain_pervideo.csv"), index=False)

    print("\n#### In-domain MAE by VIDEO TYPE (per backbone)")
    vt = idf.groupby(["backbone", "video_type"])["abs_err"].mean().round(2).unstack()
    print(vt.to_string())
    vt.to_csv(os.path.join(PAPER, "breakdown_indomain_by_videotype.csv"))

    if idf["fitzpatrick"].notna().any():
        print("\n#### In-domain MAE by FITZPATRICK (per backbone)")
        fz = idf.groupby(["backbone", "fitzpatrick"])["abs_err"].mean().round(2).unstack()
        fz = fz.reindex(columns=[c for c in FITZ_ORDER if c in fz.columns])
        print(fz.to_string())
        fz.to_csv(os.path.join(PAPER, "breakdown_indomain_by_fitzpatrick.csv"))
        print("\n#### In-domain Fitzpatrick composition (n videos, any backbone)")
        comp = idf[idf.backbone == idf.backbone.iloc[0]].groupby(
            ["dataset", "video_type", "fitzpatrick"]).size().reset_index(name="n")
        print(comp.to_string(index=False))

    # cross-backbone Fitzpatrick summary (mean over backbones) + n videos/type
    if idf["fitzpatrick"].notna().any():
        print("\n#### In-domain MAE by FITZPATRICK (mean over backbones) + n")
        mean_fz = idf.groupby("fitzpatrick")["abs_err"].mean().round(2)
        n_fz = (idf[idf.backbone == idf.backbone.iloc[0]]
                .groupby("fitzpatrick").size())
        summ = pd.DataFrame({"MAE_mean": mean_fz, "n_videos": n_fz}).reindex(
            [c for c in FITZ_ORDER if c in mean_fz.index])
        print(summ.to_string())
        summ.to_csv(os.path.join(PAPER, "breakdown_indomain_fitzpatrick_summary.csv"))

    # ---------------- BG (external) ----------------
    bg_ita = pd.read_csv(os.path.join(BGV, "bg_skintone_ita.csv"))
    bg_ita["fitzpatrick"] = bg_ita["ITA"].map(fitzpatrick)
    subj2fz = dict(zip(bg_ita["participant"], bg_ita["fitzpatrick"]))
    # robust lighting/mode from the manifest via the composed tag (some evaluators
    # do not store lighting/mode columns, e.g. the PhysNet BG evaluator).
    man = pd.read_csv(os.path.join(BGV, "bg_manifest.csv"))
    man["tag"] = (man["Subject"] + "_" + man["Mode"] + "_" + man["Lighting condition"]
                  ).str.replace(" ", "", regex=False)
    tag2mode = dict(zip(man["tag"], man["Mode"]))
    tag2light = dict(zip(man["tag"], man["Lighting condition"]))

    bg_rows = []
    for bk, cfg in BACKBONES.items():
        tag = cfg["bg"]
        f = os.path.join(BGV, f"bg_hr_results_{tag}.csv")
        if not os.path.exists(f):
            print(f"WARN: BG results missing for {bk} ({tag})"); continue
        r = pd.read_csv(f); r["backbone"] = bk
        r["fitzpatrick"] = r["subject"].map(subj2fz)
        r["mode"] = r["tag"].map(tag2mode)          # override/fill from manifest
        r["lighting"] = r["tag"].map(tag2light)
        bg_rows.append(r[["backbone", "subject", "tag", "gt_hr", "est_hr",
                          "abs_err", "fitzpatrick", "mode", "lighting"]])
    if bg_rows:
        bg = pd.concat(bg_rows, ignore_index=True)
        bg.to_csv(os.path.join(PAPER, "breakdown_bg_pervideo.csv"), index=False)
        print("\n#### BG MAE by LIGHTING (per backbone)")
        lt = bg.groupby(["backbone", "lighting"])["abs_err"].mean().round(2).unstack()
        print(lt.to_string()); lt.to_csv(os.path.join(PAPER, "breakdown_bg_by_lighting.csv"))
        print("\n#### BG MAE by MODE (per backbone)")
        mt = bg.groupby(["backbone", "mode"])["abs_err"].mean().round(2).unstack()
        print(mt.to_string()); mt.to_csv(os.path.join(PAPER, "breakdown_bg_by_mode.csv"))
        print("\n#### BG Fitzpatrick composition (all Type I/II, light)")
        print(bg_ita["fitzpatrick"].value_counts().reindex(FITZ_ORDER).dropna().to_string())

    print("\nSaved paper/breakdown_*.csv")


if __name__ == "__main__":
    main()

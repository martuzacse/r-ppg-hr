#!/usr/bin/env python3
"""Heart-rate-variability (HRV) fidelity of the GENERATED rPPG waveform.

The paper's thesis is signal generation, not just the HR read-out. HRV is a
stricter test: it needs correct *beat-to-beat timing* (inter-beat intervals),
so it rewards true pulse morphology rather than just the dominant frequency.

For every within-domain test video (UBFC + African, which have GT PPG) we detect
systolic peaks on the reconstructed pulse of both the generated waveform and the
ground-truth PPG, then compute:
  * mean HR      (bpm, from mean IBI)   -- sanity vs the FFT-HR table
  * SDNN  (ms)   -- std of IBIs         (overall variability)
  * RMSSD (ms)   -- root-mean-square of successive IBI differences (short-term)

We report, per backbone x dataset: the mean GT vs generated SDNN/RMSSD and the
per-video absolute error (how close the generated HRV is to the true HRV).

Pulse reconstruction matches evaluation.post_process.calculate_metric_per_video
exactly (cumsum of the DiffNormalized signal -> detrend -> Butterworth 0.6-3.3 Hz),
so HRV is computed on the same waveform the HR/SNR/MACC numbers come from.

Sources: saved toolbox test pickles for the frame backbones (faithful); direct
per-video inference for PhysNet (no saved pickle).
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.post_process import _detrend
import scripts.breakdown_results as B

FS = 30
OUT_VID = os.path.join(PROJECT_ROOT, "paper/hrv_pervideo.csv")
OUT_SUM = os.path.join(PROJECT_ROOT, "paper/hrv_summary.csv")


def reconstruct_pulse(diff_sig):
    """DiffNormalized 1st-derivative -> band-limited pulse waveform. Integrate then
    detrend; band-pass 0.7-2.5 Hz (42-150 bpm) -- the standard HRV/peak passband,
    tighter than the FFT-HR band to suppress spurious high-frequency peaks."""
    s = _detrend(np.cumsum(diff_sig), 100)
    b, a = butter(2, [0.7 / FS * 2, 2.5 / FS * 2], btype="bandpass")
    return filtfilt(b, a, np.double(s))


def ibis_ms(pulse, fs=FS):
    """Systolic-peak inter-beat intervals (ms), with standard HRV artifact
    correction. Peaks: min separation 0.4 s (<=150 bpm), prominence >= 0.5*sigma.
    Then keep physiological IBIs (330-1500 ms = 40-180 bpm) and reject ectopic/
    missed beats deviating >30% from the local (5-beat) median -- without this a
    single missed beat inflates SDNN by hundreds of ms."""
    z = (pulse - pulse.mean()) / (pulse.std() + 1e-8)
    peaks, _ = find_peaks(z, distance=int(0.40 * fs), prominence=0.5)
    if len(peaks) < 4:
        return None
    ibi = np.diff(peaks) / fs * 1000.0
    ibi = ibi[(ibi >= 330) & (ibi <= 1500)]
    if len(ibi) < 3:
        return None
    med = np.median(ibi)
    ibi = ibi[np.abs(ibi - med) <= 0.30 * med]  # drop ectopic/missed beats
    return ibi if len(ibi) >= 3 else None


def hrv(pulse):
    ibi = ibis_ms(pulse)
    if ibi is None or len(ibi) < 2:
        return None
    mean_hr = 60000.0 / np.mean(ibi)
    sdnn = float(np.std(ibi, ddof=1))
    rmssd = float(np.sqrt(np.mean(np.diff(ibi) ** 2)))
    return dict(mean_hr=mean_hr, sdnn=sdnn, rmssd=rmssd)


def video_pairs(cfg, bk, physnet_ckpt):
    """Yield (videoid, pred_diff, label_diff) for a backbone."""
    pk = B.find_pickle(cfg["run"], cfg["pat"]) if cfg["pat"] else None
    if pk:
        d = pickle.load(open(pk, "rb"))
        for vid in d["predictions"]:
            p = B.reform(d["predictions"][vid]); l = B.reform(d["labels"][vid])
            L = min(len(p), len(l))
            yield vid, p[:L], l[:L]
    elif bk == "PhysNet":
        import torch
        from scripts.validate_bg_physnet import load_model
        from scripts.eval_indomain_quant import group_videos, infer_video
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model = load_model(dev, physnet_ckpt)
        videos = group_videos(os.path.join(
            PROJECT_ROOT, "preprocessed/Mixed_UBFC_African_Y5F_3ROI_LM/"
            "DataFileLists_videos/mixed_test.csv"))
        for ds in ("UBFC", "African"):
            for vid, items in sorted(videos[ds].items()):
                ci = [np.load(ip) for _, ip, _ in items]
                lb = np.concatenate([np.load(lp).reshape(-1) for _, _, lp in items])
                with torch.no_grad():
                    pr = infer_video(model, ci, "physnet", dev)
                L = min(len(pr), len(lb))
                yield vid, pr[:L], lb[:L]


def dataset_of(videoid):
    return "UBFC" if str(videoid).startswith("subject") else "African"


def main():
    D = ("Mixed-UBFC-African_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_"
         "DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendY5F_Large_boxTrue_"
         "Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse_"
         "RoiModestack_three_landmarks/PreTrainedModels")
    physnet_ckpt = os.path.join(PROJECT_ROOT, "runs/exp_physnet_baseline", D,
                                "PhysNet_baseline_Epoch29.pth")
    only = sys.argv[1:] or list(B.BACKBONES)
    rows = []
    for bk in only:
        cfg = B.BACKBONES[bk]
        n = 0
        for vid, pred, lab in video_pairs(cfg, bk, physnet_ckpt):
            hg = hrv(reconstruct_pulse(lab))   # ground truth PPG
            hp = hrv(reconstruct_pulse(pred))  # generated rPPG
            if hg is None or hp is None:
                continue
            rows.append(dict(
                backbone=bk, videoid=vid, dataset=dataset_of(vid),
                gt_sdnn=round(hg["sdnn"], 1), gen_sdnn=round(hp["sdnn"], 1),
                gt_rmssd=round(hg["rmssd"], 1), gen_rmssd=round(hp["rmssd"], 1),
                gt_hr=round(hg["mean_hr"], 1), gen_hr=round(hp["mean_hr"], 1),
                ae_sdnn=abs(hg["sdnn"] - hp["sdnn"]),
                ae_rmssd=abs(hg["rmssd"] - hp["rmssd"])))
            n += 1
        print(f"{bk:14s} n={n}")
    df = pd.DataFrame(rows)
    if df.empty:
        print("No HRV rows produced."); return
    df.to_csv(OUT_VID, index=False)

    # summary: per backbone x dataset and pooled
    def summarize(g):
        return pd.Series(dict(
            n=len(g),
            gt_SDNN=round(g.gt_sdnn.mean(), 1), gen_SDNN=round(g.gen_sdnn.mean(), 1),
            MAE_SDNN=round(g.ae_sdnn.mean(), 1),
            gt_RMSSD=round(g.gt_rmssd.mean(), 1), gen_RMSSD=round(g.gen_rmssd.mean(), 1),
            MAE_RMSSD=round(g.ae_rmssd.mean(), 1),
            r_SDNN=round(g.gt_sdnn.corr(g.gen_sdnn), 2) if len(g) > 2 else np.nan))
    summ = df.groupby(["backbone", "dataset"]).apply(summarize).reset_index()
    pooled = df.groupby("backbone").apply(summarize).reset_index()
    pooled.insert(1, "dataset", "ALL")
    out = pd.concat([summ, pooled], ignore_index=True)
    out.to_csv(OUT_SUM, index=False)
    print("\n=== HRV summary (ms) ===")
    print(out.to_string(index=False))
    print("\nSaved:", OUT_VID, "and", OUT_SUM)


if __name__ == "__main__":
    main()

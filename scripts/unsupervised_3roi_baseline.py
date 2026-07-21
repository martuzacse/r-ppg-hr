#!/usr/bin/env python3
"""Classical (non-learned) rPPG baselines on the SAME privacy 3-ROI inputs.

Reviewers expect a comparison to hand-crafted chrominance/blind-source methods.
We run POS, CHROM and ICA on the identical forehead+both-cheeks ROIs the neural
generators see -- so the comparison isolates the value of *learning* the pulse,
holding the privacy-preserving input fixed.

These methods need RAW RGB (they exploit absolute chrominance ratios), so this
script consumes a RAW-input 3-ROI cache (DATA_TYPE: ['Raw']), NOT the Standardized
model cache. Each ROI (channels 0:3 forehead, 3:6 left cheek, 6:9 right cheek) is
processed independently and the three per-ROI pulses are z-normalized and averaged
(a label-free multi-ROI fusion). We then report, per dataset:
  * HR MAE (bpm)   -- FFT HR of the fused pulse vs GT
  * SNR (dB), MACC -- signal-fidelity, directly comparable to the neural table

Usage:
  python scripts/unsupervised_3roi_baseline.py \
      --filelist <RAW cache>/DataFileLists/..._0.0_1.0.csv [--methods POS CHROM ICA]
"""
import argparse
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.post_process import (_detrend, _calculate_fft_hr, _compute_macc,
                                     _calculate_SNR)
from unsupervised_methods.methods.POS_WANG import POS_WANG
from unsupervised_methods.methods.CHROME_DEHAAN import CHROME_DEHAAN
from unsupervised_methods.methods.ICA_POH import ICA_POH
from scipy.signal import butter, filtfilt

FS = 30
METHODS = {"POS": lambda f: POS_WANG(f, FS),
           "CHROM": lambda f: CHROME_DEHAAN(f, FS),
           "ICA": lambda f: ICA_POH(f, FS)}


def bandpass(x):
    b, a = butter(1, [0.6 / FS * 2, 3.3 / FS * 2], btype="bandpass")
    return filtfilt(b, a, np.double(x))


def gt_pulse(diff_label):
    """DiffNormalized GT -> pulse waveform for morphology/HR comparison."""
    return bandpass(_detrend(np.cumsum(diff_label), 100))


def znorm(x):
    return (x - np.mean(x)) / (np.std(x) + 1e-8)


def group_by_video(filelist_csv):
    df = pd.read_csv(filelist_csv)
    col = "input_files" if "input_files" in df.columns else df.columns[0]
    vids = defaultdict(list)
    for p in df[col]:
        base = os.path.basename(p)
        vid = base.split("_input")[0]
        vids[vid].append(p)
    for v in vids:
        vids[v] = sorted(vids[v], key=lambda p: int(
            os.path.basename(p).split("_input")[1].split(".")[0]))
    return vids


def dataset_of(vid):
    return "UBFC" if vid.startswith("subject") else "African"


def fuse_rois(frames, method_fn):
    """Run a classical method per ROI, z-norm each pulse, average -> fused pulse."""
    pulses = []
    for r in range(3):
        roi = frames[..., r * 3:(r + 1) * 3]           # (T,72,72,3) raw RGB
        bvp = method_fn(roi)
        if bvp is None or len(bvp) < 9 or not np.isfinite(bvp).all():
            continue
        pulses.append(znorm(bandpass(bvp)))
    if not pulses:
        return None
    L = min(len(p) for p in pulses)
    return np.mean([p[:L] for p in pulses], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filelist", required=True, help="RAW 3-ROI cache DataFileList CSV")
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "paper/unsupervised_3roi.csv"))
    args = ap.parse_args()

    vids = group_by_video(args.filelist)
    print(f"{len(vids)} videos from {args.filelist}")
    rows = []
    for name in args.methods:
        fn = METHODS[name]
        per = []
        for vid, paths in sorted(vids.items()):
            frames = np.concatenate([np.load(p) for p in paths], axis=0).astype(np.float64)
            label = np.concatenate([np.load(p.replace("input", "label")).reshape(-1)
                                    for p in paths])
            fused = fuse_rois(frames, fn)
            if fused is None:
                continue
            g = gt_pulse(label)[:len(fused)]
            hr_p = _calculate_fft_hr(fused, fs=FS)
            hr_g = _calculate_fft_hr(g, fs=FS)
            snr = _calculate_SNR(fused, hr_g, fs=FS)
            macc = _compute_macc(fused, g)
            per.append(dict(method=name, videoid=vid, dataset=dataset_of(vid),
                            gt_hr=hr_g, est_hr=hr_p, abs_err=abs(hr_p - hr_g),
                            SNR=snr, MACC=macc))
        d = pd.DataFrame(per)
        rows.append(d)
        for ds, gdf in list(d.groupby("dataset")) + [("ALL", d)]:
            print(f"  {name:6s} {ds:8s} n={len(gdf):3d}  HR_MAE={gdf.abs_err.mean():6.2f}"
                  f"  SNR={gdf.SNR.mean():6.2f}dB  MACC={gdf.MACC.mean():.3f}")
    full = pd.concat(rows, ignore_index=True)
    full.to_csv(args.out, index=False)
    # tidy summary
    summ = (full.groupby(["method", "dataset"])
            .agg(n=("videoid", "size"), HR_MAE=("abs_err", "mean"),
                 SNR_dB=("SNR", "mean"), MACC=("MACC", "mean")).round(3).reset_index())
    allrows = (full.groupby("method")
               .agg(n=("videoid", "size"), HR_MAE=("abs_err", "mean"),
                    SNR_dB=("SNR", "mean"), MACC=("MACC", "mean")).round(3).reset_index())
    allrows.insert(1, "dataset", "ALL")
    summ = pd.concat([summ, allrows], ignore_index=True)
    summ.to_csv(args.out.replace(".csv", "_summary.csv"), index=False)
    print("\nSaved:", args.out)


if __name__ == "__main__":
    main()

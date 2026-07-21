#!/usr/bin/env python3
"""Figure: GT PPG vs estimated rPPG, per model x per dataset.

Rows = models (EfficientPhys/PhysNet/TS-CAN, base & MV). Cols = one representative
subject from each dataset: UBFC (light), African (dark), BG (light, external).
Within-domain panels overlay GT PPG (gray) + estimated rPPG (color). BG has no PPG
ground truth (device HR only) -> estimated rPPG only.
"""
import os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.post_process import _detrend, _calculate_fft_hr
from scripts.validate_bg_landmark_3roi import (
    load_model as load_ep, read_bg_video, median_landmark_regions, crop_nine)
from scripts.validate_bg_multiview import load_mv_model
from scripts.validate_bg_physnet import load_model as load_pn
from dataset.data_loader.BaseLoader import BaseLoader

FS, CHUNK = 30, 180

def g(*p): return os.path.join(*p)
def find_ckpt(expdir, epoch):
    import glob
    m = glob.glob(g(PROJECT_ROOT, "runs", expdir, "*", "PreTrainedModels", f"*Epoch{epoch}.pth"))
    return m[0] if m else None

import glob as _glob
def _find(root, fn):
    m = _glob.glob(g(PROJECT_ROOT, "preprocessed", root, "**", fn), recursive=True)
    if not m: raise FileNotFoundError(fn)
    return m[0]
UBFC = None  # resolved in main()
AFR = None
BG_VID = os.path.expandvars("${DATA_ROOT}/BG_Project/data/Raw_Data/Subject_1/Fasting/sub_1_fasting_high.MOV")

def pulse(sig):
    """DiffNormalized signal -> filtered pulse waveform (z-normed) + HR."""
    s = _detrend(np.cumsum(sig), 100)
    b, a = butter(1, [0.6/FS*2, 3.3/FS*2], btype="bandpass")
    s = filtfilt(b, a, np.double(s))
    hr = _calculate_fft_hr(s, fs=FS)
    s = (s - s.mean())/(s.std()+1e-8)
    return s, hr

def infer_frame(model, data, device, mv):
    x = np.transpose(data, (0,3,1,2)).astype(np.float32)     # (T,9,H,W)
    x = torch.from_numpy(x).to(device); x = torch.cat((x, x[-1:]),0)
    with torch.no_grad(): out = model(x)
    return out.cpu().numpy().reshape(-1)[:CHUNK]

def infer_physnet(model, data, device):
    x = np.transpose(data, (3,0,1,2))[None].astype(np.float32)  # (1,9,T,H,W)
    with torch.no_grad(): y = model(torch.from_numpy(x).to(device))
    return y.cpu().numpy().reshape(-1)

def main():
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # models: (label, kind, loader, checkpoint)
    M = [
        ("EfficientPhys base","frame", lambda c: load_ep(dev,c), find_ckpt("exp_y5f_3roi_lm_hybrid",28)),
        ("EfficientPhys MV","frame_mv", lambda c: load_mv_model(dev,c), find_ckpt("exp_y5f_3roi_lm_MV_hybrid_fast",25)),
        ("PhysNet base","physnet", lambda c: load_pn(dev,c), find_ckpt("exp_physnet_baseline",29)),
        ("PhysNet MV","physnet", lambda c: load_pn(dev,c), find_ckpt("exp_physnet_mv",28)),
        ("TS-CAN base","frame", lambda c: load_ep(dev,c,backbone="tscan"), find_ckpt("exp_tscan_baseline",27)),
        ("TS-CAN MV","frame_mv", lambda c: load_mv_model(dev,c,backbone="tscan"), find_ckpt("exp_tscan_mv",25)),
    ]
    # datasets: (name, get data (T,9,H,W), gt label or None)
    up = _find("UBFC_Y5F_3ROI_LM", "subject12_input0.npy")
    ap = _find("African_MOV_Y5F_3ROI_LM", "MU_024e3cba3a9946ddbb712b9c43e9b8f9_s1_IMG_1454_input0.npy")
    du = np.load(up); lu = np.load(up.replace("_input","_label"))
    da = np.load(ap); la = np.load(ap.replace("_input","_label"))
    # BG on-the-fly
    from dataset.data_loader.face_detector.YOLO5Face import YOLO5Face
    det = YOLO5Face("Y5F", device=("cuda:0" if torch.cuda.is_available() else "cpu"))
    fr = read_bg_video(BG_VID, max_out_frames=CHUNK+30)
    reg,_ = median_landmark_regions(fr, det, sample_every=10)
    dbg = BaseLoader.standardized_data(crop_nine(fr, reg).astype(np.float64))[:CHUNK]
    DS = [("UBFC (light)", du.astype(np.float32), lu),
          ("African (dark)", da.astype(np.float32), la),
          ("BG (light, external)", dbg.astype(np.float32), None)]

    fig, axes = plt.subplots(len(M), len(DS), figsize=(15, 2.0*len(M)), sharex=True)
    t = np.arange(CHUNK)/FS
    for i,(mlabel,kind,loader,ck) in enumerate(M):
        model = loader(ck)
        for j,(dname,data,lab) in enumerate(DS):
            ax = axes[i][j]
            if kind=="physnet": est = infer_physnet(model, data, dev)
            elif kind=="frame_mv": est = infer_frame(model, data, dev, True)
            else: est = infer_frame(model, data, dev, False)
            ps, hr = pulse(est[:CHUNK])
            if lab is not None:
                gs, ghr = pulse(np.asarray(lab).reshape(-1)[:CHUNK])
                ax.plot(t, gs, color="0.6", lw=2.2, label=f"GT PPG ({ghr:.0f})")
            ax.plot(t, ps, color="C3", lw=1.4, label=f"est rPPG ({hr:.0f})")
            ax.legend(fontsize=6, loc="upper right", ncol=2, handlelength=1)
            ax.set_yticks([]); ax.set_xlim(0, CHUNK/FS)
            if i==0: ax.set_title(dname, fontsize=11)
            if j==0: ax.set_ylabel(mlabel, fontsize=8)
        del model; torch.cuda.empty_cache()
    for ax in axes[-1]: ax.set_xlabel("Time (s)", fontsize=8)
    fig.suptitle("GT PPG (gray) vs estimated rPPG (red) — HR bpm in parentheses  |  BG has no GT PPG",
                 fontsize=12)
    fig.tight_layout(rect=[0,0,1,0.98])
    out = g(PROJECT_ROOT,"visualizations","gt_vs_rppg_grid.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=130); print("Saved:", out)

if __name__ == "__main__":
    main()

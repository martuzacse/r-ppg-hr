"""Shared data loading and splitting for PPG refiner pilot."""

import os
import pickle
import random
from typing import Dict, List, Tuple

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

AFRICAN_PICKLE = os.path.join(
    PROJECT_ROOT,
    "runs/exp_african_mov_full/African-MOV_SizeW72_SizeH72_ClipLength180_"
    "DataTypeStandardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_"
    "BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse/"
    "saved_test_outputs/African_MOV_full_efficientphys_outputs.pickle",
)
UBFC_CROSS_PICKLE = os.path.join(
    PROJECT_ROOT,
    "runs/exp_ubfc_african_cross/UBFC-rPPG_SizeW72_SizeH72_ClipLength180_"
    "DataTypeStandardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_"
    "BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse/"
    "saved_test_outputs/African_MOV_full_efficientphys_Epoch22_UBFC-rPPG_outputs.pickle",
)


def concat_subject_signals(pred_dict, label_dict):
    """Concatenate clip-wise predictions in clip order."""
    clip_ids = sorted(pred_dict.keys(), key=lambda x: int(x))
    pred = torch.cat([pred_dict[i] for i in clip_ids], dim=0).cpu().numpy().flatten()
    label = torch.cat([label_dict[i] for i in clip_ids], dim=0).cpu().numpy().flatten()
    return label.astype(np.float64), pred.astype(np.float64)


def load_pickle_pairs(pickle_path: str) -> Tuple[Dict, Dict, int, bool]:
    with open(pickle_path, "rb") as f:
        data = pickle.load(f)
    fs = int(data.get("fs", 30))
    diff_flag = data.get("label_type", "") == "DiffNormalized"
    return data["predictions"], data["labels"], fs, diff_flag


def subject_domain(subject_id: str) -> str:
    s = str(subject_id)
    if s.startswith("MU_"):
        return "african"
    return "ubfc"


def load_all_subjects(
    african_pickle: str = AFRICAN_PICKLE,
    ubfc_pickle: str = UBFC_CROSS_PICKLE,
) -> Dict[str, Dict]:
    """Return {subject_id: {pred, label, domain, fs, diff_flag}}."""
    subjects = {}
    for path, force_domain in [(african_pickle, "african"), (ubfc_pickle, "ubfc")]:
        preds, labels, fs, diff_flag = load_pickle_pairs(path)
        for subj in preds:
            gt, est = concat_subject_signals(preds[subj], labels[subj])
            domain = force_domain if force_domain else subject_domain(subj)
            subjects[subj] = {
                "pred": est,
                "label": gt,
                "domain": domain,
                "fs": fs,
                "diff_flag": diff_flag,
            }
    return subjects


def split_subjects_balanced(
    subjects: Dict[str, Dict],
    pilot_per_domain: int = 6,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """Hold out pilot_per_domain African + pilot_per_domain UBFC for pilot."""
    rng = random.Random(seed)
    african = sorted([s for s, d in subjects.items() if d["domain"] == "african"])
    ubfc = sorted([s for s, d in subjects.items() if d["domain"] == "ubfc"])
    if pilot_per_domain > len(african) or pilot_per_domain > len(ubfc):
        raise ValueError(
            f"pilot_per_domain={pilot_per_domain} exceeds available "
            f"(african={len(african)}, ubfc={len(ubfc)})"
        )
    rng.shuffle(african)
    rng.shuffle(ubfc)
    pilot = african[:pilot_per_domain] + ubfc[:pilot_per_domain]
    train = african[pilot_per_domain:] + ubfc[pilot_per_domain:]
    return train, pilot


def zscore(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    std = float(np.std(x))
    if std < eps:
        return x - np.mean(x)
    return (x - np.mean(x)) / std


def window_subject(
    pred: np.ndarray,
    label: np.ndarray,
    window_len: int = 180,
    zscore_windows: bool = True,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Chunk into non-overlapping windows; drop remainder."""
    n = len(pred)
    n_win = n // window_len
    pairs = []
    for i in range(n_win):
        s, e = i * window_len, (i + 1) * window_len
        p, g = pred[s:e].copy(), label[s:e].copy()
        if zscore_windows:
            p, g = zscore(p), zscore(g)
        pairs.append((p, g))
    return pairs


def build_window_dataset(
    subjects: Dict[str, Dict],
    subject_ids: List[str],
    window_len: int = 180,
    zscore_windows: bool = True,
) -> List[Dict]:
    """List of {pred, label, subject, domain} windows."""
    windows = []
    for subj in subject_ids:
        info = subjects[subj]
        for p, g in window_subject(
            info["pred"], info["label"], window_len, zscore_windows
        ):
            windows.append(
                {
                    "pred": p,
                    "label": g,
                    "subject": subj,
                    "domain": info["domain"],
                }
            )
    return windows


def stitch_windows(windows: List[np.ndarray]) -> np.ndarray:
    return np.concatenate(windows, axis=0)

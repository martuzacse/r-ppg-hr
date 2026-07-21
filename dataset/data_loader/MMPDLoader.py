"""The dataloader for the MMPD dataset (mobile, multi-domain).

MMPD: Tang, J.; Chen, K.; Wang, Y.; Shi, Y.; Patel, S.; McDuff, D.; Liu, X.
"MMPD: Multi-Domain Mobile Video Physiology Dataset", IEEE EMBC 2023.
https://github.com/McJackTang/MMPD_rPPG_dataset

Why we use it (see paper): MMPD is the only public set that jointly provides
ground-truth PPG, clinical-style Fitzpatrick skin-tone labels (types 3-6, i.e.
deliberately dark-skewed), and tagged lighting / motion conditions. It therefore
tests (a) out-of-domain waveform fidelity, (b) dark-skin fairness with documented
labels, and (c) lighting/motion robustness -- in a single external set.

Each trial is a .mat with a `video` tensor (T,H,W,3, RGB in [0,1]) and `GT_ppg`
(pulse), plus condition fields: light, motion, exercise, skin_color, gender,
glasser, hair_cover, makeup. This loader subclasses BaseLoader, so the same
privacy-preserving 3-ROI landmark preprocessing (forehead + both cheeks -> 9
channels) is applied automatically; it additionally writes a sidecar CSV mapping
each saved clip to its (skin_color, light, motion) labels for the breakdowns.
"""
import glob
import os
import re
import csv
from multiprocessing import Manager

import numpy as np
import scipy.io
from dataset.data_loader.BaseLoader import BaseLoader
from tqdm import tqdm

# MMPD numeric label -> human readable (per the MMPD release).
LIGHT = {1: "LED-low", 2: "LED-high", 3: "Incandescent", 4: "Nature"}
MOTION = {1: "Stationary", 2: "Rotation", 3: "Talking", 4: "Walking"}
# skin_color is the Fitzpatrick type (MMPD covers 3-6).
FITZ = {3: "III", 4: "IV", 5: "V", 6: "VI"}


def _scalar(x):
    """Robustly pull a python scalar out of the many shapes scipy returns."""
    a = np.asarray(x).squeeze()
    while a.ndim > 0:
        a = a[0]
    try:
        return int(a)
    except (ValueError, TypeError):
        return a.item() if hasattr(a, "item") else a


class MMPDLoader(BaseLoader):
    """The data loader for the MMPD dataset."""

    def __init__(self, name, data_path, config_data, device=None):
        # sidecar condition rows, shared across worker processes
        self._cond_mgr = Manager()
        self.cond_rows = self._cond_mgr.list()
        super().__init__(name, data_path, config_data, device)
        self._dump_conditions()

    def get_raw_data(self, data_path):
        """subject*/*.mat -> [{index, path}]."""
        mats = glob.glob(os.path.join(data_path, "subject*", "*.mat"))
        if not mats:
            raise ValueError(self.dataset_name + " data paths empty! (expected subject*/*.mat)")
        dirs = []
        for m in sorted(mats):
            subj = re.search(r"subject(\d+)", m).group(0)
            trial = os.path.splitext(os.path.basename(m))[0]
            dirs.append({"index": f"{subj}_{trial}", "path": m, "subject": subj})
        return dirs

    def split_raw_data(self, data_dirs, begin, end):
        """Subject-disjoint split (keeps all trials of a subject together)."""
        if begin == 0 and end == 1:
            return data_dirs
        subjects = sorted({d["subject"] for d in data_dirs})
        chosen = set(subjects[int(begin * len(subjects)):int(end * len(subjects))])
        return [d for d in data_dirs if d["subject"] in chosen]

    def preprocess_dataset_subprocess(self, data_dirs, config_preprocess, i, file_list_dict):
        """Invoked by preprocess_dataset for multi_process."""
        saved_filename = data_dirs[i]["index"]
        frames, bvps, cond = self.read_mat(data_dirs[i]["path"])

        frames_clips, bvps_clips = self.preprocess(frames, bvps, config_preprocess)
        input_name_list, label_name_list = self.save_multi_process(
            frames_clips, bvps_clips, saved_filename)
        file_list_dict[i] = input_name_list

        # record condition labels per saved clip (for Fitzpatrick / lighting analysis)
        for input_name in input_name_list:
            clip = os.path.basename(input_name).replace(".npy", "")
            self.cond_rows.append(dict(
                clip=clip, videoid=saved_filename, subject=data_dirs[i]["subject"],
                fitzpatrick=FITZ.get(cond["skin_color"], str(cond["skin_color"])),
                skin_color=cond["skin_color"],
                light=LIGHT.get(cond["light"], str(cond["light"])),
                motion=MOTION.get(cond["motion"], str(cond["motion"]))))

    @staticmethod
    def read_mat(mat_file):
        """Reads one MMPD trial -> (frames (T,H,W,3) uint8, bvp (T,), condition dict)."""
        try:
            mat = scipy.io.loadmat(mat_file)
        except NotImplementedError:  # MATLAB v7.3 (HDF5)
            import mat73
            mat = mat73.loadmat(mat_file)
        frames = np.asarray(mat["video"])
        if frames.dtype != np.uint8:  # MMPD stores RGB in [0,1]
            frames = np.round(np.clip(frames, 0, 1) * 255).astype(np.uint8)
        bvp = np.asarray(mat["GT_ppg"]).reshape(-1)
        cond = {k: _scalar(mat.get(k, 0)) for k in
                ("light", "motion", "exercise", "skin_color", "gender",
                 "glasser", "hair_cover", "makeup")}
        return frames, bvp, cond

    # read_video/read_wave kept for API symmetry with other loaders
    @staticmethod
    def read_video(video_file):
        return MMPDLoader.read_mat(video_file)[0]

    @staticmethod
    def read_wave(bvp_file):
        return MMPDLoader.read_mat(bvp_file)[1]

    def _dump_conditions(self):
        """Write the per-clip condition sidecar next to the cached clips."""
        if not len(self.cond_rows):
            return
        out = os.path.join(self.cached_path, "mmpd_conditions.csv")
        os.makedirs(self.cached_path, exist_ok=True)
        rows = list(self.cond_rows)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"MMPD: wrote {len(rows)} condition rows -> {out}")

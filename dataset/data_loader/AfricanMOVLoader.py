"""Dataloader for African_Dataset — MOV/mp4 clips with BIO PPG in session JSON."""

import csv
import glob
import os
from collections import defaultdict

import numpy as np
from dataset.data_loader.BaseLoader import BaseLoader
from dataset.video_io import read_video_rgb_fps
from dataset.vitals.african_json_vitals import read_bp_mean, read_cms_spo2
from tqdm import tqdm


class AfricanMOVLoader(BaseLoader):
    """Loads African session videos (MOV and/or mp4) with participant-level splits."""

    def __init__(self, name, data_path, config_data, device=None):
        self.manifest_path = getattr(config_data, "MANIFEST_PATH", "") or ""
        self.target_video_fps = float(
            getattr(config_data.PREPROCESS, "TARGET_VIDEO_FPS", 30.0)
        )
        super().__init__(name, data_path, config_data, device)

    @staticmethod
    def _entry_from_video_path(video_path, video_kind="mov"):
        folder = os.path.dirname(video_path)
        parts = folder.split(os.sep)
        mu_dir = [p for p in parts if p.startswith("MU_")]
        if not mu_dir:
            return None
        participant = mu_dir[-1].replace("MU_", "", 1)
        session = parts[-1]
        json_path = os.path.join(folder, f"{participant}.json")
        if not os.path.isfile(json_path):
            return None
        base = os.path.splitext(os.path.basename(video_path))[0]
        index = f"MU_{participant}_s{session}_{base}"
        return {
            "index": index,
            "path": folder,
            "video_path": video_path,
            "mov_path": video_path if video_kind == "mov" else "",
            "video_kind": video_kind,
            "json_path": json_path,
            "participant": participant,
            "session": session,
        }

    @staticmethod
    def _entry_from_mov(mov_path):
        return AfricanMOVLoader._entry_from_video_path(mov_path, "mov")

    def get_raw_data(self, data_path):
        if self.manifest_path and os.path.isfile(self.manifest_path):
            return self._entries_from_manifest(self.manifest_path)

        entries = []
        for pattern, kind in [
            ("*.MOV", "mov"),
            ("*.mov", "mov"),
            ("*.mp4", "mp4"),
            ("*.MP4", "mp4"),
        ]:
            for video_path in sorted(glob.glob(os.path.join(data_path, "MU_*", "*", pattern))):
                if os.path.getsize(video_path) < 1024:
                    continue
                entry = self._entry_from_video_path(video_path, kind)
                if entry is not None:
                    entries.append(entry)
        if not entries:
            raise ValueError(self.dataset_name + " data paths empty!")
        return entries

    @staticmethod
    def _entries_from_manifest(manifest_path):
        entries = []
        with open(manifest_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                video_path = (row.get("video_path") or row.get("mov_path") or "").strip()
                if not video_path or not os.path.isfile(video_path):
                    continue
                if os.path.getsize(video_path) < 1024:
                    continue
                video_kind = (row.get("video_kind") or "").strip().lower()
                if not video_kind:
                    ext = os.path.splitext(video_path)[1].lower()
                    video_kind = "mov" if ext == ".mov" else "mp4"
                entries.append(
                    {
                        "index": row["index"],
                        "path": row["folder"],
                        "video_path": video_path,
                        "mov_path": row.get("mov_path") or (
                            video_path if video_kind == "mov" else ""
                        ),
                        "video_kind": video_kind,
                        "json_path": row["json_path"],
                        "participant": row["participant"],
                        "session": row["session"],
                    }
                )
        if not entries:
            raise ValueError("Manifest empty or all video paths missing: " + manifest_path)
        return entries

    def split_raw_data(self, data_dirs, begin, end):
        """Split by participant ID so all sessions from one person stay in one fold."""
        if begin == 0 and end == 1:
            return data_dirs

        groups = defaultdict(list)
        for item in data_dirs:
            groups[item["participant"]].append(item)

        participants = sorted(groups.keys())
        lo = int(begin * len(participants))
        hi = int(end * len(participants))
        chosen = set(participants[lo:hi])
        return [item for item in data_dirs if item["participant"] in chosen]

    def preprocess_dataset_subprocess(self, data_dirs, config_preprocess, i, file_list_dict):
        saved_filename = data_dirs[i]["index"]
        video_path = data_dirs[i]["video_path"]
        json_path = data_dirs[i]["json_path"]

        frames = self.read_video(video_path, self.target_video_fps)
        vital_label = getattr(config_preprocess, "VITAL_LABEL", "bio") or "bio"

        if config_preprocess.USE_PSUEDO_PPG_LABEL:
            bvps = self.generate_pos_psuedo_labels(frames, fs=self.config_data.FS)
        elif vital_label == "bio":
            bvps = self.read_ppg(json_path)
            if len(bvps) != len(frames):
                bvps = self.resample_ppg_to_frames(json_path, len(frames))
        elif vital_label == "spo2":
            bvps = self.read_vital_waveform(json_path, len(frames), "spo2")
        elif vital_label in ("bp_systolic", "bp_diastolic"):
            bp = read_bp_mean(json_path)
            if bp is None:
                print(f"Warning: skipping {saved_filename} — no parseable BP in JSON")
                return
            scalar = bp[0] if vital_label == "bp_systolic" else bp[1]
            bvps = np.full(len(frames), scalar, dtype=np.float64)
        else:
            raise ValueError(f"Unsupported VITAL_LABEL: {vital_label}")

        frames_clips, bvps_clips = self.preprocess(frames, bvps, config_preprocess)
        input_name_list, _ = self.save_multi_process(frames_clips, bvps_clips, saved_filename)
        file_list_dict[i] = input_name_list

    @staticmethod
    def read_video(video_file, target_fps=30.0):
        return read_video_rgb_fps(video_file, target_fps=target_fps)

    @staticmethod
    def read_ppg(json_path):
        """BIO wearable PPG from session JSON (SEQ, MS_SINCE_START, PPG)."""
        ppg, _ = AfricanMOVLoader.read_ppg_timed(json_path)
        return ppg

    @staticmethod
    def read_ppg_timed(json_path):
        import json

        with open(json_path) as f:
            meta = json.load(f)
        bio = meta["scenarios"][0]["recordings"]["BIO"]
        rows = bio[1:] if bio and bio[0][0] == "SEQ" else bio
        ms = np.asarray([float(r[1]) for r in rows], dtype=np.float64)
        ppg = np.asarray([float(r[2]) for r in rows], dtype=np.float64)
        return ppg, ms

    @staticmethod
    def resample_ppg_to_frames(json_path, target_length):
        ppg, ms = AfricanMOVLoader.read_ppg_timed(json_path)
        return AfricanMOVLoader.resample_timed_series(ppg, ms, target_length)

    @staticmethod
    def read_vital_waveform(json_path, target_length, column="spo2"):
        if column == "spo2":
            values, ms = read_cms_spo2(json_path)
        else:
            from dataset.vitals.african_json_vitals import read_cms_timed

            values, ms = read_cms_timed(json_path, column)
        return AfricanMOVLoader.resample_timed_series(values, ms, target_length)

    @staticmethod
    def resample_timed_series(values, ms, target_length):
        if len(values) < 2:
            return BaseLoader.resample_ppg(values, target_length)
        t_frame = np.linspace(ms[0], ms[-1], target_length)
        return np.interp(t_frame, ms, values).astype(np.float64)

    def preprocess_dataset(self, data_dirs, config_preprocess, begin, end):
        data_dirs_split = self.split_raw_data(data_dirs, begin, end)
        kinds = {d.get("video_kind", "mov") for d in data_dirs_split}
        print(
            f"Preprocessing {len(data_dirs_split)} video clips "
            f"({len({d['participant'] for d in data_dirs_split})} participants, "
            f"kinds={sorted(kinds)})...",
            end="\n\n",
        )
        file_list_dict = self.sequential_preprocess_manager(
            data_dirs_split, config_preprocess
        )
        self.build_file_list(file_list_dict)
        self.load_preprocessed_data()
        print("Total Number of raw files preprocessed:", len(data_dirs_split), end="\n\n")

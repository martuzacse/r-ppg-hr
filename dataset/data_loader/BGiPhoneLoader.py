"""Dataloader for BG Project iPhone 16 Pro Max MOV clips (Excel HR ground truth)."""

import csv
import os
from collections import defaultdict

from dataset.data_loader.AfricanMOVLoader import AfricanMOVLoader


class BGiPhoneLoader(AfricanMOVLoader):
    """iPhone MOV sessions from BG_Project Raw_Data + manifest CSV (hr_bpm per session)."""

    def get_raw_data(self, data_path):
        if self.manifest_path and os.path.isfile(self.manifest_path):
            return self._entries_from_bg_manifest(self.manifest_path)
        raise ValueError(
            f"{self.dataset_name}: set TEST.DATA.MANIFEST_PATH to a BG manifest CSV."
        )

    @staticmethod
    def _entries_from_bg_manifest(manifest_path):
        entries = []
        with open(manifest_path, newline="") as f:
            for row in csv.DictReader(f):
                mov_path = row["mov_path"]
                if not os.path.isfile(mov_path) or os.path.getsize(mov_path) < 1024:
                    continue
                entries.append(
                    {
                        "index": row["index"],
                        "path": row["folder"],
                        "mov_path": mov_path,
                        "participant": row["participant"],
                        "session": row["session"],
                        "lighting": row.get("lighting", ""),
                        "hr_bpm": float(row["hr_bpm"]),
                        "mode": row.get("mode", ""),
                    }
                )
        if not entries:
            raise ValueError("BG manifest empty or all MOV paths missing: " + manifest_path)
        return entries

    def split_raw_data(self, data_dirs, begin, end):
        """Split by participant (all clips from one subject stay in the same fold)."""
        if begin == 0 and end == 1:
            return data_dirs

        groups = defaultdict(list)
        for item in data_dirs:
            groups[item["participant"]].append(item)

        def _key(p):
            try:
                return int(p.split("_")[1])
            except (IndexError, ValueError):
                return p

        participants = sorted(groups.keys(), key=_key)
        lo = int(begin * len(participants))
        hi = int(end * len(participants))
        chosen = set(participants[lo:hi])
        return [item for item in data_dirs if item["participant"] in chosen]

    def preprocess_dataset_subprocess(self, data_dirs, config_preprocess, i, file_list_dict):
        saved_filename = data_dirs[i]["index"]
        mov_path = data_dirs[i]["mov_path"]
        frames = self.read_video(mov_path, self.target_video_fps)
        if config_preprocess.USE_PSUEDO_PPG_LABEL:
            bvps = self.generate_pos_psuedo_labels(frames, fs=self.config_data.FS)
        else:
            bvps = self.generate_pos_psuedo_labels(frames, fs=self.config_data.FS)
        frames_clips, bvps_clips = self.preprocess(frames, bvps, config_preprocess)
        input_name_list, _ = self.save_multi_process(frames_clips, bvps_clips, saved_filename)
        file_list_dict[i] = input_name_list

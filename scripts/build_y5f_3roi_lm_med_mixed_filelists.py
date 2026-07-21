#!/usr/bin/env python3
"""Build 70/15/15 participant-level CSVs from YOLO5Face landmark-3ROI caches.

Mirrors build_dnn_3roi_mixed_filelists.py but points to the Y5F landmark caches.
"""

import argparse
import csv
import glob
import os
import re
import random

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RANDOM_SEED = 100
SPLIT_TRAIN_END = 0.7
SPLIT_VALID_END = 0.85

SUFFIX = (
    "SizeW72_SizeH72_ClipLength180_DataTypeStandardized_"
    "DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendY5F_"
    "Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse_RoiModestack_three_landmarks"
)

UBFC_CACHE = os.path.join(
    PROJECT_ROOT, f"preprocessed/UBFC_Y5F_3ROI_LM_MED/UBFC-rPPG_{SUFFIX}"
)
AFRICAN_CACHE = os.path.join(
    PROJECT_ROOT, f"preprocessed/African_MOV_Y5F_3ROI_LM_MED/African-MOV_{SUFFIX}"
)
OUT_DIR = os.path.join(
    PROJECT_ROOT, "preprocessed/Mixed_UBFC_African_Y5F_3ROI_LM_MED/DataFileLists_videos"
)
MANIFEST = os.path.join(PROJECT_ROOT, "preprocessed/African_MOV/manifest_all_videos.csv")


def ubfc_subject_from_path(path):
    m = re.match(r"(subject\d+)_input", os.path.basename(path))
    return m.group(1) if m else None


def collect_ubfc_clips(ubfc_cache):
    by_subject = {}
    for path in sorted(glob.glob(os.path.join(ubfc_cache, "**", "*_input*.npy"), recursive=True)):
        subj = ubfc_subject_from_path(path)
        if not subj:
            continue
        if not os.path.isfile(path.replace("input", "label")):
            continue
        by_subject.setdefault(("ubfc", subj), []).append(path)
    return by_subject


def collect_african_clips(manifest_path, african_cache):
    by_participant = {}
    stats = {"mov": 0, "mp4": 0, "missing": 0}
    with open(manifest_path, newline="") as f:
        for row in csv.DictReader(f):
            video_path = (row.get("video_path") or row.get("mov_path") or "").strip()
            if not video_path or not os.path.isfile(video_path):
                continue
            index = row["index"]
            participant = row["participant"]
            kind = (row.get("video_kind") or "").lower()
            clips = sorted(glob.glob(os.path.join(african_cache, "**", f"{index}_input*.npy"), recursive=True))
            if not clips:
                stats["missing"] += 1
                continue
            stats["mp4" if kind == "mp4" else "mov"] += 1
            by_participant.setdefault(("african", participant), []).extend(clips)
    print(f"African Y5F-LM clips cached: mov={stats['mov']} mp4={stats['mp4']} missing={stats['missing']}")
    return by_participant


def split_participants(keys):
    keys = sorted(keys)
    random.seed(RANDOM_SEED)
    random.shuffle(keys)
    n = len(keys)
    return {
        "train": set(keys[: int(SPLIT_TRAIN_END * n)]),
        "valid": set(keys[int(SPLIT_TRAIN_END * n): int(SPLIT_VALID_END * n)]),
        "test": set(keys[int(SPLIT_VALID_END * n):]),
    }


def write_split(name, keys, ubfc_map, african_map, out_dir):
    rows, counts = [], {"ubfc": 0, "african": 0, "ubfc_p": 0, "african_p": 0}
    for key in sorted(keys):
        source, _ = key
        clips = ubfc_map.get(key, []) if source == "ubfc" else african_map.get(key, [])
        for path in sorted(clips):
            rows.append(path)
            counts[source] += 1
        if clips:
            counts[f"{source}_p"] += 1
    out_path = os.path.join(out_dir, f"mixed_{name}.csv")
    pd.DataFrame({"input_files": rows}).to_csv(out_path, index=False)
    print(f"{name}: {len(rows)} clips | UBFC {counts['ubfc_p']} subj ({counts['ubfc']}) "
          f"| African {counts['african_p']} subj ({counts['african']}) -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=MANIFEST)
    parser.add_argument("--out_dir", default=OUT_DIR)
    parser.add_argument("--african-cache", default=AFRICAN_CACHE)
    parser.add_argument("--ubfc-cache", default=UBFC_CACHE)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ubfc_map = collect_ubfc_clips(args.ubfc_cache)
    african_map = collect_african_clips(args.manifest, args.african_cache)
    all_keys = set(ubfc_map) | set(african_map)
    print(f"Participants: UBFC={len(ubfc_map)} African={len(african_map)} total={len(all_keys)}")

    folds = split_participants(all_keys)
    for split in ("train", "valid", "test"):
        write_split(split, folds[split], ubfc_map, african_map, args.out_dir)


if __name__ == "__main__":
    main()

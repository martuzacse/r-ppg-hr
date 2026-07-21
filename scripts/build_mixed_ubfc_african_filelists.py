#!/usr/bin/env python3
"""Build 70/15/15 participant-level train/valid/test CSVs mixing UBFC + African MOV caches."""

import argparse
import csv
import glob
import os
import re
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RANDOM_SEED = 100
SPLIT_TRAIN_END = 0.7
SPLIT_VALID_END = 0.85

UBFC_CACHE = os.path.join(
    PROJECT_ROOT,
    "preprocessed/UBFC/UBFC-rPPG_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_"
    "DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendHC_Large_boxTrue_"
    "Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse",
)
AFRICAN_CACHE = os.path.join(
    PROJECT_ROOT,
    "preprocessed/African_MOV/African-MOV_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_"
    "DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendHC_Large_boxTrue_"
    "Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse",
)
UBFC_ALL_CSV = os.path.join(
    PROJECT_ROOT,
    "preprocessed/UBFC/DataFileLists/UBFC-rPPG_SizeW72_SizeH72_ClipLength180_"
    "DataTypeStandardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_"
    "BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse_0.0_1.0.csv",
)
MANIFEST = os.path.join(PROJECT_ROOT, "preprocessed/African_MOV/manifest_all_videos.csv")
OUT_DIR = os.path.join(PROJECT_ROOT, "preprocessed/Mixed_UBFC_African/DataFileLists")


def ubfc_subject_from_path(path):
    name = os.path.basename(path)
    m = re.match(r"(subject\d+)_input", name)
    return m.group(1) if m else None


def collect_ubfc_clips():
    """participant_id -> list of input .npy paths."""
    df = pd.read_csv(UBFC_ALL_CSV)
    by_subject = {}
    for path in df["input_files"]:
        path = str(path)
        subj = ubfc_subject_from_path(path)
        if not subj or not os.path.isfile(path):
            continue
        label = path.replace("input", "label")
        if not os.path.isfile(label):
            continue
        key = ("ubfc", subj)
        by_subject.setdefault(key, []).append(path)
    return by_subject


def collect_african_clips():
    by_participant = {}
    with open(MANIFEST, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            video_path = (row.get("video_path") or row.get("mov_path") or "").strip()
            if not video_path or not os.path.isfile(video_path):
                continue
            if os.path.getsize(video_path) < 1024:
                continue
            index = row["index"]
            participant = row["participant"]
            pattern = os.path.join(AFRICAN_CACHE, f"{index}_input*.npy")
            clips = sorted(glob.glob(pattern))
            if not clips:
                continue
            key = ("african", participant)
            by_participant.setdefault(key, []).extend(clips)
    return by_participant


def split_participants(participant_keys):
    import random

    keys = sorted(participant_keys)
    random.seed(RANDOM_SEED)
    random.shuffle(keys)
    n = len(keys)
    lo_train = int(SPLIT_TRAIN_END * n)
    lo_valid = int(SPLIT_VALID_END * n)
    return {
        "train": set(keys[:lo_train]),
        "valid": set(keys[lo_train:lo_valid]),
        "test": set(keys[lo_valid:]),
    }


def write_split(name, keys, ubfc_map, african_map, out_dir):
    rows = []
    counts = {"ubfc": 0, "african": 0, "ubfc_p": 0, "african_p": 0}
    for key in sorted(keys):
        source, pid = key
        clips = ubfc_map.get(key, []) if source == "ubfc" else african_map.get(key, [])
        for path in sorted(clips):
            rows.append(path)
            counts[source] += 1
        if source == "ubfc" and clips:
            counts["ubfc_p"] += 1
        if source == "african" and clips:
            counts["african_p"] += 1

    out_path = os.path.join(out_dir, f"mixed_{name}.csv")
    pd.DataFrame({"input_files": rows}).to_csv(out_path, index=False)
    print(
        f"{name}: {len(rows)} clips | UBFC {counts['ubfc_p']} subjects "
        f"({counts['ubfc']} clips) | African {counts['african_p']} subjects "
        f"({counts['african']} clips) -> {out_path}"
    )
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default=OUT_DIR)
    args = parser.parse_args()
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    ubfc_map = collect_ubfc_clips()
    african_map = collect_african_clips()
    all_keys = set(ubfc_map) | set(african_map)
    print(f"Participants: UBFC={len(ubfc_map)} African={len(african_map)} total={len(all_keys)}")

    folds = split_participants(all_keys)
    for split in ("train", "valid", "test"):
        write_split(split, folds[split], ubfc_map, african_map, out_dir)

    summary = os.path.join(out_dir, "mixed_split_summary.csv")
    with open(summary, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "participants", "ubfc_participants", "african_participants"])
        for split in ("train", "valid", "test"):
            keys = folds[split]
            w.writerow([
                split,
                len(keys),
                sum(1 for k in keys if k[0] == "ubfc"),
                sum(1 for k in keys if k[0] == "african"),
            ])
    print(f"Summary -> {summary}")


if __name__ == "__main__":
    main()

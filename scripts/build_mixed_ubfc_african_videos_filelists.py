#!/usr/bin/env python3
"""Build 70/15/15 participant-level train/valid/test CSVs: UBFC + African MOV + mp4."""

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

UBFC_CACHE_DEFAULT = os.path.join(
    PROJECT_ROOT,
    "preprocessed/UBFC/UBFC-rPPG_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_"
    "DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendHC_Large_boxTrue_"
    "Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse",
)
AFRICAN_CACHE_DEFAULT = os.path.join(
    PROJECT_ROOT,
    "preprocessed/African_MOV/African-MOV_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_"
    "DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendHC_Large_boxTrue_"
    "Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse",
)
UBFC_ALL_CSV_DEFAULT = os.path.join(
    PROJECT_ROOT,
    "preprocessed/UBFC/DataFileLists/UBFC-rPPG_SizeW72_SizeH72_ClipLength180_"
    "DataTypeStandardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_"
    "BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse_0.0_1.0.csv",
)
OUT_DIR_DEFAULT = os.path.join(
    PROJECT_ROOT, "preprocessed/Mixed_UBFC_African/DataFileLists_videos"
)

ROI_SUFFIX = (
    "Crop_faceTrue_BackendHC_Large_boxTrue_Large_size1.5_"
    "Dyamic_DetFalse_det_len30_Median_face_boxFalse_RoiModestack_three"
)
UBFC_CACHE_3ROI = os.path.join(
    PROJECT_ROOT,
    "preprocessed/UBFC_3roi/UBFC-rPPG_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_"
    "DataAugNone_LabelTypeDiffNormalized_" + ROI_SUFFIX,
)
AFRICAN_CACHE_3ROI = os.path.join(
    PROJECT_ROOT,
    "preprocessed/African_MOV_3roi/African-MOV_SizeW72_SizeH72_ClipLength180_DataTypeStandardized_"
    "DataAugNone_LabelTypeDiffNormalized_" + ROI_SUFFIX,
)
UBFC_ALL_CSV_3ROI = os.path.join(
    PROJECT_ROOT,
    "preprocessed/UBFC_3roi/DataFileLists/UBFC-rPPG_SizeW72_SizeH72_ClipLength180_"
    "DataTypeStandardized_DataAugNone_LabelTypeDiffNormalized_"
    + ROI_SUFFIX + "_0.0_1.0.csv",
)
OUT_DIR_3ROI = os.path.join(
    PROJECT_ROOT, "preprocessed/Mixed_UBFC_African_3roi/DataFileLists_videos"
)
MANIFEST = os.path.join(PROJECT_ROOT, "preprocessed/African_MOV/manifest_all_videos.csv")


def ubfc_subject_from_path(path):
    name = os.path.basename(path)
    m = re.match(r"(subject\d+)_input", name)
    return m.group(1) if m else None


def collect_ubfc_clips(ubfc_all_csv, ubfc_cache=None):
    df = pd.read_csv(ubfc_all_csv)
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


def collect_african_clips(manifest_path, african_cache):
    by_participant = {}
    stats = {"mov": 0, "mp4": 0, "missing": 0}
    with open(manifest_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            video_path = (row.get("video_path") or row.get("mov_path") or "").strip()
            if not video_path or not os.path.isfile(video_path):
                continue
            index = row["index"]
            participant = row["participant"]
            kind = (row.get("video_kind") or "").lower()
            clips = sorted(glob.glob(os.path.join(african_cache, f"{index}_input*.npy")))
            if not clips:
                stats["missing"] += 1
                continue
            if kind == "mp4":
                stats["mp4"] += 1
            else:
                stats["mov"] += 1
            key = ("african", participant)
            by_participant.setdefault(key, []).extend(clips)
    print(f"African manifest clips cached: mov={stats['mov']} mp4={stats['mp4']} missing={stats['missing']}")
    return by_participant


def split_participants(participant_keys):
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
    parser.add_argument("--manifest", default=MANIFEST)
    parser.add_argument("--out_dir", default=OUT_DIR_DEFAULT)
    parser.add_argument("--african-cache", default=AFRICAN_CACHE_DEFAULT)
    parser.add_argument("--ubfc-cache", default=UBFC_CACHE_DEFAULT)
    parser.add_argument(
        "--ubfc-all-csv",
        default=UBFC_ALL_CSV_DEFAULT,
        help="Merged UBFC file list CSV (0.0-1.0)",
    )
    args = parser.parse_args()
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.isfile(args.manifest):
        raise FileNotFoundError(
            f"Missing {args.manifest}. Run: python scripts/build_african_mov_manifest.py"
        )
    if not os.path.isfile(args.ubfc_all_csv):
        raise FileNotFoundError(
            f"Missing {args.ubfc_all_csv}. Run UBFC 3roi preprocess + merge_ubfc_file_lists.py"
        )

    ubfc_map = collect_ubfc_clips(args.ubfc_all_csv)
    african_map = collect_african_clips(args.manifest, args.african_cache)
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

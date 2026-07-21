#!/usr/bin/env python3
"""Balanced mixed splits: equal UBFC and African participant counts per train/val/test (undersample African)."""

import argparse
import csv
import glob
import os
import random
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
OUT_DIR = os.path.join(
    PROJECT_ROOT, "preprocessed/Mixed_UBFC_African/DataFileLists_balanced"
)


def ubfc_subject_from_path(path):
    name = os.path.basename(path)
    m = re.match(r"(subject\d+)_input", name)
    return m.group(1) if m else None


def collect_ubfc_clips():
    df = pd.read_csv(UBFC_ALL_CSV)
    by_subject = {}
    for path in df["input_files"]:
        path = str(path)
        subj = ubfc_subject_from_path(path)
        if not subj or not os.path.isfile(path):
            continue
        if not os.path.isfile(path.replace("input", "label")):
            continue
        by_subject.setdefault(subj, []).append(path)
    return by_subject


def collect_african_clips():
    by_participant = {}
    with open(MANIFEST, newline="") as f:
        for row in csv.DictReader(f):
            video_path = (row.get("video_path") or row.get("mov_path") or "").strip()
            if not video_path or not os.path.isfile(video_path):
                continue
            if os.path.getsize(video_path) < 1024:
                continue
            index = row["index"]
            participant = row["participant"]
            clips = sorted(glob.glob(os.path.join(AFRICAN_CACHE, f"{index}_input*.npy")))
            if not clips:
                continue
            by_participant.setdefault(participant, []).extend(clips)
    return by_participant


def split_subject_ids(subject_ids):
    """70/15/15 on sorted-then-shuffled subject IDs within one dataset."""
    ids = sorted(subject_ids)
    random.seed(RANDOM_SEED)
    random.shuffle(ids)
    n = len(ids)
    lo_train = int(SPLIT_TRAIN_END * n)
    lo_valid = int(SPLIT_VALID_END * n)
    return {
        "train": ids[:lo_train],
        "valid": ids[lo_train:lo_valid],
        "test": ids[lo_valid:],
    }


def subsample_african(african_ids, n_ubfc, rng):
    """Pick n_ubfc African participants; use all if fewer available."""
    if len(african_ids) <= n_ubfc:
        return list(african_ids)
    return rng.sample(list(african_ids), n_ubfc)


def write_split_csv(name, ubfc_ids, african_ids, ubfc_map, african_map, out_dir):
    rows = []
    for subj in sorted(ubfc_ids):
        rows.extend(sorted(ubfc_map[subj]))
    for pid in sorted(african_ids):
        rows.extend(sorted(african_map[pid]))
    out_path = os.path.join(out_dir, f"mixed_{name}_balanced.csv")
    pd.DataFrame({"input_files": rows}).to_csv(out_path, index=False)
    n_ubfc_clips = sum(len(ubfc_map[s]) for s in ubfc_ids)
    n_afr_clips = sum(len(african_map[p]) for p in african_ids)
    print(
        f"{name}: {len(rows)} clips | UBFC {len(ubfc_ids)} subjects ({n_ubfc_clips} clips) | "
        f"African {len(african_ids)} subjects ({n_afr_clips} clips) -> {out_path}"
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
    print(f"Available: UBFC subjects={len(ubfc_map)} African participants={len(african_map)}")

    ubfc_folds = split_subject_ids(ubfc_map.keys())
    african_folds = split_subject_ids(african_map.keys())
    rng = random.Random(RANDOM_SEED)

    summary_rows = []
    for split in ("train", "valid", "test"):
        ubfc_ids = ubfc_folds[split]
        n_match = len(ubfc_ids)
        african_ids = subsample_african(african_folds[split], n_match, rng)
        write_split_csv(split, ubfc_ids, african_ids, ubfc_map, african_map, out_dir)
        summary_rows.append(
            {
                "split": split,
                "ubfc_subjects": len(ubfc_ids),
                "african_subjects": len(african_ids),
                "ubfc_clips": sum(len(ubfc_map[s]) for s in ubfc_ids),
                "african_clips": sum(len(african_map[p]) for p in african_ids),
            }
        )

    summary_path = os.path.join(out_dir, "mixed_balanced_summary.csv")
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"Summary -> {summary_path}")


if __name__ == "__main__":
    main()

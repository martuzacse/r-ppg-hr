#!/usr/bin/env python3
"""Build train/valid/test file-list CSVs from existing BG preprocessed cache + 70/15/15 split."""

import argparse
import csv
import glob
import os

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def clip_index_from_path(path):
    base = os.path.basename(path)
    # BG_Subject_10_fasting_unknown_IMG_7860_input0.npy -> BG_Subject_10_fasting_unknown_IMG_7860
    if "_input" in base:
        return base.rsplit("_input", 1)[0]
    return os.path.splitext(base)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache_glob",
        default=os.path.join(
            PROJECT_ROOT,
            "preprocessed/BG_iPhone/BG-iPhone_SizeW*/*_input*.npy",
        ),
    )
    parser.add_argument(
        "--split_csv",
        default=os.path.join(
            PROJECT_ROOT, "preprocessed/BG_iPhone/participant_split_70_15_15.csv"
        ),
    )
    parser.add_argument(
        "--manifest",
        default=os.path.join(PROJECT_ROOT, "preprocessed/BG_iPhone/manifest_all.csv"),
    )
    parser.add_argument(
        "--out_dir",
        default=os.path.join(PROJECT_ROOT, "preprocessed/BG_iPhone/DataFileLists"),
    )
    args = parser.parse_args()

    with open(args.split_csv, newline="") as f:
        p2split = {r["participant"]: r["split"] for r in csv.DictReader(f)}

    with open(args.manifest, newline="") as f:
        index_to_participant = {r["index"]: r["participant"] for r in csv.DictReader(f)}

    paths = sorted(glob.glob(args.cache_glob))
    if not paths:
        raise FileNotFoundError(f"No preprocessed clips: {args.cache_glob}")

    buckets = {"train": [], "valid": [], "test": []}
    skipped = 0
    for path in paths:
        clip_idx = clip_index_from_path(path)
        participant = index_to_participant.get(clip_idx)
        if participant is None:
            skipped += 1
            continue
        split = p2split.get(participant)
        if split not in buckets:
            skipped += 1
            continue
        buckets[split].append(path)

    os.makedirs(args.out_dir, exist_ok=True)
    for split, files in buckets.items():
        out_path = os.path.join(args.out_dir, f"bg_{split}_70_15_15.csv")
        df = pd.DataFrame(sorted(set(files)), columns=["input_files"])
        df.to_csv(out_path, index=False)
        participants = {
            index_to_participant[clip_index_from_path(p)]
            for p in files
            if clip_index_from_path(p) in index_to_participant
        }
        print(f"{split}: {len(df)} chunks -> {out_path} ({len(participants)} subjects)")
    if skipped:
        print(f"Warning: skipped {skipped} paths (index not in manifest)")


if __name__ == "__main__":
    main()

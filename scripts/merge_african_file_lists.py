#!/usr/bin/env python3
"""Merge SLURM array fragment CSVs into train/valid/test file lists."""

import argparse
import glob
import os
import sys

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import get_config


def merge_split(config, split):
    if split == "train":
        cfg = config.TRAIN.DATA
    elif split == "valid":
        cfg = config.VALID.DATA
    else:
        cfg = config.TEST.DATA

    frag_dir = os.path.join(
        os.path.dirname(cfg.FILE_LIST_PATH), "fragments", split
    )
    frag_csvs = sorted(glob.glob(os.path.join(frag_dir, "task_*.csv")))
    if not frag_csvs:
        raise FileNotFoundError(f"No fragment CSVs in {frag_dir}")

    frames = []
    for path in frag_csvs:
        df = pd.read_csv(path)
        frames.append(df)
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["input_files"]).sort_values("input_files")

    os.makedirs(os.path.dirname(cfg.FILE_LIST_PATH), exist_ok=True)
    merged.to_csv(cfg.FILE_LIST_PATH, index=False)
    print(f"{split}: {len(merged)} clips -> {cfg.FILE_LIST_PATH}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", required=True)
    args = parser.parse_args()

    config_path = args.config_file
    if not os.path.isabs(config_path):
        config_path = os.path.join(PROJECT_ROOT, config_path)

    os.chdir(PROJECT_ROOT)
    config = get_config(argparse.Namespace(config_file=config_path))

    for split in ("train", "valid", "test"):
        merge_split(config, split)


if __name__ == "__main__":
    main()

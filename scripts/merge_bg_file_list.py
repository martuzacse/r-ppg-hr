#!/usr/bin/env python3
"""Merge SLURM array fragment CSVs into BG iPhone test file list."""

import argparse
import glob
import os
import sys

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import get_config


def merge_test(config):
    cfg = config.TEST.DATA
    frag_dir = os.path.join(os.path.dirname(cfg.FILE_LIST_PATH), "fragments", "test")
    frag_csvs = sorted(glob.glob(os.path.join(frag_dir, "task_*.csv")))
    if not frag_csvs:
        raise FileNotFoundError(f"No fragment CSVs in {frag_dir}")

    frames = [pd.read_csv(path) for path in frag_csvs]
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["input_files"]).sort_values("input_files")

    os.makedirs(os.path.dirname(cfg.FILE_LIST_PATH), exist_ok=True)
    merged.to_csv(cfg.FILE_LIST_PATH, index=False)
    print(f"test: {len(merged)} chunks -> {cfg.FILE_LIST_PATH}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", required=True)
    args = parser.parse_args()

    config_path = args.config_file
    if not os.path.isabs(config_path):
        config_path = os.path.join(PROJECT_ROOT, config_path)

    os.chdir(PROJECT_ROOT)
    config = get_config(argparse.Namespace(config_file=config_path))
    merge_test(config)


if __name__ == "__main__":
    main()

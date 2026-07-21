#!/usr/bin/env python3
"""Print MOV clip counts per split for SLURM array sizing."""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from config import get_config
from dataset.data_loader.AfricanMOVLoader import AfricanMOVLoader


def count_split(config, split):
    if split == "train":
        cfg = config.TRAIN.DATA
    elif split == "valid":
        cfg = config.VALID.DATA
    else:
        cfg = config.TEST.DATA

    loader = AfricanMOVLoader.__new__(AfricanMOVLoader)
    loader.manifest_path = getattr(cfg, "MANIFEST_PATH", "") or ""
    entries = loader.get_raw_data(cfg.DATA_PATH)
    subset = loader.split_raw_data(entries, cfg.BEGIN, cfg.END)
    participants = len({e["participant"] for e in subset})
    return len(subset), participants


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", required=True)
    parser.add_argument("--split", choices=["train", "valid", "test", "all"], default="all")
    args = parser.parse_args()

    config_path = args.config_file
    if not os.path.isabs(config_path):
        config_path = os.path.join(PROJECT_ROOT, config_path)
    os.chdir(PROJECT_ROOT)
    config = get_config(argparse.Namespace(config_file=config_path))

    splits = ("train", "valid", "test") if args.split == "all" else (args.split,)
    for split in splits:
        n_clips, n_part = count_split(config, split)
        print(f"{split}_clips={n_clips}")
        print(f"{split}_participants={n_part}")


if __name__ == "__main__":
    main()

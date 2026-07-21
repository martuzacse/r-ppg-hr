#!/usr/bin/env python3
"""One-time preprocess of BG iPhone MOVs into preprocessed/BG_iPhone cache."""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from config import get_config
from dataset.data_loader.BGiPhoneLoader import BGiPhoneLoader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_file",
        default="configs/BG_IPHONE_AFRICAN_FULL_MODEL_ONLY_TEST.yaml",
    )
    args = parser.parse_args()
    if not os.path.isabs(args.config_file):
        args.config_file = os.path.join(PROJECT_ROOT, args.config_file)

    os.chdir(PROJECT_ROOT)
    config = get_config(args)
    config.defrost()
    config.TEST.DATA.DO_PREPROCESS = True
    config.freeze()

    BGiPhoneLoader(
        "test",
        config.TEST.DATA.DATA_PATH,
        config.TEST.DATA,
        device=config.DEVICE,
    )
    print("BG iPhone preprocess done.")


if __name__ == "__main__":
    main()

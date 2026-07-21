#!/usr/bin/env python3
"""Run only_test with a saved best-epoch checkpoint (no retrain)."""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from config import get_config
from main import build_data_loader
from neural_methods.trainer.EfficientPhysTrainer import EfficientPhysTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", required=True)
    parser.add_argument("--model_path", required=True)
    args = parser.parse_args()

    if not os.path.isabs(args.config_file):
        args.config_file = os.path.join(PROJECT_ROOT, args.config_file)
    os.chdir(PROJECT_ROOT)

    ns = argparse.Namespace(config_file=args.config_file)
    config = get_config(ns)
    config.defrost()
    config.TOOLBOX_MODE = "only_test"
    config.INFERENCE.MODEL_PATH = os.path.abspath(args.model_path)
    config.NUM_OF_GPU_TRAIN = 1
    config.freeze()

    data_loader_dict = {
        "train": None,
        "valid": None,
        "test": build_data_loader(config, "test"),
    }
    trainer = EfficientPhysTrainer(config, data_loader_dict)
    trainer.test(data_loader_dict)


if __name__ == "__main__":
    main()

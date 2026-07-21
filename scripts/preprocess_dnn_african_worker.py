#!/usr/bin/env python3
"""Preprocess African MOV+mp4 clips with DNN face detection (SLURM array worker)."""

import argparse
import csv
import glob
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import get_config
from dataset.data_loader.AfricanMOVLoader import AfricanMOVLoader


def split_name_to_cfg(config, split):
    if split == "train":
        return config.TRAIN.DATA
    if split == "valid":
        return config.VALID.DATA
    if split == "test":
        return config.TEST.DATA
    raise ValueError(f"Unknown split: {split}")


def clips_already_done(cached_path, index):
    return bool(glob.glob(os.path.join(cached_path, f"{index}_input*.npy")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", required=True)
    parser.add_argument("--split", choices=["train", "valid", "test"], required=True)
    parser.add_argument("--task_id", type=int, required=True)
    parser.add_argument("--num_tasks", type=int, required=True)
    args = parser.parse_args()

    config_path = args.config_file
    if not os.path.isabs(config_path):
        config_path = os.path.join(PROJECT_ROOT, config_path)

    os.chdir(PROJECT_ROOT)
    config = get_config(argparse.Namespace(config_file=config_path))
    cfg = split_name_to_cfg(config, args.split)

    loader = AfricanMOVLoader.__new__(AfricanMOVLoader)
    loader.dataset_name = cfg.DATASET
    loader.raw_data_path = cfg.DATA_PATH
    loader.cached_path = cfg.CACHED_PATH
    loader.config_data = cfg
    loader.manifest_path = getattr(cfg, "MANIFEST_PATH", "") or ""
    loader.target_video_fps = float(getattr(cfg.PREPROCESS, "TARGET_VIDEO_FPS", 30.0))
    loader.inputs = []
    loader.labels = []

    # Initialize the face detector
    backend = cfg.PREPROCESS.CROP_FACE.BACKEND
    if backend == "DNN":
        from dataset.data_loader.face_detector.DNNFaceDetector import DNNFaceDetector
        loader.dnn_detector = DNNFaceDetector(conf_threshold=0.5)
        print("DNN face detector loaded ✓")
    elif "Y5F" in backend:
        from dataset.data_loader.face_detector.YOLO5Face import YOLO5Face
        loader.Y5FObj = YOLO5Face(backend, device="cpu")
        print("YOLO5Face detector loaded (CPU) ✓")

    os.makedirs(loader.cached_path, exist_ok=True)
    data_dirs = loader.split_raw_data(
        loader.get_raw_data(cfg.DATA_PATH), cfg.BEGIN, cfg.END
    )
    assigned = [
        (i, data_dirs[i])
        for i in range(len(data_dirs))
        if i % args.num_tasks == args.task_id
    ]

    print(
        f"split={args.split} task={args.task_id}/{args.num_tasks} "
        f"clips={len(assigned)}/{len(data_dirs)} cached={loader.cached_path}"
    )

    fragment_paths = []
    for i, entry in assigned:
        if clips_already_done(loader.cached_path, entry["index"]):
            print(f"skip existing {entry['index']}")
            paths = sorted(
                glob.glob(
                    os.path.join(loader.cached_path, f"{entry['index']}_input*.npy")
                )
            )
            fragment_paths.extend(paths)
            continue

        file_list_dict = {}
        loader.preprocess_dataset_subprocess(
            [entry], cfg.PREPROCESS, 0, file_list_dict
        )
        fragment_paths.extend(file_list_dict.get(0, []))
        print(f"done {entry['index']} -> {len(file_list_dict.get(0, []))} chunks")

    frag_dir = os.path.join(
        os.path.dirname(cfg.FILE_LIST_PATH), "fragments", args.split
    )
    os.makedirs(frag_dir, exist_ok=True)
    frag_csv = os.path.join(frag_dir, f"task_{args.task_id:04d}.csv")
    with open(frag_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["input_files"])
        for p in sorted(fragment_paths):
            w.writerow([p])
    print(f"wrote fragment {frag_csv} ({len(fragment_paths)} clips)")


if __name__ == "__main__":
    main()

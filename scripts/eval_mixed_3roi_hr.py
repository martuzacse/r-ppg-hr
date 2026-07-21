#!/usr/bin/env python3
"""Evaluate mixed 3-ROI 9ch HR test pickle (same breakdowns as full-face mixed run)."""

import argparse
import glob
import os
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_default_pickle():
    pattern = os.path.join(
        PROJECT_ROOT,
        "runs/exp_mixed_ubfc_african_mov_mp4_3roi",
        "**",
        "*saved_test_outputs*.pickle",
    )
    matches = sorted(glob.glob(pattern, recursive=True), key=os.path.getmtime, reverse=True)
    return matches[0] if matches else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pickle", default=None, help="Test pickle path (default: latest 3roi run)")
    parser.add_argument("--manifest", default=os.path.join(
        PROJECT_ROOT, "preprocessed/African_MOV/manifest_all_videos.csv"
    ))
    parser.add_argument("--cms_agg", default="median", choices=["median", "mean", "mode"])
    args = parser.parse_args()

    pickle_path = args.pickle or find_default_pickle()
    if not pickle_path or not os.path.isfile(pickle_path):
        print("No 3-ROI mixed test pickle found. Pass --pickle explicitly.", file=sys.stderr)
        sys.exit(1)

    print("Three-ROI 9-channel mixed HR evaluation")
    print(f"Pickle: {pickle_path}")
    cmd = [
        sys.executable,
        os.path.join(PROJECT_ROOT, "scripts/eval_mixed_test_metrics.py"),
        "--pickle", pickle_path,
        "--manifest", args.manifest,
        "--cms_agg", args.cms_agg,
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Infer high/low lighting for BG iPhone MOVs (filename or face ROI luminance)."""

import argparse
import csv
import glob
import os
import re
import subprocess
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def lighting_from_filename(filename):
    base = os.path.splitext(filename)[0].lower()
    if "high" in base:
        return "high", "filename"
    if "low" in base:
        return "low", "filename"
    return None, None


def mean_face_luminance(mov_path, target_fps=30.0, max_frames=90):
    """Sample mean grayscale intensity in center ROI via ffmpeg (no OpenCV)."""
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            mov_path,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    import json

    stream = json.loads(probe.stdout)["streams"][0]
    w, h = int(stream["width"]), int(stream["height"])
    # center 40% crop (face region proxy)
    cw, ch = int(w * 0.4), int(h * 0.4)
    x, y = (w - cw) // 2, (h - ch) // 2

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        mov_path,
        "-vf",
        f"fps={target_fps},crop={cw}:{ch}:{x}:{y},format=gray,scale=64:64",
        "-frames:v",
        str(max_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    if raw.size == 0:
        return float("nan")
    return float(np.mean(raw))


def assign_pair_lighting(paths):
    """Two IMG_* clips in same folder -> brighter = high, darker = low."""
    scored = []
    for p in paths:
        lum = mean_face_luminance(p)
        scored.append((p, lum))
    scored.sort(key=lambda x: x[1])
    if len(scored) != 2 or any(np.isnan(s[1]) for s in scored):
        return {p: ("unknown", "pair_failed") for p in paths}
    return {
        scored[0][0]: ("low", f"luminance_{scored[0][1]:.1f}"),
        scored[1][0]: ("high", f"luminance_{scored[1][1]:.1f}"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root",
        default=os.path.expandvars("${DATA_ROOT}/BG_Project/data/Raw_Data"),
    )
    parser.add_argument(
        "--out_csv",
        default=os.path.join(PROJECT_ROOT, "preprocessed/BG_iPhone/lighting_labels.csv"),
    )
    parser.add_argument("--write_manifest", action="store_true")
    args = parser.parse_args()

    movs = sorted(glob.glob(os.path.join(args.data_root, "Subject_*", "*", "*.MOV")))
    movs += sorted(glob.glob(os.path.join(args.data_root, "Subject_*", "*", "*.mov")))

    # group by subject+session folder
    groups = {}
    for mov in movs:
        folder = os.path.dirname(mov)
        groups.setdefault(folder, []).append(mov)

    rows = []
    for folder in sorted(groups.keys()):
        paths = sorted(groups[folder])
        inferred = {}
        unnamed = []
        for p in paths:
            light, method = lighting_from_filename(os.path.basename(p))
            if light:
                inferred[p] = (light, method)
            else:
                unnamed.append(p)

        if len(unnamed) == 2:
            inferred.update(assign_pair_lighting(unnamed))
        elif len(unnamed) == 1:
            inferred[unnamed[0]] = ("unknown", "single_clip")
        else:
            for p in unnamed:
                inferred[p] = ("unknown", "multi_clip")

        parts = folder.split(os.sep)
        subject, session = parts[-2], parts[-1]
        for p in paths:
            light, method = inferred.get(p, ("unknown", "missing"))
            rows.append(
                {
                    "participant": subject,
                    "session": session,
                    "mov_file": os.path.basename(p),
                    "lighting": light,
                    "lighting_source": method,
                    "mov_path": p,
                }
            )

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    fields = ["participant", "session", "mov_file", "lighting", "lighting_source", "mov_path"]
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    from collections import Counter

    c = Counter(r["lighting"] for r in rows)
    src = Counter(r["lighting_source"] for r in rows)
    print(f"Wrote {len(rows)} rows -> {args.out_csv}")
    print("Lighting counts:", dict(c))
    print("Source counts:", dict(src))

    # summary table by subject
    print("\nPer subject (Fasting/GI x lighting):")
    by_subj = {}
    for r in rows:
        by_subj.setdefault(r["participant"], []).append(r)
    for subj in sorted(by_subj.keys(), key=lambda s: int(s.split("_")[1])):
        items = by_subj[subj]
        desc = ", ".join(
            f"{r['session']}/{r['lighting']}({os.path.splitext(r['mov_file'])[0]})"
            for r in sorted(items, key=lambda x: (x["session"], x["lighting"]))
        )
        print(f"  {subj}: {desc}")


if __name__ == "__main__":
    main()

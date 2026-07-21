#!/usr/bin/env python3
"""Scan African_Dataset MOV + mp4 files and write manifest CSVs."""

import argparse
import csv
import glob
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dataset.vitals.african_json_vitals import read_bp_mean, read_cms_spo2


def _session_meta(json_path, video_path):
    bio_samples = 0
    duration_s = ""
    spo2_samples = 0
    bp_sys_mean = ""
    bp_dia_mean = ""
    has_bp = "0"
    try:
        with open(json_path) as f:
            meta = json.load(f)
        bio = meta["scenarios"][0]["recordings"]["BIO"]
        rows = bio[1:] if bio and bio[0][0] == "SEQ" else bio
        bio_samples = len(rows)
        if rows:
            duration_s = (float(rows[-1][1]) - float(rows[0][1])) / 1000.0
    except (KeyError, IndexError, TypeError, ValueError):
        pass
    try:
        spo2, _ = read_cms_spo2(json_path)
        spo2_samples = len(spo2)
    except (KeyError, IndexError, TypeError, ValueError, OSError):
        pass
    bp = read_bp_mean(json_path)
    if bp is not None:
        bp_sys_mean = f"{bp[0]:.1f}"
        bp_dia_mean = f"{bp[1]:.1f}"
        has_bp = "1"
    size_gb = os.path.getsize(video_path) / (1024 ** 3)
    return {
        "size_gb": f"{size_gb:.3f}",
        "bio_samples": bio_samples,
        "duration_s": f"{duration_s:.2f}" if duration_s != "" else "",
        "spo2_samples": spo2_samples,
        "bp_sys_mean": bp_sys_mean,
        "bp_dia_mean": bp_dia_mean,
        "has_bp": has_bp,
    }


def entry_from_video(video_path, data_root, video_kind):
    """One manifest row for MOV or mp4 in a session folder."""
    if os.path.getsize(video_path) < 1024:
        return None
    folder = os.path.dirname(video_path)
    rel = os.path.relpath(folder, data_root)
    parts = rel.split(os.sep)
    if len(parts) < 2 or not parts[0].startswith("MU_"):
        return None
    participant = parts[0].replace("MU_", "", 1)
    session = parts[1]
    json_path = os.path.join(folder, f"{participant}.json")
    if not os.path.isfile(json_path):
        return None
    base = os.path.splitext(os.path.basename(video_path))[0]
    index = f"MU_{participant}_s{session}_{base}"
    meta = _session_meta(json_path, video_path)
    row = {
        "index": index,
        "participant": participant,
        "session": session,
        "folder": folder,
        "video_path": video_path,
        "video_kind": video_kind,
        "json_path": json_path,
        **meta,
    }
    if video_kind == "mov":
        row["mov_path"] = video_path
    else:
        row["mov_path"] = ""
    return row


def entry_from_mov(mov_path, data_root):
    """Backward-compatible wrapper."""
    return entry_from_video(mov_path, data_root, "mov")


MANIFEST_FIELDS = [
    "index",
    "participant",
    "session",
    "folder",
    "mov_path",
    "json_path",
    "size_gb",
    "bio_samples",
    "duration_s",
    "spo2_samples",
    "bp_sys_mean",
    "bp_dia_mean",
    "has_bp",
]

MANIFEST_FIELDS_VIDEOS = MANIFEST_FIELDS + ["video_path", "video_kind"]


def write_manifest(rows, out_path, fieldnames=None):
    fields = fieldnames or MANIFEST_FIELDS
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {out_path}")


def pilot_subset(all_rows, n_participants, prefer_mov=True):
    """One clip per participant (prefer MOV when available)."""
    by_p = {}
    for row in sorted(all_rows, key=lambda r: (r["participant"], r["session"], r["index"])):
        pid = row["participant"]
        if pid not in by_p:
            by_p[pid] = row
            continue
        if prefer_mov and row.get("video_kind") == "mov":
            by_p[pid] = row
    chosen = sorted(by_p.keys())[:n_participants]
    return [by_p[p] for p in chosen]


def collect_videos(data_root):
    patterns = ["*.MOV", "*.mov", "*.mp4", "*.MP4"]
    paths = []
    for pat in patterns:
        paths.extend(glob.glob(os.path.join(data_root, "MU_*", "*", pat)))
    return sorted(set(paths))


def video_kind_from_path(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".mov",):
        return "mov"
    if ext in (".mp4",):
        return "mp4"
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root",
        default=os.path.expandvars("${DATA_ROOT}/African_Dataset"),
    )
    parser.add_argument(
        "--out_dir",
        default=os.path.expandvars("${REPO_ROOT}/preprocessed/African_MOV"),
    )
    parser.add_argument("--pilot_n", type=int, default=50)
    args = parser.parse_args()

    mov_rows = []
    all_video_rows = []
    for video_path in collect_videos(args.data_root):
        kind = video_kind_from_path(video_path)
        if not kind:
            continue
        row = entry_from_video(video_path, args.data_root, kind)
        if row:
            all_video_rows.append(row)
            if kind == "mov":
                mov_rows.append({k: row[k] for k in MANIFEST_FIELDS if k in row})

    all_path = os.path.join(args.out_dir, "manifest_all.csv")
    write_manifest(mov_rows, all_path, MANIFEST_FIELDS)

    all_videos_path = os.path.join(args.out_dir, "manifest_all_videos.csv")
    write_manifest(all_video_rows, all_videos_path, MANIFEST_FIELDS_VIDEOS)

    bp_rows = [r for r in mov_rows if r["has_bp"] == "1"]
    bp_path = os.path.join(args.out_dir, "manifest_all_bp.csv")
    write_manifest(bp_rows, bp_path, MANIFEST_FIELDS)

    bp_video_rows = [r for r in all_video_rows if r["has_bp"] == "1"]
    bp_videos_path = os.path.join(args.out_dir, "manifest_all_videos_bp.csv")
    write_manifest(bp_video_rows, bp_videos_path, MANIFEST_FIELDS_VIDEOS)

    pilot = pilot_subset(mov_rows, args.pilot_n)
    pilot_path = os.path.join(args.out_dir, f"manifest_pilot_{args.pilot_n}.csv")
    write_manifest(pilot, pilot_path, MANIFEST_FIELDS)

    n_mov = sum(1 for r in all_video_rows if r["video_kind"] == "mov")
    n_mp4 = sum(1 for r in all_video_rows if r["video_kind"] == "mp4")
    participants = len({r["participant"] for r in all_video_rows})
    print(f"MOV-only manifest: {len(mov_rows)} clips")
    print(f"All videos manifest: {len(all_video_rows)} (mov={n_mov} mp4={n_mp4})")
    print(f"Participants (videos): {participants}")
    print(f"Clips with BP (MOV manifest): {len(bp_rows)}")
    n_bp_mov = sum(1 for r in bp_video_rows if r["video_kind"] == "mov")
    n_bp_mp4 = sum(1 for r in bp_video_rows if r["video_kind"] == "mp4")
    print(f"Clips with BP (all videos): {len(bp_video_rows)} (mov={n_bp_mov} mp4={n_bp_mp4})")


if __name__ == "__main__":
    main()

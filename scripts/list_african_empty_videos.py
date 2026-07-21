#!/usr/bin/env python3
"""List zero-byte MOV/mp4 under African_Dataset (for Box/rclone restore)."""

import argparse
import csv
import os
from collections import defaultdict


def scan(root: str, min_bytes: int):
    rows = []
    by_subject = defaultdict(list)
    for mu in sorted(os.listdir(root)):
        if not mu.startswith("MU_"):
            continue
        for dirpath, _, files in os.walk(os.path.join(root, mu)):
            for fn in files:
                low = fn.lower()
                if not (low.endswith(".mov") or low.endswith(".mp4")):
                    continue
                p = os.path.join(dirpath, fn)
                sz = os.path.getsize(p)
                if sz >= min_bytes:
                    continue
                rel = os.path.relpath(p, root)
                rows.append(
                    {
                        "rel_path": rel,
                        "subject": mu,
                        "session": os.path.relpath(dirpath, root),
                        "filename": fn,
                        "size_bytes": sz,
                    }
                )
                by_subject[mu].append(rel)
    return rows, by_subject


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default=os.path.expandvars("${DATA_ROOT}/African_Dataset"),
        help="African_Dataset root",
    )
    parser.add_argument(
        "--min-bytes",
        type=int,
        default=1,
        help="Treat files smaller than this as missing (default: any 0-byte)",
    )
    parser.add_argument(
        "--out",
        default="preprocessed/African_MOV/missing_videos_from_box.csv",
        help="Output CSV (relative to repo root unless absolute)",
    )
    args = parser.parse_args()

    rows, by_subject = scan(args.root, args.min_bytes)
    out = args.out
    if not os.path.isabs(out):
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        out = os.path.join(repo, out)
    os.makedirs(os.path.dirname(out), exist_ok=True)

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["rel_path", "subject", "session", "filename", "size_bytes"]
        )
        w.writeheader()
        w.writerows(rows)

    both_dead = 0
    for mu, paths in by_subject.items():
        sess_videos = defaultdict(list)
        for rel in paths:
            sess = "/".join(rel.split("/")[:2])
            sess_videos[sess].append(rel)
        for sess, plist in sess_videos.items():
            if len(plist) >= 2:
                both_dead += 1

    print(f"Wrote {len(rows)} missing paths -> {out}")
    print(f"Subjects with any empty video: {len(by_subject)}")
    print(f"Sessions with MOV+mp4 both empty: {both_dead}")


if __name__ == "__main__":
    main()

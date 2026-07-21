#!/usr/bin/env python3
"""Participant-level 70/15/15 split for BG iPhone (all sessions/clips of a subject stay in one fold)."""

import argparse
import csv
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def subject_sort_key(participant):
    # Subject_1 .. Subject_22
    try:
        return int(participant.split("_")[1])
    except (IndexError, ValueError):
        return participant


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default=os.path.join(PROJECT_ROOT, "preprocessed/BG_iPhone/manifest_all.csv"),
    )
    parser.add_argument(
        "--out_dir",
        default=os.path.join(PROJECT_ROOT, "preprocessed/BG_iPhone"),
    )
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--valid_ratio", type=float, default=0.15)
    args = parser.parse_args()

    with open(args.manifest, newline="") as f:
        rows = list(csv.DictReader(f))

    participants = sorted({r["participant"] for r in rows}, key=subject_sort_key)
    n = len(participants)
    n_train = int(round(n * args.train_ratio))
    n_valid = int(round(n * args.valid_ratio))
    if n_train + n_valid >= n:
        n_train = max(1, n - 2)
        n_valid = 1
    n_test = n - n_train - n_valid

    train_p = set(participants[:n_train])
    valid_p = set(participants[n_train : n_train + n_valid])
    test_p = set(participants[n_train + n_valid :])

    split_map = {}
    for p in train_p:
        split_map[p] = "train"
    for p in valid_p:
        split_map[p] = "valid"
    for p in test_p:
        split_map[p] = "test"

    os.makedirs(args.out_dir, exist_ok=True)
    split_path = os.path.join(args.out_dir, "participant_split_70_15_15.csv")
    with open(split_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["participant", "split"])
        w.writeheader()
        for p in participants:
            w.writerow({"participant": p, "split": split_map[p]})

    base_fields = list(rows[0].keys())
    fieldnames = base_fields if "split" in base_fields else base_fields + ["split"]

    for split_name in ("train", "valid", "test"):
        subset = [
            {**r, "split": split_name}
            for r in rows
            if split_map.get(r["participant"]) == split_name
        ]
        out_path = os.path.join(args.out_dir, f"manifest_{split_name}_70_15_15.csv")
        with open(out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(subset)
        print(f"{split_name}: {len(subset)} clips, {len({r['participant'] for r in subset})} subjects -> {out_path}")

    print(f"Wrote participant split -> {split_path}")
    print(f"Total subjects: {n} (train={len(train_p)} valid={len(valid_p)} test={len(test_p)})")


if __name__ == "__main__":
    main()

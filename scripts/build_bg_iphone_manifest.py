#!/usr/bin/env python3
"""Build manifest for BG iPhone dataset (MOV paths + Excel HR ground truth).

Folder layout per subject:
  Fasting/  -> Excel Mode "Fasting"
  GI/       -> Excel Mode "Glucose Intake"  (GI = Glucose Intake)
"""

import argparse
import csv
import glob
import os
import re

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SESSION_TO_MODE = {
    "Fasting": "Fasting",
    "GI": "Glucose Intake",  # folder name GI
}


def load_lighting_lookup(labels_csv):
    """participant|session|mov_file -> lighting from analyze_bg_iphone_lighting.py"""
    lookup = {}
    if not labels_csv or not os.path.isfile(labels_csv):
        return lookup
    with open(labels_csv, newline="") as f:
        for row in csv.DictReader(f):
            key = (row["participant"], row["session"], row["mov_file"])
            lookup[key] = row["lighting"]
    return lookup


def lighting_from_name(filename, participant, session, lighting_lookup):
    base = os.path.splitext(filename)[0].lower()
    if "high" in base:
        return "high"
    if "low" in base:
        return "low"
    key = (participant, session, filename)
    if key in lighting_lookup:
        return lighting_lookup[key]
    return "unknown"


def load_hr_table(excel_path):
    df = pd.read_excel(excel_path, sheet_name="Data", header=1)
    hr_map = {}
    for _, row in df.iterrows():
        subj = str(row["Subject"]).strip()
        mode = str(row["Mode"]).strip()
        hr = row["HR (bpm)"]
        if pd.isna(hr) or not subj.startswith("Subject_"):
            continue
        hr_map[(subj, mode)] = float(hr)
    return hr_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root",
        default=os.path.expandvars("${DATA_ROOT}/BG_Project/data/Raw_Data"),
    )
    parser.add_argument(
        "--excel",
        default=os.path.expandvars("${DATA_ROOT}/BG_Project/data/Raw_Data/Data_Collection_Jan_22.xlsx"),
    )
    parser.add_argument(
        "--out_dir",
        default=os.path.join(PROJECT_ROOT, "preprocessed/BG_iPhone"),
    )
    parser.add_argument(
        "--lighting_csv",
        default=os.path.join(PROJECT_ROOT, "preprocessed/BG_iPhone/lighting_labels.csv"),
    )
    args = parser.parse_args()

    hr_map = load_hr_table(args.excel)
    lighting_lookup = load_lighting_lookup(args.lighting_csv)
    if lighting_lookup:
        print(f"Lighting labels: {args.lighting_csv} ({len(lighting_lookup)} clips)")
    movs = sorted(glob.glob(os.path.join(args.data_root, "Subject_*", "*", "*.MOV")))
    movs += sorted(glob.glob(os.path.join(args.data_root, "Subject_*", "*", "*.mov")))

    rows = []
    missing_hr = []
    for mov_path in movs:
        folder = os.path.dirname(mov_path)
        parts = folder.split(os.sep)
        subject = parts[-2]
        session = parts[-1]
        if session not in SESSION_TO_MODE:
            continue
        mode = SESSION_TO_MODE[session]
        key = (subject, mode)
        if key not in hr_map:
            missing_hr.append(mov_path)
            continue
        mov_basename = os.path.basename(mov_path)
        mov_name = os.path.splitext(mov_basename)[0]
        lighting = lighting_from_name(
            mov_basename, subject, session, lighting_lookup
        )
        # Keep legacy index for IMG_* caches (…_unknown_IMG_xxxx); Sub1–2 use high/low in filename.
        if "high" in mov_name.lower() or "low" in mov_name.lower():
            index = f"BG_{subject}_{session.lower()}_{lighting}_{mov_name}"
        else:
            index = f"BG_{subject}_{session.lower()}_unknown_{mov_name}"
        rows.append(
            {
                "index": index,
                "participant": subject,
                "session": session,
                "lighting": lighting,
                "mode": mode,
                "folder": folder,
                "mov_path": mov_path,
                "hr_bpm": f"{hr_map[key]:.1f}",
            }
        )

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "manifest_all.csv")
    fieldnames = [
        "index",
        "participant",
        "session",
        "lighting",
        "mode",
        "folder",
        "mov_path",
        "hr_bpm",
    ]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    participants = len({r["participant"] for r in rows})
    print(f"Wrote {len(rows)} clips ({participants} subjects) -> {out_path}")
    if missing_hr:
        print(f"Warning: {len(missing_hr)} MOVs skipped (no Excel HR row)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Add wide lighting columns on Data sheet (legacy).

Prefer: python scripts/build_bg_excel_video_clips_sheet.py
  -> sheet 'Video_clips' with one row per video (Lighting condition + Video path).
"""

import argparse
import csv
import os
import shutil
from datetime import datetime

from openpyxl import load_workbook

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SESSION_TO_MODE = {
    "Fasting": "Fasting",
    "GI": "Glucose Intake",
}

HEADER_ROW = 2


def load_lighting_by_session(lighting_csv):
    """(participant, mode) -> {low: mov_file, high: mov_file}."""
    groups = {}
    with open(lighting_csv, newline="") as f:
        for row in csv.DictReader(f):
            participant = row["participant"]
            mode = SESSION_TO_MODE.get(row["session"], row["session"])
            key = (participant, mode)
            groups.setdefault(key, {})[row["lighting"]] = row["mov_file"]
    return groups


def find_or_add_column(ws, header_name):
    headers = [ws.cell(HEADER_ROW, c).value for c in range(1, ws.max_column + 1)]
    if header_name in headers:
        return headers.index(header_name) + 1
    col = ws.max_column + 1
    ws.cell(HEADER_ROW, col, header_name)
    return col


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--excel",
        default=os.path.expandvars("${DATA_ROOT}/BG_Project/data/Raw_Data/Data_Collection_Jan_22.xlsx"),
    )
    parser.add_argument(
        "--lighting_csv",
        default=os.path.join(PROJECT_ROOT, "preprocessed/BG_iPhone/lighting_labels.csv"),
    )
    parser.add_argument("--backup", action="store_true")
    args = parser.parse_args()

    if not os.path.isfile(args.lighting_csv):
        raise FileNotFoundError(
            f"Run: python scripts/analyze_bg_iphone_lighting.py\nMissing {args.lighting_csv}"
        )

    lighting = load_lighting_by_session(args.lighting_csv)

    if args.backup:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = args.excel.replace(".xlsx", f"_backup_{stamp}.xlsx")
        shutil.copy2(args.excel, backup_path)
        print(f"Backup: {backup_path}")

    wb = load_workbook(args.excel)
    ws = wb["Data"]

    col_subject = find_or_add_column(ws, "Subject")
    col_mode = find_or_add_column(ws, "Mode")
    col_condition = find_or_add_column(ws, "Lighting condition")
    col_low = find_or_add_column(ws, "Low light video")
    col_high = find_or_add_column(ws, "High light video")

    updated = 0
    for row in range(HEADER_ROW + 1, ws.max_row + 1):
        subject = ws.cell(row, col_subject).value
        mode = ws.cell(row, col_mode).value
        if not subject or not mode:
            continue
        key = (str(subject).strip(), str(mode).strip())
        pair = lighting.get(key)
        if not pair:
            ws.cell(row, col_condition, "unknown")
            continue
        ws.cell(row, col_condition, "low + high (2 iPhone clips per session)")
        ws.cell(row, col_low, pair.get("low", ""))
        ws.cell(row, col_high, pair.get("high", ""))
        updated += 1

    wb.save(args.excel)
    print(f"Updated {updated} rows in {args.excel}")
    print("Added/updated columns:")
    print("  - Lighting condition")
    print("  - Low light video")
    print("  - High light video")


if __name__ == "__main__":
    main()

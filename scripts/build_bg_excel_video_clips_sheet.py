#!/usr/bin/env python3
"""
Build Excel sheet 'Video_clips': one row per MOV with lighting condition + full video path.
Use this sheet to group rPPG/HR scores by low vs high lighting.

Session-level vitals (HR, HRV, SpO2, ...) are copied from the Data sheet (same for both clips).
"""

import argparse
import csv
import os
import shutil
from datetime import datetime

import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils.dataframe import dataframe_to_rows

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SESSION_TO_MODE = {
    "Fasting": "Fasting",
    "GI": "Glucose Intake",
}
MODE_TO_SESSION = {v: k for k, v in SESSION_TO_MODE.items()}

VIDEO_CLIP_COLUMNS = [
    "Subject",
    "Name",
    "Date",
    "Mode",
    "Session folder",
    "Lighting condition",
    "Video file",
    "Video path",
    "HR (bpm)",
    "HRV (RMSSD)",
    "HRV (SDNN)",
    "SpO2 (%)",
    "BP (Before)",
    "BG (gm/dL)",
    "BP (After)",
    "Lighting source",
]


def load_session_table(excel_path):
    df = pd.read_excel(excel_path, sheet_name="Data", header=1)
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    # drop wide lighting helper cols if present — Video_clips replaces them
    for col in ("Lighting condition", "Low light video", "High light video"):
        if col in df.columns:
            df = df.drop(columns=[col])
    df["Subject"] = df["Subject"].astype(str).str.strip()
    df["Mode"] = df["Mode"].astype(str).str.strip()
    return df.set_index(["Subject", "Mode"], drop=False)


def build_video_rows(session_df, lighting_csv):
    rows = []
    with open(lighting_csv, newline="") as f:
        for clip in csv.DictReader(f):
            participant = clip["participant"]
            session = clip["session"]
            mode = SESSION_TO_MODE.get(session, session)
            key = (participant, mode)
            if key not in session_df.index:
                print(f"Warning: no Data row for {key}")
                continue
            sess = session_df.loc[key]
            rows.append(
                {
                    "Subject": participant,
                    "Name": sess.get("Name", ""),
                    "Date": sess.get("Date", ""),
                    "Mode": mode,
                    "Session folder": session,
                    "Lighting condition": clip["lighting"],
                    "Video file": clip["mov_file"],
                    "Video path": clip["mov_path"],
                    "HR (bpm)": sess.get("HR (bpm)", ""),
                    "HRV (RMSSD)": sess.get("HRV (RMSSD)", ""),
                    "HRV (SDNN)": sess.get("HRV (SDNN)", ""),
                    "SpO2 (%)": sess.get("SpO2 (%)", ""),
                    "BP (Before)": sess.get("BP (Before)", ""),
                    "BG (gm/dL)": sess.get("BG (gm/dL)", ""),
                    "BP (After)": sess.get("BP (After)", ""),
                    "Lighting source": clip.get("lighting_source", ""),
                }
            )
    return pd.DataFrame(rows, columns=VIDEO_CLIP_COLUMNS)


def write_video_clips_sheet(excel_path, video_df):
    wb = load_workbook(excel_path)
    if "Video_clips" in wb.sheetnames:
        del wb["Video_clips"]
    ws = wb.create_sheet("Video_clips", 1)

    ws.cell(1, 1, "One row per iPhone MOV — group scores by 'Lighting condition' (low / high)")
    for c, name in enumerate(VIDEO_CLIP_COLUMNS, start=1):
        ws.cell(2, c, name)
    for r_idx, row in enumerate(
        dataframe_to_rows(video_df, index=False, header=False), start=3
    ):
        for c_idx, value in enumerate(row, start=1):
            ws.cell(r_idx, c_idx, value)

    wb.save(excel_path)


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
            "Run: python scripts/analyze_bg_iphone_lighting.py first."
        )

    if args.backup:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = args.excel.replace(".xlsx", f"_backup_{stamp}.xlsx")
        shutil.copy2(args.excel, backup)
        print(f"Backup: {backup}")

    session_df = load_session_table(args.excel)
    video_df = build_video_rows(session_df, args.lighting_csv)
    write_video_clips_sheet(args.excel, video_df)

    print(f"Wrote sheet 'Video_clips': {len(video_df)} rows -> {args.excel}")
    print(video_df.groupby("Lighting condition").size().to_string())
    print("\nUse columns: Lighting condition | Video path | HR (bpm)")
    print("Join model scores on Video path or manifest index.")


if __name__ == "__main__":
    main()

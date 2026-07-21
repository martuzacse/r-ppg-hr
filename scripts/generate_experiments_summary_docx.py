#!/usr/bin/env python3
"""Generate docs/EXPERIMENTS_SUMMARY.docx — organized by dataset, file type, Fitzpatrick."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "docs" / "EXPERIMENTS_SUMMARY.docx"

METRIC_COLS = ["Experiment", "Vital", "Input", "N", "MAE", "RMSE", "Pearson", "R²"]


def _fmt(val) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        if val != val:
            return "n/a"
        return f"{val:.4f}".rstrip("0").rstrip(".")
    s = str(val).strip()
    return s if s else "—"


def _row(exp, vital, inp, n, mae, rmse, pearson, r2) -> list[str]:
    return [_fmt(exp), _fmt(vital), _fmt(inp), _fmt(n), _fmt(mae), _fmt(rmse), _fmt(pearson), _fmt(r2)]


def _set_doc_style(doc: Document) -> None:
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10)


def _add_title(doc: Document, text: str) -> None:
    p = doc.add_heading(text, level=0)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    doc.add_heading(text, level=level)


def _add_para(doc: Document, text: str) -> None:
    doc.add_paragraph(text)


def _add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    if not rows:
        _add_para(doc, "(No rows)")
        return
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            table.rows[ri + 1].cells[ci].text = str(val)
    doc.add_paragraph()


def _parse_eval_log(path: Path) -> dict:
    """Parse eval_*.log metric blocks (Overall, video_kind, Fitzpatrick)."""
    if not path.is_file():
        return {}
    text = path.read_text(errors="replace")
    out: dict = {}
    current = None
    for line in text.splitlines():
        line = line.strip()
        if line == "=== Overall ===":
            current = "Overall"
            out[current] = {}
            continue
        if line.startswith("===") and line.endswith("==="):
            current = None
            continue
        if line.startswith("video_kind="):
            current = line
            out[current] = {}
            continue
        if line.startswith("Fitzpatrick "):
            current = line
            out[current] = {}
            continue
        if current is None:
            continue
        m = re.match(r"N subjects:\s*(\d+)", line)
        if m:
            out[current]["N"] = int(m.group(1))
            continue
        for key in ("MAE", "RMSE", "Pearson", "R2"):
            m = re.match(rf"{key}:\s*(.+)", line)
            if m:
                val = m.group(1).split("+")[0].strip()
                if "nan" in val.lower() or "n/a" in val.lower():
                    out[current][key] = None
                else:
                    try:
                        out[current][key] = float(val.split()[0])
                    except ValueError:
                        out[current][key] = val
    return out


def _m(block: dict | None) -> tuple:
    if not block:
        return None, None, None, None, None
    return block.get("N"), block.get("MAE"), block.get("RMSE"), block.get("Pearson"), block.get("R2")


def build_document() -> Document:
    doc = Document()
    _set_doc_style(doc)

    _add_title(doc, "rPPG — Experiments Results Summary")
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.add_run(f"Generated {date.today().isoformat()}").italic = True

    _add_heading(doc, "Overview")
    _add_para(
        doc,
        "EfficientPhys on 72×72 face video (30 fps, 180-frame chunks). "
        "Full frame = 3 RGB channels (single face crop). "
        "3 zones (3-ROI) = forehead + left cheek + right cheek stacked (9 RGB channels). "
        "African eval uses JSON wearable ground truth (CMS HR / CMS SpO₂ / cuff BP). "
        "UBFC eval uses PPG label → FFT HR. "
        "Split: participant-level 70% / 15% / 15% test (0.85–1.0) unless noted.",
    )

    # --- Pre-parsed log data ---
    spo2_ff = _parse_eval_log(PROJECT_ROOT / "logs/african_vitals_all_videos/spo2/eval_938898.log")
    spo2_3r = _parse_eval_log(PROJECT_ROOT / "logs/african_vitals_3roi/spo2/eval_939127.log")
    sys_ff = _parse_eval_log(PROJECT_ROOT / "logs/african_vitals_all_videos/bp_sys/eval_938900.log")
    sys_3r = _parse_eval_log(PROJECT_ROOT / "logs/african_vitals_3roi/bp_sys/eval_939134.log")
    dia_ff = _parse_eval_log(PROJECT_ROOT / "logs/african_vitals_all_videos/bp_dia/eval_938902.log")
    dia_3r = _parse_eval_log(PROJECT_ROOT / "logs/african_vitals_3roi/bp_dia/eval_939141.log")

    # =====================================================================
    # SECTION 1 — BY DATASET
    # =====================================================================
    _add_heading(doc, "1. Results by Dataset")

    _add_heading(doc, "1.1 African MOV only (manifest_all.csv, MOV camera)", level=2)
    _add_table(
        doc,
        METRIC_COLS,
        [
            _row("African MOV full", "HR", "Full frame", 35, 1.1908, 1.6885, 0.9846, 0.9693),
            _row("African MOV full", "SpO₂", "Full frame", 35, 1.0067, 1.1806, None, -0.6973),
            _row("African MOV full", "Sys BP", "Full frame", 34, 14.9059, 20.9340, None, -0.0128),
            _row("African MOV full", "Dia BP", "Full frame", 34, 9.6391, 14.3294, None, -0.0367),
        ],
    )

    _add_heading(doc, "1.2 African MOV + mp4 (manifest_all_videos.csv)", level=2)
    _add_para(doc, "Vitals: full-frame and 3-ROI models. HR mixed models trained on UBFC + African MOV + mp4.")
    _add_table(
        doc,
        METRIC_COLS,
        [
            _row("Mixed full ep 28", "HR", "Full frame", 87, 3.9761, 11.2847, 0.6187, -0.1070),
            _row("Mixed 3-ROI ep 29", "HR", "3 zones", 87, 3.3058, 9.4788, 0.6986, 0.2190),
            _row("All-videos SpO₂ ep 8", "SpO₂", "Full frame", *_m(spo2_ff.get("Overall", {}))),
            _row("All-videos SpO₂ ep 29", "SpO₂", "3 zones", *_m(spo2_3r.get("Overall", {}))),
            _row("All-videos Sys BP ep 21", "Sys BP", "Full frame", *_m(sys_ff.get("Overall", {}))),
            _row("All-videos Sys BP ep 29", "Sys BP", "3 zones", *_m(sys_3r.get("Overall", {}))),
            _row("All-videos Dia BP ep 1", "Dia BP", "Full frame", *_m(dia_ff.get("Overall", {}))),
            _row("All-videos Dia BP ep 29", "Dia BP", "3 zones", *_m(dia_3r.get("Overall", {}))),
        ],
    )

    _add_heading(doc, "1.3 UBFC-rPPG", level=2)
    _add_table(
        doc,
        METRIC_COLS,
        [
            _row("UBFC baseline", "HR", "Full frame", 38, None, None, None, None),
            _row("African ep 22 cross-test", "HR", "Full frame", 38, 14.71, 27.36, 0.415, -1.56),
            _row("Mixed full ep 28 (in mixed test)", "HR", "Full frame", 4, 1.5381, 2.1973, 0.9833, 0.8092),
            _row("Mixed 3-ROI ep 29 (in mixed test)", "HR", "3 zones", 4, 1.0986, 1.5845, 0.9991, 0.9942),
        ],
    )
    _add_para(doc, "UBFC has no SpO₂ or BP JSON labels — vitals not applicable.")

    _add_heading(doc, "1.4 Mixed UBFC + African (combined test sets)", level=2)
    _add_table(
        doc,
        METRIC_COLS,
        [
            _row("Mixed imbalanced", "HR", "Full frame", 41, 4.00, 12.42, 0.730, 0.474),
            _row("Mixed balanced ep 2", "HR", "Full frame", 12, 16.12, 25.02, 0.584, -0.725),
            _row("Mixed generalize ep 21", "HR", "Full frame", 12, 16.85, 25.89, 0.547, -0.847),
            _row("Mixed full ep 28", "HR", "Full frame", 91, 3.8689, 11.0435, 0.7095, 0.1834),
            _row("Mixed 3-ROI ep 29", "HR", "3 zones", 91, 3.2087, 9.2741, 0.7836, 0.4516),
        ],
    )

    # =====================================================================
    # SECTION 2 — BY FILE TYPE (MOV vs mp4)
    # =====================================================================
    _add_heading(doc, "2. Results by File Type (MOV vs mp4)")
    _add_para(
        doc,
        "Applies to African MOV + mp4 experiments only. African MOV-only runs use MOV exclusively.",
    )

    _add_heading(doc, "2.1 Heart rate — mixed models (JSON CMS HR)", level=2)
    _add_table(
        doc,
        METRIC_COLS,
        [
            _row("Mixed full ep 28", "HR", "MOV", 51, 4.0464, 10.8588, 0.6646, -0.0875),
            _row("Mixed full ep 28", "HR", "mp4", 36, 3.8764, 11.8618, 0.5567, -0.1324),
            _row("Mixed 3-ROI ep 29", "HR", "MOV", 51, 2.3784, 7.0029, 0.7968, 0.5477),
            _row("Mixed 3-ROI ep 29", "HR", "mp4", 36, 4.6196, 12.1514, 0.6125, -0.1884),
        ],
    )

    _add_heading(doc, "2.2 SpO₂ — all-videos models", level=2)
    _add_table(
        doc,
        METRIC_COLS,
        [
            _row("All-videos SpO₂ ep 8", "SpO₂", "MOV", *_m(spo2_ff.get("video_kind=mov", {}))),
            _row("All-videos SpO₂ ep 8", "SpO₂", "mp4", *_m(spo2_ff.get("video_kind=mp4", {}))),
            _row("All-videos SpO₂ ep 29", "SpO₂", "MOV", *_m(spo2_3r.get("video_kind=mov", {}))),
            _row("All-videos SpO₂ ep 29", "SpO₂", "mp4", *_m(spo2_3r.get("video_kind=mp4", {}))),
        ],
    )

    _add_heading(doc, "2.3 Systolic BP — all-videos models", level=2)
    _add_table(
        doc,
        METRIC_COLS,
        [
            _row("All-videos Sys BP ep 21", "Sys BP", "MOV", *_m(sys_ff.get("video_kind=mov", {}))),
            _row("All-videos Sys BP ep 21", "Sys BP", "mp4", *_m(sys_ff.get("video_kind=mp4", {}))),
            _row("All-videos Sys BP ep 29", "Sys BP", "MOV", *_m(sys_3r.get("video_kind=mov", {}))),
            _row("All-videos Sys BP ep 29", "Sys BP", "mp4", *_m(sys_3r.get("video_kind=mp4", {}))),
        ],
    )

    _add_heading(doc, "2.4 Diastolic BP — all-videos models", level=2)
    _add_table(
        doc,
        METRIC_COLS,
        [
            _row("All-videos Dia BP ep 1", "Dia BP", "MOV", *_m(dia_ff.get("video_kind=mov", {}))),
            _row("All-videos Dia BP ep 1", "Dia BP", "mp4", *_m(dia_ff.get("video_kind=mp4", {}))),
            _row("All-videos Dia BP ep 29", "Dia BP", "MOV", *_m(dia_3r.get("video_kind=mov", {}))),
            _row("All-videos Dia BP ep 29", "Dia BP", "mp4", *_m(dia_3r.get("video_kind=mp4", {}))),
        ],
    )

    # =====================================================================
    # SECTION 3 — BY FITZPATRICK
    # =====================================================================
    _add_heading(doc, "3. Results by Fitzpatrick Scale")
    _add_para(
        doc,
        "Fitzpatrick IV–VI from African session JSON participant metadata. "
        "Pearson/R² are n/a when N < 2 or predictions are near-constant (SpO₂/BP).",
    )

    _add_heading(doc, "3.1 Heart rate — African MOV only (full frame, ep 22)", level=2)
    _add_table(
        doc,
        METRIC_COLS,
        [
            _row("African MOV full", "HR", "Fitz IV", 1, 1.1328, 1.1328, None, None),
            _row("African MOV full", "HR", "Fitz V", 15, 0.8135, 1.1632, 0.9915, 0.9807),
            _row("African MOV full", "HR", "Fitz VI", 19, 1.4918, 2.0288, 0.9824, 0.9637),
            _row("African MOV full", "HR", "All test", 35, 1.1908, 1.6885, 0.9846, 0.9693),
        ],
    )

    _add_heading(doc, "3.2 Heart rate — African MOV + mp4 mixed 3-ROI (ep 29)", level=2)
    _add_table(
        doc,
        METRIC_COLS,
        [
            _row("Mixed 3-ROI", "HR", "Fitz IV", 5, 0.4609, 0.6318, 0.6429, 0.2872),
            _row("Mixed 3-ROI", "HR", "Fitz V", 30, 0.9281, 1.2509, 0.9914, 0.9804),
            _row("Mixed 3-ROI", "HR", "Fitz VI", 52, 4.9510, 12.2221, 0.6443, -0.0247),
        ],
    )

    _add_heading(doc, "3.3 Heart rate — mixed generalize (balanced test, ep 21)", level=2)
    _add_table(
        doc,
        METRIC_COLS,
        [
            _row("Mixed generalize", "HR", "Fitz V", 4, 5.74, 8.69, 0.676, 0.012),
            _row("Mixed generalize", "HR", "Fitz VI", 2, 36.92, 37.21, 1.000, -37.46),
        ],
    )

    _add_heading(doc, "3.4 SpO₂ — African MOV only (full frame, ep 21)", level=2)
    _add_table(
        doc,
        METRIC_COLS,
        [
            _row("African MOV SpO₂", "SpO₂", "Fitz IV", 1, 0.2710, 0.2710, None, None),
            _row("African MOV SpO₂", "SpO₂", "Fitz V", 15, 1.0959, 1.3022, None, -0.6168),
            _row("African MOV SpO₂", "SpO₂", "Fitz VI", 19, 0.9749, 1.1068, None, -0.8272),
            _row("African MOV SpO₂", "SpO₂", "All test", 35, 1.0067, 1.1806, None, -0.6973),
        ],
    )

    _add_heading(doc, "3.5 SpO₂ — African MOV + mp4 (all-videos)", level=2)
    _add_table(
        doc,
        METRIC_COLS,
        [
            _row("All-videos ep 8", "SpO₂", "Fitz IV", *_m(spo2_ff.get("Fitzpatrick 4", {}))),
            _row("All-videos ep 8", "SpO₂", "Fitz V", *_m(spo2_ff.get("Fitzpatrick 5", {}))),
            _row("All-videos ep 8", "SpO₂", "Fitz VI", *_m(spo2_ff.get("Fitzpatrick 6", {}))),
            _row("All-videos ep 29", "SpO₂", "Fitz IV", *_m(spo2_3r.get("Fitzpatrick 4", {}))),
            _row("All-videos ep 29", "SpO₂", "Fitz V", *_m(spo2_3r.get("Fitzpatrick 5", {}))),
            _row("All-videos ep 29", "SpO₂", "Fitz VI", *_m(spo2_3r.get("Fitzpatrick 6", {}))),
        ],
    )

    _add_heading(doc, "3.6 Systolic BP — African MOV only (full frame, ep 17)", level=2)
    _add_table(
        doc,
        METRIC_COLS,
        [
            _row("African MOV Sys BP", "Sys BP", "Fitz IV", 1, 19.6625, 19.6625, None, None),
            _row("African MOV Sys BP", "Sys BP", "Fitz V", 14, 16.4161, 22.4812, None, -0.0791),
            _row("African MOV Sys BP", "Sys BP", "Fitz VI", 19, 13.5428, 19.7851, None, -0.0015),
            _row("African MOV Sys BP", "Sys BP", "All test", 34, 14.9059, 20.9340, None, -0.0128),
        ],
    )

    _add_heading(doc, "3.7 Systolic BP — African MOV + mp4 (all-videos)", level=2)
    _add_table(
        doc,
        METRIC_COLS,
        [
            _row("All-videos ep 21", "Sys BP", "Fitz IV", *_m(sys_ff.get("Fitzpatrick 4", {}))),
            _row("All-videos ep 21", "Sys BP", "Fitz V", *_m(sys_ff.get("Fitzpatrick 5", {}))),
            _row("All-videos ep 21", "Sys BP", "Fitz VI", *_m(sys_ff.get("Fitzpatrick 6", {}))),
            _row("All-videos ep 29", "Sys BP", "Fitz IV", *_m(sys_3r.get("Fitzpatrick 4", {}))),
            _row("All-videos ep 29", "Sys BP", "Fitz V", *_m(sys_3r.get("Fitzpatrick 5", {}))),
            _row("All-videos ep 29", "Sys BP", "Fitz VI", *_m(sys_3r.get("Fitzpatrick 6", {}))),
        ],
    )

    _add_heading(doc, "3.8 Diastolic BP — African MOV only (full frame, ep 21)", level=2)
    _add_table(
        doc,
        METRIC_COLS,
        [
            _row("African MOV Dia BP", "Dia BP", "Fitz IV", 1, 4.8641, 4.8641, None, None),
            _row("African MOV Dia BP", "Dia BP", "Fitz V", 14, 11.1266, 16.0345, None, -0.1272),
            _row("African MOV Dia BP", "Dia BP", "Fitz VI", 19, 8.7943, 13.2945, None, -0.0070),
            _row("African MOV Dia BP", "Dia BP", "All test", 34, 9.6391, 14.3294, None, -0.0367),
        ],
    )

    _add_heading(doc, "3.9 Diastolic BP — African MOV + mp4 (all-videos)", level=2)
    _add_table(
        doc,
        METRIC_COLS,
        [
            _row("All-videos ep 1", "Dia BP", "Fitz IV", *_m(dia_ff.get("Fitzpatrick 4", {}))),
            _row("All-videos ep 1", "Dia BP", "Fitz V", *_m(dia_ff.get("Fitzpatrick 5", {}))),
            _row("All-videos ep 1", "Dia BP", "Fitz VI", *_m(dia_ff.get("Fitzpatrick 6", {}))),
            _row("All-videos ep 29", "Dia BP", "Fitz IV", *_m(dia_3r.get("Fitzpatrick 4", {}))),
            _row("All-videos ep 29", "Dia BP", "Fitz V", *_m(dia_3r.get("Fitzpatrick 5", {}))),
            _row("All-videos ep 29", "Dia BP", "Fitz VI", *_m(dia_3r.get("Fitzpatrick 6", {}))),
        ],
    )

    # =====================================================================
    # APPENDIX
    # =====================================================================
    _add_heading(doc, "Appendix A — Experiment coverage matrix")
    _add_table(
        doc,
        ["Vital", "Full frame datasets", "3 zones datasets"],
        [
            ["HR", "African MOV; African MOV+mp4; UBFC; Mixed", "Mixed UBFC + African MOV+mp4"],
            ["SpO₂", "African MOV; African MOV+mp4", "African MOV+mp4 only"],
            ["Sys / Dia BP", "African MOV; African MOV+mp4", "African MOV+mp4 only"],
        ],
    )

    _add_heading(doc, "Appendix B — Reproduce")
    _add_para(doc, "HR (JSON CMS): python scripts/eval_african_json_hr.py --pickle <pickle> --manifest preprocessed/African_MOV/manifest_all.csv")
    _add_para(doc, "Vitals: python scripts/eval_african_json_vitals.py --pickle <pickle> --manifest <manifest> --vital {spo2|systolic|diastolic}")
    _add_para(doc, "Mixed HR: python scripts/eval_mixed_test_metrics.py --pickle <pickle>  |  python scripts/eval_mixed_3roi_hr.py --pickle <pickle>")
    _add_para(doc, "Regenerate this document: python scripts/generate_experiments_summary_docx.py")

    return doc


def main() -> int:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc = build_document()
    doc.save(str(OUTPUT_PATH))
    print(f"Wrote {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

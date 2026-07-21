"""Read SpO2 and blood pressure from African_Dataset session JSON files."""

import json
from typing import Optional, Tuple

import numpy as np

CMS_COLUMNS = {"time": 0, "ppg": 1, "hr": 2, "spo2": 3}


def read_cms_timed(json_path: str, column: str = "spo2") -> Tuple[np.ndarray, np.ndarray]:
    """Return CMS time series for ``column`` (time, ppg, hr, spo2) and time in ms."""
    if column not in CMS_COLUMNS:
        raise ValueError(f"Unknown CMS column: {column}")
    col_idx = CMS_COLUMNS[column]

    with open(json_path) as f:
        meta = json.load(f)
    cms = meta["scenarios"][0]["recordings"]["CMS"]
    rows = cms[1:] if cms and cms[0][0] == "time" else cms
    ms = np.asarray([float(r[0]) for r in rows], dtype=np.float64)
    values = np.asarray([float(r[col_idx]) for r in rows], dtype=np.float64)
    return values, ms


def read_cms_spo2(json_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """SpO2 (%) and CMS timestamps (ms)."""
    return read_cms_timed(json_path, "spo2")


def aggregate_cms_series(values: np.ndarray, method: str = "median") -> float:
    """Aggregate a CMS vital time series to one scalar per session."""
    values = np.asarray(values, dtype=np.float64)
    if method == "median":
        return float(np.median(values))
    if method == "mean":
        return float(np.mean(values))
    if method == "mode":
        uniq, counts = np.unique(values, return_counts=True)
        return float(uniq[np.argmax(counts)])
    raise ValueError(f"Unknown aggregation method: {method}")


def parse_bp_value(value_str: str) -> Optional[Tuple[float, float]]:
    """Parse ``'129/81'`` into (systolic, diastolic) mmHg."""
    if value_str is None:
        return None
    text = str(value_str).strip()
    if not text or "/" not in text:
        return None
    parts = text.split("/")
    if len(parts) != 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


def _read_bp_side(json_path: str, side: str) -> Optional[Tuple[float, float]]:
    with open(json_path) as f:
        meta = json.load(f)
    rec = meta["scenarios"][0]["recordings"].get(side)
    if not rec or not isinstance(rec, dict):
        return None
    return parse_bp_value(rec.get("value"))


def read_bp_mean(json_path: str) -> Optional[Tuple[float, float]]:
    """Mean of BPbefore and BPafter (mmHg); use whichever side exists if only one."""
    before = _read_bp_side(json_path, "BPbefore")
    after = _read_bp_side(json_path, "BPafter")
    if before is None and after is None:
        return None
    if before is None:
        return after
    if after is None:
        return before
    sys_mmHg = (before[0] + after[0]) / 2.0
    dia_mmHg = (before[1] + after[1]) / 2.0
    return sys_mmHg, dia_mmHg

#!/usr/bin/env python3
"""Compare Full-Face DNN Hybrid vs 3-ROI DNN Hybrid results.

Extracts metrics from both training runs and displays side-by-side comparison.
"""

import glob
import os
import re
from pathlib import Path

import pandas as pd


def extract_metrics_from_log(log_path):
    """Extract test metrics from a training log file."""
    if not os.path.isfile(log_path):
        return None

    metrics = {}
    try:
        with open(log_path, 'r') as f:
            content = f.read()

        # Look for test metrics section
        patterns = {
            'MAE': r'MAE\s*:\s*([\d.]+)',
            'RMSE': r'RMSE\s*:\s*([\d.]+)',
            'MAPE': r'MAPE\s*:\s*([\d.]+)',
            'Pearson': r'Pearson\s*:\s*([\d.]+)',
            'SNR': r'SNR\s*:\s*([\d.]+)',
            'R2': r'R2\s*:\s*([\d.]+)',
            'BA': r'BA\s*:\s*([\d.]+)',
        }

        for metric, pattern in patterns.items():
            match = re.search(pattern, content)
            if match:
                metrics[metric] = float(match.group(1))

        # Extract training time
        elapsed_pattern = r'Elapsed["\']?\s*:\s*([\d:]+)'
        match = re.search(elapsed_pattern, content)
        if match:
            metrics['Elapsed'] = match.group(1)

    except Exception as e:
        print(f"Error parsing {log_path}: {e}")
        return None

    return metrics if metrics else None


def find_latest_log(job_pattern):
    """Find the latest log file matching a job pattern."""
    pattern = f"logs/**/{job_pattern}_*.log"
    logs = sorted(glob.glob(pattern, recursive=True))
    return logs[-1] if logs else None


def get_model_info(run_dir):
    """Extract model and dataset info from training directory."""
    info = {}
    # Parse the directory name for configuration
    dirname = os.path.basename(run_dir) if run_dir else ""
    if 'RoiModefull' in dirname:
        info['ROI Mode'] = 'Full Face'
    elif 'RoiModestack_three' in dirname:
        info['ROI Mode'] = '3-ROI Stack'

    if 'BackendDNN' in dirname:
        info['Face Detection'] = 'DNN'
    elif 'BackendHC' in dirname:
        info['Face Detection'] = 'Haar Cascade'

    return info


def main():
    project_root = Path(__file__).parent.parent

    print("\n" + "=" * 80)
    print("COMPARISON: Full-Face DNN Hybrid vs 3-ROI DNN Hybrid")
    print("=" * 80 + "\n")

    # Full-Face run (944487)
    print("Fetching Full-Face results (job 944487)...")
    ff_log = find_latest_log("dnn_hybrid_train_4gpu_944487")
    ff_metrics = extract_metrics_from_log(ff_log) if ff_log else None

    # 3-ROI run (946091)
    print("Fetching 3-ROI results (job 946091)...")
    roi_log = find_latest_log("dnn_3roi_hybrid_train_8gpu_946091")
    roi_metrics = extract_metrics_from_log(roi_log) if roi_log else None

    if not ff_metrics or not roi_metrics:
        print("\n[INFO] Training may still be in progress. Check back when job 946091 completes.")
        print("\nCurrent log locations:")
        if ff_log:
            print(f"  Full-Face: {ff_log}")
        if roi_log:
            print(f"  3-ROI: {roi_log}")
        return

    # Build comparison table
    comparison_data = {
        'Metric': list(ff_metrics.keys()),
        'Full-Face (4 GPU)': list(ff_metrics.values()),
        '3-ROI (8 GPU)': list(roi_metrics.values()),
    }

    df = pd.DataFrame(comparison_data)

    # Add improvement column (lower is better for MAE/RMSE/MAPE, higher for others)
    improvements = []
    for metric, ff_val, roi_val in zip(
        comparison_data['Metric'],
        comparison_data['Full-Face (4 GPU)'],
        comparison_data['3-ROI (8 GPU)']
    ):
        if isinstance(ff_val, (int, float)) and isinstance(roi_val, (int, float)):
            if metric in ('MAE', 'RMSE', 'MAPE'):
                # Lower is better
                improvement = ((ff_val - roi_val) / ff_val * 100) if ff_val != 0 else 0
                improvements.append(f"{improvement:+.1f}%")
            elif metric in ('Pearson', 'SNR', 'R2'):
                # Higher is better
                improvement = ((roi_val - ff_val) / ff_val * 100) if ff_val != 0 else 0
                improvements.append(f"{improvement:+.1f}%")
            else:
                improvements.append("—")
        else:
            improvements.append("—")

    df['Improvement'] = improvements

    print("TEST METRICS COMPARISON")
    print("-" * 80)
    print(df.to_string(index=False))
    print("-" * 80)

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Full-Face Run:  job 944487, 4 GPUs, 5.5 hours")
    print(f"3-ROI Run:      job 946091, 8 GPUs, ~12 hours expected")
    print("\nKey Differences:")
    print("  • Input channels: 3 (RGB) vs 9 (3 ROIs × 3 RGB)")
    print("  • Privacy: Full face stored vs only forehead + cheeks")
    print("  • Model capacity: Same EfficientPhys, different IN_CHANNELS")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()

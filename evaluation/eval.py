#!/usr/bin/env python3
"""
eval.py — Post-hoc comparison script for molecular property prediction.

Reads a CSV with model predictions, computes regression metrics (RMSE, MAE, R²)
for each prediction column against the target column.

Usage:
    python evaluation/eval.py --csv path/to/results.csv
    python evaluation/eval.py --csv path/to/results.csv --target_col target
    python evaluation/eval.py --csv path/to/results.csv --pred_cols pred_base pred_sft
"""

import sys
import argparse
import math
from pathlib import Path

# Make repo root importable regardless of working directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def compute_column_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """
    Compute RMSE, MAE, R² between y_true and y_pred, ignoring NaN predictions.

    Returns dict with rmse, mae, r2, n_valid, n_failed.
    """
    combined = pd.DataFrame({"true": y_true, "pred": pd.to_numeric(y_pred, errors="coerce")})
    n_total = len(combined)
    valid = combined.dropna()
    n_valid = len(valid)
    n_failed = n_total - n_valid

    if n_valid == 0:
        return {"rmse": None, "mae": None, "r2": None, "n_valid": 0, "n_failed": n_failed}

    yt = valid["true"].values
    yp = valid["pred"].values

    mse = mean_squared_error(yt, yp)
    return {
        "rmse": round(math.sqrt(mse), 4),
        "mae": round(float(mean_absolute_error(yt, yp)), 4),
        "r2": round(float(r2_score(yt, yp)), 4),
        "n_valid": n_valid,
        "n_failed": n_failed,
    }


def auto_detect_pred_cols(df: pd.DataFrame, target_col: str) -> list:
    """Return columns whose names start with 'pred_', excluding target_col."""
    cols = [c for c in df.columns if c.startswith("pred_") and c != target_col]
    return cols


def print_results_table(results: dict):
    """Print a formatted results table to stdout."""
    if not results:
        print("No prediction columns found.")
        return

    col_width = max(len(k) for k in results) + 2
    header = f"{'Column':<{col_width}}  {'RMSE':>8}  {'MAE':>8}  {'R2':>8}  {'Valid':>7}  {'Failed':>7}"
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for col_name, m in results.items():
        if m["rmse"] is None:
            row = f"{col_name:<{col_width}}  {'N/A':>8}  {'N/A':>8}  {'N/A':>8}  {m['n_valid']:>7}  {m['n_failed']:>7}"
        else:
            row = (
                f"{col_name:<{col_width}}"
                f"  {m['rmse']:>8.4f}"
                f"  {m['mae']:>8.4f}"
                f"  {m['r2']:>8.4f}"
                f"  {m['n_valid']:>7}"
                f"  {m['n_failed']:>7}"
            )
        print(row)
    print("=" * len(header) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Compute regression metrics from a predictions CSV."
    )
    parser.add_argument(
        "--csv",
        required=True,
        help="Path to results CSV (must contain target and prediction columns).",
    )
    parser.add_argument(
        "--target_col",
        default="target",
        help="Name of the ground-truth column (default: 'target').",
    )
    parser.add_argument(
        "--pred_cols",
        nargs="+",
        default=None,
        help=(
            "Prediction column name(s) to evaluate. "
            "If omitted, auto-detects columns starting with 'pred_'."
        ),
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_file():
        raise SystemExit(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    if args.target_col not in df.columns:
        raise SystemExit(
            f"Target column '{args.target_col}' not found in {csv_path.name}. "
            f"Available columns: {list(df.columns)}"
        )

    y_true = pd.to_numeric(df[args.target_col], errors="coerce")

    if args.pred_cols:
        pred_cols = args.pred_cols
        missing = [c for c in pred_cols if c not in df.columns]
        if missing:
            raise SystemExit(f"Prediction column(s) not found in CSV: {missing}")
    else:
        pred_cols = auto_detect_pred_cols(df, args.target_col)
        if not pred_cols:
            # Fall back: try the column named "prediction" if it exists
            if "prediction" in df.columns:
                pred_cols = ["prediction"]
            else:
                raise SystemExit(
                    f"No prediction columns found (expected names starting with 'pred_' "
                    f"or pass --pred_cols explicitly). Columns: {list(df.columns)}"
                )

    print(f"CSV       : {csv_path.resolve()}")
    print(f"Target    : {args.target_col}  ({y_true.notna().sum()} valid values)")
    print(f"Pred cols : {pred_cols}")

    results = {}
    for col in pred_cols:
        results[col] = compute_column_metrics(y_true, df[col])

    print_results_table(results)


if __name__ == "__main__":
    main()

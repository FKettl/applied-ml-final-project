"""Aggregate all experiment results into a single tidy CSV.

Scans:
  - scripts/classical_results/results.csv          (classical ML baseline)
  - experiments/exp_*/results/metrics.json         (LLM zero-shot + SFT)

Reads each experiment's tokenization.yaml + training.yaml to label rows with
dataset / representation / method, then writes one combined table to:

    results/all_results.csv

Usage:
    python scripts/collect_results.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
CLASSICAL_CSV = REPO_ROOT / "scripts" / "classical_results" / "results.csv"
OUT_CSV = REPO_ROOT / "results" / "all_results.csv"

COLUMNS = [
    "experiment", "group", "dataset", "representation", "split_type", "method",
    "model", "rmse", "mae", "r2", "n_samples", "n_failed",
]


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def collect_llm_results() -> list[dict]:
    """Read metrics.json from every experiment that has been evaluated."""
    rows: list[dict] = []
    for exp_dir in sorted(EXPERIMENTS_DIR.glob("exp_*")):
        if not exp_dir.is_dir():
            continue
        metrics_path = exp_dir / "results" / "metrics.json"
        if not metrics_path.exists():
            print(f"  [skip] {exp_dir.name}: no results/metrics.json yet")
            continue

        metrics = json.loads(metrics_path.read_text())
        tok = _load_yaml(exp_dir / "tokenization.yaml")
        train = _load_yaml(exp_dir / "training.yaml")

        method = train.get("method", "base")
        rep = tok.get("tokenization_type", "?")
        group = "baseline" if method == "base" else "finetuning"

        rows.append({
            "experiment": exp_dir.name,
            "group": group,
            "dataset": tok.get("dataset", "?"),
            "representation": rep,
            "split_type": tok.get("split_type", "random"),
            "method": "zero-shot" if method == "base" else "sft",
            "model": train.get("model_id", "Qwen2.5-7B"),
            "rmse": metrics.get("rmse"),
            "mae": metrics.get("mae"),
            "r2": metrics.get("r2"),
            "n_samples": metrics.get("n_samples"),
            "n_failed": metrics.get("n_failed"),
        })
        print(f"  [ok]   {exp_dir.name}: RMSE={metrics.get('rmse')}")
    return rows


def collect_classical_results() -> list[dict]:
    """Read the classical ML baseline CSV (both random and scaffold splits)."""
    if not CLASSICAL_CSV.exists():
        print(f"  [skip] classical: {CLASSICAL_CSV} not found")
        return []

    df = pd.read_csv(CLASSICAL_CSV)
    rows: list[dict] = []
    for _, r in df.iterrows():
        rows.append({
            "experiment": f"classical_{r['dataset']}_{r['split_type']}_{r['model']}",
            "group": "baseline",
            "dataset": r["dataset"],
            "representation": "rdkit_features",
            "split_type": r["split_type"],
            "method": "classical",
            "model": r["model"],
            "rmse": round(float(r["rmse"]), 4),
            "mae": round(float(r["mae"]), 4),
            "r2": round(float(r["r2"]), 4),
            "n_samples": int(r["n_test"]),
            "n_failed": 0,
        })
        print(f"  [ok]   classical {r['dataset']}/{r['split_type']}/{r['model']}: RMSE={r['rmse']:.4f}")
    return rows


def main() -> None:
    print("Collecting classical ML results...")
    classical = collect_classical_results()
    print("\nCollecting LLM experiment results...")
    llm = collect_llm_results()

    all_rows = classical + llm
    if not all_rows:
        print("\nNo results found yet. Run experiments first.")
        sys.exit(0)

    df = pd.DataFrame(all_rows, columns=COLUMNS)
    # Sort: baselines first ("baseline" < "finetuning"), then dataset / representation / method
    df = df.sort_values(
        ["split_type", "group", "dataset", "representation", "method", "model"],
    ).reset_index(drop=True)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    print(f"\n{'='*70}")
    print("  COMBINED RESULTS")
    print(f"{'='*70}")
    print(df.to_string(index=False))
    print(f"\nSaved to: {OUT_CSV}")


if __name__ == "__main__":
    main()

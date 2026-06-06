#!/usr/bin/env python3
"""
run_holdout.py — Repeated holdout for statistical robustness.

Wraps run_experiment.py, running the same experiment with multiple random seeds
and reporting mean ± std across seeds for RMSE, MAE, and R².

Each seed modifies test sampling (if test_size < full test set) by temporarily
overriding the seed in the evaluation config. The model weights are loaded once
and reused across seeds to save time.

Usage:
    python evaluation/run_holdout.py --exp experiments/exp_001_esol_canonical/
    python evaluation/run_holdout.py --exp experiments/exp_001_esol_canonical/ --n_seeds 5
"""

import sys
import argparse
import gc
import json
import math
from pathlib import Path
from datetime import datetime

# Make repo root importable regardless of working directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from transformers import set_seed

# Import helpers from the experiment runner
from experiments.run_experiment import load_configs, load_model, run_inference, compute_metrics


_BASE_SEEDS = [42, 43, 44, 45, 46]


def parse_args():
    p = argparse.ArgumentParser(
        description="Repeated holdout evaluation for molecular property prediction."
    )
    p.add_argument(
        "--exp",
        required=True,
        help="Path to the experiment folder (e.g. experiments/exp_001_esol_canonical/).",
    )
    p.add_argument(
        "--n_seeds",
        type=int,
        default=5,
        help="Number of seeds to run (default: 5; uses seeds 42–46).",
    )
    return p.parse_args()


def _metric_stats(values: list) -> dict:
    """Return mean and std for a list of floats, filtering out None."""
    valid = [v for v in values if v is not None]
    if not valid:
        return {"mean": None, "std": None}
    return {"mean": round(float(np.mean(valid)), 4), "std": round(float(np.std(valid)), 4)}


def main():
    args = parse_args()
    exp_dir = Path(args.exp).resolve()
    if not exp_dir.is_dir():
        raise SystemExit(f"Experiment directory not found: {exp_dir}")

    n_seeds = min(args.n_seeds, len(_BASE_SEEDS))
    seeds = _BASE_SEEDS[:n_seeds]

    parts = exp_dir.name.split("_")
    exp_id = "_".join(parts[:2]) if len(parts) >= 2 else exp_dir.name
    exp_name = "_".join(parts[2:]) if len(parts) > 2 else ""

    print(f"\n{'='*60}")
    print(f"  Repeated Holdout — {exp_id} ({exp_name})")
    print(f"  Seeds: {seeds}")
    print(f"{'='*60}\n")

    # ── Load configs once ──────────────────────────────────────────────────────
    cfg = load_configs(exp_dir)
    eval_cfg = cfg["evaluation"]
    smiles_col = eval_cfg["data"]["smiles_col"]
    target_col = eval_cfg["data"]["target_col"]
    raw_test_path = eval_cfg["data"]["raw_test_path"]
    test_size = eval_cfg["inference"].get("test_size")

    print(f"[+] Loading test data: {raw_test_path}")
    df_full = pd.read_csv(raw_test_path)
    print(f"    {len(df_full)} samples found")

    # ── Load model once ────────────────────────────────────────────────────────
    model, tokenizer = load_model(cfg)

    # ── Run inference per seed ─────────────────────────────────────────────────
    all_metrics = []

    for seed in seeds:
        print(f"\n--- [Seed {seed}] ---")
        set_seed(seed)

        # Subsample test set with this seed if test_size is set
        if test_size and len(df_full) > test_size:
            df_test = df_full.sample(n=test_size, random_state=seed).reset_index(drop=True)
            print(f"    Subsampled to {test_size} samples")
        else:
            df_test = df_full.copy()

        # Temporarily patch the seed in cfg so run_inference sees correct device/config
        cfg["evaluation"]["inference"]["seed"] = seed

        predictions = run_inference(model, tokenizer, df_test, cfg)
        metrics = compute_metrics(predictions)
        all_metrics.append(metrics)

        print(
            f"    RMSE={metrics['rmse']}  MAE={metrics['mae']}  R²={metrics['r2']}"
            f"  (valid={metrics['n_samples'] - metrics['n_failed']}, failed={metrics['n_failed']})"
        )

    # ── Clean up model ─────────────────────────────────────────────────────────
    del model, tokenizer
    torch.cuda.empty_cache()
    gc.collect()

    # ── Aggregate results ──────────────────────────────────────────────────────
    rmse_vals = [m["rmse"] for m in all_metrics]
    mae_vals = [m["mae"] for m in all_metrics]
    r2_vals = [m["r2"] for m in all_metrics]

    rmse_stats = _metric_stats(rmse_vals)
    mae_stats = _metric_stats(mae_vals)
    r2_stats = _metric_stats(r2_vals)

    print(f"\n{'='*60}")
    print(f"  Repeated Holdout Summary ({n_seeds} seeds)")
    print(f"{'='*60}")
    print(f"  RMSE : {rmse_stats['mean']} ± {rmse_stats['std']}")
    print(f"  MAE  : {mae_stats['mean']} ± {mae_stats['std']}")
    print(f"  R²   : {r2_stats['mean']} ± {r2_stats['std']}")
    print(f"{'='*60}\n")

    # ── Save to CSV ────────────────────────────────────────────────────────────
    output_dir = Path(__file__).resolve().parent
    output_path = output_dir / f"holdout_results_{exp_name or exp_id}.csv"

    rows = []
    for seed, m in zip(seeds, all_metrics):
        rows.append({
            "exp_id": exp_id,
            "exp_name": exp_name,
            "seed": seed,
            "rmse": m["rmse"],
            "mae": m["mae"],
            "r2": m["r2"],
            "n_samples": m["n_samples"],
            "n_failed": m["n_failed"],
        })

    # Append summary row
    rows.append({
        "exp_id": exp_id,
        "exp_name": exp_name,
        "seed": "mean±std",
        "rmse": f"{rmse_stats['mean']} ± {rmse_stats['std']}",
        "mae": f"{mae_stats['mean']} ± {mae_stats['std']}",
        "r2": f"{r2_stats['mean']} ± {r2_stats['std']}",
        "n_samples": "",
        "n_failed": "",
    })

    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"[+] Holdout results saved to: {output_path}")


if __name__ == "__main__":
    main()

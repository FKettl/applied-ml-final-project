"""Classical ML baseline for ESOL and LIPO.

Trains a Random Forest on RDKit features
(Morgan fingerprints + the SAME 6 curated descriptors fed to the LLM prompts)
for both random and scaffold splits. Results serve as the traditional ML
comparison point for the LLM fine-tuning paper.

The descriptor set is imported from ``utils.descriptors`` (single source of
truth), so the classical model and every LLM experiment see the identical
hand-engineered features. This keeps the "LLM vs classical" comparison fair:
both have access to the same descriptors; they differ only in the molecular
representation (Morgan fingerprint vs SMILES/SELFIES string) and the model.

Usage:
    python scripts/classical_baseline.py
    python scripts/classical_baseline.py --dataset esol
    python scripts/classical_baseline.py --dataset lipo --split_type scaffold
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Insert at the FRONT unconditionally so the repo's own `utils` package always wins
# over any same-named package in the environment (e.g. a site-packages `utils`).
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from utils.descriptors import compute_descriptors  # noqa: E402 (after sys.path setup)

RAW_DIR = REPO_ROOT / "dataset" / "raw"
RESULTS_DIR = REPO_ROOT / "scripts" / "classical_results"

# The 6 curated descriptor keys shared with the LLM prompts (utils/descriptors.py).
DESCRIPTOR_KEYS = ["rings", "aromatic_rings", "fraction_csp3", "rot_bonds", "hbd", "tpsa"]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RANDOM_STATE = 42
LOW_VARIANCE_THRESHOLD = 1e-8

DATASETS = ["esol", "lipo"]
SPLIT_TYPES = ["random", "scaffold"]

MODELS = {
    "random_forest": RandomForestRegressor(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
}


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def _mol_from_smiles(smiles: str):
    """Parse a SMILES string into an RDKit Mol, returning None on failure."""
    if pd.isna(smiles):
        return None
    return Chem.MolFromSmiles(str(smiles))


def _descriptor_row(smiles: str) -> dict:
    """Return the 6 curated RDKit descriptor values for a molecule.

    Uses the shared ``utils.descriptors.compute_descriptors`` so the feature set
    is identical to the descriptors injected into the LLM prompts. Returns zeros
    for all descriptors when the SMILES cannot be parsed.
    """
    desc = compute_descriptors(smiles) if not pd.isna(smiles) else None
    if desc is None:
        return {k: 0.0 for k in DESCRIPTOR_KEYS}
    return {k: float(desc[k]) for k in DESCRIPTOR_KEYS}


def get_rdkit_features(smiles_series: pd.Series) -> pd.DataFrame:
    """Compute RDKit features for a series of SMILES strings.

    Features:
    - Morgan fingerprints: radius=2, 1024 bits  (columns fp_0 … fp_1023)
    - 6 curated descriptors (shared with LLM prompts: rings, aromatic_rings,
      fraction_csp3, rot_bonds, hbd, tpsa)

    Total: 1030 columns.

    Invalid SMILES are handled gracefully: fingerprint bits and
    descriptors are set to zero for those rows.

    Parameters
    ----------
    smiles_series : pd.Series
        Series of SMILES strings (any index is preserved).

    Returns
    -------
    pd.DataFrame
        Shape (len(smiles_series), 1034) with the same index.
    """
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

    mols = smiles_series.map(_mol_from_smiles)

    # --- Morgan fingerprints ---
    fp_rows = []
    for mol in mols:
        if mol is None:
            fp_rows.append(np.zeros(1024, dtype=np.uint8))
        else:
            fp_rows.append(fpgen.GetFingerprintAsNumPy(mol).astype(np.uint8))

    fp_df = pd.DataFrame(
        np.vstack(fp_rows),
        index=smiles_series.index,
        columns=[f"fp_{i}" for i in range(1024)],
    )

    # --- Molecular descriptors (shared 6, from utils.descriptors) ---
    desc_df = pd.DataFrame(
        [_descriptor_row(s) for s in smiles_series],
        index=smiles_series.index,
    )

    return pd.concat([fp_df, desc_df], axis=1)


# ---------------------------------------------------------------------------
# Variance filter (no-leakage: fit on train, apply to test)
# ---------------------------------------------------------------------------

def fit_variance_filter(X_train: pd.DataFrame, threshold: float = LOW_VARIANCE_THRESHOLD):
    """Return column names that pass the variance threshold on X_train."""
    variances = X_train.var(axis=0)
    return variances[variances > threshold].index.tolist()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute RMSE, MAE, and R² for a set of predictions."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


# ---------------------------------------------------------------------------
# Single condition runner
# ---------------------------------------------------------------------------

def run_condition(dataset: str, split_type: str) -> list[dict]:
    """Train and evaluate all models for one (dataset, split_type) combination.

    Parameters
    ----------
    dataset : str
        One of "esol" or "lipo".
    split_type : str
        One of "random" or "scaffold".

    Returns
    -------
    list[dict]
        One result row per model.  Empty list if any CSV is missing.
    """
    print(f"\n--- {dataset.upper()} / {split_type} ---")

    # --- Load splits ---
    split_files = {
        split: RAW_DIR / f"{dataset}_{split_type}_{split}.csv"
        for split in ("train", "val", "test")
    }

    missing = [str(p) for p in split_files.values() if not p.exists()]
    if missing:
        print(
            f"  [SKIP] Missing CSV files:\n"
            + "\n".join(f"    {p}" for p in missing)
            + "\n  Run `python data_preparation/dataset_division.py` first."
        )
        return []

    train_df = pd.read_csv(split_files["train"])
    val_df = pd.read_csv(split_files["val"])
    test_df = pd.read_csv(split_files["test"])

    # Concatenate train + val for final evaluation (proper protocol)
    trainval_df = pd.concat([train_df, val_df], ignore_index=True)

    n_trainval = len(trainval_df)
    n_test = len(test_df)
    print(f"  train+val: {n_trainval}  |  test: {n_test}")

    # --- Compute features ---
    print("  Computing RDKit features for train+val …", end=" ", flush=True)
    X_trainval = get_rdkit_features(trainval_df["smiles"])
    y_trainval = trainval_df["target"].values
    print("done")

    print("  Computing RDKit features for test …", end=" ", flush=True)
    X_test = get_rdkit_features(test_df["smiles"])
    y_test = test_df["target"].values
    print("done")

    # --- Variance filter (fit on train+val only) ---
    kept_cols = fit_variance_filter(X_trainval, threshold=LOW_VARIANCE_THRESHOLD)
    n_dropped = X_trainval.shape[1] - len(kept_cols)
    if n_dropped:
        print(f"  Variance filter: dropped {n_dropped} near-zero-variance features "
              f"({len(kept_cols)} kept).")
    X_trainval = X_trainval[kept_cols].values
    X_test = X_test[kept_cols].values

    # --- Train and evaluate each model ---
    results = []
    for model_name, model in MODELS.items():
        print(f"  Fitting {model_name} …", end=" ", flush=True)
        model.fit(X_trainval, y_trainval)
        y_pred = model.predict(X_test)
        metrics = compute_metrics(y_test, y_pred)
        print(
            f"RMSE={metrics['rmse']:.4f}  MAE={metrics['mae']:.4f}  R²={metrics['r2']:.4f}"
        )
        results.append(
            {
                "dataset": dataset,
                "split_type": split_type,
                "model": model_name,
                "n_train": n_trainval,
                "n_test": n_test,
                **metrics,
            }
        )

    return results


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------

def print_summary(rows: list[dict]) -> None:
    """Print a formatted summary table of all results."""
    if not rows:
        print("\nNo results to display.")
        return

    col_w = {"dataset": 7, "split_type": 9, "model": 20, "n_train": 7,
              "n_test": 6, "rmse": 8, "mae": 8, "r2": 8}

    header = (
        f"{'dataset':<{col_w['dataset']}}  "
        f"{'split':<{col_w['split_type']}}  "
        f"{'model':<{col_w['model']}}  "
        f"{'n_train':>{col_w['n_train']}}  "
        f"{'n_test':>{col_w['n_test']}}  "
        f"{'RMSE':>{col_w['rmse']}}  "
        f"{'MAE':>{col_w['mae']}}  "
        f"{'R2':>{col_w['r2']}}"
    )
    sep = "-" * len(header)

    print(f"\n{'='*len(header)}")
    print("CLASSICAL BASELINE RESULTS")
    print(sep)
    print(header)
    print(sep)
    for r in rows:
        print(
            f"{r['dataset']:<{col_w['dataset']}}  "
            f"{r['split_type']:<{col_w['split_type']}}  "
            f"{r['model']:<{col_w['model']}}  "
            f"{r['n_train']:>{col_w['n_train']}}  "
            f"{r['n_test']:>{col_w['n_test']}}  "
            f"{r['rmse']:>{col_w['rmse']}.4f}  "
            f"{r['mae']:>{col_w['mae']}.4f}  "
            f"{r['r2']:>{col_w['r2']}.4f}"
        )
    print(sep)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classical ML baseline (Random Forest) for ESOL and LIPO.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dataset",
        choices=DATASETS,
        default=None,
        help="Run only this dataset (default: both).",
    )
    parser.add_argument(
        "--split_type",
        choices=SPLIT_TYPES,
        default=None,
        help="Run only this split type (default: both).",
    )
    args = parser.parse_args()

    datasets = [args.dataset] if args.dataset else DATASETS
    split_types = [args.split_type] if args.split_type else SPLIT_TYPES

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_results: list[dict] = []

    for dataset in datasets:
        for split_type in split_types:
            rows = run_condition(dataset, split_type)
            all_results.extend(rows)

    if not all_results:
        print(
            "\nNo results were produced. "
            "Make sure dataset/raw/ contains the split CSVs "
            "(run `python data_preparation/dataset_division.py` first)."
        )
        return

    # --- Save outputs ---
    results_csv = RESULTS_DIR / "results.csv"
    results_json = RESULTS_DIR / "results.json"

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(results_csv, index=False)

    with results_json.open("w") as fh:
        json.dump(all_results, fh, indent=2)

    print_summary(all_results)
    print(f"\nResults saved to:\n  {results_csv}\n  {results_json}")


if __name__ == "__main__":
    main()

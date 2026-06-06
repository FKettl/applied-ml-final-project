"""Download and split ESOL and LIPO molecular property datasets.

Downloads raw CSVs from DeepChem's GitHub, applies RDKit canonicalization,
deduplication, and creates both random (80/10/10) and scaffold (70/15/15)
splits using Bemis-Murcko scaffolds.

Usage
-----
    python data_preparation/dataset_division.py
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Repo root and sys.path setup
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "dataset" / "raw"

# ---------------------------------------------------------------------------
# Dependency checks
# ---------------------------------------------------------------------------
try:
    import requests
except ImportError as e:
    raise ImportError(
        "requests is required. Install with: pip install requests"
    ) from e

try:
    import pandas as pd
except ImportError as e:
    raise ImportError(
        "pandas is required. Install with: pip install pandas"
    ) from e

try:
    from sklearn.model_selection import train_test_split
except ImportError as e:
    raise ImportError(
        "scikit-learn is required. Install with: pip install scikit-learn"
    ) from e

try:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
except ImportError as e:
    raise ImportError(
        "rdkit is required. Install with: pip install rdkit"
    ) from e

try:
    import selfies as sf
except ImportError as e:
    raise ImportError(
        "selfies is required (every experiment must use the same molecule set, "
        "so we drop molecules that cannot be encoded as SELFIES). "
        "Install with: pip install selfies"
    ) from e

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 42

DATASETS = {
    "esol": {
        "urls": [
            "https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv",
            "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv",
        ],
        "smiles_col": "smiles",
        "target_col": "measured log solubility in mols per litre",
    },
    "lipo": {
        "urls": [
            "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv",
            "https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/Lipophilicity.csv",
            "https://raw.githubusercontent.com/deepchem/deepchem/develop/datasets/Lipophilicity.csv",
        ],
        "smiles_col": "smiles",
        "target_col": "exp",
    },
}


# ---------------------------------------------------------------------------
# Download / load
# ---------------------------------------------------------------------------

def _download_or_load(dataset_name: str, cfg: dict) -> pd.DataFrame:
    """Return a DataFrame for *dataset_name*, downloading if necessary.

    Tries each URL in cfg["urls"] in order, stopping at the first success.
    """
    raw_path = RAW_DIR / f"{dataset_name}_raw.csv"

    if raw_path.exists():
        print(f"[{dataset_name}] Found existing file at {raw_path}, skipping download.")
        df = pd.read_csv(raw_path)
    else:
        urls = cfg["urls"]
        last_error: str = ""

        for url in urls:
            print(f"[{dataset_name}] Trying {url} ...")
            try:
                resp = requests.get(url, timeout=30)
                if resp.status_code == 200:
                    raw_path.write_bytes(resp.content)
                    print(f"[{dataset_name}] Saved to {raw_path}")
                    df = pd.read_csv(raw_path)
                    break
                last_error = f"HTTP {resp.status_code}"
                print(f"  -> {last_error}, trying next source...")
            except Exception as exc:
                last_error = str(exc)
                print(f"  -> {last_error}, trying next source...")
        else:
            print(
                f"\n[ERROR] All download sources failed for '{dataset_name}'.\n"
                f"Last error: {last_error}\n\n"
                f"Manual download — place the file at:\n"
                f"  {raw_path}\n\n"
                f"Sources tried:\n" + "\n".join(f"  {u}" for u in urls) + "\n\n"
                f"For LIPO specifically, you can also download from:\n"
                f"  https://moleculenet.org/datasets-1  (MoleculeNet official)\n"
                f"  The file should have columns: smiles, exp\n"
            )
            sys.exit(1)

    # Rename columns to standard names
    df = df.rename(
        columns={
            cfg["smiles_col"]: "smiles",
            cfg["target_col"]: "target",
        }
    )
    return df


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def _canonicalize_and_clean(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Drop NaN rows, canonicalize SMILES, drop duplicates."""
    n_start = len(df)

    # Drop rows with missing smiles or target
    df = df.dropna(subset=["smiles", "target"]).copy()
    n_after_nan = len(df)
    if n_start - n_after_nan:
        print(f"  Dropped {n_start - n_after_nan} rows with NaN smiles/target.")

    # Canonicalize SMILES with RDKit; drop rows where RDKit returns None
    canonical_smiles: list[str | None] = []
    for smi in df["smiles"]:
        mol = Chem.MolFromSmiles(str(smi))
        canonical_smiles.append(Chem.MolToSmiles(mol, canonical=True) if mol else None)

    df["smiles"] = canonical_smiles
    n_before_rdkit = len(df)
    df = df.dropna(subset=["smiles"])
    if n_before_rdkit - len(df):
        print(f"  Dropped {n_before_rdkit - len(df)} rows where RDKit returned None.")

    # Drop duplicate canonical SMILES (keep first)
    n_before_dedup = len(df)
    df = df.drop_duplicates(subset=["smiles"], keep="first")
    if n_before_dedup - len(df):
        print(f"  Dropped {n_before_dedup - len(df)} duplicate canonical SMILES.")

    # Keep only molecules that encode to SELFIES. This guarantees the SMILES and
    # SELFIES experimental conditions (and the classical baseline) run on the
    # IDENTICAL molecule set — no silent SMILES fallback can contaminate the
    # canonical-vs-SELFIES comparison (B6).
    def _selfies_ok(smi: str) -> bool:
        try:
            return bool(sf.encoder(smi))
        except Exception:
            return False

    n_before_selfies = len(df)
    df = df[df["smiles"].apply(_selfies_ok)]
    n_dropped_selfies = n_before_selfies - len(df)
    if n_dropped_selfies:
        print(f"  Dropped {n_dropped_selfies} molecules that cannot be encoded as SELFIES.")
    else:
        print("  All molecules are SELFIES-encodable (0 dropped).")

    print(f"  Clean dataset size: {len(df)} molecules.")
    return df[["smiles", "target"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Random split
# ---------------------------------------------------------------------------

def _random_split(df: pd.DataFrame, dataset_name: str) -> None:
    """Create 80/10/10 random split and save CSVs."""
    train_df, temp_df = train_test_split(
        df, test_size=0.20, random_state=RANDOM_STATE
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=RANDOM_STATE
    )

    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        out_path = RAW_DIR / f"{dataset_name}_random_{split_name}.csv"
        split_df[["smiles", "target"]].to_csv(out_path, index=False)
        print(f"  [random/{split_name}] {len(split_df)} molecules → {out_path.name}")


# ---------------------------------------------------------------------------
# Scaffold split (Bemis-Murcko)
# ---------------------------------------------------------------------------

def _get_scaffold(smiles: str) -> str:
    """Return the Bemis-Murcko scaffold SMILES for a molecule."""
    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmilesFromSmiles(smiles)
        return scaffold if scaffold else ""
    except Exception:
        return ""


def _scaffold_split(df: pd.DataFrame, dataset_name: str) -> None:
    """Create ~70/15/15 scaffold split and save CSVs."""
    # Compute scaffolds
    scaffolds: dict[str, list[int]] = defaultdict(list)
    for idx, smi in enumerate(df["smiles"]):
        scaffold = _get_scaffold(smi)
        scaffolds[scaffold].append(idx)

    # Sort scaffolds by size (descending) for greedy assignment
    sorted_scaffolds = sorted(scaffolds.values(), key=len, reverse=True)

    n_total = len(df)
    train_cutoff = int(0.70 * n_total)
    val_cutoff = int(0.85 * n_total)

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    for scaffold_indices in sorted_scaffolds:
        current_total = len(train_idx) + len(val_idx) + len(test_idx)
        if current_total < train_cutoff:
            train_idx.extend(scaffold_indices)
        elif current_total < val_cutoff:
            val_idx.extend(scaffold_indices)
        else:
            test_idx.extend(scaffold_indices)

    splits = {"train": train_idx, "val": val_idx, "test": test_idx}
    for split_name, indices in splits.items():
        split_df = df.iloc[indices][["smiles", "target"]]
        out_path = RAW_DIR / f"{dataset_name}_scaffold_{split_name}.csv"
        split_df.to_csv(out_path, index=False)
        print(f"  [scaffold/{split_name}] {len(split_df)} molecules → {out_path.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def process_dataset(dataset_name: str, cfg: dict) -> None:
    print(f"\n{'='*60}")
    print(f" Dataset: {dataset_name.upper()}")
    print(f"{'='*60}")

    df_raw = _download_or_load(dataset_name, cfg)
    df_clean = _canonicalize_and_clean(df_raw, dataset_name)

    print("\n  >> Random split (80 / 10 / 10)")
    _random_split(df_clean, dataset_name)

    print("\n  >> Scaffold split (Bemis-Murcko, ~70 / 15 / 15)")
    _scaffold_split(df_clean, dataset_name)

    print(f"\n  Summary for {dataset_name}:")
    print(f"    Total clean molecules : {len(df_clean)}")
    print(f"    Target range          : [{df_clean['target'].min():.3f}, {df_clean['target'].max():.3f}]")
    print(f"    Target mean ± std     : {df_clean['target'].mean():.3f} ± {df_clean['target'].std():.3f}")


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {RAW_DIR}")

    for name, config in DATASETS.items():
        process_dataset(name, config)

    print("\nAll datasets processed successfully.")

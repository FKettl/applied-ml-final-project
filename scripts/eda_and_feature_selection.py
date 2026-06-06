"""Exploratory Data Analysis and Feature Selection for ESOL and LIPO datasets.

Covers the following ML pipeline steps:
  1. Dataset statistics (size, target distribution, missing values)
  2. Feature extraction   — 10 RDKit descriptors computed from SMILES
  3. Feature-target correlation analysis
  4. Inter-feature correlation analysis (redundancy detection)
  5. Feature selection decision — drops highly correlated / low-importance features
  6. Saves all outputs to scripts/eda_outputs/

Usage
-----
    python scripts/eda_and_feature_selection.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

try:
    import selfies as sf
except ImportError:  # SELFIES count is reported only when the library is present
    sf = None

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

RAW_DIR   = REPO_ROOT / "dataset" / "raw"
OUT_DIR   = REPO_ROOT / "scripts" / "eda_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# All 10 candidate descriptors (before selection)
# ---------------------------------------------------------------------------
ALL_DESCRIPTORS = {
    "mol_wt":         "Molecular Weight (g/mol)",
    "tpsa":           "Topological Polar Surface Area (Å²)",
    "hba":            "H-Bond Acceptors",
    "hbd":            "H-Bond Donors",
    "rot_bonds":      "Rotatable Bonds",
    "rings":          "Number of Rings",
    "aromatic_rings": "Aromatic Rings",
    "heavy_atoms":    "Heavy Atom Count",
    "heteroatoms":    "Heteroatom Count",
    "fraction_csp3":  "Fraction of sp³ Carbons",
}

# Feature selection thresholds
INTER_FEATURE_CORR_THRESHOLD = 0.80   # drop one of a pair above this
MIN_TARGET_CORR_THRESHOLD    = 0.00   # informational only; all kept unless redundant

# ---------------------------------------------------------------------------
# RDKit feature computation
# ---------------------------------------------------------------------------

def compute_all_descriptors(smiles: str) -> dict | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return {
        "mol_wt":         round(Descriptors.MolWt(mol), 2),
        "tpsa":           round(rdMolDescriptors.CalcTPSA(mol), 2),
        "hba":            rdMolDescriptors.CalcNumHBA(mol),
        "hbd":            rdMolDescriptors.CalcNumHBD(mol),
        "rot_bonds":      rdMolDescriptors.CalcNumRotatableBonds(mol),
        "rings":          rdMolDescriptors.CalcNumRings(mol),
        "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "heavy_atoms":    rdMolDescriptors.CalcNumHeavyAtoms(mol),
        "heteroatoms":    rdMolDescriptors.CalcNumHeteroatoms(mol),
        "fraction_csp3":  round(rdMolDescriptors.CalcFractionCSP3(mol), 3),
    }


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    rows = [compute_all_descriptors(s) for s in df["smiles"]]
    valid_idx = [i for i, r in enumerate(rows) if r is not None]
    feat_df = pd.DataFrame(
        [rows[i] for i in valid_idx],
        index=df.index[valid_idx],
    )
    return feat_df


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_target_distribution(df: pd.DataFrame, dataset: str, target_label: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle(f"{dataset.upper()} — Target Distribution ({target_label})", fontsize=13)

    axes[0].hist(df["target"], bins=40, color="steelblue", edgecolor="white")
    axes[0].set_xlabel(target_label)
    axes[0].set_ylabel("Count")
    axes[0].set_title("Histogram")

    axes[1].boxplot(df["target"], vert=True, patch_artist=True,
                    boxprops=dict(facecolor="steelblue", alpha=0.6))
    axes[1].set_ylabel(target_label)
    axes[1].set_title("Boxplot")

    plt.tight_layout()
    out = OUT_DIR / f"{dataset}_target_distribution.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved: {out.name}")


def plot_feature_target_corr(corr: pd.Series, dataset: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["tomato" if v >= 0.4 else "steelblue" for v in corr.values]
    ax.barh(corr.index, corr.values, color=colors)
    ax.axvline(0.4, color="tomato", linestyle="--", linewidth=0.8, label="|r| = 0.4")
    ax.set_xlabel("|Pearson r| with target")
    ax.set_title(f"{dataset.upper()} — Feature–Target Correlation")
    ax.legend()
    plt.tight_layout()
    out = OUT_DIR / f"{dataset}_feature_target_corr.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved: {out.name}")


def plot_inter_feature_heatmap(feat_df: pd.DataFrame, dataset: str) -> None:
    corr = feat_df.corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, ax=ax, annot_kws={"size": 8})
    ax.set_title(f"{dataset.upper()} — Inter-Feature Correlation Matrix")
    plt.tight_layout()
    out = OUT_DIR / f"{dataset}_inter_feature_corr.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved: {out.name}")


def plot_molecule_size_distribution(df: pd.DataFrame, feat_df: pd.DataFrame, dataset: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(feat_df["heavy_atoms"], bins=40, color="seagreen", edgecolor="white")
    ax.set_xlabel("Heavy Atom Count")
    ax.set_ylabel("Count")
    ax.set_title(f"{dataset.upper()} — Molecule Size Distribution")
    plt.tight_layout()
    out = OUT_DIR / f"{dataset}_molecule_size.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved: {out.name}")


# ---------------------------------------------------------------------------
# Feature selection logic
# ---------------------------------------------------------------------------

def select_features(feat_df: pd.DataFrame, target: pd.Series) -> tuple[list[str], list[str], dict]:
    """
    Greedy feature selection:
      1. Sort features by |correlation with target| descending.
      2. Iterate; drop a feature if it correlates > threshold with an already-kept feature.

    Returns (kept, dropped, report_dict).
    """
    feat_target_corr = feat_df.corrwith(target).abs().sort_values(ascending=False)
    inter_corr = feat_df.corr().abs()

    kept: list[str] = []
    dropped: list[dict] = []

    for feat in feat_target_corr.index:
        redundant_with = None
        for kept_feat in kept:
            if inter_corr.loc[feat, kept_feat] > INTER_FEATURE_CORR_THRESHOLD:
                redundant_with = kept_feat
                break
        if redundant_with is None:
            kept.append(feat)
        else:
            dropped.append({
                "feature": feat,
                "reason": f"|r| = {inter_corr.loc[feat, redundant_with]:.3f} with '{redundant_with}' "
                          f"(threshold {INTER_FEATURE_CORR_THRESHOLD})",
                "target_corr": round(float(feat_target_corr[feat]), 3),
            })

    report = {
        "threshold": INTER_FEATURE_CORR_THRESHOLD,
        "kept": kept,
        "dropped": dropped,
        "feature_target_corr": {f: round(float(v), 3) for f, v in feat_target_corr.items()},
    }
    return kept, [d["feature"] for d in dropped], report


# ---------------------------------------------------------------------------
# Per-dataset analysis
# ---------------------------------------------------------------------------

DATASET_META = {
    "esol": {
        "target_label": "logS (log mol/L)",
        "description":  "Aqueous solubility — 1,117 molecules (Delaney 2004)",
    },
    "lipo": {
        "target_label": "logD at pH 7.4",
        "description":  "Lipophilicity — 4,200 molecules (ChEMBL)",
    },
}


def analyse_dataset(dataset: str) -> dict:
    meta = DATASET_META[dataset]
    print(f"\n{'='*60}")
    print(f"  {dataset.upper()} — {meta['description']}")
    print(f"{'='*60}")

    # Load train split only (feature selection must use training data)
    train_path = RAW_DIR / f"{dataset}_random_train.csv"
    test_path  = RAW_DIR / f"{dataset}_random_test.csv"
    val_path   = RAW_DIR / f"{dataset}_random_val.csv"

    if not train_path.exists():
        print(f"  [SKIP] {train_path.name} not found — run dataset_division.py first.")
        return {}

    train_df = pd.read_csv(train_path)
    val_df   = pd.read_csv(val_path)
    test_df  = pd.read_csv(test_path)
    full_df  = pd.concat([train_df, val_df, test_df], ignore_index=True)

    # ── 1. Dataset statistics ──────────────────────────────────────
    stats = {
        "n_total":  len(full_df),
        "n_train":  len(train_df),
        "n_val":    len(val_df),
        "n_test":   len(test_df),
        "target_mean":  round(float(full_df["target"].mean()), 4),
        "target_std":   round(float(full_df["target"].std()), 4),
        "target_min":   round(float(full_df["target"].min()), 4),
        "target_max":   round(float(full_df["target"].max()), 4),
    }
    print(f"\n  Split sizes  : train={stats['n_train']}  val={stats['n_val']}  test={stats['n_test']}")
    print(f"  Target range : [{stats['target_min']}, {stats['target_max']}]")
    print(f"  Target mean  : {stats['target_mean']} ± {stats['target_std']}")

    # ── 2. Data cleaning summary ───────────────────────────────────
    # (cleaning happens in dataset_division.py; document the result here)
    n_invalid = full_df["smiles"].apply(lambda s: Chem.MolFromSmiles(s) is None).sum()
    print(f"  Invalid SMILES after cleaning : {n_invalid}  (should be 0)")

    # SELFIES-encodability of the ORIGINAL downloaded dataset. dataset_division.py
    # drops un-encodable molecules so all experiments share one molecule set (B6);
    # this reports how many were dropped for that reason as a data-quality stat.
    n_selfies_invalid_raw = 0
    raw_path = RAW_DIR / f"{dataset}_raw.csv"
    if sf is not None and raw_path.exists():
        raw_df = pd.read_csv(raw_path)
        smiles_col = "smiles" if "smiles" in raw_df.columns else raw_df.columns[-1]
        n_raw = 0
        for s in raw_df[smiles_col].dropna().astype(str):
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue  # RDKit-invalid, counted separately upstream
            n_raw += 1
            try:
                if not sf.encoder(Chem.MolToSmiles(mol)):
                    n_selfies_invalid_raw += 1
            except Exception:
                n_selfies_invalid_raw += 1
        pct = (100.0 * n_selfies_invalid_raw / n_raw) if n_raw else 0.0
        print(f"  Invalid SELFIES in raw data   : {n_selfies_invalid_raw} / {n_raw} "
              f"({pct:.2f}%) — dropped before splitting")
    stats["n_selfies_invalid_raw"] = int(n_selfies_invalid_raw)

    # ── 3. Target distribution plot ────────────────────────────────
    print("\n  >> Generating plots...")
    plot_target_distribution(full_df, dataset, meta["target_label"])
    plot_molecule_size_distribution(full_df, extract_features(full_df), dataset)

    # ── 4. Feature extraction on train split ──────────────────────
    print("\n  >> Extracting RDKit features from training set...")
    feat_train = extract_features(train_df)
    print(f"     {len(feat_train)} molecules × {len(feat_train.columns)} features")

    # ── 5. Feature–target correlation ─────────────────────────────
    target_train = train_df["target"].iloc[feat_train.index]
    feat_target_corr = feat_train.corrwith(target_train).abs().sort_values(ascending=False)
    print(f"\n  Feature–target |r| (training set):")
    for feat, corr in feat_target_corr.items():
        bar = "█" * int(corr * 20)
        print(f"    {feat:20s} {corr:.3f}  {bar}")
    plot_feature_target_corr(feat_target_corr, dataset)

    # ── 6. Inter-feature correlation ──────────────────────────────
    print(f"\n  Inter-feature pairs with |r| > {INTER_FEATURE_CORR_THRESHOLD}:")
    inter_corr = feat_train.corr().abs()
    found_any = False
    for i in range(len(feat_train.columns)):
        for j in range(i + 1, len(feat_train.columns)):
            v = inter_corr.iloc[i, j]
            if v > INTER_FEATURE_CORR_THRESHOLD:
                a, b = feat_train.columns[i], feat_train.columns[j]
                print(f"    {a:20s} <-> {b:20s}  |r| = {v:.3f}  ← redundant")
                found_any = True
    if not found_any:
        print("    None found.")
    plot_inter_feature_heatmap(feat_train, dataset)

    # ── 7. Feature selection ──────────────────────────────────────
    kept, dropped_names, selection_report = select_features(feat_train, target_train)
    print(f"\n  Feature selection result:")
    print(f"    Kept    ({len(kept)}) : {kept}")
    print(f"    Dropped ({len(dropped_names)}) : {dropped_names}")
    for d in selection_report["dropped"]:
        print(f"      - {d['feature']:20s} | {d['reason']}")

    return {
        "dataset": dataset,
        "statistics": stats,
        "n_invalid_smiles": int(n_invalid),
        "feature_selection": selection_report,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print(f"EDA & Feature Selection — output directory: {OUT_DIR}\n")

    all_results = {}
    for dataset in ["esol", "lipo"]:
        result = analyse_dataset(dataset)
        if result:
            all_results[dataset] = result

    if not all_results:
        return

    # ── Save combined report ───────────────────────────────────────
    report_path = OUT_DIR / "feature_selection_report.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nFull report saved: {report_path}")

    # ── Print final selection summary ──────────────────────────────
    print(f"\n{'='*60}")
    print("  FINAL FEATURE SELECTION SUMMARY")
    print(f"{'='*60}")
    print("  Both datasets receive the same features (computed from SMILES via RDKit).")
    print("  Features selected on training set only; applied identically to val/test.\n")

    if "esol" in all_results and "lipo" in all_results:
        esol_kept = set(all_results["esol"]["feature_selection"]["kept"])
        lipo_kept = set(all_results["lipo"]["feature_selection"]["kept"])
        final = sorted(esol_kept & lipo_kept,
                       key=lambda f: all_results["esol"]["feature_selection"]["feature_target_corr"].get(f, 0),
                       reverse=True)
        dropped_either = sorted((esol_kept | lipo_kept) - set(final))
        print(f"  Features kept in BOTH datasets ({len(final)}):")
        for f in final:
            ec = all_results["esol"]["feature_selection"]["feature_target_corr"].get(f, 0)
            lc = all_results["lipo"]["feature_selection"]["feature_target_corr"].get(f, 0)
            print(f"    {f:20s}  ESOL |r|={ec:.3f}   LIPO |r|={lc:.3f}")
        if dropped_either:
            print(f"\n  Features dropped (redundant in at least one dataset):")
            for f in dropped_either:
                print(f"    {f}")

    n_final = len(final)
    print(f"\n  These {n_final} features are included in every LLM prompt alongside the")
    print(f"  molecular string (canonical SMILES or SELFIES).")
    print(f"  The SMILES vs SELFIES comparison remains controlled: both conditions")
    print(f"  receive identical descriptor blocks.")


if __name__ == "__main__":
    main()

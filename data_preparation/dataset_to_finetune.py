"""Convert raw molecular property CSVs to SFT-ready JSONL files.

Each output JSONL file contains one JSON object per line in the format
expected by ``finetune/sft/train.py``::

    {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "-2.3400"}]}

Usage
-----
Generate ALL 12 combinations (2 datasets × 3 tokenizations × 2 split types)
for all 3 splits (train/val/test) — 36 files total:

    python data_preparation/dataset_to_finetune.py

Generate a specific combination:

    python data_preparation/dataset_to_finetune.py \\
        --dataset esol --tokenization canonical --split_type random
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path

# ---------------------------------------------------------------------------
# Repo root and sys.path setup (must come before local imports)
# ---------------------------------------------------------------------------
# Insert at the FRONT unconditionally so the repo's own `utils`/`tokenization`
# packages always win over any same-named package in the environment (e.g. a
# site-packages `utils` on the cluster, which otherwise shadows utils.descriptors).
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

RAW_DIR = REPO_ROOT / "dataset" / "raw"
SFT_DIR = REPO_ROOT / "dataset" / "sft_ready"

# ---------------------------------------------------------------------------
# Dependency checks
# ---------------------------------------------------------------------------
try:
    import pandas as pd
except ImportError as e:
    raise ImportError(
        "pandas is required. Install with: pip install pandas"
    ) from e

from tokenization import tokenize  # noqa: E402 (after sys.path setup)
from utils.descriptors import compute_descriptors, descriptors_to_text  # noqa: E402

# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------
DATASETS = {
    "esol": {
        "property_description": "aqueous solubility (logS, measured in log mol/L)",
    },
    "lipo": {
        "property_description": "lipophilicity (logD at pH 7.4)",
    },
}

FORMAT_DESCRIPTIONS = {
    "canonical": "canonical SMILES",
    "tokensmiles": "TokenSMILES (grammar-driven standardization, Gonzalez-Ortiz et al. 2026)",
    "selfies": "SELFIES (Self-Referencing Embedded Strings)",
}

SPLITS = ("train", "val", "test")
TOKENIZATION_TYPES = ("canonical", "tokensmiles", "selfies")
SPLIT_TYPES = ("random", "scaffold")

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------
PROMPT_TEMPLATE = (
    "You are an expert chemist. "
    "Predict the {property_description} of the following molecule.\n\n"
    "Format: {format_description}\n"
    "Molecule: {representation}\n"
    "{descriptors}"
    "Respond with only a single decimal number. No units, no explanation."
)


# ---------------------------------------------------------------------------
# Core processing
# ---------------------------------------------------------------------------

def _build_user_message(
    smiles: str,
    property_description: str,
    format_description: str,
    tokenization_type: str,
) -> str:
    representation = tokenize(smiles, tokenization_type)
    desc = compute_descriptors(smiles)
    descriptors_block = (descriptors_to_text(desc) + "\n") if desc else "\n"
    return PROMPT_TEMPLATE.format(
        property_description=property_description,
        format_description=format_description,
        representation=representation,
        descriptors=descriptors_block,
    )


def process_combination(
    dataset: str,
    tokenization_type: str,
    split_type: str,
) -> None:
    """Generate JSONL files for all three splits of one (dataset, tokenization, split_type)."""
    property_description = DATASETS[dataset]["property_description"]
    format_description = FORMAT_DESCRIPTIONS[tokenization_type]

    for split in SPLITS:
        csv_path = RAW_DIR / f"{dataset}_{split_type}_{split}.csv"

        if not csv_path.exists():
            print(
                f"  [SKIP] {csv_path.name} not found. "
                f"Run dataset_division.py first."
            )
            continue

        df = pd.read_csv(csv_path)

        # Validate expected columns
        if "smiles" not in df.columns or "target" not in df.columns:
            print(
                f"  [ERROR] {csv_path.name} must have 'smiles' and 'target' columns. "
                f"Skipping."
            )
            continue

        output_data: list[dict] = []
        n_errors = 0

        for _, row in df.iterrows():
            smiles = str(row["smiles"])
            value = float(row["target"])

            try:
                user_content = _build_user_message(
                    smiles=smiles,
                    property_description=property_description,
                    format_description=format_description,
                    tokenization_type=tokenization_type,
                )
            except Exception as exc:
                n_errors += 1
                if n_errors <= 3:
                    print(f"    [WARN] Tokenization failed for '{smiles}': {exc}")
                continue

            assistant_content = f"{value:.4f}"

            output_data.append(
                {
                    "messages": [
                        {"role": "user", "content": user_content},
                        {"role": "assistant", "content": assistant_content},
                    ]
                }
            )

        out_filename = f"{dataset}_{tokenization_type}_{split_type}_{split}.jsonl"
        out_path = SFT_DIR / out_filename

        with open(out_path, "w", encoding="utf-8") as f:
            for item in output_data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        status = f"{len(output_data)} records"
        if n_errors:
            status += f" ({n_errors} errors skipped)"
        print(f"  [{split:5s}] {out_filename}  ({status})")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert raw molecular property CSVs to SFT-ready JSONL files."
    )
    parser.add_argument(
        "--dataset",
        choices=list(DATASETS.keys()),
        help="Dataset to process (default: all datasets).",
    )
    parser.add_argument(
        "--tokenization",
        choices=TOKENIZATION_TYPES,
        help="Tokenization strategy (default: all strategies).",
    )
    parser.add_argument(
        "--split_type",
        choices=SPLIT_TYPES,
        help="Split type (default: all split types).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    datasets = [args.dataset] if args.dataset else list(DATASETS.keys())
    tokenizations = [args.tokenization] if args.tokenization else list(TOKENIZATION_TYPES)
    split_types = [args.split_type] if args.split_type else list(SPLIT_TYPES)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    SFT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {SFT_DIR}\n")

    total_combinations = len(datasets) * len(tokenizations) * len(split_types)
    done = 0

    for dataset, tokenization, split_type in product(datasets, tokenizations, split_types):
        done += 1
        print(
            f"[{done}/{total_combinations}] "
            f"dataset={dataset}  tokenization={tokenization}  split_type={split_type}"
        )
        process_combination(
            dataset=dataset,
            tokenization_type=tokenization,
            split_type=split_type,
        )

    print(f"\nDone. Generated files are in {SFT_DIR}")


if __name__ == "__main__":
    main()

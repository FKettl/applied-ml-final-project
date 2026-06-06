#!/usr/bin/env bash
# prepare_data.sh — Download ESOL + LIPO and generate SFT training files.
# Run once before fine-tuning. Safe to re-run (skips already-downloaded files).
#
# Usage:
#   bash prepare_data.sh

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

echo "============================================================"
echo "  Data Preparation"
echo "============================================================"
echo ""

echo "[1/2] Downloading datasets and creating train/val/test splits..."
python data_preparation/dataset_division.py

echo ""
echo "[2/2] Generating SFT JSONL files (canonical + selfies, random + scaffold splits)..."
python data_preparation/dataset_to_finetune.py --split_type random   --tokenization canonical
python data_preparation/dataset_to_finetune.py --split_type random   --tokenization selfies
python data_preparation/dataset_to_finetune.py --split_type scaffold --tokenization canonical
python data_preparation/dataset_to_finetune.py --split_type scaffold --tokenization selfies

echo ""
echo "============================================================"
echo "  Done."
echo "  dataset/raw/       -> CSV splits (train/val/test)"
echo "  dataset/sft_ready/ -> JSONL files for fine-tuning"
echo "============================================================"

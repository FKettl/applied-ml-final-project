#!/usr/bin/env bash
# run_article1_baselines.sh — ARTICLE EXPERIMENT 1: Baselines.
#
# Runs the three baseline approaches and collects all metrics into one CSV:
#   (a) Classical ML      — Random Forest on RDKit features
#   (b) Zero-shot SMILES  — Qwen 2.5 7B, no fine-tuning, canonical SMILES   (ESOL + LIPO)
#   (c) Zero-shot SELFIES — Qwen 2.5 7B, no fine-tuning, SELFIES            (ESOL + LIPO)
#
# No training required. Classical runs on CPU; zero-shot needs 1 GPU.
# Run prepare_data.sh first.
#
# Usage:
#   bash run_article1_baselines.sh
#   bash run_article1_baselines.sh --gpus 0

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

GPUS=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus|-g) GPUS="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done
if [[ -n "$GPUS" ]]; then export CUDA_VISIBLE_DEVICES="$GPUS"; fi

ZEROSHOT_EXPS=(
    # random split
    exp_1_esol_canonical_base
    exp_2_lipo_canonical_base
    exp_3_esol_selfies_base
    exp_4_lipo_selfies_base
    # scaffold split (generalization test — B3)
    exp_9_esol_canonical_base_scaffold
    exp_10_lipo_canonical_base_scaffold
    exp_11_esol_selfies_base_scaffold
    exp_12_lipo_selfies_base_scaffold
)

echo "############################################################"
echo "#  ARTICLE EXPERIMENT 1 — BASELINES"
echo "#  classical ML  +  zero-shot SMILES  +  zero-shot SELFIES"
echo "#  CUDA_VISIBLE: ${CUDA_VISIBLE_DEVICES:-all}"
echo "############################################################"

echo ""
echo "==> [1/3] Classical ML baseline (Random Forest, both splits)..."
python scripts/classical_baseline.py

echo ""
echo "==> [2/3] Zero-shot LLM evaluations (no fine-tuning)..."
for exp in "${ZEROSHOT_EXPS[@]}"; do
    echo ""
    echo "--- $exp ---"
    python experiments/run_experiment.py "experiments/$exp/"
done

echo ""
echo "==> [3/3] Collecting all metrics into results/all_results.csv..."
python scripts/collect_results.py

echo ""
echo "############################################################"
echo "#  Article Experiment 1 complete."
echo "#  Combined metrics: results/all_results.csv"
echo "############################################################"

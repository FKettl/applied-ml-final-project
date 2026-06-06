#!/usr/bin/env bash
# run_article2_finetuning.sh — ARTICLE EXPERIMENT 2: Fine-tuning.
#
# Fine-tunes Qwen 2.5 7B (SFT + LoRA) on each (dataset × representation), then
# evaluates each model on its test set and appends all metrics to the shared CSV:
#   SFT SMILES  — canonical SMILES  (ESOL + LIPO)
#   SFT SELFIES — SELFIES           (ESOL + LIPO)
#
# For each experiment the script:
#   1. trains       (run_finetune.py)
#   2. registers    the checkpoint path into the experiment's training.yaml
#   3. evaluates    (run_experiment.py)
# then collects everything (including the baselines, if already run) into
# results/all_results.csv.
#
# Run prepare_data.sh first. Needs GPUs for training.
#
# Usage:
#   bash run_article2_finetuning.sh               # all visible GPUs
#   bash run_article2_finetuning.sh --gpus 0,1,2,3
#   bash run_article2_finetuning.sh --gpus 1,3   # 2 GPUs, num_processes auto = 2

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

GPUS=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus|-g) GPUS="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [[ -n "$GPUS" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPUS"
    IFS=',' read -ra _G <<< "$GPUS"
    NUM_PROCESSES="${#_G[@]}"
else
    NUM_PROCESSES=$(nvidia-smi --list-gpus 2>/dev/null | wc -l || echo 4)
fi

SFT_EXPS=(
    # random split
    exp_5_esol_canonical_sft
    exp_6_lipo_canonical_sft
    exp_7_esol_selfies_sft
    exp_8_lipo_selfies_sft
    # scaffold split (generalization test — B3)
    exp_13_esol_canonical_sft_scaffold
    exp_14_lipo_canonical_sft_scaffold
    exp_15_esol_selfies_sft_scaffold
    exp_16_lipo_selfies_sft_scaffold
)

echo "############################################################"
echo "#  ARTICLE EXPERIMENT 2 — FINE-TUNING (SFT + LoRA)"
echo "#  SFT SMILES  +  SFT SELFIES   (ESOL + LIPO)"
echo "#  num_processes: $NUM_PROCESSES   CUDA_VISIBLE: ${CUDA_VISIBLE_DEVICES:-all}"
echo "############################################################"

for exp in "${SFT_EXPS[@]}"; do
    exp_dir="experiments/$exp"
    ckpt_path="$(pwd)/results/$exp"

    echo ""
    echo "============================================================"
    echo "  $exp"
    echo "============================================================"

    echo "[1/3] Fine-tuning..."
    python run_finetune.py --type sft --exp "$exp" --num-processes "$NUM_PROCESSES"

    echo "[2/3] Registering checkpoint: $ckpt_path"
    python -c "
import yaml, pathlib
p = pathlib.Path('$exp_dir/training.yaml')
cfg = yaml.safe_load(p.read_text()) or {}
cfg['checkpoint_path'] = '$ckpt_path'
p.write_text(yaml.dump(cfg, default_flow_style=False, allow_unicode=True))
print('  checkpoint_path written.')
"

    echo "[3/3] Evaluating on test set..."
    python experiments/run_experiment.py "$exp_dir/"
done

echo ""
echo "==> Collecting all metrics into results/all_results.csv..."
python scripts/collect_results.py

echo ""
echo "############################################################"
echo "#  Article Experiment 2 complete."
echo "#  Combined metrics: results/all_results.csv"
echo "############################################################"

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

For the full research design, see `research_design.md`.

## Project Context

Molecular property prediction via LLM fine-tuning. Part of an Applied ML masters final project.
Goal: fine-tune Qwen 2.5 7B Instruct (SFT + LoRA) to predict ESOL (aqueous solubility, logS) and
LIPO (lipophilicity, logD) from molecular string representations.

Scientific contribution: the SFT paradigm applied to a general instruction-tuned LLM (Qwen 2.5 7B),
as opposed to chemistry-specific encoders (ChemBERTa, MolBERT) with regression heads. The model
generates property values as text via next-token prediction — no regression head.
Two comparisons: (1) SFT vs classical ML baseline (Random Forest on RDKit features),
(2) canonical SMILES vs SELFIES as the molecular representation.

Methodology invariants (keep these consistent across every experiment):
- **Shared descriptors**: the 6 curated RDKit descriptors in `utils/descriptors.py`
  (rings, aromatic_rings, fraction_csp3, rot_bonds, hbd, tpsa) are fed to BOTH the LLM
  prompts AND the classical baseline. Every condition sees the same hand-engineered
  features; conditions differ only in representation (FP vs SMILES/SELFIES) and model.
- **One molecule set**: `dataset_division.py` drops any molecule that cannot be encoded
  as SELFIES, so the SMILES, SELFIES, and classical conditions run on identical molecules
  (no silent SMILES fallback contaminating the representation comparison).
- **Two split protocols**: random (80/10/10) and Bemis-Murcko scaffold (~70/15/15). Scaffold
  is the harder generalization test and is reported alongside random.
- **Completion-only SFT loss**: training is in prompt-completion format with
  `completion_only_loss=true` (no packing), so loss is computed only on the answer number.
- **Parse-failure handling**: at eval, an unparseable model output is imputed with the train
  target mean so all conditions are scored on the full test set; `n_failed` is always reported.

No code runs here — all training/evaluation runs on a lab cluster (GPUs).
The cluster mirrors this repo. Model checkpoints and results are stored there.

## Commands

```bash
# ── One-time setup ────────────────────────────────────────────────────────────
bash prepare_data.sh          # download ESOL + LIPO, generate train/val/test + JSONL files
python scripts/eda_and_feature_selection.py   # EDA + feature selection report → scripts/eda_outputs/

# ── Article experiments (each runs everything + writes results/all_results.csv) ─
bash run_article1_baselines.sh   # classical ML + zero-shot SMILES + zero-shot SELFIES (no training)
bash run_article2_finetuning.sh  # SFT SMILES + SFT SELFIES (trains 4 models, then evaluates)

# Both accept --gpus to restrict visible GPUs (num_processes auto = GPU count):
bash run_article1_baselines.sh --gpus 0
bash run_article2_finetuning.sh --gpus 0,1,2,3

# ── Manual / single-experiment equivalents ───────────────────────────────────
python data_preparation/dataset_division.py
python data_preparation/dataset_to_finetune.py --split_type random --tokenization canonical
python scripts/classical_baseline.py --split_type random
python run_finetune.py --type sft --exp exp_5 --num-processes 4
python experiments/run_experiment.py experiments/exp_1_esol_canonical_base/
python scripts/collect_results.py            # re-aggregate all metrics into one CSV
```

Install: `pip install -r requirements.txt` (add `selfies` and `rdkit` if not present)

## Project Structure

```
appliedml/
├── prepare_data.sh             # One-time setup: download datasets + generate JSONL
├── run_article1_baselines.sh   # Article Exp 1: classical + zero-shot SMILES + zero-shot SELFIES
├── run_article2_finetuning.sh  # Article Exp 2: SFT SMILES + SFT SELFIES (train + eval)
├── run_finetune.py             # Fine-tuning entry point (called by article 2 script)
│
├── utils/
│   ├── config.py               # merge_configs(base, override) — shared across the project
│   └── descriptors.py          # 6 selected RDKit descriptors for prompt enrichment (single source)
│
├── tokenization/               # Molecular string representations
│   ├── __init__.py             # exports tokenize(smiles, tokenization_type)
│   ├── canonical.py            # RDKit canonical SMILES
│   ├── tokensmiles.py          # TokenSMILES (reference only, not used in experiments)
│   └── selfies_tokenizer.py    # SELFIES representation
│
├── data_preparation/
│   ├── dataset_division.py     # Download (multi-URL fallback) + splits → dataset/raw/
│   └── dataset_to_finetune.py  # Raw splits → SFT JSONL (string + descriptors) → dataset/sft_ready/
│
├── scripts/
│   ├── eda_and_feature_selection.py  # EDA + correlation-based feature selection → eda_outputs/
│   ├── classical_baseline.py         # Random Forest on RDKit features (Article Exp 1)
│   └── collect_results.py            # Aggregate all metrics → results/all_results.csv
│
├── dataset/                    # All data files (generated by prepare_data.sh)
│   ├── raw/                    # CSV splits: {dataset}_{split_type}_{split}.csv
│   └── sft_ready/              # JSONL: {dataset}_{representation}_{split_type}_{split}.jsonl
│
├── finetune/
│   ├── utils.py                # Training shared code: load_experiment_config, etc.
│   ├── base_config.yaml        # Common training defaults: models, LoRA, hardware, data paths
│   └── sft/
│       ├── train.py            # SFT trainer (trl.SFTTrainer + LoRA + FSDP)
│       ├── config.yaml         # SFT method defaults: lr, packing, eval_strategy
│       └── fsdp.yaml           # Accelerate FSDP config for SFT
│
├── results/
│   └── all_results.csv         # Combined metrics across all experiments (collect_results.py)
│
└── experiments/
    ├── base_configs/           # Complete defaults: tokenization / training / evaluation .yaml
    ├── exp_1_esol_canonical_base/   # ── Article Exp 1: zero-shot baselines ──
    │   ├── tokenization.yaml   #   tokenization overrides
    │   ├── training.yaml       #   model + method (+ data paths / checkpoint for SFT)
    │   ├── evaluation.yaml     #   test data path
    │   └── experiment.md       #   hypothesis + notes
    ├── exp_2_lipo_canonical_base/
    ├── exp_3_esol_selfies_base/
    ├── exp_4_lipo_selfies_base/
    ├── exp_5_esol_canonical_sft/    # ── Article Exp 2: SFT models ──
    ├── exp_6_lipo_canonical_sft/
    ├── exp_7_esol_selfies_sft/
    ├── exp_8_lipo_selfies_sft/
    └── run_experiment.py       # Runner: configs → inference → metrics → tracking.xlsx
```

## Experiments

Ordered simpler → complex, grouped into two **article experiments**. The classical
ML baseline (exp 00) is part of Article Experiment 1.

**Article Experiment 1 — Baselines** (`run_article1_baselines.sh`, no training):

| Exp | Folder | Dataset | Representation | Method |
|-----|--------|---------|---------------|--------|
| 00 | (scripts/classical_baseline.py) | ESOL + LIPO | RDKit features | Random Forest |
| 1 | exp_1_esol_canonical_base | ESOL | Canonical SMILES | Zero-shot |
| 2 | exp_2_lipo_canonical_base | LIPO | Canonical SMILES | Zero-shot |
| 3 | exp_3_esol_selfies_base | ESOL | SELFIES | Zero-shot |
| 4 | exp_4_lipo_selfies_base | LIPO | SELFIES | Zero-shot |

**Article Experiment 2 — Fine-tuning** (`run_article2_finetuning.sh`, ~5h/model on 4 GPUs):

| Exp | Folder | Dataset | Representation | Method |
|-----|--------|---------|---------------|--------|
| 5 | exp_5_esol_canonical_sft | ESOL | Canonical SMILES | SFT + LoRA |
| 6 | exp_6_lipo_canonical_sft | LIPO | Canonical SMILES | SFT + LoRA |
| 7 | exp_7_esol_selfies_sft | ESOL | SELFIES | SFT + LoRA |
| 8 | exp_8_lipo_selfies_sft | LIPO | SELFIES | SFT + LoRA |

**Scaffold-split mirror (exp 9–16)** — same 8 conditions on the Bemis-Murcko scaffold
split (the harder generalization test). The zero-shot ones (9–12) run inside
`run_article1_baselines.sh`; the SFT ones (13–16) run inside `run_article2_finetuning.sh`.
`classical_baseline.py` already covers both splits.

| Exp | Folder | Dataset | Representation | Method |
|-----|--------|---------|---------------|--------|
| 9  | exp_9_esol_canonical_base_scaffold  | ESOL | Canonical SMILES | Zero-shot |
| 10 | exp_10_lipo_canonical_base_scaffold | LIPO | Canonical SMILES | Zero-shot |
| 11 | exp_11_esol_selfies_base_scaffold   | ESOL | SELFIES | Zero-shot |
| 12 | exp_12_lipo_selfies_base_scaffold   | LIPO | SELFIES | Zero-shot |
| 13 | exp_13_esol_canonical_sft_scaffold  | ESOL | Canonical SMILES | SFT + LoRA |
| 14 | exp_14_lipo_canonical_sft_scaffold  | LIPO | Canonical SMILES | SFT + LoRA |
| 15 | exp_15_esol_selfies_sft_scaffold    | ESOL | SELFIES | SFT + LoRA |
| 16 | exp_16_lipo_selfies_sft_scaffold    | LIPO | SELFIES | SFT + LoRA |

All results are aggregated into `results/all_results.csv` by `scripts/collect_results.py`
(called automatically at the end of each article script). The CSV carries a `split_type`
column so random and scaffold rows are kept distinct.

Key comparisons (random split; repeat on scaffold with exp 9–16):
- **Representation (zero-shot)**: 1 vs 3 (ESOL), 2 vs 4 (LIPO)
- **Representation (SFT)**: 5 vs 7 (ESOL), 6 vs 8 (LIPO)
- **Fine-tuning gain**: 1 vs 5 (ESOL SMILES), 2 vs 6 (LIPO SMILES), 3 vs 7, 4 vs 8
- **LLM vs classical**: any LLM exp vs the classical baseline
- **Random vs scaffold generalization gap**: 1 vs 9, 5 vs 13, … (same condition, both splits)

## Config System

Three-layer merge via `utils/config.py merge_configs()`:
- `experiments/base_configs/{name}.yaml` → complete defaults
- `experiments/exp_NNN/{name}.yaml` → only what differs

For fine-tuning: `finetune/base_config.yaml` + `finetune/sft/config.yaml` + `exp/training.yaml`
For evaluation: `base_configs/tokenization.yaml` + `base_configs/training.yaml` + `base_configs/evaluation.yaml`, each merged with experiment override.

The `training.yaml` in each experiment is consumed by BOTH `run_finetune.py` (reads `data.*` and `model_id`) AND `run_experiment.py` (reads `model_id`, `method`, `checkpoint_path`).

## Data Pipeline

```
dataset_division.py → dataset/raw/{dataset}_{split_type}_{split}.csv
dataset_to_finetune.py → dataset/sft_ready/{dataset}_{representation}_{split_type}_{split}.jsonl
run_finetune.py → finetune/sft/train.py → results/{exp_name}/ (on cluster)
run_experiment.py → experiments/{exp_name}/results/ (on cluster)
```

## Environment Variables (lab cluster)

```bash
HF_HOME=/home/jovyan/privado/caches/huggingface
HUGGINGFACE_HUB_CACHE=/home/jovyan/privado/caches/huggingface
TRANSFORMERS_CACHE=/home/jovyan/privado/caches/huggingface
TMPDIR=/home/jovyan/privado/tmp_build
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

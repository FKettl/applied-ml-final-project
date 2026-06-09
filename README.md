# Molecular Property Prediction via LLM Fine-tuning

Fine-tuning Qwen 2.5 7B Instruct (SFT + LoRA) to predict aqueous solubility (ESOL, logS) and
lipophilicity (LIPO, logD) from molecular string representations. Compared against a Random Forest
baseline on RDKit features, and canonical SMILES vs SELFIES as the molecular representation.

See `research_design.md` for the full methodology and `RESULTS.md` for results and analysis.

---

## Setup

```bash
pip install -r requirements.txt
pip install selfies rdkit
# GPU training only (lab cluster):
pip install torch transformers trl peft accelerate bitsandbytes flash-attn
```

## Data preparation

```bash
bash prepare_data.sh
```

Downloads ESOL and LIPO, generates random (80/10/10) and scaffold (~70/15/15) splits, and
produces all SFT JSONL files. Safe to re-run.

## Experiments

Two article experiments, each with a convenience script:

```bash
# Article 1 — baselines (Random Forest + zero-shot LLM, no training, ~1h on 1 GPU)
bash run_article1_baselines.sh --gpus 0

# Article 2 — SFT + LoRA (trains 8 models, ~40 GPU-hours on 4×48GB GPUs)
bash run_article2_finetuning.sh --gpus 0,1,2,3
```

Both scripts write to `results/all_results.csv` when done. See `run.txt` for the full step-by-step
guide including single-experiment commands and debugging variants.

## Structure

```
data_preparation/   dataset download, splitting, JSONL generation
dataset/            raw CSV splits + SFT-ready JSONL files
experiments/        per-experiment configs (yaml) + run_experiment.py runner
finetune/           SFT trainer (trl.SFTTrainer + LoRA + FSDP)
scripts/            classical baseline, EDA, results aggregation
tokenization/       canonical SMILES and SELFIES converters
utils/              config merging, shared RDKit descriptors
```

## Results summary

Full tables and analysis in `RESULTS.md`. Short version:

- **SFT works across all 8 conditions** — large, consistent gains over zero-shot.
- **Representation is dataset-dependent** — SELFIES wins on ESOL (especially scaffold split);
  canonical SMILES wins on LIPO.
- **vs Random Forest** — SFT LLM matches/edges RF on ESOL; RF retains a clear edge on LIPO.

# Research Design: SFT of General-Purpose LLMs for Molecular Property Prediction

## 1. Research Questions

1. **Fine-tuning gain**: Does SFT meaningfully improve a general LLM over zero-shot on molecular property prediction?
2. **Representation**: Does SELFIES yield better predictions than canonical SMILES after fine-tuning?
3. **LLM vs classical ML**: Can a fine-tuned general LLM match or exceed a Random Forest on standard molecular benchmarks?

---

## 2. Novelty and Motivation

Most molecular property prediction with "LLMs" in the literature uses chemistry-specific
encoder models (ChemBERTa, MolBERT, ChemGPT) with a regression head bolted on. These are not
fine-tuned as generative models — they are classifiers/regressors that happen to use a
transformer backbone pre-trained on SMILES.

This work does something different: **SFT of a general-purpose instruction-tuned LLM (Qwen 2.5 7B)
to generate molecular property values as text**. The model is not given a regression head. It
learns to produce numbers in the same way it produces any other text, via next-token prediction
on (molecule, property) training pairs formatted as chat messages.

This paradigm is underexplored and has practical implications:
- General LLMs are cheaper to maintain than domain-specific models
- SFT allows multi-property and multi-task training without architectural changes
- The generation format naturally extends to uncertainty estimation through sampling

The representation comparison (SELFIES vs canonical SMILES) tests whether input format
affects the LLM's ability to learn chemistry from fine-tuning data.

---

## 3. Experimental Design

### 3.1 Full experiment table

| Exp | Script       | Dataset | Representation | Method     | GPU cost       |
|-----|--------------|---------|---------------|------------|----------------|
| 0   | run_exp_0.sh | Both    | RDKit + RF    | Classical  | none (CPU)     |
| 1   | run_exp_1.sh | ESOL    | Canonical     | SFT        | ~5h, 4 GPUs   |
| 2   | run_exp_2.sh | ESOL    | SELFIES       | SFT        | ~5h, 4 GPUs   |
| 3   | run_exp_3.sh | LIPO    | Canonical     | SFT        | ~5h, 4 GPUs   |
| 4   | run_exp_4.sh | LIPO    | SELFIES       | SFT        | ~5h, 4 GPUs   |
| 5   | run_exp_5.sh | ESOL    | Canonical     | Zero-Shot  | ~10 min, 1 GPU |
| 6   | run_exp_6.sh | LIPO    | Canonical     | Zero-Shot  | ~30 min, 1 GPU |

**Training runs needed on cluster: 4** (exp 1–4).
Exp 5 and 6 are inference-only — run after exp 1 and 3 complete to measure fine-tuning gain.

### 3.2 Key pairwise comparisons

Each comparison changes exactly one variable:

| Comparison | What it isolates                                    |
|------------|-----------------------------------------------------|
| 1 vs 5     | Fine-tuning gain — ESOL, canonical                  |
| 3 vs 6     | Fine-tuning gain — LIPO, canonical                  |
| 1 vs 2     | Representation — canonical vs SELFIES, ESOL, SFT    |
| 3 vs 4     | Representation — canonical vs SELFIES, LIPO, SFT    |
| 1 vs 0     | LLM SFT vs classical ML — ESOL                     |
| 3 vs 0     | LLM SFT vs classical ML — LIPO                     |

### 3.3 Evaluation metrics

- **RMSE** (primary) — penalizes large errors, standard for regression benchmarks
- **MAE** — interpretable in property units
- **R²** — proportion of variance explained

Two split protocols are run for every condition:
- **Random** (80/10/10) — standard in-distribution estimate.
- **Bemis-Murcko scaffold** (~70/15/15) — out-of-distribution generalization test; train and
  test share no molecular scaffolds. This is the MoleculeNet-recommended protocol and the
  harder, more honest number.

**Parse-failure handling**: the LLM emits text, so a small fraction of outputs may not contain a
parseable number (especially zero-shot). Dropping those rows would score each condition on a
different subset, biasing comparisons toward models that fail more. Instead, an unparseable output
is imputed with the **training-set target mean** (the no-information prediction), so all conditions
are scored on the identical full test set; the failure count `n_failed` is always reported.

Only molecules that encode to **SELFIES** are kept (filtered before splitting), so SMILES, SELFIES,
and the classical baseline all run on the **identical molecule set**.

---

## 4. Molecular Representations

### 4.1 Canonical SMILES
Standard RDKit canonical form. One unique string per molecule. The baseline — widely used
in molecular ML, so results are directly comparable to prior work.

Example: `CC(=O)Oc1ccccc1C(=O)O`

### 4.2 SELFIES
Self-Referencing Embedded Strings (Krenn et al., 2020). A different molecular language with
two key properties:

1. **100% chemical validity by construction**: every SELFIES string decodes to a valid molecule.
   With SMILES, most random strings are invalid.

2. **Different grammar**: uses semantic bracket tokens (`[Branch1]`, `[Ring1]`, `[=C]`)
   rather than SMILES parentheses and bond symbols. The vocabulary is more structured and
   explicit about chemical semantics.

Example: `[C][C][=Branch1][C][=O][O][C][=C1][C][=C][C][=C1][C][Branch1][C][=O][O]`

Hypothesis: SELFIES' explicit structural grammar may help the LLM better learn the
relationship between molecular structure and property from limited fine-tuning data.

### 4.3 Why TokenSMILES was considered and dropped
SC-017 (Gonzalez-Ortiz et al., *Chem. Sci.* 2026) introduces TokenSMILES — a grammar-constrained
SMILES framework designed for systematic isomer enumeration. When applied to an existing
canonical SMILES (which already has a unique form), TokenSMILES reduces to space-tokenized
Kekulé SMILES (`CC(=O)O → C C (=O) O`). The difference from canonical is too small to
constitute a meaningful experimental condition for fine-tuning.

---

## 5. Datasets

### ESOL (Delaney, 2004)
- 1,128 molecules, experimental aqueous solubility (logS, log mol/L)
- Source: MoleculeNet
- Experimentally measured — not RDKit-computable, no feature–target circularity
- Small dataset: tests whether SFT works in low-data regimes

### LIPO (Lipophilicity, ChEMBL)
- 4,200 molecules, experimental lipophilicity (logD at pH 7.4)
- Source: MoleculeNet
- Larger dataset: tests whether fine-tuning improvements scale with data

Both are standard MoleculeNet benchmarks with published baselines for direct comparison.

---

## 6. Training Setup

| Component         | Configuration                              |
|-------------------|--------------------------------------------|
| Model             | Qwen 2.5 7B Instruct                       |
| Fine-tuning       | SFT + LoRA (r=16, α=32)                   |
| Framework         | HuggingFace TRL + accelerate (FSDP)        |
| Hardware          | Lab cluster: 4× 48 GB GPUs                 |
| Epochs            | 5 (best-val-loss checkpoint kept)          |
| Learning rate     | 2×10⁻⁴ (cosine schedule)                  |
| Global batch size | 32                                         |
| Max seq length    | 512 tokens                                 |
| Loss              | completion-only (loss on the answer only)  |

The loss is computed **only on the assistant's number**, not the prompt: training uses TRL
prompt-completion format with `completion_only_loss` and no packing. This matters because the
answer is ~7 characters while the prompt is long; computing loss over the whole sequence would
spend almost all the gradient on reproducing the prompt.

**Prompt format** (the same 6 curated RDKit descriptors are appended for every condition,
including the classical baseline — see `utils/descriptors.py`):
```
You are an expert chemist. Predict the {property_description} of the following molecule.

Format: {format_description}
Molecule: {representation}
Rings: {n}
Aromatic rings: {n}
Fraction sp3 carbons: {x}
Rotatable bonds: {n}
H-bond donors: {n}
Polar surface area: {x}
Respond with only a single decimal number. No units, no explanation.
```
**Assistant response:** `"-2.3400"` (4 decimal places)

The descriptors are a deliberate, controlled input: identical across SMILES/SELFIES and shared with
the classical model. The SMILES-vs-SELFIES comparison therefore isolates the string representation,
and the LLM-vs-classical comparison isolates the model + representation (both see the same
descriptors).

---

## 7. How to Run

```bash
# ── One-time setup ─────────────────────────────────────────────────────────
bash prepare_data.sh        # download ESOL + LIPO, generate train/val/test CSVs + JSONL files

# ── Classical baseline (no GPU) ────────────────────────────────────────────
bash run_exp_0.sh

# ── SFT experiments (4 GPUs each, ~5h each) ───────────────────────────────
bash run_exp_1.sh           # or: bash run_exp_1.sh --gpus 0,1,2,3
bash run_exp_2.sh
bash run_exp_3.sh
bash run_exp_4.sh

# ── Zero-shot baselines (1 GPU, ~10–30 min each) ──────────────────────────
bash run_exp_5.sh --gpus 0  # ESOL zero-shot — run any time, no prior training needed
bash run_exp_6.sh --gpus 0  # LIPO zero-shot
```

Each `run_exp_N.sh` (1–4):
1. Calls `run_finetune.py` to train (GPUs auto-detected or set via `--gpus`)
2. Auto-writes `checkpoint_path` into the experiment's `training.yaml`
3. Calls `run_experiment.py` to evaluate on test set
4. Saves `predictions.csv`, `metrics.json`, and updates `tracking.xlsx`

`run_exp_5.sh` and `run_exp_6.sh` skip training entirely — just inference with the base model.

---

## 8. Expected Results and Interpretation

| Comparison | Possible finding | Interpretation |
|---|---|---|
| exp 1 vs 5 (ESOL SFT vs zero-shot) | SFT >> zero-shot | Fine-tuning teaches chemistry the base model did not know |
| exp 1 vs 5 | SFT ≈ zero-shot | Qwen already knows enough chemistry; pretraining data is sufficient |
| exp 3 vs 6 (LIPO SFT vs zero-shot) | Larger gap than ESOL | More data → more fine-tuning gain |
| exp 1 vs 2 (canonical vs SELFIES, ESOL) | SELFIES better | Explicit grammar tokens help the LLM learn structure–property mapping |
| exp 1 vs 2 | SELFIES ≈ canonical | LLMs are robust to molecular representation format |
| exp 1 vs 0 (SFT vs RF, ESOL) | SFT competitive | Fine-tuned general LLMs can approach classical ML on molecular tasks |
| exp 1 vs 0 | RF >> SFT | Domain-specific features still dominate; LLMs need more data or task-specific pretraining |

The most paper-worthy outcome: **SFT >> zero-shot AND SELFIES ≠ canonical**, showing
both that fine-tuning provides meaningful gains and that representation choice matters.
A null result on representation (SELFIES ≈ canonical) is also publishable: it suggests
LLMs are robust to molecular input format, which has practical implications for deployment.

# Methodology — SFT of a General-Purpose LLM for Molecular Property Prediction

> Companion document for writing the article. It describes **exactly what was done at every
> step of the pipeline** — datasets, cleaning, EDA, feature selection, representations, prompt
> construction, models, and the planned experiment matrix. **No results are reported here.**
> Every number below is a dataset characteristic or a design choice, not a model outcome.

The pipeline runs in this order:

```
dataset_division.py ─► dataset_to_finetune.py ─► classical_baseline.py / run_finetune.py / run_experiment.py
   (download, clean,        (build SFT prompts)        (train + evaluate the models)
    split)
eda_and_feature_selection.py runs after splitting and drives the feature-selection decision.
```

---

## 1. Study overview and research questions

The study fine-tunes a **general-purpose instruction-tuned LLM (Qwen 2.5 7B Instruct)** to predict
molecular properties by **generating the numeric value as text** (next-token prediction), with
**no regression head**. This is contrasted with a classical Random Forest baseline and across two
molecular string representations.

Three research questions:

1. **Fine-tuning gain** — does SFT meaningfully improve the LLM over zero-shot prompting?
2. **Representation** — does SELFIES differ from canonical SMILES after fine-tuning?
3. **LLM vs classical ML** — can the fine-tuned LLM match a Random Forest on standard benchmarks?

Each question is isolated by a controlled pairwise comparison (Section 11).

---

## 2. Datasets

Two standard **MoleculeNet** regression benchmarks were chosen, both with **experimentally
measured** targets:

| Dataset | Property (target) | Unit | Source | Molecules (raw) |
|---|---|---|---|---|
| **ESOL** | Aqueous solubility (logS) | log mol/L | Delaney (2004), MoleculeNet | ~1,128 |
| **LIPO** | Lipophilicity (logD at pH 7.4) | log ratio | ChEMBL, MoleculeNet | 4,200 |

**Why these two (and not the course's earlier ZINC250k targets):** logP/QED/SAS in ZINC250k are
*RDKit-computed* quantities, so predicting them from RDKit features is circular (the model would be
re-deriving a deterministic formula). ESOL and LIPO are **measured in the laboratory**, so there is
no feature–target circularity — the correct setting for a genuine modeling study. ESOL is small
(tests SFT in a low-data regime); LIPO is ~4× larger (tests whether gains scale with data).

Datasets are downloaded automatically with multi-URL fallback (DeepChem GitHub / S3 mirrors). The
column names are standardized on load to `smiles` and `target` (ESOL source column
`measured log solubility in mols per litre`; LIPO source column `exp`).

### Target distributions (after cleaning, full set)

| Dataset | n (clean) | mean | std | min | max |
|---|---|---|---|---|---|
| ESOL | 1,117 | −3.050 | 2.095 | −11.60 | 1.58 |
| LIPO | 4,200 | 2.186 | 1.203 | −1.50 | 4.50 |

These are reported by the EDA script (`feature_selection_report.json`). ESOL has a wide,
left-skewed range; LIPO is tighter and roughly centered near +2.2 (relevant context for
interpreting model behavior later).

---

## 3. Data preparation and cleaning (`data_preparation/dataset_division.py`)

Each dataset is cleaned with the following ordered steps (all deterministic):

1. **Drop missing values** — rows with NaN `smiles` or NaN `target` are removed.
2. **Canonicalize SMILES with RDKit** — each SMILES is parsed (`Chem.MolFromSmiles`) and
   re-emitted in canonical form (`Chem.MolToSmiles(..., canonical=True)`). Molecules RDKit cannot
   parse are dropped.
3. **Deduplicate** — duplicate canonical SMILES are removed (first occurrence kept), so identical
   molecules cannot appear in more than one split.
4. **SELFIES filter** — molecules that cannot be encoded as SELFIES are dropped *before splitting*.
   This is a deliberate invariant: it guarantees the canonical-SMILES, SELFIES, and classical
   conditions all run on the **identical molecule set**, so no silent SMILES fallback can
   contaminate the representation comparison. (For ESOL this brings the set from ~1,128 to 1,117.)
5. **Standardize** — keep only the `smiles` and `target` columns and reset the index.

After cleaning, the number of RDKit-invalid SMILES is **0** by construction (verified in EDA).

---

## 4. Data splitting

Two split protocols are produced for **every** dataset, with a fixed random seed (`RANDOM_STATE = 42`):

### 4.1 Random split — 80 / 10 / 10
Standard in-distribution estimate. Implemented with two successive `train_test_split` calls
(80% train; the remaining 20% split evenly into val/test).

| Dataset | train | val | test |
|---|---|---|---|
| ESOL | 893 | 112 | 112 |
| LIPO | 3,360 | 420 | 420 |

### 4.2 Bemis–Murcko scaffold split — ~70 / 15 / 15
The harder, out-of-distribution generalization test (MoleculeNet-recommended): **train and test
share no molecular scaffolds**. Implemented greedily:

1. Compute the Bemis–Murcko scaffold of each molecule (`MurckoScaffold.MurckoScaffoldSmilesFromSmiles`).
2. Group molecules by scaffold and sort groups by size (descending).
3. Assign whole groups in order: fill train until ~70% of molecules, then val until ~85%, then test.

Because whole scaffold groups are kept together, exact split sizes deviate slightly from the
nominal percentages. Observed test-set sizes: **ESOL = 168, LIPO = 630** (train+val accordingly
make up the remainder, ~781/168 and ~2,940/630 for train/val).

**Leakage prevention:** deduplication happens before splitting; for the scaffold split, sharing a
scaffold forces molecules into the same split, so no scaffold straddles train and test.

---

## 5. Exploratory Data Analysis (`scripts/eda_and_feature_selection.py`)

EDA is run on the cleaned splits and produces both printed statistics and saved figures
(`scripts/eda_outputs/`). It covers:

1. **Dataset statistics** — split sizes, target mean/std/min/max (Section 2 table).
2. **Data-quality checks** — count of RDKit-invalid SMILES after cleaning (0); count of
   SELFIES-unencodable molecules in the *raw* download (reported as the number dropped for the
   SELFIES invariant).
3. **Target distribution** — histogram + boxplot per dataset
   (`{dataset}_target_distribution.png`).
4. **Molecule size distribution** — histogram of heavy-atom counts
   (`{dataset}_molecule_size.png`).
5. **Feature extraction** — 10 candidate RDKit descriptors computed on the **training split only**.
6. **Feature–target correlation** — |Pearson r| of each descriptor with the target
   (`{dataset}_feature_target_corr.png`).
7. **Inter-feature correlation** — full correlation heatmap to detect redundancy
   (`{dataset}_inter_feature_corr.png`).
8. **Feature selection** — described in Section 6; the decision and all correlations are saved to
   `feature_selection_report.json`.

All feature statistics are computed on the **training set only**, then applied unchanged to
val/test, to avoid information leakage from the held-out data into the feature choice.

---

## 6. Feature engineering and selection

### 6.1 Candidate descriptors (10)

Ten interpretable RDKit descriptors were computed as candidates:

| Descriptor | Meaning |
|---|---|
| `mol_wt` | Molecular weight (g/mol) |
| `tpsa` | Topological polar surface area (Å²) |
| `hba` | H-bond acceptors |
| `hbd` | H-bond donors |
| `rot_bonds` | Rotatable bonds |
| `rings` | Number of rings |
| `aromatic_rings` | Aromatic rings |
| `heavy_atoms` | Heavy-atom count |
| `heteroatoms` | Heteroatom count |
| `fraction_csp3` | Fraction of sp³ carbons |

### 6.2 Selection algorithm

A **greedy correlation-based filter** removes redundant features (run per dataset, on the training
split only):

1. Rank features by |correlation with the target|, descending.
2. Walk the ranked list; **keep** a feature unless it correlates **|r| > 0.80** with an
   already-kept feature, in which case **drop** it (the lower-target-correlation member of the
   redundant pair is the one dropped, since it is reached later in the ranking).

Threshold: `INTER_FEATURE_CORR_THRESHOLD = 0.80`. No feature is dropped for low target correlation
alone — only redundancy triggers removal.

### 6.3 What was dropped, and why (per dataset)

**ESOL** — dropped 2 of 10:

| Dropped | Reason | (its target |r|) |
|---|---|---|
| `heavy_atoms` | |r| = 0.922 with `mol_wt` (kept; higher target corr) | 0.584 |
| `hba` | |r| = 0.898 with `tpsa` (kept) | 0.045 |

**LIPO** — dropped 2 of 10:

| Dropped | Reason | (its target |r|) |
|---|---|---|
| `mol_wt` | |r| = 0.980 with `heavy_atoms` (kept; higher target corr) | 0.166 |
| `heteroatoms` | |r| = 0.816 with `tpsa` (kept) | 0.002 |

Note the size descriptor behaves oppositely across datasets: in ESOL `mol_wt` has the higher
target correlation (0.641 vs 0.584), so `heavy_atoms` is dropped; in LIPO `heavy_atoms` is the
better correlate, so `mol_wt` is dropped. This is why the *intersection* (next step) excludes both
`mol_wt` and `heavy_atoms`.

### 6.4 Final feature set (6, shared by both datasets and all models)

The **intersection** of the features kept in both datasets gives the **6 descriptors** used
everywhere (LLM prompts and the classical baseline):

```
rings, aromatic_rings, fraction_csp3, rot_bonds, hbd, tpsa
```

Using a single shared set keeps the comparison fair: every condition (canonical SMILES, SELFIES,
and Random Forest) sees the **identical** hand-engineered features, so the comparisons isolate the
*representation* and the *model*, not the feature set. These six are defined as the single source
of truth in `utils/descriptors.py`.

---

## 7. Molecular representations

Two representations are compared as the model input (the experimental "representation" axis):

### 7.1 Canonical SMILES (`tokenization/canonical.py`)
RDKit canonical SMILES — one unique string per molecule, the standard in molecular ML.
Example: `CC(=O)Oc1ccccc1C(=O)O`.

### 7.2 SELFIES (`tokenization/selfies_tokenizer.py`)
Self-Referencing Embedded Strings (Krenn et al., 2020). Two relevant properties: (1) **100%
chemical validity by construction** — every SELFIES string decodes to a valid molecule; (2) a
**more explicit grammar** with semantic bracket tokens (`[Branch1]`, `[Ring1]`, `[=C]`).
SELFIES is produced from the canonical SMILES; encoding failures raise (rather than falling back to
SMILES) because the dataset was pre-filtered to be SELFIES-encodable — surfacing an error guards
the representation invariant.
Example: `[C][C][=Branch1][C][=O][O][C][=C1][C][=C][C][=C1][C][Branch1][C][=O][O]`.

**Hypothesis:** SELFIES' explicit structural grammar may help the LLM learn the structure–property
mapping from limited fine-tuning data.

### 7.3 TokenSMILES — considered and dropped
TokenSMILES (Gonzalez-Ortiz et al., *Chem. Sci.* 2026) is a grammar-constrained framework for
isomer enumeration. Applied to an already-canonical SMILES it reduces to space-tokenized Kekulé
SMILES, too small a change from canonical to be a meaningful experimental condition. The code
remains in the repo (`tokenization/tokensmiles.py`) for reference but is **not used** in any
experiment.

---

## 8. Prompt construction (`data_preparation/dataset_to_finetune.py`)

Each (molecule, target) pair becomes a chat-format training example. The **user message** uses one
fixed template; the **assistant message** is the target value formatted to 4 decimals.

**Prompt template:**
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
- `{property_description}` — `"aqueous solubility (logS, measured in log mol/L)"` (ESOL) or
  `"lipophilicity (logD at pH 7.4)"` (LIPO).
- `{format_description}` — `"canonical SMILES"` or `"SELFIES (Self-Referencing Embedded Strings)"`.
- `{representation}` — the molecule string in the chosen representation.
- The six descriptor lines are the **shared selected features** (Section 6.4), identical across
  representations.

**Assistant response:** e.g. `"-2.3400"` (4 decimal places).

The same descriptor block is appended for **every** condition, including the classical baseline, so
the SMILES-vs-SELFIES comparison isolates only the string representation, and the LLM-vs-classical
comparison isolates the model (both see the same descriptors).

Output: JSONL files `dataset/sft_ready/{dataset}_{representation}_{split_type}_{split}.jsonl`, one
JSON object per line in TRL chat format:
```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "-2.3400"}]}
```

---

## 9. Models

### 9.1 Classical baseline — Random Forest (`scripts/classical_baseline.py`)

The traditional-ML comparison point.

- **Features (per molecule):**
  - Morgan fingerprints — radius 2, **1024 bits** (`fp_0 … fp_1023`).
  - The **6 shared curated descriptors** (Section 6.4).
  - Total: **1030 features**. Invalid SMILES would get zero-filled features (none occur after
    cleaning).
- **Variance filter:** near-zero-variance fingerprint bits (variance ≤ 1e-8) are dropped, fit on
  the **train+val** set only and applied to test.
- **Model:** `RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)`.
  (A Linear Regression model was initially included but **removed** — it added no value as a
  baseline.)
- **Protocol:** trained on **train + val combined**, evaluated on **test** (proper final-evaluation
  protocol). Run for both datasets × both split types.

### 9.2 LLM — zero-shot (base model)
Qwen 2.5 7B Instruct, **no fine-tuning**: the base model is prompted directly with the template of
Section 8 and its text output is parsed. Establishes the untrained floor and the fine-tuning
baseline.

### 9.3 LLM — Supervised Fine-Tuning + LoRA (`finetune/sft/train.py`)
Qwen 2.5 7B Instruct fine-tuned to generate the target number.

- **Method:** SFT with **LoRA** adapters — `r = 16`, `alpha = 32` (α = 2r), `dropout = 0.05`,
  `bias = none`, applied to `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`.
- **Framework:** HuggingFace **TRL `SFTTrainer`** + `accelerate` with **FSDP** (sharded across GPUs).
- **Completion-only loss:** training uses prompt–completion format with `completion_only_loss = true`
  and `packing = false`, so cross-entropy is computed **only on the assistant's number**, not the
  long prompt. This is essential because the answer is ~7 characters while the prompt is long;
  full-sequence loss would spend nearly all the gradient on reproducing the prompt.
- **Hyperparameters:** 5 epochs; learning rate **2×10⁻⁴**, cosine schedule, warmup ratio 0.05;
  weight decay 0.01; max grad norm 1.0; **global batch size 32**; max sequence length **512**;
  bf16; gradient checkpointing; optimizer `adamw_torch_fused`; seed 42.
- **Checkpoint selection:** evaluate each epoch; `load_best_model_at_end = true` with
  `metric_for_best_model = eval_loss` (lower is better) — the **best-validation-loss** epoch is
  kept, not the last.
- **Hardware:** lab cluster, 4× 48 GB GPUs (~5 h per model).

**Config layering** (`utils/config.py merge_configs`): `finetune/base_config.yaml` (shared
defaults) → `finetune/sft/config.yaml` (SFT method defaults) → `experiments/exp_*/training.yaml`
(per-experiment overrides such as the data paths). Evaluation configs layer analogously from
`experiments/base_configs/`.

---

## 10. Evaluation protocol (`experiments/run_experiment.py`)

Identical for every condition (zero-shot, SFT; both representations and splits):

1. **Inference** — generate on the held-out **test** CSV with `max_new_tokens = 32`,
   `batch_size = 8`, `device = cuda`, seed 42.
2. **Parsing** — extract the first number from the generated text with the regex
   `-?\d+\.?\d*`. If no number is found, the output is a **parse failure**.
3. **Parse-failure handling (imputation)** — a failed output is **not dropped**; it is imputed with
   the **training-set target mean** (the no-information prediction). This scores every condition on
   the *identical full test set*, so a model is not flattered by failing on hard molecules. The
   failure count **`n_failed`** is always reported for transparency.
4. **Metrics** — **RMSE** (primary), **MAE** (property units), **R²** (variance explained).
5. **Outputs** — `predictions.csv` (row-level y_true/y_pred/raw text/parse flag), `metrics.json`,
   and an appended row in `experiments/tracking.xlsx`. `scripts/collect_results.py` aggregates all
   conditions into `results/all_results.csv` (with a `split_type` column distinguishing random vs
   scaffold).

---

## 11. Experiment matrix and planned comparisons

### 11.1 Full matrix

The LLM study is a **2 × 2 × 2** design — **dataset** {ESOL, LIPO} × **representation**
{canonical SMILES, SELFIES} × **method** {zero-shot, SFT} — run on **both split protocols**
{random, scaffold} = **16 LLM conditions**. The classical Random Forest is run on both datasets ×
both splits as the reference.

| Exp | Dataset | Representation | Method | Split |
|---|---|---|---|---|
| 00 | ESOL + LIPO | Morgan FP + descriptors | Random Forest | random + scaffold |
| 1 | ESOL | canonical | zero-shot | random |
| 2 | LIPO | canonical | zero-shot | random |
| 3 | ESOL | SELFIES | zero-shot | random |
| 4 | LIPO | SELFIES | zero-shot | random |
| 5 | ESOL | canonical | SFT | random |
| 6 | LIPO | canonical | SFT | random |
| 7 | ESOL | SELFIES | SFT | random |
| 8 | LIPO | SELFIES | SFT | random |
| 9–12 | (1–4 mirror) | canonical / SELFIES | zero-shot | scaffold |
| 13–16 | (5–8 mirror) | canonical / SELFIES | SFT | scaffold |

Orchestration:
- `run_article1_baselines.sh` → classical RF + all zero-shot (exp 1–4, 9–12), no training.
- `run_article2_finetuning.sh` → all SFT (exp 5–8, 13–16): train then evaluate.

### 11.2 Controlled pairwise comparisons (each changes exactly one variable)

| Comparison | Isolates |
|---|---|
| zero-shot → SFT, same dataset/representation (e.g. 1→5, 2→6) | **Fine-tuning gain** |
| canonical vs SELFIES, same dataset/method (e.g. 5 vs 7, 6 vs 8) | **Representation effect** (meaningful only after SFT) |
| any LLM condition vs Random Forest, same dataset/split | **LLM vs classical ML** |
| random vs scaffold, same condition (e.g. 5 vs 13) | **Generalization gap** (in-distribution vs out-of-distribution) |

---

## 12. Reproducibility and invariants

- **Single fixed seed (42)** throughout: splitting, feature extraction, training, and inference.
- **Identical molecule set** across all conditions (SELFIES pre-filter before splitting).
- **Identical 6 descriptors** in every prompt and in the classical features.
- **Train-only feature statistics** (selection, variance filter) applied unchanged to val/test.
- **Best-val-loss checkpointing** (not last epoch).
- **Full test set scored** for every condition (parse-failure imputation), with `n_failed` reported.
- Path resolution is anchored to the repo root, so scripts run identically from any working
  directory. No data runs locally — all training/evaluation runs on the lab cluster; the repo is
  mirrored there.

### Key file map
| Step | File |
|---|---|
| Download, clean, split | `data_preparation/dataset_division.py` |
| EDA + feature selection | `scripts/eda_and_feature_selection.py` → `scripts/eda_outputs/` |
| Shared descriptors (6) | `utils/descriptors.py` |
| Representations | `tokenization/canonical.py`, `tokenization/selfies_tokenizer.py` |
| Build SFT prompts | `data_preparation/dataset_to_finetune.py` → `dataset/sft_ready/` |
| Classical baseline | `scripts/classical_baseline.py` |
| SFT training | `finetune/sft/train.py` (+ `finetune/base_config.yaml`, `finetune/sft/config.yaml`) |
| Evaluation | `experiments/run_experiment.py` |
| Aggregation | `scripts/collect_results.py` → `results/all_results.csv` |

---

## Appendix A — Feature–target correlations (training set, |Pearson r|)

Descriptive EDA output (not model results). Used only to rank features for the greedy selection.

**ESOL**

| Feature | |r| with target | Status |
|---|---|---|
| mol_wt | 0.641 | kept in ESOL (dropped in LIPO) |
| heavy_atoms | 0.584 | **dropped** (redundant with mol_wt) |
| rings | 0.514 | **final** |
| aromatic_rings | 0.479 | **final** |
| fraction_csp3 | 0.234 | **final** |
| rot_bonds | 0.232 | **final** |
| heteroatoms | 0.194 | kept in ESOL (dropped in LIPO) |
| hbd | 0.190 | **final** |
| tpsa | 0.114 | **final** |
| hba | 0.045 | **dropped** (redundant with tpsa) |

**LIPO**

| Feature | |r| with target | Status |
|---|---|---|
| aromatic_rings | 0.300 | **final** |
| rings | 0.288 | **final** |
| hbd | 0.202 | **final** |
| heavy_atoms | 0.186 | kept in LIPO (dropped in ESOL) |
| mol_wt | 0.166 | **dropped** (redundant with heavy_atoms) |
| tpsa | 0.149 | **final** |
| fraction_csp3 | 0.057 | **final** |
| hba | 0.037 | kept in LIPO (dropped in ESOL) |
| rot_bonds | 0.026 | **final** |
| heteroatoms | 0.002 | **dropped** (redundant with tpsa) |

**Final shared set (intersection):** `rings, aromatic_rings, fraction_csp3, rot_bonds, hbd, tpsa`.

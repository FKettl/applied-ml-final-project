# exp_001 — ESOL Canonical (Baseline)

## Hypothesis

Baseline: Qwen 2.5 7B fine-tuned on ESOL with canonical SMILES. Establishes the baseline RMSE/MAE/R² for the dataset. All other ESOL experiments are compared to this.

## Variable Changed

None — this is the reference experiment.

## Dataset

- **Property**: ESOL (aqueous solubility, logS)
- **Tokenization**: canonical SMILES (e.g., `CC(=O)O`)
- **Split**: random

## Notes

- All ESOL experiments (001–003) share the same data split and model; only tokenization changes.
- Results from this experiment set the expected performance floor for the ESOL ablation.

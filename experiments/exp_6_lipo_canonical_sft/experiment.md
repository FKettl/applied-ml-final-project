# exp_004 — LIPO Canonical (Baseline)

## Hypothesis

Baseline for LIPO dataset with canonical SMILES. LogD prediction on 4200 experimental measurements. Larger dataset than ESOL; expected to show stronger fine-tuning signal.

## Variable Changed

`dataset`: `esol` → `lipo` (reference within LIPO ablation; canonical tokenization unchanged).

## Dataset

- **Property**: LIPO (lipophilicity, logD)
- **Tokenization**: canonical SMILES (e.g., `CC(=O)O`)
- **Split**: random

## Notes

- Reference experiment for all LIPO experiments (004–006).
- LIPO (~4200 samples) is larger than ESOL (~1128 samples); more training data may improve convergence.
- Comparison with exp_001 reveals the effect of dataset/property on model performance.

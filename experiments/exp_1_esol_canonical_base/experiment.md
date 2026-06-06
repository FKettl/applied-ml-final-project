# exp_5 — ESOL Canonical Zero-Shot (Fine-Tuning Gain Baseline)

## Hypothesis

Qwen 2.5 7B Instruct without any fine-tuning can already produce numerical predictions
for aqueous solubility from a canonical SMILES string. The base model has seen chemistry
literature during pretraining and may have implicit knowledge of structure–property
relationships. This experiment measures that prior knowledge directly.

## Purpose

Paired with exp_1 (same dataset, same representation, SFT). The difference in RMSE
between exp_5 and exp_1 is the measured gain from fine-tuning.

- **Large gap (exp_5 >> exp_1)**: SFT successfully teaches the model chemistry it
  did not know. Fine-tuning is essential.
- **Small gap (exp_5 ≈ exp_1)**: The base model already captures the structure–property
  relationship. Fine-tuning adds little; the model's pretraining data is sufficient.

## Variable Changed

Method only: base (zero-shot) vs SFT (exp_1). Everything else is identical.

## Notes

- No training required — inference only. Run time: ~10 minutes on 1 GPU.
- If the base model fails to produce a parseable number for many inputs, that itself
  is a result worth reporting (instruction-following failure without task-specific tuning).

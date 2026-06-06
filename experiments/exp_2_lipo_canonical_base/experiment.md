# exp_6 — LIPO Canonical Zero-Shot (Fine-Tuning Gain Baseline)

## Hypothesis

Qwen 2.5 7B Instruct without any fine-tuning can produce predictions for lipophilicity
(logD at pH 7.4) from a canonical SMILES string. Paired with exp_3 to measure the gain
from fine-tuning on the larger LIPO dataset.

## Purpose

Paired with exp_3 (same dataset, same representation, SFT). The RMSE difference between
exp_6 and exp_3 measures fine-tuning gain on a larger dataset (4,200 molecules vs 1,128
for ESOL). Comparing the gain on LIPO (exp_3 - exp_6) vs ESOL (exp_1 - exp_5) shows
whether more fine-tuning data leads to greater improvement over the zero-shot baseline.

## Variable Changed

Method only: base (zero-shot) vs SFT (exp_3). Everything else is identical.

## Notes

- No training required — inference only. Run time: ~30 minutes on 1 GPU (larger test set).
- LIPO's test set is ~420 molecules vs ESOL's ~113 — results are more statistically stable.

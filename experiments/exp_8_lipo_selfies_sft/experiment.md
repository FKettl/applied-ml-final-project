# exp_006 — LIPO SELFIES Tokenization

## Hypothesis

Tokenization experiment on LIPO: tests SELFIES representation on logD prediction. Comparison with exp_004 and exp_005 provides the full tokenization ablation for LIPO.

## Variable Changed

`tokenization_type`: `canonical` → `selfies` (e.g., `[C][C][=Branch1][C][=O][O]`)

## Dataset

- **Property**: LIPO (lipophilicity, logD)
- **Tokenization**: SELFIES (Self-Referencing Embedded Strings)
- **Split**: random

## Notes

- Reference experiment: exp_004 (LIPO canonical).
- Completes the full tokenization ablation for LIPO alongside exp_005.
- Cross-dataset comparison with exp_003 reveals whether SELFIES effects are property-dependent.

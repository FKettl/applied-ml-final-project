# exp_003 — ESOL SELFIES Tokenization

## Hypothesis

Hypothesis: SELFIES representation guarantees chemical validity and uses a different grammar. May improve or hurt performance compared to canonical SMILES; tests whether grammar choice matters.

## Variable Changed

`tokenization_type`: `canonical` → `selfies` (e.g., `[C][C][=Branch1][C][=O][O]`)

## Dataset

- **Property**: ESOL (aqueous solubility, logS)
- **Tokenization**: SELFIES (Self-Referencing Embedded Strings)
- **Split**: random

## Notes

- Reference experiment: exp_001 (ESOL canonical).
- SELFIES guarantees syntactic chemical validity by construction, unlike SMILES.
- The grammar-level difference from SMILES may affect how the LLM tokenizer segments the input.
- Together with exp_002, completes the full tokenization ablation for ESOL.

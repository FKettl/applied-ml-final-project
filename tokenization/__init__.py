"""Molecular representation strategies for LLM fine-tuning.

Available strategies
--------------------
canonical
    RDKit canonical SMILES — standard, unambiguous form.
tokensmiles
    TokenSMILES (Gonzalez-Ortiz et al., Chem. Sci. 2026, DOI 10.1039/D5SC05004A).
    Left-context symbols (, =, #, /, \\ attach before atoms; right-context symbols
    ), digits attach after atoms. Kekulé form enforced (no aromatic lowercase atoms).
    Example: CC(=O)O → C C (=O) O
selfies
    SELFIES (Self-Referencing Embedded Strings) — every string is a valid molecule.
"""

from .canonical import to_canonical
from .tokensmiles import to_token_smiles
from .selfies_tokenizer import to_selfies

VALID_TYPES = ("canonical", "tokensmiles", "selfies")


def tokenize(smiles: str, tokenization_type: str) -> str:
    """Dispatch a SMILES string to the requested representation strategy.

    Parameters
    ----------
    smiles : str
        Input SMILES string.
    tokenization_type : str
        One of ``"canonical"``, ``"tokensmiles"``, or ``"selfies"``.

    Returns
    -------
    str
        The converted molecular representation.

    Raises
    ------
    ValueError
        If ``tokenization_type`` is not one of the valid types.
    """
    if tokenization_type == "canonical":
        return to_canonical(smiles)
    elif tokenization_type == "tokensmiles":
        return to_token_smiles(smiles)
    elif tokenization_type == "selfies":
        return to_selfies(smiles)
    raise ValueError(
        f"Unknown tokenization_type: {tokenization_type!r}. Choose from {VALID_TYPES}"
    )


__all__ = ["to_canonical", "to_token_smiles", "to_selfies", "tokenize", "VALID_TYPES"]

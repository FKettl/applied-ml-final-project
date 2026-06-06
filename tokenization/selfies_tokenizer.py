try:
    import selfies as sf
except ImportError as e:
    raise ImportError(
        "selfies is required for SELFIES tokenization. "
        "Install it with: pip install selfies"
    ) from e

try:
    from rdkit import Chem
    _RDKIT_AVAILABLE = True
except ImportError:
    _RDKIT_AVAILABLE = False

from .canonical import to_canonical


def to_selfies(smiles: str) -> str:
    """Convert a SMILES string to its SELFIES representation.

    Uses the ``selfies`` library for conversion. Raises on failure rather than
    silently returning canonical SMILES: the dataset is pre-filtered to
    SELFIES-encodable molecules in ``data_preparation/dataset_division.py``, so a
    failure here would mean an un-filtered molecule slipped through. Falling back
    to SMILES would silently contaminate the canonical-vs-SELFIES comparison, so
    we surface the error instead (B6).

    Parameters
    ----------
    smiles : str
        Input SMILES string.

    Returns
    -------
    str
        SELFIES string.

    Raises
    ------
    ValueError
        If the molecule cannot be encoded as SELFIES.
    """
    canonical = to_canonical(smiles)
    encoded = sf.encoder(canonical)
    if not encoded:
        raise ValueError(f"SELFIES encoding returned empty for SMILES: {smiles!r}")
    return encoded

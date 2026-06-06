try:
    from rdkit import Chem
except ImportError as e:
    raise ImportError(
        "rdkit is required for canonical SMILES tokenization. "
        "Install it with: pip install rdkit"
    ) from e


def to_canonical(smiles: str) -> str:
    """Convert a SMILES string to its canonical RDKit form.

    Parameters
    ----------
    smiles : str
        Input SMILES string.

    Returns
    -------
    str
        Canonical SMILES string, or the original string if RDKit cannot parse it.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    return Chem.MolToSmiles(mol, canonical=True)

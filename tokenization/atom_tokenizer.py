import re

# Standard atom-level SMILES tokenization pattern from the literature.
# Each chemical token (atom, bond, bracket group, ring closure, etc.) becomes
# a separate space-separated token so the LLM tokenizer sees individual units.
_ATOM_TOKEN_PATTERN = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p"
    r"|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)


def to_atom_tokens(smiles: str) -> str:
    """Tokenize a SMILES string at the atom level.

    Splits the SMILES into individual chemical tokens separated by spaces,
    so that each atom, bond symbol, bracket group, and ring closure digit
    becomes a distinct token for the LLM tokenizer.

    Example
    -------
    >>> to_atom_tokens("CC(=O)O")
    'C C ( = O ) O'

    Parameters
    ----------
    smiles : str
        Input SMILES string.

    Returns
    -------
    str
        Space-separated atom-level tokens.
    """
    tokens = _ATOM_TOKEN_PATTERN.findall(smiles)
    return " ".join(tokens)

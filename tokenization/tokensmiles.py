"""TokenSMILES representation from Gonzalez-Ortiz et al., Chem. Sci. 2026.

Tokenization rules (Section "Tokenization of SMILES into TokenSMILES"):
  - Left-context symbols  ( = # / \\ -  attach immediately BEFORE the next atom.
  - Right-context symbols  ) @ % ] digit  attach immediately AFTER the preceding atom.
  - Aromaticity symbols are excluded (Constraint 5): SMILES is first converted to
    Kekulé form via RDKit so lowercase aromatic atoms (c, n, o, ...) never appear.

Example:
    CC(=O)O   →  C C (=O) O
    CC(C)C(C)C →  C C (C) C (C) C       (paper's own example)
    C1CCCCC1   →  C1 C C C C C1
"""

try:
    from rdkit import Chem
except ImportError as e:
    raise ImportError(
        "rdkit is required for TokenSMILES. Install it with: pip install rdkit"
    ) from e

# Characters that accumulate as left-context and prefix the next atom token.
_LEFT_CTX = set("(=#/\\-")

# Characters that are appended to the most recently completed atom token.
_RIGHT_CTX = set(")@")


def _kekule(smiles: str) -> str:
    """Return the RDKit Kekulé canonical SMILES (no aromatic lowercase atoms)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    Chem.Kekulize(mol, clearAromaticFlags=True)
    return Chem.MolToSmiles(mol, kekuleSmiles=True, canonical=True)


def to_token_smiles(smiles: str) -> str:
    """Convert a SMILES string to TokenSMILES representation.

    Applies the SC-017 tokenization rules: left-context symbols attach before
    atoms, right-context symbols attach after atoms. The SMILES is first
    converted to Kekulé form to satisfy Constraint 5 (no aromatic symbols).

    Parameters
    ----------
    smiles : str
        Input SMILES string (any valid RDKit-parseable form).

    Returns
    -------
    str
        Space-separated TokenSMILES tokens, e.g. ``"C C (=O) O"``.
        Falls back to canonical SMILES if Kekulization fails.

    Examples
    --------
    >>> to_token_smiles("CC(=O)O")
    'C C (=O) O'
    >>> to_token_smiles("CC(C)C(C)C")
    'C C (C) C (C) C'
    >>> to_token_smiles("C1CCCCC1")
    'C1 C C C C C1'
    """
    smi = _kekule(smiles)

    tokens: list[str] = []
    pending_left = ""
    i = 0
    n = len(smi)

    while i < n:
        c = smi[i]

        # ── Left-context: accumulate until we hit an atom ───────────────────
        if c in _LEFT_CTX:
            pending_left += c
            i += 1

        # ── Bracket atom [...]  ─────────────────────────────────────────────
        elif c == "[":
            j = smi.index("]", i) + 1          # find matching ]
            token = pending_left + smi[i:j]     # e.g. "([NH]" or "[OH]"
            pending_left = ""
            i = j
            # Collect right-context immediately following
            while i < n:
                rc = smi[i]
                if rc in _RIGHT_CTX:
                    token += rc
                    i += 1
                elif rc == "%" and i + 2 < n and smi[i + 1 : i + 3].isdigit():
                    token += smi[i : i + 3]
                    i += 3
                elif rc.isdigit():
                    token += rc
                    i += 1
                else:
                    break
            tokens.append(token)

        # ── Regular atom (uppercase, optionally followed by one lowercase) ──
        elif c.isupper():
            if i + 1 < n and smi[i + 1].islower():
                atom = smi[i : i + 2]           # e.g. Br, Cl, Si
                i += 2
            else:
                atom = c
                i += 1
            token = pending_left + atom
            pending_left = ""
            # Collect right-context
            while i < n:
                rc = smi[i]
                if rc in _RIGHT_CTX:
                    token += rc
                    i += 1
                elif rc == "%" and i + 2 < n and smi[i + 1 : i + 3].isdigit():
                    token += smi[i : i + 3]
                    i += 3
                elif rc.isdigit():
                    token += rc
                    i += 1
                else:
                    break
            tokens.append(token)

        # ── Fragment separator ──────────────────────────────────────────────
        elif c == ".":
            tokens.append(".")
            pending_left = ""
            i += 1

        # ── Stray right-context (edge cases, append to last token) ──────────
        elif c in _RIGHT_CTX:
            if tokens:
                tokens[-1] += c
            i += 1

        elif c.isdigit():
            if tokens:
                tokens[-1] += c
            i += 1

        else:
            i += 1  # skip unknown characters

    return " ".join(tokens)

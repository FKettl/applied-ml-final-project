"""Shared RDKit molecular descriptor computation for LLM prompt enrichment.

Feature selection — correlation analysis on ESOL and LIPO training sets (see
scripts/eda_and_feature_selection.py for the full report):

  Dropped (redundant in at least one dataset, threshold |r| > 0.80):
    mol_wt      — |r|=0.98 with heavy_atoms in LIPO (heavy_atoms has higher target corr there)
    heavy_atoms — |r|=0.92 with mol_wt in ESOL (mol_wt has higher target corr there)
    hba         — |r|=0.90 with tpsa in ESOL
    heteroatoms — |r|=0.82 with tpsa in LIPO

  Kept (present in both datasets after selection, 6 features):
    rings, aromatic_rings, fraction_csp3, rot_bonds, hbd, tpsa
"""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

# Human-readable labels used in prompt text
_DESCRIPTOR_LABELS = {
    "rings":          "Rings",
    "aromatic_rings": "Aromatic rings",
    "fraction_csp3":  "Fraction sp3 carbons",
    "rot_bonds":      "Rotatable bonds",
    "hbd":            "H-bond donors",
    "tpsa":           "Polar surface area",
}


def compute_descriptors(smiles: str) -> dict[str, float] | None:
    """Compute the 6 selected RDKit descriptors for a SMILES string.

    Returns None if RDKit cannot parse the molecule.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return {
        "rings":          rdMolDescriptors.CalcNumRings(mol),
        "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "fraction_csp3":  round(rdMolDescriptors.CalcFractionCSP3(mol), 3),
        "rot_bonds":      rdMolDescriptors.CalcNumRotatableBonds(mol),
        "hbd":            rdMolDescriptors.CalcNumHBD(mol),
        "tpsa":           round(rdMolDescriptors.CalcTPSA(mol), 2),
    }


def descriptors_to_text(desc: dict[str, float]) -> str:
    """Format descriptor dict as a prompt-ready text block.

    Example output (trailing newline included):
        Molecular weight: 180.16
        Polar surface area: 63.60
        H-bond donors: 1
        Rings: 1
        Aromatic rings: 1
        Rotatable bonds: 3
        Fraction sp3 carbons: 0.250
    """
    lines = [f"{_DESCRIPTOR_LABELS[k]}: {v}" for k, v in desc.items()]
    return "\n".join(lines) + "\n"

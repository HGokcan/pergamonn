"""Spin multiplicity of the input molecules.

Per molecule, the first of:
  1. an SD property  multiplicity  (or  mult / spin_multiplicity) in the SDF entry
  2. the YAML key  mult  (one value for every molecule of the run), if given
  3. the radicals of the structure: number of radical electrons + 1 (RDKit; radicals come from
     the  M  RAD  lines of the SDF, or atoms with fewer bonds + hydrogens than their valence)
Closed-shell molecules without radicals are singlets (1). Only open-shell models
(aimnet2-nse) use the multiplicity; the others refuse molecules with multiplicity > 1.
"""
SD_KEYS = ('multiplicity', 'mult', 'spin_multiplicity', 'Multiplicity')


def _sd_value(get):
    for k in SD_KEYS:
        v = get(k)
        if v is not None and str(v).strip():
            try:
                return int(float(str(v).strip()))
            except ValueError:
                raise ValueError(f'SD property {k} = {v!r} is not a number') from None
    return None


def rdkit_multiplicity(mol, default=None):
    """(multiplicity, source) of an RDKit molecule; source: 'sdf', 'yaml' or 'structure'."""
    v = _sd_value(lambda k: mol.GetProp(k) if mol.HasProp(k) else None)
    if v is not None:
        return v, 'sdf'
    if default is not None:
        return int(default), 'yaml'
    from rdkit.Chem import Descriptors
    return Descriptors.NumRadicalElectrons(mol) + 1, 'structure'


# Open Babel version, for a pybel molecule. calc_instantaneous read its molecules with
# pybel and called this; it now reads them with RDKit and calls rdkit_multiplicity above,
# which is the same logic without the mol-block round trip. Kept until the RDKit path has
# been validated on the laptop; nothing calls it.
#
# def pybel_multiplicity(mol, default=None):
#     """(multiplicity, source) of a pybel molecule (radicals from RDKit on its mol block)."""
#     v = _sd_value(lambda k: mol.data[k] if k in mol.data else None)
#     if v is not None:
#         return v, 'sdf'
#     if default is not None:
#         return int(default), 'yaml'
#     try:
#         from rdkit import Chem
#         m = Chem.MolFromMolBlock(mol.write('mol'), removeHs=False)
#         if m is not None:
#             return rdkit_multiplicity(m)[0], 'structure'
#     except Exception:
#         pass
#     return 1, 'structure'

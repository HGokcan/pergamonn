"""Spin multiplicity of the input molecules.

For a molecule read from an SDF, the first of:
  1. an SD property  multiplicity  (or  mult / spin_multiplicity) in the SDF entry
  2. an  M  RAD  line: RDKit's radical-electron count + 1
  3. the YAML key  mult  (one value for every molecule of the run), if given
  4. 1

So the file decides whenever it says anything, and the YAML value is used only for the
molecules whose file states neither form. One unpaired electron can only be a doublet, so
that case is read and not announced; two or more could be the maximum spin or a lower one
(a triplet and an open-shell singlet are written identically), so the value is reported as
an assumption. The same rule holds for SMILES input, where the radicals come from the
string: see pergamonn_utilities.mol_input. Note what RDKit does NOT do: a radical written
with a missing hydrogen and no  M  RAD  line gets an implicit hydrogen instead of a radical
electron, so it is read as a closed-shell molecule. An  M  RAD  line (or the SD property, or
mult) is the only way to declare an open-shell molecule; the electron-parity check in
pergamonn_utilities.mol_input catches the cases where that was forgotten.

Only open-shell models (aimnet2-nse) use the multiplicity; the others refuse molecules with
multiplicity > 1.

For XYZ input neither the charge nor the multiplicity is in the file; see
pergamonn_utilities.mol_input for where they come from.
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
    """(multiplicity, source) of an RDKit molecule; see sdf_multiplicity for the order.

    The old order of this function put the YAML mult above the M  RAD lines of the file; it
    now follows sdf_multiplicity, so the file decides whenever it states anything.
    """
    mult, source, _ = sdf_multiplicity(mol, default)
    return mult, source


def sdf_multiplicity(mol, default=None):
    """(multiplicity, source, note) of a molecule read from an SDF.

    source: 'sdf' (the SD property), 'M  RAD', 'config' (the YAML mult) or 'default'.
    note: None, or what to warn about - a file that states a multiplicity twice and
    disagrees with itself.
    """
    from rdkit.Chem import Descriptors
    sd = _sd_value(lambda k: mol.GetProp(k) if mol.HasProp(k) else None)
    rad = Descriptors.NumRadicalElectrons(mol)
    note = None
    if sd is not None:
        if rad and rad + 1 != sd:
            note = (f"the SD property says multiplicity {sd} and the M  RAD lines say "
                    f"{rad + 1}; the SD property is used")
        return sd, 'sdf', note
    if rad:
        # Two or more unpaired electrons: rad + 1 is the maximum spin, and the file cannot
        # say whether that is what it means. O-O with a radical on each oxygen is the triplet
        # written exactly as the open-shell singlet would be, and the parity check passes
        # either way, so the only honest thing is to say that the value was assumed.
        note = (f'{rad} radical electrons and no multiplicity stated: multiplicity '
                f'{rad + 1} is assumed, the highest the radicals allow. Give a '
                f"'multiplicity' SD property or mult to ask for another spin state"
                if rad > 1 else None)
        return rad + 1, 'M  RAD', note
    if default is not None:
        return int(default), 'config', None
    return 1, 'default', None


# Open Babel version, for a pybel molecule. calc_instantaneous read its molecules with
# pybel and called this; it now reads them with RDKit and calls sdf_multiplicity above.
# Kept until the RDKit path has been validated on the laptop; nothing calls it.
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

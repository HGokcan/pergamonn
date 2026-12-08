"""Conformer generation for global LCSE: RDKit (ETKDGv3, default) or OpenEye OMEGA.

Both return a list of (natoms, 3) position arrays in the atom order of the input
molecule (hydrogens explicit, as in the input SDF), plus a short report string.
Checks shared by both engines:
  structure_check(mol)   -> function(positions) -> (ok, reason): bonds of the molecular
                            graph not broken (< 1.25 x reference length), no new bonds
                            (non-bonded pairs > 1.1 x reference length; UFF radii)
  stereo_key(mol, pos)   -> canonical isomeric SMILES with stereo assigned from 3D;
                            a conformer must give the key of the bound ligand (same
                            chirality / double-bond geometry, same protonation state)
"""
import numpy as np

# UFF bond radii (Rappe et al. JACS 1992), as in get_unique_conformers.get_valid_mols
UFF_RADII = {1: 0.354, 5: 0.838, 6: 0.757, 7: 0.700, 8: 0.658, 9: 0.668,
             14: 1.117, 15: 1.117, 16: 1.064, 17: 1.044, 32: 1.197, 33: 1.211,
             34: 1.190, 35: 1.192, 51: 1.407, 52: 1.386, 53: 1.382}


def _radius(z):
    if z in UFF_RADII:
        return UFF_RADII[z]
    from rdkit import Chem
    return Chem.GetPeriodicTable().GetRcovalent(z)


def structure_check(mol):
    """Return check(positions) -> (ok, reason) for the molecular graph of mol."""
    n = mol.GetNumAtoms()
    r = np.array([_radius(a.GetAtomicNum()) for a in mol.GetAtoms()])
    ref = r[:, None] + r[None, :]
    bonded = np.zeros((n, n), dtype=bool)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bonded[i, j] = bonded[j, i] = True
    iu = np.triu_indices(n, 1)
    bonded_u, ref_u = bonded[iu], ref[iu]

    def check(positions):
        x = np.asarray(positions, dtype=float)
        d = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)[iu]
        broken = bonded_u & (d > 1.25 * ref_u)
        formed = ~bonded_u & (d < 1.10 * ref_u)
        if broken.any():
            k = int(np.argmax(broken))
            return False, f'bond {iu[0][k]}-{iu[1][k]} broken ({d[k]:.2f} A)'
        if formed.any():
            k = int(np.argmax(formed))
            return False, f'atoms {iu[0][k]}-{iu[1][k]} too close ({d[k]:.2f} A, new bond or clash)'
        return True, None
    return check


def stereo_key(mol, positions=None):
    """Canonical isomeric SMILES (hydrogens implicit, charges kept) with stereo from 3D."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    m = Chem.Mol(mol)
    if positions is not None:
        conf = m.GetConformer()
        for a, p in enumerate(positions):
            conf.SetAtomPosition(a, Point3D(*map(float, p)))
    Chem.AssignStereochemistryFrom3D(m)
    return Chem.MolToSmiles(Chem.RemoveHs(m), isomericSmiles=True)


# ---------------------------------------------------------------------------
def rdkit_conformers(mol, nconf_max=1000, rms=0.3, seed=42):
    """ETKDGv3 conformers (stereo of the input kept, duplicates within rms A on heavy
    atoms removed). Returns (list of positions, report)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.Mol(mol)
    Chem.AssignStereochemistryFrom3D(m)
    m.RemoveAllConformers()
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.pruneRmsThresh = float(rms)
    params.numThreads = 0                      # all CPU threads
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    params.enforceChirality = True
    ids = list(AllChem.EmbedMultipleConfs(m, numConfs=int(nconf_max), params=params))
    note = ''
    if not ids:                                # difficult molecules: random starting coordinates
        params.useRandomCoords = True
        ids = list(AllChem.EmbedMultipleConfs(m, numConfs=int(nconf_max), params=params))
        note = ' (random-coordinate embedding)'
    out = [np.array(m.GetConformer(i).GetPositions()) for i in ids]
    return out, f'RDKit ETKDGv3: {len(out)} conformer(s) after RMS {rms} A pruning{note}'


def omega_available():
    try:
        from openeye import oechem
        return bool(oechem.OEChemIsLicensed())
    except Exception:
        return False


def omega_conformers(mol, nconf_max=1000, rms=0.3, use_gpu=False):
    """OpenEye OMEGA conformers with the settings of the original PERGAMONN strain code
    (hydrogens sampled, energy window 999, RMS 0.3 A, stereo of the input kept).
    Needs openeye-toolkits and OE_LICENSE. Returns (list of positions, report)."""
    from openeye import oechem, oeomega
    from rdkit import Chem
    opts = oeomega.OEOmegaOptions()
    opts.GetMolBuilderOptions().SetSampleHydrogens(True)
    opts.GetTorDriveOptions().SetUseGPU(bool(use_gpu))
    opts.SetStrictStereo(False)
    opts.SetWarts(True)
    opts.SetMaxConfs(int(nconf_max))
    opts.SetEnergyWindow(999)
    opts.SetFixRMS(float(rms))
    opts.SetRangeIncrement(3)
    opts.SetRMSRange('0.2, 0.4, 0.6, 0.8')
    omega = oeomega.OEOmega(opts)

    ims = oechem.oemolistream()
    ims.SetFormat(oechem.OEFormat_SDF)
    ims.openstring(Chem.MolToMolBlock(mol))
    oemol = oechem.OEMol()
    oechem.OEReadMolecule(ims, oemol)
    ret = omega.Build(oemol)
    if ret != oeomega.OEOmegaReturnCode_Success:
        return [], f'OMEGA failed: {oeomega.OEGetOmegaError(ret)}'
    z_in = [a.GetAtomicNum() for a in mol.GetAtoms()]
    z_oe = [a.GetAtomicNum() for a in oemol.GetAtoms()]
    if z_in != z_oe:
        return [], 'OMEGA changed the atoms or their order; conformers cannot be used'
    out = []
    for conf in oemol.GetConfs():
        xyz = oechem.OEFloatArray(3 * conf.GetMaxAtomIdx())
        conf.GetCoords(xyz)
        out.append(np.array(xyz, dtype=float).reshape(-1, 3)[:len(z_in)])
    return out, f'OMEGA: {len(out)} conformer(s)'


def generate_conformers(mol, engine='rdkit', nconf_max=1000, rms=0.3, seed=42, use_gpu=False):
    if engine == 'omega':
        return omega_conformers(mol, nconf_max, rms, use_gpu)
    return rdkit_conformers(mol, nconf_max, rms, seed)

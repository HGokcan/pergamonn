"""Read a single prepared, nonperiodic pocket and its fixed ligand coordinates."""
from pathlib import Path

import numpy as np
from rdkit import Chem

from pergamonn_protein_tools.pocket import read_pdb


def _path(case, key, base):
    value = case.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{key} must specify a file')
    path = Path(base) / value
    if not path.is_file():
        raise ValueError(f'{key}: file not found: {path}')
    return path


def _charge(value, name):
    # Avoid interpreting a YAML boolean or truncating a non-integral charge.
    if type(value) is not int:
        raise ValueError(f'{name} must be an integer')
    return value


def _system(numbers, positions, charge, name):
    z = np.asarray(numbers, dtype=np.int64)
    xyz = np.asarray(positions, dtype=np.float64)
    if z.ndim != 1 or not len(z) or (z <= 0).any():
        raise ValueError(f'{name}: empty structure or unknown element')
    if xyz.shape != (len(z), 3) or not np.isfinite(xyz).all():
        raise ValueError(f'{name}: expected finite Cartesian coordinates in angstroms')
    electrons = int(z.sum()) - charge
    if electrons <= 0:
        raise ValueError(f'{name}: invalid electron count {electrons} at net charge {charge:+d}')
    if electrons % 2:
        raise ValueError(f'{name}: odd electron count {electrons} at net charge {charge:+d}; '
                         'the scoring models require a closed-shell system')
    return z, xyz, charge


def _pocket(path, charge):
    lines = path.read_text().splitlines()
    records = [line for line in lines if line[:6].strip() in ('ATOM', 'HETATM')]
    if sum(line[:6].strip() == 'MODEL' for line in lines) > 1:
        raise ValueError(f'{path}: provide a single prepared PDB model')
    if any(len(line) < 78 or not line[76:78].strip() for line in records):
        raise ValueError(f'{path}: prepared ATOM/HETATM records must include the element field')
    if any(line[16] != ' ' for line in records):
        raise ValueError(f'{path}: resolve alternate locations before scoring')
    atoms = read_pdb(lines)
    if len(atoms) != len(records):
        raise ValueError(f'{path}: not all pocket atom records belong to the same PDB model')
    return _system(atoms.numbers, atoms.xyz, charge, 'pocket')


def _ligand(path):
    supplier = Chem.SDMolSupplier(str(path), sanitize=True, removeHs=False, strictParsing=True)
    if len(supplier) != 1:
        raise ValueError(f'{path}: expected one SDF record')
    mol = supplier[0]
    if mol is None or mol.GetNumConformers() != 1 or not mol.GetConformer().Is3D():
        raise ValueError(f'{path}: expected one readable 3D ligand conformer')
    if any(a.GetNumImplicitHs() or a.GetNumExplicitHs() for a in mol.GetAtoms()):
        raise ValueError(f'{path}: hydrogens must be explicit atoms with coordinates')
    if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise ValueError(f'{path}: ligand has unpaired electrons')
    return mol


def _indexed_species(mol):
    # Preserve input maps, then label every atom on a copy so the comparison also
    # checks indexed connectivity, isotopes, formal charges and stereochemistry.
    maps = tuple(a.GetAtomMapNum() for a in mol.GetAtoms())
    indexed = Chem.Mol(mol)
    for i, atom in enumerate(indexed.GetAtoms(), 1):
        atom.SetAtomMapNum(i)
    return maps, Chem.MolToSmiles(indexed, isomericSmiles=True)


def _ligand_system(mol, label):
    return _system([a.GetAtomicNum() for a in mol.GetAtoms()], mol.GetConformer().GetPositions(),
                   Chem.GetFormalCharge(mol), label)


def read_case(case: dict, base: Path, only_inter: bool):
    """Return P, L2, L3 as (atomic numbers, Cartesian angstroms, integer charge).

    P is the entire selected environment including caps and included cofactors.
    No protonation, pocket extraction, charge inference for P, or optimization
    is performed. Interaction-only scoring neither needs nor reads L3.
    """
    if not isinstance(case, dict):
        raise ValueError('each scoring case must be a mapping')
    allowed = {'id', 'pocket', 'pocket_charge', 'bound_ligand', 'ligand_charge', 'local_ligand'}
    extra = set(case) - allowed
    if extra:
        raise ValueError('unknown case fields: ' + ', '.join(sorted(map(str, extra))))
    if not isinstance(case.get('id'), str) or not case['id'].strip():
        raise ValueError('id must be a non-empty string')
    pocket = _pocket(_path(case, 'pocket', base), _charge(case.get('pocket_charge'), 'pocket_charge'))
    bound = _ligand(_path(case, 'bound_ligand', base))
    l2 = _ligand_system(bound, 'bound_ligand')
    if 'ligand_charge' in case and _charge(case['ligand_charge'], 'ligand_charge') != l2[2]:
        raise ValueError('ligand_charge differs from the bound ligand SDF formal charge')
    if only_inter:
        return pocket, l2, None
    local = _ligand(_path(case, 'local_ligand', base))
    if _indexed_species(bound) != _indexed_species(local):
        raise ValueError('bound_ligand and local_ligand must have the same indexed chemical '
                         'structure, including hydrogens, formal charges and stereochemistry')
    return pocket, l2, _ligand_system(local, 'local_ligand')

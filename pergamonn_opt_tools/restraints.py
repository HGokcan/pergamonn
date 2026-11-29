"""Restraints on internal coordinates (dihedrals, angles, bonds) for the
batched optimizer, and detection of the torsions to restrain.

Conventions (identical to ASE's get_dihedral / get_angle / get_distance):
  dihedral  IUPAC sign, reported in degrees in [0, 360)
  angle     degrees in [0, 180]
  bond      Angstrom
Atom indices are 0-based, in the order of the atoms in the SDF file.

The restraint energy for one coordinate q with target q0 is

    E = 0.5 * k * (d + s)^2,      d = q - q0  (wrapped to [-pi, pi) for dihedrals)

where s is a shift updated between optimization rounds (augmented Lagrangian /
method of multipliers: s <- s + d). With the shift, the restrained coordinate
converges to its target value although k stays moderate. Units of k:
eV/rad^2 for dihedrals and angles, eV/A^2 for bonds.
"""
import math

import numpy as np
import torch

KINDS = ('dihedral', 'angle', 'bond')
N_ATOMS = {'dihedral': 4, 'angle': 3, 'bond': 2}

# key names used in the results for each kind (kept from the original code)
RESULT_KEYS = {'dihedral': ('constrained_dih', 'constrained_dih_values'),
             'angle': ('constrained_ang', 'constrained_ang_values'),
             'bond': ('constrained_bond', 'constrained_bond_values')}


# ---------------------------------------------------------------------------
# internal coordinates (torch) from atom positions
#   p: (..., k, 3) positions of the k atoms of each coordinate  ->  (...)
# A tiny epsilon in the vector norms keeps gradients finite for degenerate
# geometries (e.g. a linear angle); its effect on the values is ~1e-12.
# ---------------------------------------------------------------------------
_EPS2 = 1.0e-24


def _norm(v):
    return torch.sqrt((v * v).sum(-1) + _EPS2)


def dihedral_from_points(p):
    """Dihedral angles in radians, in (-pi, pi], IUPAC sign."""
    b1 = p[..., 1, :] - p[..., 0, :]
    b2 = p[..., 2, :] - p[..., 1, :]
    b3 = p[..., 3, :] - p[..., 2, :]
    n1 = torch.cross(b1, b2, dim=-1)
    n2 = torch.cross(b2, b3, dim=-1)
    y = _norm(b2) * (b1 * n2).sum(-1)
    x = (n1 * n2).sum(-1)
    return torch.atan2(y, x)


def angle_from_points(p):
    """Bond angles in radians, in [0, pi] (atan2 form, stable near 0 and pi)."""
    u = p[..., 0, :] - p[..., 1, :]
    v = p[..., 2, :] - p[..., 1, :]
    return torch.atan2(_norm(torch.cross(u, v, dim=-1)), (u * v).sum(-1))


def bond_from_points(p):
    """Distances in Angstrom."""
    return _norm(p[..., 1, :] - p[..., 0, :])


POINT_FN = {'dihedral': dihedral_from_points, 'angle': angle_from_points, 'bond': bond_from_points}


def _gather(pos, idx):
    b = torch.arange(pos.shape[0], device=pos.device)[:, None, None]
    return pos[b, idx]                      # (B, M, k, 3)


# convenience versions taking (pos (B,N,3), idx (B,M,k)) -> (B,M); used in tests
def dihedrals(pos, idx):
    return dihedral_from_points(_gather(pos, idx))


def angles(pos, idx):
    return angle_from_points(_gather(pos, idx))


def bonds(pos, idx):
    return bond_from_points(_gather(pos, idx))


COORD_FN = {'dihedral': dihedrals, 'angle': angles, 'bond': bonds}


def wrap_angle(x):
    """Wrap radians to [-pi, pi)."""
    return torch.remainder(x + math.pi, 2.0 * math.pi) - math.pi


class RestraintSet:
    """Restraints of one kind for a padded batch of molecules.

    idx_lists: per molecule, a list of index tuples (may be empty)
    pos:       (B, N, 3) float64 starting coordinates; targets are the values
               of the coordinates in these starting structures, unless
    targets:   per molecule, explicit target values (degrees for dihedrals and
               angles, A for bonds), e.g. the grid values of a PES scan.

    Molecules can have different numbers of restraints. Only the real entries
    (mask True) are ever evaluated, so padding never enters a gradient.
    Dense (B, M) arrays hold targets and shifts; padding entries stay 0.
    """

    def __init__(self, kind, idx_lists, pos, k, targets=None):
        if kind not in KINDS:
            raise ValueError(f'unknown restraint kind {kind!r}')
        self.kind = kind
        self.k = float(k)
        n = N_ATOMS[kind]
        B = pos.shape[0]
        M = max([len(l) for l in idx_lists] + [1])
        dev = pos.device
        idx = torch.zeros((B, M, n), dtype=torch.long, device=dev)
        mask = torch.zeros((B, M), dtype=torch.bool, device=dev)
        for i, lst in enumerate(idx_lists):
            if lst:
                idx[i, :len(lst)] = torch.as_tensor(lst, dtype=torch.long, device=dev)
                mask[i, :len(lst)] = True
        self.idx, self.mask = idx, mask
        self.idx_lists = [[list(map(int, t)) for t in l] for l in idx_lists]
        self.target = torch.zeros((B, M), dtype=torch.float64, device=dev)
        self.shift = torch.zeros_like(self.target)
        with torch.no_grad():
            rows = torch.arange(B, device=dev)
            b, m, q = self._values(pos, rows)
            self.target[b, m] = q
        if targets is not None:
            # explicit targets per molecule, in report units: degrees (dihedral, angle) or A (bond)
            for i, vals in enumerate(targets):
                if vals is None:
                    continue
                v = torch.as_tensor(np.asarray(vals, dtype=float), dtype=torch.float64, device=dev)
                if kind != 'bond':
                    v = torch.deg2rad(v)
                if kind == 'dihedral':
                    v = wrap_angle(v)
                self.target[i, :len(v)] = v

    # ------------------------------------------------------------------
    def _values(self, pos_rows, rows):
        """Coordinate values of the real entries of `rows`.

        pos_rows: (n, N, 3) positions of these rows. Returns (b, m, q): local row
        index, restraint slot and value of every real entry.
        """
        mask = self.mask[rows]
        b, m = torch.nonzero(mask, as_tuple=True)
        idx = self.idx[rows][b, m]                         # (K, k)
        p = pos_rows[b[:, None], idx]                      # (K, k, 3)
        return b, m, POINT_FN[self.kind](p)

    def _deviation(self, pos_rows, rows):
        b, m, q = self._values(pos_rows, rows)
        d = q - self.target[rows][b, m]
        if self.kind == 'dihedral':
            d = wrap_angle(d)
        return b, m, d

    def energy(self, pos_rows, rows):
        """Restraint energy (eV) per molecule for the batch rows `rows`."""
        b, m, d = self._deviation(pos_rows, rows)
        e = 0.5 * self.k * (d + self.shift[rows][b, m]) ** 2
        out = torch.zeros(len(rows), dtype=e.dtype, device=e.device)
        return out.index_add(0, b, e)

    def forces(self, pos_rows, rows):
        """Restraint energy and forces (-dE/dx) for rows; pos_rows is (len(rows), N, 3)."""
        x = pos_rows.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            e = self.energy(x, rows)
            if e.requires_grad:
                g = torch.autograd.grad(e.sum(), x)[0]
            else:                                          # no real restraint in these rows
                g = torch.zeros_like(x)
        return e.detach(), -g

    def deviation_rows(self, pos_rows, rows):
        """q - q0 as a dense (n, M) array (radians or Angstrom), 0 for padding."""
        with torch.no_grad():
            b, m, d = self._deviation(pos_rows, rows)
            out = torch.zeros(self.mask[rows].shape, dtype=torch.float64, device=self.mask.device)
            out[b, m] = d.to(torch.float64)
        return out

    def update_shift_rows(self, pos_rows, rows):
        """Augmented-Lagrangian update s <- s + d for rows; returns d."""
        d = self.deviation_rows(pos_rows, rows)
        with torch.no_grad():
            self.shift[rows] = self.shift[rows] + d
        return d

    def constraint_jacobian(self, pos_rows, rows):
        """Deviations q - q0 (n, M) and their gradients dq/dx (n, M, N, 3) for rows.

        Padding entries have zero deviation and zero gradient. Used by the exact
        constraint projection (BatchOptimizer._polish)."""
        x = pos_rows.detach().clone().requires_grad_(True)
        n, M = len(rows), self.mask.shape[1]
        mask = self.mask[rows]
        G = torch.zeros((n, M) + tuple(x.shape[1:]), dtype=torch.float64, device=x.device)
        with torch.enable_grad():
            b, m, d = self._deviation(x, rows)
            dense = torch.zeros((n, M), dtype=torch.float64, device=x.device).index_put((b, m), d.to(torch.float64))
            for j in range(M):
                if mask[:, j].any():
                    G[:, j] = torch.autograd.grad(dense[:, j].sum(), x, retain_graph=True)[0]
        return dense.detach(), G

    # ------------------------------------------------------------------
    def targets_for_report(self, i):
        """Target values of molecule i as in the original results (dihedral 0-360 deg)."""
        n = len(self.idx_lists[i])
        t = self.target[i, :n].cpu().numpy()
        if self.kind == 'dihedral':
            return [float(v) for v in np.degrees(t) % 360.0]
        if self.kind == 'angle':
            return [float(v) for v in np.degrees(t)]
        return [float(v) for v in t]

    def max_abs_deviation(self, pos_rows, rows):
        """Max |q - q0| per row, in degrees (angular) or Angstrom (bond)."""
        d = self.deviation_rows(pos_rows, rows).abs().max(dim=-1)[0]
        return d * (180.0 / math.pi) if self.kind != 'bond' else d


def validate_indices(idx_lists, natoms, kind):
    """Return an error string for the first invalid index tuple, else None."""
    n = N_ATOMS[kind]
    for t in idx_lists:
        if len(t) != n:
            return f'{kind} restraint {list(t)} must have {n} atom indices'
        if len(set(t)) != n:
            return f'{kind} restraint {list(t)} uses an atom twice'
        if min(t) < 0 or max(t) >= natoms:
            return f'{kind} restraint {list(t)} has an index outside 0..{natoms - 1}'
    return None


# ---------------------------------------------------------------------------
# torsions to restrain when no indices are given ("all rotatable torsions")
# ---------------------------------------------------------------------------
def openeye_available():
    try:
        from openeye import oechem
        return bool(oechem.OEChemIsLicensed())
    except Exception:
        return False


def oe_torsions(sdf_path, get_ring=True):
    """OPTIONAL (needs an OpenEye licence; rotor_source: openeye).
    Torsions per molecule (file order) with OpenEye, as in omega_torsions.get_oe_rotors:
    one dihedral per rotatable bond (first neighbour on each side) plus, with
    get_ring, dihedrals of non-aromatic ring atoms so rings keep their shape."""
    import copy
    from openeye import oechem
    ifs = oechem.oemolistream()
    if not ifs.open(str(sdf_path)):
        raise RuntimeError(f'OpenEye cannot open {sdf_path}')
    out = []
    for mol in ifs.GetOEMols():
        dihedrals, rot_bond_3, ring_bonds = [], [], []
        oechem.OEFindRingAtomsAndBonds(mol)
        if get_ring:
            for a1 in mol.GetAtoms():
                if a1.IsInRing() and not a1.IsAromatic():
                    for a2 in [nb for nb in a1.GetAtoms() if nb.IsInRing()]:
                        nb2 = [nb for nb in a2.GetAtoms() if nb.IsInRing() and nb != a1]
                        for a3 in nb2:
                            nb3 = [nb.GetIdx() for nb in a3.GetAtoms() if nb.IsInRing() and nb != a2]
                            if not nb3:
                                continue
                            rd = [a1.GetIdx(), a2.GetIdx(), nb2[0].GetIdx(), nb3[0]]
                            rb1 = [a2.GetIdx(), nb2[0].GetIdx()]
                            rb2 = rb1[::-1]
                            if rb1 not in ring_bonds or rb2 not in ring_bonds:
                                ring_bonds += [rb1, rb2]
                                dihedrals.append(rd)
        for bond in mol.GetBonds():
            if bond.IsRotor():
                a1i, a2i = bond.GetBgnIdx(), bond.GetEndIdx()
                a1, a2 = bond.GetBgn(), bond.GetEnd()
                for nbor in a1.GetAtoms():
                    if nbor.GetIdx() != a2i:
                        d1 = [nbor.GetIdx(), a1i, a2i]
                        if d1 not in rot_bond_3:
                            rot_bond_3.append(d1)
                            for nbor2 in a2.GetAtoms():
                                if nbor2.GetIdx() not in d1:
                                    dihedrals.append(copy.copy(d1) + [nbor2.GetIdx()])
                                    break
        out.append(dihedrals)
    return out


# Rotatable bond: single, not in a ring, neither atom terminal (D1, hydrogens
# count), not next to a triple bond. Amide C-N bonds ARE included (RDKit's
# Lipinski.RotatableBondSmarts excludes amide N-H bonds); with this pattern the
# torsions of the original test runs are reproduced exactly.
ROTATABLE_BOND_SMARTS = '[!D1&!$(*#*)]-&!@[!D1&!$(*#*)]'


def rdkit_torsions(mol, get_hydrogen=False):
    """Torsions to restrain for one RDKit molecule (hydrogens explicit), as in
    restrained_min_performer.get_tors: for every rotatable bond, the dihedrals
    over its heavy-atom neighbours, without duplicates from symmetric terminal
    groups (e.g. both O of a carboxylate) or from rings."""
    from rdkit import Chem
    patt = Chem.MolFromSmarts(ROTATABLE_BOND_SMARTS)
    torsions = []
    for a1, a2 in mol.GetSubstructMatches(patt):
        prev_tor = []
        for i in mol.GetAtomWithIdx(a1).GetNeighbors():
            a1x = i.GetIdx()
            for j in mol.GetAtomWithIdx(a2).GetNeighbors():
                a2x = j.GetIdx()
                if a1x == a2 or a2x == a1:
                    continue
                tor = [a1x, a1, a2, a2x]
                if get_hydrogen:
                    if len(set(tor) & set(prev_tor)) < 3:
                        torsions.append(tor)
                    prev_tor = tor
                    continue
                if any(mol.GetAtomWithIdx(a).GetSymbol() == 'H' for a in tor):
                    continue
                diff1, diff2 = list(set(tor) - set(prev_tor)), list(set(prev_tor) - set(tor))
                is_different = True
                if len(diff1) == 1 and len(diff2) == 1:
                    i1, i2 = diff1[0], diff2[0]
                    if mol.GetAtomWithIdx(i1).GetSymbol() == mol.GetAtomWithIdx(i2).GetSymbol():
                        nb1 = [nb.GetIdx() for nb in mol.GetAtomWithIdx(i1).GetNeighbors()]
                        nb2 = [nb.GetIdx() for nb in mol.GetAtomWithIdx(i2).GetNeighbors()]
                        if len(nb1) == 1 and len(nb2) > len(nb1):
                            torsions = [t for t in torsions if t != prev_tor]
                        elif not set(nb1) - set(nb2):
                            is_different = False
                if is_different:
                    torsions.append(tor)
                prev_tor = tor
    rings = [list(r) for r in mol.GetRingInfo().AtomRings()]
    if rings:
        same = []
        for i in range(len(torsions) - 2):
            t0 = set(torsions[i])
            for t in torsions[i + 1:]:
                d0, d1 = list(t0 - set(t)), list(set(t) - t0)
                if len(d0) == 1 and len(d1) == 1 and any(d0[0] in r and d1[0] in r for r in rings):
                    same.append(t)
        torsions = [t for t in torsions if t not in same]
    return torsions

# ---------------------------------------------------------------------------
# numpy versions (single molecule), used for ASE results and in tests
# ---------------------------------------------------------------------------
def np_coordinate(kind, xyz, t):
    """Value of one internal coordinate: degrees (dihedral 0-360, angle 0-180) or Angstrom."""
    p = np.asarray(xyz, dtype=float)[list(t)]
    if kind == 'dihedral':
        b1, b2, b3 = p[1] - p[0], p[2] - p[1], p[3] - p[2]
        n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
        y = np.linalg.norm(b2) * np.dot(b1, n2)
        return float(np.degrees(np.arctan2(y, np.dot(n1, n2))) % 360.0)
    if kind == 'angle':
        u, v = p[0] - p[1], p[2] - p[1]
        return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v)), np.dot(u, v))))
    return float(np.linalg.norm(p[1] - p[0]))


def np_deviation(kind, value, target):
    """|value - target|, dihedrals wrapped (degrees or Angstrom)."""
    d = value - target
    if kind == 'dihedral':
        d = (d + 180.0) % 360.0 - 180.0
    return abs(d)

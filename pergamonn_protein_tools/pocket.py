"""Protein substructure (pocket) around the ligands: spherical selection and H capping.

Selection (one sphere per ligand file, so every ligand of the file sees the same protein atoms):
  select_pocket(input protein, [all ligands of the file]) fixes the residues once; then
  extract_pocket(minimized protein of a ligand, selection=...) cuts exactly those residues from
  each ligand's minimized protein and caps them in its coordinates.
  P1, P2  = min / max x, y, z over all atoms of all ligands (the ligand box)
  centre  = (P1 + P2) / 2
  d       = |P2 - P1| / 2            distance from the centre to the far-out corners
  R       = rcut + d                 rcut default 8 A
  A residue is selected when any of its atoms is within R of the centre.

Then, along each chain (sequence neighbours are found from the peptide bonds, not from the
residue numbers):
  * every selected segment is extended by `extend` residues on each side (default 1), so a
    selected residue never ends at a cut;
  * gaps of at most `fill_gap` unselected residues between selected ones are filled (default 3).

Capping: every covalent bond between a selected and an unselected atom (peptide C-N, a
disulfide S-S, a link to a cofactor) is cut and the kept atom gets a hydrogen on the bond
vector, as a QM/MM link atom:
    H = X + d_XH * (Y - X) / |Y - X|      X kept, Y removed
    d_XH = 1.09 (C), 1.01 (N), 1.34 (S), 0.96 (O) A
Caps are neutral (aldehyde at a C-side cut, NH2 at an N-side cut, SH at a cut disulfide), so
the charge of the substructure is the sum of the charges of the selected residues.

Everything is done on arrays in memory. Each cap is stored inside the residue of its kept atom,
right after that residue's atoms, so the arrays (what the NNP gets) and the PDB written from
them have the same, correct order; the PDB is written once.
"""
from dataclasses import dataclass, field

import numpy as np

from pergamonn_utilities.units import NM2ANGSTROM

# X-H bond lengths (A) of the cap hydrogens, by the element of the kept atom
CAP_BOND = {'C': 1.09, 'N': 1.01, 'S': 1.34, 'O': 0.96}
# covalent radii (A) used to find the bonds between residues (Cordero et al. 2008)
COV_RADII = {'H': 0.31, 'C': 0.76, 'N': 0.71, 'O': 0.66, 'S': 1.05, 'P': 1.07, 'F': 0.57,
             'CL': 1.02, 'BR': 1.20, 'I': 1.39, 'SE': 1.20, 'B': 0.84, 'SI': 1.11, 'FE': 1.32,
             'ZN': 1.22, 'MG': 1.41, 'CA': 1.76, 'MN': 1.39, 'CU': 1.32, 'CO': 1.26, 'NI': 1.24,
             'NA': 1.66, 'K': 2.03}
BOND_TOL = 0.45                       # A added to the sum of the covalent radii
METALS = {'NA', 'K', 'MG', 'CA', 'ZN', 'FE', 'MN', 'CU', 'CO', 'NI', 'LI', 'CD', 'HG'}
ION_CHARGE = {'NA': 1, 'K': 1, 'LI': 1, 'CL': -1, 'BR': -1, 'I': -1, 'F': -1, 'MG': 2,
              'CA': 2, 'ZN': 2, 'MN': 2, 'CU': 2, 'CO': 2, 'NI': 2, 'CD': 2, 'FE': 2}
WATER = {'HOH', 'WAT', 'H2O', 'TIP3', 'SOL'}
# protein residue names, protonation and terminal variants included (pergamonn_mm.complex_min
# imports this set, so the MM step and the pocket agree on what a protein residue is)
AMINO = {'ALA', 'ARG', 'AR0', 'ARN', 'ASN', 'ASP', 'ASH', 'CYS', 'CYX', 'CYM', 'GLN', 'GLU',
         'GLH', 'GLY', 'HIS', 'HID', 'HIE', 'HIP', 'HSD', 'HSE', 'HSP', 'ILE', 'LEU', 'LYS',
         'LYN', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'TYM', 'VAL', 'ACE', 'NME'}
ATOMIC_NUMBER = {'H': 1, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'NA': 11, 'MG': 12, 'SI': 14,
                 'P': 15, 'S': 16, 'CL': 17, 'K': 19, 'CA': 20, 'MN': 25, 'FE': 26, 'CO': 27,
                 'NI': 28, 'CU': 29, 'ZN': 30, 'SE': 34, 'BR': 35, 'I': 53}


class PocketError(ValueError):
    """The structure cannot be cut or its charge cannot be determined."""


# ---------------------------------------------------------------------------------------------
# a structure as arrays
# ---------------------------------------------------------------------------------------------
@dataclass
class Structure:
    """Atoms as arrays, in file order. res_index[i] is the residue of atom i."""
    record: list                 # 'ATOM' / 'HETATM'
    name: list                   # atom names
    resname: list
    chain: list
    resseq: list                 # int
    icode: list
    element: list                # upper case, e.g. 'C', 'CL'
    xyz: np.ndarray              # (N, 3) A
    res_index: np.ndarray = None # (N,) int
    residues: list = field(default_factory=list)   # [(chain, resseq, icode, resname, [atom idx])]
    source: list = None          # index of the atom in the parent structure (-1 for caps)

    def __len__(self):
        return len(self.name)

    @property
    def numbers(self):
        return np.array([ATOMIC_NUMBER.get(e, 0) for e in self.element], dtype=np.int64)

    def build_residues(self):
        res, idx, key0 = [], [], None
        for i in range(len(self.name)):
            key = (self.chain[i], self.resseq[i], self.icode[i], self.resname[i])
            if key != key0:
                res.append([*key, []])
                key0 = key
            res[-1][4].append(i)
            idx.append(len(res) - 1)
        self.residues = [tuple(r) for r in res]
        self.res_index = np.array(idx, dtype=np.int64)
        return self


def _element(line, name):
    el = line[76:78].strip().upper() if len(line) >= 78 else ''
    if el:
        return el
    nm = name.strip().upper().lstrip('0123456789')
    if nm[:2] in COV_RADII and nm[:2] not in ('CA', 'CD', 'NE', 'HG', 'CB', 'CG', 'NH', 'ND'):
        return nm[:2]
    return nm[:1]


def read_pdb(path_or_lines):
    """ATOM / HETATM records of a PDB file (first model, first altloc) as a Structure."""
    lines = path_or_lines
    if isinstance(path_or_lines, str):
        with open(path_or_lines) as fh:
            lines = fh.readlines()
    rec, name, resn, ch, seq, ic, el, xyz = [], [], [], [], [], [], [], []
    for line in lines:
        if line.startswith('ENDMDL'):
            break
        if not (line.startswith('ATOM') or line.startswith('HETATM')):
            continue
        if line[16] not in (' ', 'A', '1'):
            continue                                   # alternate locations other than the first
        nm = line[12:16]
        rec.append(line[:6].strip())
        name.append(nm.strip())
        resn.append(line[17:21].strip())
        ch.append(line[21])
        seq.append(int(line[22:26]))
        ic.append(line[26].strip())
        el.append(_element(line, nm))
        xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    if not name:
        raise PocketError('no ATOM / HETATM records read')
    return Structure(rec, name, resn, ch, seq, ic, el, np.array(xyz, dtype=float)).build_residues()


def structure_from_openmm(topology, positions, protein_names=None):
    """Structure from an OpenMM topology and positions (Quantity or array in nm), in memory: no
    PDB is written or read. Residues whose name is not in protein_names are HETATM records."""
    try:
        from openmm import unit
        xyz = np.asarray(positions.value_in_unit(unit.angstrom), dtype=float)
    except AttributeError:
        xyz = np.asarray(positions, dtype=float) * NM2ANGSTROM
    rec, name, resn, ch, seq, ic, el = [], [], [], [], [], [], []
    for res in topology.residues():
        hetero = protein_names is not None and res.name.upper() not in protein_names
        for a in res.atoms():
            rec.append('HETATM' if hetero else 'ATOM')
            name.append(a.name)
            resn.append(res.name)
            ch.append(res.chain.id[:1] if res.chain.id else ' ')
            seq.append(int(res.id))
            ic.append((res.insertionCode or '').strip())
            el.append(a.element.symbol.upper() if a.element is not None else '')
    return Structure(rec, name, resn, ch, seq, ic, el, xyz[[a.index for a in topology.atoms()]]
                     ).build_residues()


# ---------------------------------------------------------------------------------------------
# bonds between residues
# ---------------------------------------------------------------------------------------------
def inter_residue_bonds(s):
    """Covalent bonds between heavy atoms of different residues, from distances:
    d <= r_cov(a) + r_cov(b) + BOND_TOL. Metal ions and waters are never bonded (they are kept
    or dropped as whole residues)."""
    from scipy.spatial import cKDTree
    heavy = [i for i, e in enumerate(s.element)
             if e != 'H' and e not in METALS and s.resname[i] not in WATER]
    heavy = np.array(heavy, dtype=np.int64)
    if len(heavy) < 2:
        return []
    tree = cKDTree(s.xyz[heavy])
    pairs = tree.query_pairs(2 * max(COV_RADII.values()) + BOND_TOL, output_type='ndarray')
    bonds = []
    for a, b in pairs:
        i, j = int(heavy[a]), int(heavy[b])
        if s.res_index[i] == s.res_index[j]:
            continue
        cut = COV_RADII.get(s.element[i], 0.77) + COV_RADII.get(s.element[j], 0.77) + BOND_TOL
        if np.linalg.norm(s.xyz[i] - s.xyz[j]) <= cut:
            bonds.append((i, j) if i < j else (j, i))
    return sorted(bonds)


def _atom(s, r, name):
    for i in s.residues[r][4]:
        if s.name[i] == name:
            return i
    return None


def chain_segments(s, bonds):
    """Lists of residue indices linked by peptide bonds C(i)-N(i+1), in sequence order."""
    nxt, prv = {}, {}
    for i, j in bonds:
        for a, b in ((i, j), (j, i)):
            if s.name[a] == 'C' and s.name[b] == 'N':
                ra, rb = int(s.res_index[a]), int(s.res_index[b])
                nxt[ra], prv[rb] = rb, ra
    segs = []
    for r in range(len(s.residues)):
        if r in prv:
            continue
        seg = [r]
        while seg[-1] in nxt:
            seg.append(nxt[seg[-1]])
        segs.append(seg)
    return segs


# ---------------------------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------------------------
def ligand_sphere(lig_xyz, rcut=8.0):
    """(centre, R, d, P1, P2) of the sphere around all ligand atoms (array (M, 3) or list of
    arrays, one per ligand)."""
    xyz = np.vstack([np.asarray(x, dtype=float).reshape(-1, 3) for x in
                     (lig_xyz if isinstance(lig_xyz, (list, tuple)) else [lig_xyz])])
    p1, p2 = xyz.min(0), xyz.max(0)
    centre = (p1 + p2) / 2
    d = float(np.linalg.norm(p2 - p1) / 2)
    return centre, float(rcut) + d, d, p1, p2


def select_residues(s, centre, radius, bonds=None, extend=1, fill_gap=3, keep_water=False):
    """Residue indices of the pocket: residues with an atom within radius of centre, then
    segments extended by `extend` residues and gaps <= fill_gap filled, along each chain."""
    dist = np.linalg.norm(s.xyz - centre, axis=1)
    inside = set(int(r) for r in np.unique(s.res_index[dist <= radius]))
    if not keep_water:
        inside = {r for r in inside if s.residues[r][3] not in WATER}
    direct = set(inside)
    bonds = inter_residue_bonds(s) if bonds is None else bonds
    for seg in chain_segments(s, bonds):
        pos = [k for k, r in enumerate(seg) if r in inside]
        if not pos:
            continue
        add = set()
        for k in pos:                                   # extend each selected residue's segment
            for e in range(1, extend + 1):
                for kk in (k - e, k + e):
                    if 0 <= kk < len(seg):
                        add.add(seg[kk])
        inside |= add
        pos = sorted(k for k, r in enumerate(seg) if r in inside)
        for a, b in zip(pos, pos[1:]):                  # fill short gaps
            if 1 < b - a <= fill_gap + 1:
                inside.update(seg[a + 1:b])
    return sorted(inside), sorted(direct)


def bonded_neighbours(s):
    """{atom index: [bonded atom indices]} from distances, hydrogens included."""
    from scipy.spatial import cKDTree
    out = {i: [] for i in range(len(s))}
    keep = [i for i, e in enumerate(s.element) if e not in METALS and s.resname[i] not in WATER]
    if len(keep) < 2:
        return out
    idx = np.array(keep, dtype=np.int64)
    tree = cKDTree(s.xyz[idx])
    rmax = 2 * max(COV_RADII.values()) + BOND_TOL
    for a, b in tree.query_pairs(rmax, output_type='ndarray'):
        i, j = int(idx[a]), int(idx[b])
        cut = COV_RADII.get(s.element[i], 0.77) + COV_RADII.get(s.element[j], 0.77) + BOND_TOL
        if np.linalg.norm(s.xyz[i] - s.xyz[j]) <= cut:
            out[i].append(j)
            out[j].append(i)
    return out


def open_backbone(s):
    """Backbone N and C atoms of protein residues whose peptide neighbour is missing.

    A pocket that was cut by hand has dangling backbone atoms: the N of the first residue of a
    fragment lost the C before it, the C of the last one lost the N after it. Both end up with
    two bonds instead of three, which is what this looks for, so a fragment that is already
    capped -- an extra H on the N or the C, or an ACE / NME residue next to it -- is not
    reported. Returns [(atom index, element)]."""
    nb = bonded_neighbours(s)
    out = []
    for i, nm in enumerate(s.name):
        if s.resname[i].strip().upper() not in AMINO or nm.strip() not in ('N', 'C'):
            continue
        if len(nb[i]) < 3:
            out.append((i, s.element[i]))
    return out


def cap_structure(s, atoms=None):
    """A copy of `s` with one H added to every open backbone atom (open_backbone).

    The H sits where the missing atom was, estimated as the direction opposite the atom's
    other bonds, at the X-H distance of CAP_BOND (N-H 1.01 A, C-H 1.09 A). Returns
    (structure, caps) with caps = [(index in the new structure, residue text)]; an empty list
    means the input needed nothing."""
    todo = open_backbone(s) if atoms is None else atoms
    if not todo:
        return s, []
    nb = bonded_neighbours(s)
    add = {}
    for i, el in todo:
        if el not in CAP_BOND:
            raise PocketError(f'cannot cap {s.name[i]} of {s.resname[i]} '
                              f'{s.chain[i]}{s.resseq[i]}{s.icode[i]}: no X-H distance for {el}')
        if nb[i]:
            v = -sum((s.xyz[j] - s.xyz[i]) / np.linalg.norm(s.xyz[j] - s.xyz[i]) for j in nb[i])
            n = np.linalg.norm(v)
            v = v / n if n > 1e-6 else np.array([0.0, 0.0, 1.0])
        else:
            v = np.array([0.0, 0.0, 1.0])
        add.setdefault(int(s.res_index[i]), []).append((i, el, s.xyz[i] + CAP_BOND[el] * v))

    rec, name, resn, ch, seq, ic, el_, xyz, src, caps = [], [], [], [], [], [], [], [], [], []
    for r, (chain, rs, icode, rname, atoms_of_r) in enumerate(s.residues):
        used = {s.name[i].strip() for i in atoms_of_r}
        for i in atoms_of_r:
            rec.append(s.record[i]); name.append(s.name[i]); resn.append(rname); ch.append(chain)
            seq.append(rs); ic.append(icode); el_.append(s.element[i]); xyz.append(s.xyz[i])
            src.append(i)
        for i, e, h in add.get(r, []):
            base, k = 'HX' + e[0], 2
            nm = base
            while nm in used:
                nm, k = f'{base}{k}', k + 1
            used.add(nm)
            rec.append(s.record[i]); name.append(nm); resn.append(rname); ch.append(chain)
            seq.append(rs); ic.append(icode); el_.append('H'); xyz.append(h); src.append(-1)
            caps.append((len(name) - 1, f'{s.name[i].strip()} of {rname} {chain}{rs}{icode}'))
    sub = Structure(rec, name, resn, ch, seq, ic, el_, np.array(xyz, dtype=float),
                    source=src).build_residues()
    return sub, caps


# ---------------------------------------------------------------------------------------------
# charges of residues
# ---------------------------------------------------------------------------------------------
# The titratable side chains, identified by their own heavy atoms and not by the residue name:
# a pocket prepared by hand often keeps the name HIS where the hydrogens say HID, HIE or HIP, and
# the same happens with ASP/ASH, GLU/GLH, LYS/LYN, CYS/CYM, ARG/AR0 and TYR/TYM. Each entry is
#   (kind, heavy atoms that identify the side chain, hydrogens of the protonated state, charge
#    of the protonated state, charge without those hydrogens, name of each state)
# and the state is decided by the hydrogens that are actually there (Amber naming; the CHARMM
# names HSD / HSE / HSP, AR0 and TYM are understood as well).
#
#   ASP  OD1 + OD2 carboxylate       HD1 or HD2 -> ASH 0,   else ASP -1
#   GLU  OE1 + OE2 carboxylate       HE1 or HE2 -> GLH 0,   else GLU -1
#   HIS  ND1 + CE1 + NE2 + CD2 ring  HD1 and HE2 -> HIP +1, HD1 -> HID 0, HE2 -> HIE 0
#   LYS  NZ ammonium                 HZ1 + HZ2 + HZ3 -> LYS +1, two of them -> LYN 0
#   ARG  NE + CZ + NH1 + NH2         HE + HH11 + HH12 + HH21 + HH22 -> ARG +1, one missing -> AR0 0
#   CYS  SG thiol                    HG -> CYS 0, no HG in a disulfide -> CYX 0, otherwise CYM -1
#   TYR  CZ + OH phenol              HH -> TYR 0, else TYM -1
#   SER  OG hydroxyl                 HG -> SER 0, else -1 (deprotonated serine)
#   THR  OG1 hydroxyl                HG1 -> THR 0, else -1 (deprotonated threonine)
TITRATABLE = (
    # kind   heavy atoms              protonating H                                  qH  q-  states
    ('HIS', {'ND1', 'CE1', 'NE2', 'CD2'}, ({'HD1', 'HE2'},),                          1, 0,
     ('HIP', 'HIS')),
    ('ASP', {'OD1', 'OD2'},               ({'HD1'}, {'HD2'}),                          0, -1,
     ('ASH', 'ASP')),
    ('GLU', {'OE1', 'OE2'},               ({'HE1'}, {'HE2'}),                          0, -1,
     ('GLH', 'GLU')),
    ('ARG', {'NE', 'CZ', 'NH1', 'NH2'},   ({'HE', 'HH11', 'HH12', 'HH21', 'HH22'},),   1, 0,
     ('ARG', 'AR0')),
    ('LYS', {'NZ'},                       ({'HZ1', 'HZ2', 'HZ3'},),                    1, 0,
     ('LYS', 'LYN')),
    ('CYS', {'SG'},                       ({'HG'},),                                   0, -1,
     ('CYS', 'CYM')),
    ('TYR', {'CZ', 'OH'},                 ({'HH'},),                                   0, -1,
     ('TYR', 'TYM')),
    ('SER', {'OG'},                       ({'HG'},),                                   0, -1,
     ('SER', 'SER(-)')),
    ('THR', {'OG1'},                      ({'HG1'},),                                  0, -1,
     ('THR', 'THR(-)')),
)
# the HIS state when only one of HD1 / HE2 is there (neutral either way, but the name differs)
HIS_SINGLE = {'HD1': 'HID', 'HE2': 'HIE'}
# residue names of the states above, so a file that already uses them is not called unknown
TITRATABLE_NAMES = {'ASP', 'ASH', 'GLU', 'GLH', 'HIS', 'HID', 'HIE', 'HIP', 'HSD', 'HSE', 'HSP',
                    'LYS', 'LYN', 'ARG', 'AR0', 'ARN', 'CYS', 'CYM', 'CYX', 'TYR', 'TYM',
                    'SER', 'THR'}


def residue_state(s, r, ss_bonded=False):
    """(state, charge) of residue r, read from its atoms: the protonation state the hydrogens
    show (HIP, HIE, ASH, AR0, CYM, ...) and the formal charge that goes with it.

    The residue name is not trusted for the protonation state -- a hand-prepared pocket keeps
    HIS for HID, HIE and HIP alike -- so the side chain decides (see TITRATABLE). The name is
    still what identifies waters, ions and anything PERGAMONN does not know. Termini count on
    top of the side chain: an N-terminal nitrogen with three hydrogens (H1 / H2 / H3) is +1, a
    C-terminal OXT without HXT is -1. The state is None for a residue with no titratable side
    chain."""
    chain, seq, ic, resn, atoms = s.residues[r]
    names = {s.name[i] for i in atoms}
    rn = resn.strip().upper()
    if rn in WATER:
        return None, 0
    if len(atoms) == 1 and s.element[atoms[0]] in ION_CHARGE:
        return None, ION_CHARGE[s.element[atoms[0]]]
    # the name says whether this is an amino acid at all (a cofactor or a ligand residue has to
    # be declared with residue_charges); the atoms then say which protonation state it is in
    if rn not in AMINO and rn not in TITRATABLE_NAMES and rn not in STANDARD_NEUTRAL:
        raise PocketError(f'unknown residue {resn} {chain}{seq}{ic}: give its charge with '
                          f'residue_charges')
    q = 0
    if {'H1', 'H2', 'H3'} <= names or {'HN1', 'HN2', 'HN3'} <= names:
        q += 1                                     # N-terminal ammonium
    if 'OXT' in names and 'HXT' not in names:
        q -= 1                                     # C-terminal carboxylate
    for kind, heavy, protonated, q_h, q_deprot, (name_h, name_deprot) in TITRATABLE:
        if not heavy <= names:
            continue
        if any(h <= names for h in protonated):
            return name_h, q + q_h
        if kind == 'HIS':                          # neutral: whichever nitrogen carries the H
            for h, state in HIS_SINGLE.items():
                if h in names:
                    return state, q
            return 'HIS(0H)', q                    # no HD1 and no HE2: the ring has no H at all
        if kind == 'CYS' and ss_bonded:
            return 'CYX', q                        # in a disulfide: neutral without HG
        return name_deprot, q + q_deprot
    return None, q


def residue_charge(s, r, ss_bonded=False):
    """Formal charge of residue r, from its atoms (see residue_state)."""
    return residue_state(s, r, ss_bonded=ss_bonded)[1]


def derived_charge(s, skip=(), ss_bonded=None):
    """(total charge, [(label, residue name, state)]) of a whole structure, read from its atoms.

    skip: residue indices left out of the sum (a declared cofactor, say). ss_bonded: the residue
    indices in a disulfide, computed here when not given. The second return value lists the
    titratable residues whose protonation state does not match their residue name (HIS that is
    really HIP, ARG that is really AR0, ...), for the log."""
    if ss_bonded is None:
        ss_bonded = set()
        for i, j in inter_residue_bonds(s):
            if s.element[i] == 'S' and s.element[j] == 'S':
                ss_bonded.update((int(s.res_index[i]), int(s.res_index[j])))
    total, odd = 0, []
    for r, (chain, seq, ic, resn, _atoms) in enumerate(s.residues):
        if r in skip:
            continue
        state, q = residue_state(s, r, ss_bonded=r in ss_bonded)
        total += q
        rn = resn.strip().upper()
        if state is not None and state != rn:
            label = f'{chain}:{seq}{ic}'.strip() if chain else f'{seq}{ic}'.strip()
            odd.append((label, rn, state))
    return total, odd


def state_text(odd, limit=12):
    """'HIS 18 -> HIP, ARG 63 -> AR0 ... (14 in all)' for the log."""
    shown = [f'{rn} {label} -> {state}' for label, rn, state in odd[:limit]]
    return ', '.join(shown) + (f' ... ({len(odd)} in all)' if len(odd) > limit else '')


STANDARD_NEUTRAL = {'ALA', 'ASN', 'GLN', 'GLY', 'ILE', 'LEU', 'MET', 'PHE', 'PRO', 'SER', 'THR',
                    'TRP', 'TYR', 'VAL', 'ACE', 'NME', 'NMA'}


# ---------------------------------------------------------------------------------------------
# the pocket
# ---------------------------------------------------------------------------------------------
@dataclass
class Pocket:
    structure: Structure            # the capped substructure (arrays, PDB order)
    charge: int
    residues: list                  # [(chain, resseq, icode, resname)] selected
    caps: list                      # [(atom index in structure, kept atom index in parent,
                                    #   removed atom index in parent)]
    centre: np.ndarray
    radius: float
    d: float
    rcut: float
    n_direct: int                   # residues inside the sphere before extension / gap filling

    @property
    def xyz(self):
        return self.structure.xyz

    @property
    def numbers(self):
        return self.structure.numbers

    def summary(self):
        return {'rcut_A': self.rcut, 'd_A': self.d, 'R_sphere_A': self.radius,
                'centre': [float(x) for x in self.centre], 'n_residues': len(self.residues),
                'n_residues_in_sphere': self.n_direct, 'n_atoms': len(self.structure),
                'n_caps': len(self.caps), 'charge': self.charge}


@dataclass
class PocketSelection:
    """The residues of a pocket, fixed once per protein and ligand file, so that every ligand of
    the file gets exactly the same protein atoms (in its own minimized coordinates)."""
    keys: list                      # [(chain, resseq, icode)] in protein order
    centre: np.ndarray
    radius: float
    d: float
    rcut: float
    n_direct: int


def select_pocket(protein, lig_xyz, rcut=8.0, extend=1, fill_gap=3, keep_water=False):
    """One selection for all ligands of a file: the box over ALL their atoms (a list of arrays,
    one per ligand, normally the input poses), its sphere, and the residues of `protein` (the
    input protein) inside it, extended and gap-filled along the chains."""
    s = read_pdb(protein) if isinstance(protein, str) else protein
    centre, radius, d, _, _ = ligand_sphere(lig_xyz, rcut)
    sel, direct = select_residues(s, centre, radius, inter_residue_bonds(s), extend, fill_gap,
                                  keep_water)
    return PocketSelection([tuple(s.residues[r][:3]) for r in sel], centre, radius, d,
                           float(rcut), len(direct))


def extract_pocket(protein, lig_xyz=None, rcut=8.0, extend=1, fill_gap=3, keep_water=False,
                   residue_charges=None, selection=None):
    """Capped substructure of `protein` (Structure or PDB path).

    selection: a PocketSelection from select_pocket (the residues fixed for all ligands of the
    file); the same residues are cut from this structure, e.g. the minimized protein of one
    ligand, and capped in its own coordinates. A selected residue missing from the structure is
    an error. Without selection, the residues are selected here from lig_xyz (one ligand or a
    list of ligands). A selection whose radius / d / rcut are None (a list of residues given by
    hand) is cut just the same, and those values stay None in the pocket.
    residue_charges: optional {(chain, resseq, icode): charge} for residues the name rules do
    not cover (cofactors), or to check them (e.g. from the MM system)."""
    s = read_pdb(protein) if isinstance(protein, str) else protein
    bonds = inter_residue_bonds(s)
    if selection is None:
        if lig_xyz is None:
            raise PocketError('give lig_xyz or a selection')
        centre, radius, d, _, _ = ligand_sphere(lig_xyz, rcut)
        sel, direct = select_residues(s, centre, radius, bonds, extend, fill_gap, keep_water)
        n_direct = len(direct)
    else:
        index = {tuple(res[:3]): r for r, res in enumerate(s.residues)}
        missing = [k for k in selection.keys if k not in index]
        if missing:
            raise PocketError(f'selected residues not in this structure: {missing[:5]}'
                              f'{" ..." if len(missing) > 5 else ""}')
        sel = sorted(index[k] for k in selection.keys)
        centre, radius, d, rcut = selection.centre, selection.radius, selection.d, selection.rcut
        n_direct = selection.n_direct
    selset = set(sel)
    ss = set()
    for i, j in bonds:
        if s.element[i] == 'S' and s.element[j] == 'S':
            ss.update((int(s.res_index[i]), int(s.res_index[j])))

    # cuts: bonds with one atom kept
    cuts = {}
    for i, j in bonds:
        ri, rj = int(s.res_index[i]), int(s.res_index[j])
        if (ri in selset) != (rj in selset):
            keep, gone = (i, j) if ri in selset else (j, i)
            cuts.setdefault(int(s.res_index[keep]), []).append((keep, gone))

    rec, name, resn, ch, seq, ic, el, xyz, src, caps = [], [], [], [], [], [], [], [], [], []
    charge = 0
    for r in sel:
        chain, rs, icode, rname, atoms = s.residues[r]
        for i in atoms:
            rec.append(s.record[i]); name.append(s.name[i]); resn.append(rname); ch.append(chain)
            seq.append(rs); ic.append(icode); el.append(s.element[i]); xyz.append(s.xyz[i])
            src.append(i)
        used = {s.name[i] for i in atoms}
        for keep, gone in cuts.get(r, []):
            ek = s.element[keep]
            if ek not in CAP_BOND:
                raise PocketError(f'cannot cap a cut bond on {ek} ({s.name[keep]} of {rname} '
                                  f'{chain}{rs}{icode}); change rcut so the bond is not cut')
            v = s.xyz[gone] - s.xyz[keep]
            h = s.xyz[keep] + CAP_BOND[ek] * v / np.linalg.norm(v)
            base = 'HX' + ek[0]
            nm, k = base, 2
            while nm in used:
                nm, k = f'{base}{k}', k + 1
            used.add(nm)
            caps.append((len(name), int(keep), int(gone)))
            rec.append(s.record[keep]); name.append(nm); resn.append(rname); ch.append(chain)
            seq.append(rs); ic.append(icode); el.append('H'); xyz.append(h); src.append(-1)
        key = (chain, rs, icode)
        if residue_charges and key in residue_charges:
            q = int(residue_charges[key])
        else:
            q = residue_charge(s, r, ss_bonded=r in ss)
        charge += q

    sub = Structure(rec, name, resn, ch, seq, ic, el, np.array(xyz, dtype=float),
                    source=src).build_residues()
    # radius / d / rcut are None for a selection that was given as a list of residues
    # (--calc binding, perform_mm_min: False): there is no sphere to report
    return Pocket(sub, charge, [tuple(s.residues[r][:4]) for r in sel], caps, centre, radius,
                  d, None if rcut is None else float(rcut), n_direct)


# ---------------------------------------------------------------------------------------------
# PDB output
# ---------------------------------------------------------------------------------------------
def _pdb_name(name, element):
    if len(name) >= 4 or len(element) == 2:
        return f'{name:<4s}'
    return f' {name:<3s}'


def pdb_lines(s, remarks=None):
    out = [f'REMARK   1 {r}\n' for r in (remarks or [])]
    prev_chain = None
    serial = 0
    for i in range(len(s)):
        if prev_chain is not None and s.chain[i] != prev_chain:
            out.append('TER\n')
        prev_chain = s.chain[i]
        serial += 1
        x, y, z = s.xyz[i]
        out.append(f'{s.record[i]:<6s}{serial % 100000:5d} {_pdb_name(s.name[i], s.element[i])}'
                   f' {s.resname[i]:>3s} {s.chain[i]:1s}{s.resseq[i]:4d}{s.icode[i]:1s}   '
                   f'{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}          {s.element[i]:>2s}\n')
    out.append('END\n')
    return out


def write_pdb(s, path, remarks=None):
    with open(path, 'w') as fh:
        fh.writelines(pdb_lines(s, remarks))
    return path

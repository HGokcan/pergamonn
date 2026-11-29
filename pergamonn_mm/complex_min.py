"""MM minimization of protein-ligand complexes with OpenMM (the first step of --calc binding).

For every ligand of an SDF file, the complex of the protein (PDB) and that ligand is built and
minimized in OpenMM; the minimized protein (PDB) and ligand (SDF) are written for the NNP steps.

Protein
  * Read with OpenMM's PDBFile; disulfide bonds are found from the SG-SG distances.
  * Protonation states are taken from the hydrogens of the input (the protein must be
    protonated): OpenMM matches every residue to the force-field template with the same atoms,
    so HID / HIE / HIP, ASH, GLH, LYN, CYX and CYM (deprotonated Cys) follow from the hydrogens
    that are present; no residue is renamed and no hydrogen is deleted or rebuilt. The states
    found are reported in the log.
  * The protein is used as it is: chain ends must be NH3+ / COO- or ACE / NME caps (also at
    chain breaks); other forms (an NH2 or an aldehyde left by truncation) stop the run.
  * Force field: Amber ff14SB (default) or ff19SB.
  * Hetero groups of the PDB: waters are removed (kept with keep_water: True); monatomic
    ions are kept with the Amber ion parameters; every other hetero group (cofactor, metal
    complex, additive) must be given with cofactor_sdf: an SDF with its hydrogens (the
    protonation state to use) and the coordinates of the PDB. It is matched to the PDB residue
    by its heavy atoms and replaced by the SDF molecule (charges and force field as the ligand).
    A hetero group without an SDF stops the run, so no protonation state is ever guessed.
Ligand (and cofactors)
  * Read with RDKit from the SDF (bond orders, formal charges, explicit hydrogens).
  * Partial charges: NAGL, then AM1-BCC with antechamber if NAGL fails (charges.py).
  * Force field: GAFF 2.11 (default) or an OpenFF force field (e.g. openff-2.2.1, Sage), through
    openmmforcefields; the charges above are used as they are (no sqm unless NAGL failed).
  * One force field and template generator per protein, in memory: each unique molecule is
    typed once per run (GAFF: antechamber / parmchk2) and reused, without files.
Minimization
  * Implicit solvent (default OBC2; HCT, OBC1, GBn, GBn2) or vacuum, no cutoff, no constraints.
  * Harmonic positional restraints, E = k |r - r0|^2 with k = 100 kJ/mol/nm^2 (as the original
    code), on the protein backbone (CA, C, N, O; default), on all protein heavy atoms, or none.
  * OpenMM L-BFGS (LocalEnergyMinimizer) to `tolerance` (kJ/mol/nm) or `nsteps` iterations.
  * Platform (device): auto (default) takes the fastest that works, CUDA > HIP > Metal >
    OpenCL > CPU; gpu takes the first GPU platform that works; cuda / opencl / metal / hip / cpu
    ask for one. gpuid is the GPU number (default: OpenMM picks the best device), precision (single | mixed | double) the GPU precision
    (default mixed; a GPU without double-precision support, such as Apple GPUs through OpenCL,
    falls back to single, and the log says so; double is never lowered). On Apple silicon
    OpenMM's GPU platform is OpenCL (Metal with the openmm-metal plugin). The platform used is
    reported for every ligand.
  * Reported MM energies exclude the restraint energy.
"""
import os
import sys
from dataclasses import dataclass, field

import numpy as np

from pergamonn_mm.charges import DEFAULT_METHODS, assign_charges

WATER_NAMES = {'HOH', 'WAT', 'H2O', 'TIP3', 'SOL'}
ION_NAMES = {'NA', 'K', 'CL', 'MG', 'CA', 'ZN', 'MN', 'LI', 'RB', 'CS', 'F', 'BR', 'I', 'CU',
             'FE', 'CO', 'NI', 'CD', 'SR', 'BA'}
PROTEIN_FF = {'ff14sb': 'amber14/protein.ff14SB.xml', 'ff19sb': 'amber/protein.ff19SB.xml'}
IMPLICIT = {'hct': 'implicit/hct.xml', 'obc1': 'implicit/obc1.xml', 'obc2': 'implicit/obc2.xml',
            'gbn': 'implicit/gbn.xml', 'gbn2': 'implicit/gbn2.xml'}
RESTRAIN = ('backbone', 'heavy', 'none')
BACKBONE = {'CA', 'C', 'N', 'O'}
AMINO = {'ALA', 'ARG', 'ASN', 'ASP', 'ASH', 'CYS', 'CYX', 'CYM', 'GLN', 'GLU', 'GLH', 'GLY',
         'HIS', 'HID', 'HIE', 'HIP', 'ILE', 'LEU', 'LYS', 'LYN', 'MET', 'PHE', 'PRO', 'SER',
         'THR', 'TRP', 'TYR', 'VAL', 'ACE', 'NME'}


# device -> OpenMM platforms to try, in order
DEVICES = {'auto': ('CUDA', 'HIP', 'Metal', 'OpenCL', 'CPU'),
           'gpu': ('CUDA', 'HIP', 'Metal', 'OpenCL'),
           'cuda': ('CUDA',), 'hip': ('HIP',), 'opencl': ('OpenCL',), 'metal': ('Metal',),
           'cpu': ('CPU',)}


def available_platforms():
    import openmm
    return [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]


def _prop(ctx, name):
    try:
        return ctx.getPlatform().getPropertyValue(ctx, name)
    except Exception:                                  # noqa: BLE001 (not all platforms have it)
        return ''


def make_context(system, positions, device='auto', gpuid=None, precision='mixed'):
    """OpenMM Context on the first platform of DEVICES[device] that is installed and works
    (a GPU platform can be installed without a usable GPU). device 'auto' ends with the CPU;
    an explicit GPU request that cannot be met is an error. Returns (context, platform
    text, [platforms skipped and why])."""
    import openmm
    have = available_platforms()
    tried = []
    for name in DEVICES[device]:
        if name not in have:
            tried.append(f'{name}: not installed')
            continue
        plat = openmm.Platform.getPlatformByName(name)
        gpu = name in ('CUDA', 'OpenCL', 'HIP', 'Metal')
        has_prec = gpu and (name != 'Metal' or 'Precision' in plat.getPropertyNames())
        # mixed precision needs double-precision support on the GPU, which Apple GPUs (OpenCL)
        # and some others lack: if mixed fails, single precision is tried and the platform text
        # says so. An explicit request for double precision is never lowered.
        precisions = [precision] + (['single'] if has_prec and precision == 'mixed' else [])
        ctx, prec_note, last = None, '', None
        for prec in precisions:
            props = {'Precision': prec} if has_prec else {}
            if name in ('CUDA', 'OpenCL', 'HIP') and gpuid is not None:
                props['DeviceIndex'] = str(gpuid)     # else OpenMM picks the best device
            try:
                ctx = openmm.Context(system, openmm.VerletIntegrator(0.001), plat, props)
                ctx.setPositions(positions)
            except Exception as err:                   # noqa: BLE001 (next precision / platform)
                # with mixed precision, OpenCL skips every device without double support and
                # then reports 'No compatible OpenCL platform' (Apple GPUs), so any failure with
                # mixed precision is retried with single precision
                last = str(err).splitlines()[0]
                continue
            if prec != precision:
                prec_note = f'; {precision} precision failed on this GPU: {last}'
            used_prec = prec
            break
        if ctx is None:
            msg = last or 'could not create a context'
            if name == 'OpenCL' and sys.platform == 'darwin' and 'No compatible OpenCL' in msg:
                msg += (' (on macOS, OpenMM from conda-forge needs the package ocl_icd_wrapper_apple '
                        'to see the Apple GPU: mamba install -c conda-forge ocl_icd_wrapper_apple)')
            tried.append(f'{name}: {msg}')
            continue
        text = name
        if name in ('CUDA', 'OpenCL', 'HIP'):
            dev = _prop(ctx, 'DeviceIndex')
            dname = _prop(ctx, 'DeviceName')
            text += (f' (device {dev}{": " + dname if dname else ""}, {used_prec} precision'
                     f'{prec_note})')
        elif name == 'Metal':
            text += f' ({used_prec} precision{prec_note})' if has_prec else ''
        elif name == 'CPU':
            text += f' ({ctx.getPlatform().getPropertyValue(ctx, "Threads")} threads)'
        return ctx, text, tried
    raise MMError(f'no OpenMM platform for device {device!r}: ' + '; '.join(tried)
                  + f' (installed: {", ".join(have)})')


class MMError(RuntimeError):
    """The complex cannot be set up or minimized."""


@dataclass
class MMSettings:
    protein_ff: str = 'ff14sb'
    ligand_ff: str = 'gaff-2.11'
    charge_methods: tuple = DEFAULT_METHODS
    implicit: str = 'obc2'                 # or None / 'none' for vacuum
    restrain: str = 'backbone'
    k_restraint: float = 100.0             # kJ/mol/nm^2, E = k |r - r0|^2
    tolerance: float = 10.0                # kJ/mol/nm
    nsteps: int = 1000                     # 0 = until converged
    keep_water: bool = False
    cofactor_sdf: tuple = ()               # SDF files of the cofactors (with coordinates)
    device: str = 'auto'                   # auto | cpu | gpu | cuda | opencl | metal | hip
    gpuid: int = None                      # GPU number (OpenMM DeviceIndex); None: OpenMM picks
    precision: str = 'mixed'               # GPU precision: single | mixed | double
    warnings: list = field(default_factory=list)

    def check(self):
        self.protein_ff = str(self.protein_ff).lower()
        if self.protein_ff not in PROTEIN_FF:
            raise MMError(f'protein_ff must be one of {sorted(PROTEIN_FF)}, got {self.protein_ff!r}')
        imp = None if self.implicit in (None, False) else str(self.implicit).lower()
        if imp in ('none', 'vacuum', 'false', ''):
            imp = None
        if imp is not None and imp not in IMPLICIT:
            raise MMError(f'implicit must be one of {sorted(IMPLICIT)} or None, got {self.implicit!r}')
        self.implicit = imp
        self.restrain = str(self.restrain).lower()
        if self.restrain not in RESTRAIN:
            raise MMError(f'mm_restrain must be one of {RESTRAIN}, got {self.restrain!r}')
        if isinstance(self.charge_methods, str):
            self.charge_methods = tuple(m.strip() for m in self.charge_methods.split(','))
        if isinstance(self.cofactor_sdf, str):
            self.cofactor_sdf = (self.cofactor_sdf,)
        self.device = 'auto' if self.device in (None, '') else str(self.device).strip().lower()
        if self.device.startswith('cuda:'):          # cuda:N, as the NNP device key
            self.device, self.gpuid = 'cuda', int(self.device.split(':')[1])
        if self.device not in DEVICES:
            raise MMError(f'device must be one of {sorted(DEVICES)}, got {self.device!r}')
        if self.gpuid not in (None, ''):
            self.gpuid = int(self.gpuid)
        else:
            self.gpuid = None
        self.precision = str(self.precision).lower()
        if self.precision not in ('single', 'mixed', 'double'):
            raise MMError(f'precision must be single, mixed or double, got {self.precision!r}')
        return self


# ---------------------------------------------------------------------------------------------
def read_sdf(path):
    """RDKit molecules (hydrogens kept) and their titles; unreadable entries are None."""
    from rdkit import Chem
    mols = list(Chem.SDMolSupplier(path, removeHs=False, sanitize=True))
    names = []
    for i, m in enumerate(mols):
        names.append(m.GetProp('_Name').strip() if m is not None and m.HasProp('_Name')
                     and m.GetProp('_Name').strip() else f'mol_{i}')
    return mols, names


def openff_molecule(rdmol, name):
    from openff.toolkit import Molecule
    mol = Molecule.from_rdkit(rdmol, allow_undefined_stereo=True, hydrogens_are_explicit=True)
    mol.name = name
    return mol


def template_generator(molecules, ligand_ff):
    if str(ligand_ff).lower().startswith('gaff'):
        from openmmforcefields.generators import GAFFTemplateGenerator
        return GAFFTemplateGenerator(molecules=molecules, forcefield=ligand_ff)
    from openmmforcefields.generators import SMIRNOFFTemplateGenerator
    return SMIRNOFFTemplateGenerator(molecules=molecules, forcefield=ligand_ff)


def protonation_states(topology):
    """{state: [residue ids]} of titratable residues, from their hydrogens."""
    out = {}
    for res in topology.residues():
        names = {a.name for a in res.atoms()}
        rn = res.name.upper()
        state = None
        if rn in ('HIS', 'HID', 'HIE', 'HIP'):
            hd, he = 'HD1' in names, 'HE2' in names
            state = 'HIP' if hd and he else 'HID' if hd else 'HIE' if he else 'HIS(no H)'
        elif rn in ('ASP', 'ASH'):
            state = 'ASH' if names & {'HD1', 'HD2'} else 'ASP'
        elif rn in ('GLU', 'GLH'):
            state = 'GLH' if names & {'HE1', 'HE2'} else 'GLU'
        elif rn in ('LYS', 'LYN'):
            state = 'LYS' if {'HZ1', 'HZ2', 'HZ3'} <= names else 'LYN'
        elif rn in ('CYS', 'CYX', 'CYM'):
            ss = any(b[0].element is not None and b[0].element.symbol == 'S' and
                     b[1].element is not None and b[1].element.symbol == 'S' and
                     b[0].residue is not b[1].residue
                     for b in res.bonds())
            state = 'CYX' if ss else 'CYS' if 'HG' in names else 'CYM'
        if state is not None:
            out.setdefault(state, []).append(f'{res.name}{res.id}{res.chain.id}')
    return out


def rename_caps(topology):
    """Terminal caps written as unknown hetero residues (e.g. UNK) are renamed ACE / NME when
    their atoms and their bond to the chain say so: C2H3O bonded through its C to a backbone N
    (ACE), NCH4 bonded through its N to a backbone C (NME). Returns the renamed residues."""
    from collections import Counter
    ext = {}
    for b in topology.bonds():
        a1, a2 = b[0], b[1]
        if a1.residue is not a2.residue:
            ext.setdefault(a1.residue, []).append((a1, a2))
            ext.setdefault(a2.residue, []).append((a2, a1))
    renamed = []
    for res in topology.residues():
        if res.name.upper() in AMINO or res.name.upper() in WATER_NAMES:
            continue
        comp = Counter(a.element.symbol for a in res.atoms() if a.element is not None)
        links = ext.get(res, [])
        if len(links) != 1:
            continue
        mine, other = links[0]
        if other.residue.name.upper() not in AMINO:
            continue
        if comp == Counter({'C': 2, 'O': 1, 'H': 3}) and mine.element.symbol == 'C' and other.name == 'N':
            renamed.append(f'{res.name}{res.id} -> ACE')
            res.name = 'ACE'
        elif comp == Counter({'N': 1, 'C': 1, 'H': 4}) and mine.element.symbol == 'N' and other.name == 'C':
            renamed.append(f'{res.name}{res.id} -> NME')
            res.name = 'NME'
    return renamed


def check_termini(topology):
    """The input protein is used as it is: every chain end must be a charged terminus (NH3+,
    COO-) or capped (ACE / NME), the forms Amber has templates for. Returns the chain ends that
    are not, e.g. an N-terminal NH2 or a C-terminal aldehyde (a truncated chain capped with H);
    nothing is changed."""
    nbr = {}
    for b in topology.bonds():
        nbr.setdefault(b[0], []).append(b[1])
        nbr.setdefault(b[1], []).append(b[0])
    hyd = lambda a: [x for x in nbr.get(a, []) if x.element is not None and x.element.symbol == 'H']
    bad = []
    for res in topology.residues():
        if res.name.upper() not in AMINO or res.name.upper() in ('ACE', 'NME'):
            continue
        atoms = {a.name: a for a in res.atoms()}
        rid = f'{res.name}{res.id}{res.chain.id}'
        n, c = atoms.get('N'), atoms.get('C')
        if n is not None and not any(x.residue is not res for x in nbr.get(n, [])):
            want = 2 if res.name.upper() == 'PRO' else 3
            if len(hyd(n)) != want:
                loose = [a.name for a in res.atoms() if a.element is not None
                         and a.element.symbol == 'H' and not nbr.get(a)]
                hint = (f'; hydrogen(s) {", ".join(loose)} are not bonded: OpenMM bonds N-terminal '
                        f'hydrogens by the names H1, H2, H3') if loose else ''
                bad.append(f'{rid}: N-terminal N with {len(hyd(n))} H (NH3+ needs {want}){hint}')
        if c is not None and not any(x.residue is not res for x in nbr.get(c, [])):
            if 'OXT' not in atoms:
                what = 'aldehyde (H on C)' if hyd(c) else 'no OXT'
                bad.append(f'{rid}: C-terminal {what} (COO- needs OXT)')
            elif hyd(atoms['OXT']):
                bad.append(f'{rid}: C-terminal COOH (COO- has no H on OXT)')
    return bad


COFACTOR_MATCH_A = 0.5


def match_cofactor(res, xyz, cofactors):
    """Index of the cofactor molecule that is this PDB residue: same heavy-atom elements and
    counts, and every heavy atom of the SDF molecule within COFACTOR_MATCH_A of a PDB heavy atom
    of the same element. None if no molecule matches."""
    from collections import Counter
    heavy = [a for a in res.atoms() if a.element is not None and a.element.symbol != 'H']
    comp = Counter(a.element.symbol for a in heavy)
    for k, c in enumerate(cofactors):
        rd = c['rdkit']
        idx = [a.GetIdx() for a in rd.GetAtoms() if a.GetAtomicNum() > 1]
        if Counter(rd.GetAtomWithIdx(i).GetSymbol() for i in idx) != comp:
            continue
        pos = rd.GetConformer().GetPositions()
        ok = True
        for i in idx:
            sym = rd.GetAtomWithIdx(i).GetSymbol()
            d = min(np.linalg.norm(xyz[a.index] - pos[i]) for a in heavy if a.element.symbol == sym)
            if d > COFACTOR_MATCH_A:
                ok = False
                break
        if ok:
            return k
    return None


def native_obc2(system):
    """Replace the CustomGBForce of implicit/obc2.xml by OpenMM's native GBSAOBCForce (the same
    OBC2 model with the same ACE surface term, ~8x faster on the CPU). Per atom: radius = or +
    0.009 nm (offset), scale = sr / or."""
    import openmm
    idx = [i for i, f in enumerate(system.getForces()) if isinstance(f, openmm.CustomGBForce)]
    if len(idx) != 1:
        return False
    gb = system.getForce(idx[0])
    if [gb.getPerParticleParameterName(i) for i in range(gb.getNumPerParticleParameters())] != \
            ['charge', 'or', 'sr']:
        return False
    obc = openmm.GBSAOBCForce()
    obc.setNonbondedMethod(openmm.GBSAOBCForce.NoCutoff)
    obc.setSoluteDielectric(1.0)
    obc.setSolventDielectric(78.5)
    for i in range(gb.getNumParticles()):
        q, r_off, sr = gb.getParticleParameters(i)
        obc.addParticle(q, r_off + 0.009, sr / r_off)
    system.removeForce(idx[0])
    system.addForce(obc)
    return True


def residue_charges(system, topology):
    """{(chain id, residue id): rounded net charge} from the NonbondedForce of the system."""
    import openmm
    nb = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    q = np.array([nb.getParticleParameters(i)[0].value_in_unit(
        openmm.unit.elementary_charge) for i in range(system.getNumParticles())])
    out = {}
    for res in topology.residues():
        tot = float(sum(q[a.index] for a in res.atoms()))
        out[(res.chain.id, res.id)] = int(round(tot))
    return out


# ---------------------------------------------------------------------------------------------
class ComplexMinimizer:
    """Minimizes one protein with each ligand of an SDF file."""

    def __init__(self, protein_pdb, settings=None, out=None):
        from openmm import app
        self.s = (settings or MMSettings()).check()
        self.out = out or sys.stdout
        have = available_platforms()
        if not any(p in have for p in DEVICES[self.s.device]):
            raise MMError(f'device: {self.s.device} needs one of the OpenMM platforms '
                          f'{", ".join(DEVICES[self.s.device])}; installed: {", ".join(have)}')
        self.protein_pdb = protein_pdb
        pdb = app.PDBFile(protein_pdb)
        self.cofactors = self._read_cofactors()
        self.topology, self.positions, self.removed = self._clean_protein(pdb)
        if not any(a.element is not None and a.element.symbol == 'H'
                   for a in self.topology.atoms()):
            raise MMError(f'{protein_pdb} has no hydrogens: the protein must be protonated '
                          f'(protonation states are taken from its hydrogens)')
        self.states = protonation_states(self.topology)
        # one force field and one template generator for the whole run, in memory: every unique
        # molecule (ligand, cofactor) is typed (GAFF: antechamber / parmchk2) once, then reused;
        # nothing is written to disk. Residues are matched to molecules by their full graph
        # (elements, bonds, hydrogens), so a ligand cannot get another molecule's parameters.
        self._generator = template_generator([c['molecule'] for c in self.cofactors], self.s.ligand_ff)
        self._ff = self._forcefield()
        self._charged = {}                 # SMILES -> first molecule with its charges

    # -----------------------------------------------------------------
    def _clean_protein(self, pdb):
        from openmm import app, unit
        mod = app.Modeller(pdb.topology, pdb.positions)
        self.renamed_caps = rename_caps(mod.topology)
        bad = check_termini(mod.topology)
        if bad:
            raise MMError(f'{self.protein_pdb}: the protein is used as it is, and every chain end must be '
                          f'NH3+ / COO- or capped with ACE / NME (Amber templates); found: '
                          + '; '.join(bad))
        xyz = np.asarray(mod.positions.value_in_unit(unit.angstrom))
        drop, removed, missing = [], {}, []
        self.ions = []
        for res in mod.topology.residues():
            rn = res.name.upper()
            atoms = list(res.atoms())
            if rn in AMINO:
                continue
            if rn in WATER_NAMES:
                if not self.s.keep_water:
                    drop.append(res)
                    removed[rn] = removed.get(rn, 0) + 1
                continue
            if len(atoms) == 1 and atoms[0].element is not None and \
                    atoms[0].element.symbol.upper() in ION_NAMES:
                self.ions.append(f'{res.name}{res.id}{res.chain.id}')      # Amber ion parameters
                continue
            # any other hetero group must be one of the cofactor_sdf molecules (protonation
            # and bond orders come from the SDF); it is replaced by that molecule
            k = match_cofactor(res, xyz, self.cofactors)
            if k is None:
                missing.append(f'{res.name}{res.id}{res.chain.id}')
                continue
            if self.cofactors[k]['residue'] is not None:
                raise MMError(f'cofactor {self.cofactors[k]["name"]} matches two residues: '
                              f'{self.cofactors[k]["residue"]} and {res.name}{res.id}{res.chain.id}')
            self.cofactors[k]['residue'] = f'{res.name}{res.id}{res.chain.id}'
            self.cofactors[k]['resname'] = res.name.upper()[:3]
            self.cofactors[k]['resid'], self.cofactors[k]['chain'] = res.id, res.chain.id
            drop.append(res)
        if missing:
            raise MMError(
                f'{self.protein_pdb} has hetero group(s) other than the ligand: {", ".join(missing)}. '
                f'Give them with cofactor_sdf (an SDF with their hydrogens, i.e. the protonation '
                f'state to use, and their coordinates in the PDB), or remove them from the PDB.')
        unused = [c['name'] for c in self.cofactors if c['residue'] is None]
        if unused:
            raise MMError(f'cofactor_sdf molecule(s) {", ".join(unused)} match no hetero group of '
                          f'{self.protein_pdb} (heavy atoms must be within {COFACTOR_MATCH_A} A '
                          f'of the PDB atoms)')
        if drop:
            mod.delete(drop)
        return mod.topology, mod.positions, removed

    def _read_cofactors(self):
        mols = []
        for f in self.s.cofactor_sdf:
            rd, names = read_sdf(f)
            for m, n in zip(rd, names):
                if m is None:
                    raise MMError(f'cofactor {n} in {f} could not be read')
                mol = openff_molecule(m, n)
                used, failed = assign_charges(mol, self.s.charge_methods)
                mols.append({'name': n, 'file': f, 'molecule': mol, 'rdkit': m,
                             'charge_method': used, 'charge_failures': failed,
                             'residue': None, 'resname': None})
        return mols

    def reference_structure(self):
        """The input protein as it enters the MM step (waters removed, caps renamed) with the
        cofactors at their SDF coordinates, as a pocket Structure: the structure on which the
        pocket residues are selected once for all ligands."""
        from openmm import app, unit
        from pergamonn_protein_tools.pocket import structure_from_openmm
        mod = app.Modeller(self.topology, self.positions)
        for c in self.cofactors:
            n_before = mod.topology.getNumResidues()
            pos = c['rdkit'].GetConformer().GetPositions() * 0.1
            mod.add(c['molecule'].to_topology().to_openmm(), pos * unit.nanometer)
            for r in list(mod.topology.residues())[n_before:]:
                r.name, r.id, r.chain.id = c['resname'], c['resid'], c['chain']
        return structure_from_openmm(mod.topology, mod.positions, protein_names=AMINO)

    def _charges(self, lig):
        """Charges of a ligand, once per molecule: another pose (or copy) of a molecule seen before
        gets the charges of the first one, mapped atom by atom (the atom order may differ), so
        NAGL or sqm runs once per molecule; the template of the first copy is reused as well."""
        from openff.toolkit import Molecule
        key = lig.to_smiles()
        first = self._charged.get(key)
        if first is None:
            used, failed = assign_charges(lig, self.s.charge_methods)
            self._charged[key] = {'molecule': lig, 'method': used, 'name': lig.name}
            self._generator.add_molecules([lig])
            return used, failed
        iso, amap = Molecule.are_isomorphic(first['molecule'], lig, return_atom_map=True)
        if not iso:                                     # cannot happen for equal SMILES
            raise MMError(f'{lig.name}: same SMILES as {first["name"]} but not isomorphic')
        q = first['molecule'].partial_charges
        new = np.zeros(lig.n_atoms)
        for i, j in amap.items():
            new[j] = q[i].m_as('elementary_charge')
        from openff.units import unit as offunit
        lig.partial_charges = new * offunit.elementary_charge
        return f'{first["method"]}, from {first["name"]}', []

    def _forcefield(self):
        from openmm import app
        files = [PROTEIN_FF[self.s.protein_ff], 'amber14/tip3p.xml']
        if self.s.implicit:
            files.append(IMPLICIT[self.s.implicit])
        ff = app.ForceField(*files)
        ff.registerTemplateGenerator(self._generator.generator)
        return ff

    # -----------------------------------------------------------------
    def minimize(self, rdmol, name):
        """Minimize the complex with one ligand. Returns a dict with the minimized protein
        (topology, positions), ligand coordinates (A) and energies."""
        import openmm
        from openmm import app, unit

        lig = openff_molecule(rdmol, name)
        used, failed = self._charges(lig)
        mod = app.Modeller(self.topology, self.positions)
        groups = [('LIG', lig, rdmol, None, None)] + [
            (c['resname'], c['molecule'], c['rdkit'], c['resid'], c['chain']) for c in self.cofactors]
        for resname, mol, rd, resid, chain in groups:
            top = mol.to_topology().to_openmm()
            pos = rd.GetConformer().GetPositions() * 0.1          # A -> nm
            n_before = mod.topology.getNumResidues()
            mod.add(top, pos * unit.nanometer)
            new = list(mod.topology.residues())[n_before:]
            for r in new:
                r.name = resname
                if resid is not None:          # cofactor: its residue number and chain of the PDB
                    r.id, r.chain.id = resid, chain
        lig_res = next(r for r in mod.topology.residues() if r.name == 'LIG')
        ff = self._ff
        kw = dict(nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False)
        if self.s.implicit:
            kw['soluteDielectric'], kw['solventDielectric'] = 1.0, 78.5
        try:
            system = ff.createSystem(mod.topology, **kw)
        except Exception as err:
            raise MMError(f'{name}: OpenMM could not build the system: {err}') from err
        if self.s.implicit == 'obc2':
            native_obc2(system)

        positions = mod.positions
        if self.s.restrain != 'none':
            rest = openmm.CustomExternalForce('k_rest*((x-x0)^2+(y-y0)^2+(z-z0)^2)')
            rest.addGlobalParameter('k_rest', self.s.k_restraint)
            for p in ('x0', 'y0', 'z0'):
                rest.addPerParticleParameter(p)
            n = 0
            for atom in mod.topology.atoms():
                if atom.residue.name.upper() not in AMINO:
                    continue
                if atom.element is None or atom.element.symbol == 'H':
                    continue
                if self.s.restrain == 'backbone' and atom.name not in BACKBONE:
                    continue
                rest.addParticle(atom.index, positions[atom.index].value_in_unit(unit.nanometer))
                n += 1
            rest.setForceGroup(1)
            system.addForce(rest)
        for f in system.getForces():
            if not isinstance(f, openmm.CustomExternalForce):
                f.setForceGroup(0)

        ctx, platform, tried = make_context(system, positions, self.s.device, self.s.gpuid,
                                            self.s.precision)
        e0 = ctx.getState(getEnergy=True, groups={0}).getPotentialEnergy().value_in_unit(
            unit.kilojoule_per_mole)
        openmm.LocalEnergyMinimizer.minimize(ctx, self.s.tolerance, int(self.s.nsteps))
        st = ctx.getState(getEnergy=True, getPositions=True, groups={0})
        e1 = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        xyz = st.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        state_all = ctx.getState(getForces=True, groups={0})
        fmax = float(np.linalg.norm(state_all.getForces(asNumpy=True).value_in_unit(
            unit.kilojoule_per_mole / unit.nanometer), axis=1).max())

        lig_idx = [a.index for a in lig_res.atoms()]
        x0 = np.asarray(positions.value_in_unit(unit.angstrom))
        ha = [i for i, a in zip(lig_idx, lig_res.atoms()) if a.element.symbol != 'H']
        bb = [a.index for a in mod.topology.atoms()
              if a.residue.name.upper() in AMINO and a.name == 'CA']
        out_mod = app.Modeller(mod.topology, st.getPositions())
        out_mod.delete([r for r in out_mod.topology.residues() if r.name == 'LIG'])
        return {
            'ligand': name,
            'charge_method': used,
            'charge_failures': failed,
            'ligand_charge': int(round(lig.total_charge.m_as('elementary_charge'))),
            'platform': platform,
            'platforms_skipped': tried,
            'E_mm_initial_kJmol': e0,
            'E_mm_final_kJmol': e1,
            'fmax_final_kJmol_nm': fmax,
            'ligand_heavy_rmsd_A': float(np.sqrt(((xyz[ha] - x0[ha]) ** 2).sum(1).mean())),
            'protein_CA_rmsd_A': float(np.sqrt(((xyz[bb] - x0[bb]) ** 2).sum(1).mean())),
            'residue_charges': residue_charges(system, mod.topology),
            'protein_topology': out_mod.topology,
            'protein_positions': out_mod.positions,
            'ligand_xyz': xyz[lig_idx],
        }

    # -----------------------------------------------------------------
    def run(self, ligand_sdf, savedir, stem=None):
        """Minimize the protein with every ligand of ligand_sdf. Writes, per ligand,
        <stem>_<ligand>_protein.pdb and <stem>_<ligand>_ligand.sdf in savedir; returns
        {ligand: result}. A ligand that fails is kept with its error."""
        from openmm import app
        from rdkit import Chem
        from rdkit.Geometry import Point3D
        os.makedirs(savedir, exist_ok=True)
        stem = stem or os.path.splitext(os.path.basename(ligand_sdf))[0]
        mols, names = read_sdf(ligand_sdf)
        results = {}
        for m, name in zip(mols, names):
            safe = ''.join(c if c.isalnum() or c in '-_.' else '_' for c in name)
            if m is None:
                results[name] = {'error': 'the SDF entry could not be read'}
                print(f'@ WARNING: {name}: the SDF entry could not be read', file=self.out, flush=True)
                continue
            try:
                r = self.minimize(m, name)
            except Exception as err:                       # noqa: BLE001 (kept in the results)
                results[name] = {'error': f'{type(err).__name__}: {err}'}
                print(f'@ WARNING: {name}: MM minimization failed: {err}', file=self.out, flush=True)
                continue
            pdb_out = os.path.join(savedir, f'{stem}_{safe}_protein.pdb')
            with open(pdb_out, 'w') as fh:
                app.PDBFile.writeFile(r.pop('protein_topology'), r.pop('protein_positions'), fh,
                                      keepIds=True)
            lig = Chem.Mol(m)
            conf = lig.GetConformer()
            for i, p in enumerate(r['ligand_xyz']):
                conf.SetAtomPosition(i, Point3D(*map(float, p)))
            for k in ('charge_method', 'E_mm_initial_kJmol', 'E_mm_final_kJmol'):
                lig.SetProp(k, str(r[k]))
            sdf_out = os.path.join(savedir, f'{stem}_{safe}_ligand.sdf')
            with Chem.SDWriter(sdf_out) as w:
                w.write(lig)
            r['protein_pdb'], r['ligand_sdf'] = pdb_out, sdf_out
            r['ligand_xyz'] = r['ligand_xyz'].tolist()
            results[name] = r
            print(f'  {name:<20s} charges {r["charge_method"]:<28s} E_MM {r["E_mm_initial_kJmol"]:14.1f}'
                  f' -> {r["E_mm_final_kJmol"]:14.1f} kJ/mol   ligand RMSD {r["ligand_heavy_rmsd_A"]:.3f} A'
                  f'   CA RMSD {r["protein_CA_rmsd_A"]:.3f} A   [{r["platform"]}]', file=self.out, flush=True)
        return results

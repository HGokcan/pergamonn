"""``--calc binding``: a proxy for the protein-ligand binding energy from NNP energies.

For every protein-ligand pair (a protein PDB and an SDF of ligands / poses, optionally a
cofactor SDF), all in memory; structures are written once, at the end:

  STEP 0  pocket residues: the box over ALL ligands of the SDF, its sphere (R = rcut + half the
          box diagonal, rcut 8 A) and the residues inside it (extended and gap-filled along the
          chains), selected once on the input protein (pergamonn.protein_tools.pocket)
  STEP 1  MM minimization of each protein-ligand(-cofactor) complex with OpenMM
          (pergamonn.mm.complex_min): protonation from the input hydrogens, GAFF2 + NAGL
          charges, OBC2 implicit solvent, restrained backbone
  STEP 2  the pocket: the residues of step 0 cut from each minimized complex and capped with H
          (the cofactor, when inside the sphere, is part of the pocket, i.e. of P)
  STEP 3  bound conformation of the ligand (CPCM, water):
            opt_in_pocket: False (default)  restrained minimization of the ligand alone, all
                rotatable heavy-atom torsions held at their MM values (bonds, angles and the H
                torsions relax to the NNP)
            opt_in_pocket: True  optimization of the pocket + ligand complex with the side chains
                of the residues within free_cutoff (3 A sphere, same centre) and the ligand free,
                everything else frozen (neighbour-list CPCM model b973c_cpcm_nb)
  STEP 4  interaction energy, gas phase (model_name, default aimnet2-2025):
            E_interaction = E(PL) - E(P) - E(L), with the bound ligand in PL and L
  STEP 5  electronic desolvation penalty: E_desolvation = E_gas(L) - E_CPCM(L), bound ligand
  STEP 6  local conformational energy: E_conformation = E_CPCM(bound) - E_CPCM(local minimum)
          (local minimum: unrestrained minimization of the bound ligand in CPCM)
  STEP 7  E_binding_proxy = E_interaction + E_desolvation + E_conformation
  only_inter: True stops after step 4 (no desolvation, conformation or proxy).

Optimizers: the batched optimizers (CPU or GPU) by default; engine: ase uses ASE instead
(FixInternals for the restrained ligand, FixAtoms for the pocket). ase_optimizer selects the
ASE optimizer for both: lbfgs (default) or bfgs.

Outputs (all in the output folder, out_path/out_dir), XXX = protein PDB name without a
trailing '_protein'
(tyk2_protein.pdb -> tyk2), Y = ligand / pose name:
  XXX_Y_pocket_min.pdb (or _pocket_opt.pdb)  the pocket, protein residues only, capped
  XXX_Y_cofactor_min.sdf (or _opt.sdf)       the cofactor, if any
  XXX_Y_ligand_bound.sdf                     the bound ligand
  XXX_Y_ligand_local_min.sdf                 its local minimum in CPCM
and the results pickle (pickle_out): {XXX: {Y: {energies, details}}}.
The torsions held in the bound conformation come from rotor_source (rdkit, or openeye with a
licence), as in --calc opt.
perform_mm_min: False skips the MM step for inputs that are already minimized: no OpenMM at
all, the pocket is the residues of pocket_residues (charges read from the side chains) and the
poses are used as they are. From the input folder the inputs are then conformations of ONE protein,
named <base>_protein_<n>.pdb + <base>_ligand_<n>.sdf, and the results are keyed <base>_<n>.
"""
import contextlib
import glob
import os
import pickle
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml

from pergamonn.mlip import registry as mlip_registry
from pergamonn.mlip.engrad import EnGradASE, element_errors, load_engrad_fn
from pergamonn.opt_tools import restraints as rs
from pergamonn.opt_tools.batched_instantaneous import (
    DEFAULT_GPU_BATCHSIZE_ATOMS, padding_coords, padding_species, resolve_device)
from pergamonn.opt_tools.calc_instantaneous import _as_bool, _under
from pergamonn.utilities import benchmark
from pergamonn.utilities import paths as pth
from pergamonn.utilities.ase_optimizers import ase_optimizer, check_ase_optimizer
from pergamonn.utilities import long_range as lr
from pergamonn.utilities import mol_input as mi
from pergamonn.utilities.environment import print_environment
from pergamonn.utilities.printing import pergamonn_header, print_section_header
from pergamonn.utilities.units import EV2HARTREE, HARTREE2KCAL

# no cofactor: the cofactor entries of the results are None (not NaN, so a reader can test
# them with "is None" and they survive a round trip through any format)
NO_COFACTOR = None
CPCM_MODEL = 'b973c_cpcm'
CPCM_NB_MODEL = 'b973c_cpcm_nb'
# engine: ase -- attempts with FixInternals' epsilon multiplied by 10 each time (as
# pergamonn.opt_tools.restrained_min_performer does for --calc opt)
EPSILON_TRIES = 7
BACKBONE = {'CA', 'C', 'N', 'O'}

BANNER = """
┌┐ ┬┌┐┌┌┬┐┬┌┐┌┌─┐  ┌─┐┌┐┌┌─┐┬─┐┌─┐┬ ┬  ┌─┐┬─┐┌─┐─┐ ┬┬ ┬
├┴┐││││ │││││││ ┬  ├┤ │││├┤ ├┬┘│ ┬└┬┘  ├─┘├┬┘│ │┌┴┬┘└┬┘
└─┘┴┘└┘─┴┘┴┘└┘└─┘  └─┘┘└┘└─┘┴└─└─┘ ┴   ┴  ┴└─└─┘┴ └─ ┴
    """


RESIDUE_RE = re.compile(r'^(?:(?P<chain>[A-Za-z0-9]):)?(?P<seq>-?\d+)(?P<icode>[A-Za-z])?$')


def parse_pocket_residues(entries, err=ValueError):
    """pocket_residues -> [(chain or None, resseq, icode)] in the given order, duplicates kept out.

    Accepted per entry: 101, '101', 'A:101', 'A:101B' (insertion code). Without a chain the
    residue is looked up in every chain of the PDB and must be unique there."""
    out = []
    if entries in (None, '', []):
        return out
    if isinstance(entries, (str, int)):
        entries = [x.strip() for x in str(entries).replace(',', ' ').split()]
    for e in entries:
        m = RESIDUE_RE.match(str(e).strip())
        if not m:
            raise err(f'pocket_residues: {e!r} is not a residue; use 101, A:101 or A:101B')
        key = (m.group('chain'), int(m.group('seq')), (m.group('icode') or '').strip())
        if key not in out:
            out.append(key)
    return out


def resolve_pocket_keys(ref, keys):
    """(resolved keys, missing, ambiguous) of pocket_residues against one structure.

    A residue given without a chain is looked up in every chain and has to be in one only."""
    by_key = {tuple(r[:3]): i for i, r in enumerate(ref.residues)}
    by_seq = {}
    for (chain, seq, ic) in by_key:
        by_seq.setdefault((seq, ic), []).append(chain)
    out, missing, ambiguous = [], [], []
    for chain, seq, ic in keys:
        if chain is not None:
            (out if (chain, seq, ic) in by_key else missing).append(
                (chain, seq, ic) if (chain, seq, ic) in by_key else f'{chain}:{seq}{ic}')
            continue
        chains = sorted(set(by_seq.get((seq, ic), [])))
        if not chains:
            missing.append(f'{seq}{ic}')
        elif len(chains) > 1:
            ambiguous.append(f'{seq}{ic} (chains {", ".join(chains)})')
        else:
            out.append((chains[0], seq, ic))
    return out, missing, ambiguous


def pocket_residue_error(protein_pdb, missing, ambiguous, keys):
    """The message for residues that a PDB does not hold, or holds in several chains."""
    pdb = os.path.basename(protein_pdb)
    parts = []
    if missing:
        parts.append(f'pocket_residues not in {pdb}: {", ".join(str(m) for m in missing)}. With '
                     f'perform_mm_min: False the same residues are cut from every input PDB, so '
                     f'each one has to hold them')
    if ambiguous:
        example = next((q for c, q, i in keys if c is None), 101)
        parts.append(f'pocket_residues in several chains of {pdb}: {"; ".join(ambiguous)}. Give '
                     f'the chain, e.g. A:{example}')
    return ' '.join(parts)


def residue_text(keys, limit=12):
    """'A:101, A:102, 105 ... (23 in all)' for the log."""
    shown = [f'{c}:{q}{i}' if c else f'{q}{i}' for c, q, i in keys[:limit]]
    return ', '.join(shown) + (f' ... ({len(keys)} in all)' if len(keys) > limit else '')


class BindingSettingsError(ValueError):
    """Invalid settings for --calc binding."""


@dataclass
class BindingSettings:
    # where the inputs come from and where the outputs go (pergamonn.utilities.paths):
    # in_path / in_dir default to <folder of the config YAML>/input_files, and
    # out_path / out_dir to <folder of the config YAML>/<stem of the config YAML>. The input
    # folder holds <name>_protein.pdb + <name>_ligands.sdf [+ <name>_cofactor.sdf] pairs,
    # unless the files are named one by one with protein_pdb + in_mol or with pairs.
    in_path: str = None
    in_dir: str = None
    protein_pdb: str = None          # one pair: protein_pdb + in_mol [+ cofactor_sdf]
    in_mol: str = None               # in_sdf is read as in_mol (its old name)
    cofactor_sdf: str = None
    pairs: list = None               # [[protein.pdb, ligands.sdf(, cofactor.sdf)], ...]
    out_path: str = None
    out_dir: str = None
    logfile: str = None
    pickle_out: str = 'pergamonn_binding_results.pkl'
    overwrite_pickle: bool = False

    # NNP models
    model: str = 'aimnet'
    model_name: str = 'aimnet2-2025'          # gas-phase model: E(PL), E(P), E(L)
    ensemble: bool = True
    model_no: int = 0
    device: str = 'cpu'                       # NNP: cpu | gpu | cuda | cuda:N
    gpuid: int = None                         # GPU number, NNP (cuda:N) and MM (DeviceIndex)
    batchsize_atoms: int = None
    # long-range terms of the gas model: aimnet adds D3 and Coulomb to the .pt models, the file
    # itself has neither (pergamonn.utilities.long_range). The defaults ask for the whole D3
    # sum, because aimnet's own 15 A cutoff does not cancel in E(PL) - E(P) - E(L).
    gas_d3_range: str = lr.DEFAULT_D3_RANGE              # full (no cutoff) | default (15 A)
    gas_smoothing_fraction: float = lr.DEFAULT_SMOOTHING   # taper width / cutoff; 0.0: none
    gas_lr_coulomb: str = lr.DEFAULT_LR_COULOMB           # simple | dsf | ewald | pme

    # pocket
    rcut: float = 8.0                         # A, sphere radius = rcut + half the ligand-box diagonal
    pocket_extend: int = 1
    pocket_fill_gap: int = 3

    # bound conformation and optimizations
    opt_in_pocket: bool = False
    free_cutoff: float = 3.0                  # A, free side chains within free_cutoff + d of the centre
    fmax_pocket: float = 0.01                 # eV/A
    frms_pocket: float = 0.005                # eV/A
    engine: str = 'batched'                   # batched | ase
    fmax_conformer: float = 0.03              # eV/A, bound (restrained) and local minimization
    frms_conformer: float = 0.015             # eV/A
    max_iter: int = 500                       # max steps = max_iter * opt_steps
    opt_steps: int = 50
    restrain_tol_deg: float = 0.01
    epsilon: float = 1.0e-7                   # engine: ase, FixInternals projection threshold
    rotor_source: str = 'rdkit'               # torsions to hold: rdkit | openeye (licence)
    perform_mm_min: bool = True               # False: the inputs are already minimized
    extract_pocket: bool = True               # False: the input PDB is the pocket already
    pocket_residues: list = field(default_factory=list)   # perform_mm_min: False -- the pocket
    protein_charge: object = None             # perform_mm_min: False -- charge of the pocket protein
    cofactor_charge: object = None            # ... of the cofactor(s); 0 without one
    cofactor_residue_no: object = None        # residue number(s) of the cofactor(s) in the PDB
    cofactor_residue_name: object = None      # residue name(s), e.g. HEM
    ase_optimizer: str = 'lbfgs'              # engine: ase -- lbfgs | bfgs
    only_inter: bool = False

    # MM step (pergamonn.mm.complex_min.MMSettings)
    mm_device: str = 'auto'
    mm_precision: str = 'mixed'
    protein_ff: str = 'ff14sb'
    ligand_ff: str = 'gaff-2.11'
    charge_methods: object = ('nagl', 'am1bcc')
    implicit: object = 'obc2'
    mm_restrain: str = 'backbone'
    mm_k_restraint: float = 100.0
    mm_tolerance: float = 10.0
    mm_nsteps: int = 1000
    keep_water: bool = False
    mm_verbose: bool = False       # True: let the OpenFF / openmmforcefields INFO lines through

    # filled by resolve()
    pair_list: list = field(default_factory=list)
    pair_labels: list = field(default_factory=list)   # (results key, conformation no|None)
    pocket_keys: list = field(default_factory=list)   # (chain|None, resseq, icode) of pocket_residues
    cofactor_list: list = field(default_factory=list)   # [(resseq, resname, charge)] of the cofactors
    given: set = field(default_factory=set)             # the keys the user actually gave
    config_file: str = None          # the config YAML, when there is one (path defaults)
    input_path: str = None           # the resolved input folder
    savedir: str = None              # the resolved output folder: every output goes here
    structures_dir: str = None       # = savedir (kept so the writing code reads the same)
    picklefile: str = None
    torch_device: object = None
    gas_key: str = None
    gas_long_range: object = None     # (cutoff, smoothing, method) handed to load_engrad_fn
    warnings: list = field(default_factory=list)

    @classmethod
    def from_yaml(cls, path, logfile=None):
        with open(path) as fh:
            config = yaml.safe_load(fh) or {}
        return cls.from_dict(config, logfile=logfile, config_file=path)

    @classmethod
    def from_dict(cls, config, logfile=None, config_file=None):
        s = cls()
        s.config_file = config_file
        config, old = pth.migrate_old_keys(config)   # inp_path / inp_dir, parentdir / inpdir / savedir
        s.warnings.extend(old)
        s.given = set(config or ())
        names = {f for f in cls.__dataclass_fields__ if f not in ('pair_list', 'picklefile', 'torch_device',
                                                                 'pocket_keys', 'cofactor_list',
                                                                 'pair_labels', 'given', 'gas_key',
                                                                 'gas_long_range', 'config_file',
                                                                 'input_path', 'savedir',
                                                                 'structures_dir', 'warnings')}
        for key, value in (config or {}).items():
            # the results file used to be JSON: the old key names are still read
            k = {'Egas': None, 'egas': None, 'Esol': None, 'esol': None, 'do_qbc': None,
                 'json_out': 'pickle_out', 'overwrite_json': 'overwrite_pickle',
                 'in_sdf': 'in_mol'}.get(key, key)
            if k is None:
                s.warnings.append(f'{key!r} is not used by --calc binding (the models are fixed: '
                                  f'gas model_name for the interaction energy, CPCM for the rest)')
            elif k in names:
                setattr(s, k, value)
            else:
                s.warnings.append(f'unknown setting {key!r} is ignored')
        if logfile is not None:
            s.logfile = logfile
        s.resolve()
        return s

    def resolve(self):
        try:
            for k in ('overwrite_pickle', 'ensemble', 'opt_in_pocket', 'only_inter', 'keep_water',
                      'perform_mm_min', 'extract_pocket',
                      'mm_verbose'):
                setattr(self, k, _as_bool(getattr(self, k), k))
            for k in ('rcut', 'free_cutoff', 'fmax_pocket', 'frms_pocket', 'fmax_conformer',
                      'frms_conformer', 'restrain_tol_deg', 'epsilon', 'mm_k_restraint',
                      'mm_tolerance', 'gas_smoothing_fraction'):
                setattr(self, k, float(getattr(self, k)))
            for k in ('model_no', 'max_iter', 'opt_steps', 'pocket_extend', 'pocket_fill_gap', 'mm_nsteps'):
                setattr(self, k, int(float(getattr(self, k))))
            if self.gpuid not in (None, ''):
                self.gpuid = int(float(self.gpuid))
            else:
                self.gpuid = None
            if self.batchsize_atoms is not None:
                self.batchsize_atoms = int(float(self.batchsize_atoms))
        except (TypeError, ValueError) as err:
            raise BindingSettingsError(f'invalid value in settings: {err}') from None
        self.ase_optimizer = check_ase_optimizer(self.ase_optimizer, BindingSettingsError)
        self.rotor_source = str(self.rotor_source).strip().lower()
        if self.rotor_source not in ('rdkit', 'openeye'):
            raise BindingSettingsError(f"rotor_source must be 'rdkit' or 'openeye', got "
                                       f'{self.rotor_source!r}')
        if self.rotor_source == 'openeye' and not rs.openeye_available():
            raise BindingSettingsError('rotor_source: openeye, but OpenEye is not installed or '
                                       'not licensed (set OE_LICENSE, or use rotor_source: rdkit)')
        self.pocket_keys = parse_pocket_residues(self.pocket_residues, BindingSettingsError)
        if not self.perform_mm_min and self.extract_pocket and not self.pocket_keys:
            raise BindingSettingsError(
                'perform_mm_min: False needs pocket_residues: without the MM step there is no '
                'minimized complex to cut the pocket from, so the residues of the pocket have to '
                'be given, e.g. pocket_residues: [A:101, A:102, 105]. If the input PDB is already '
                'the extracted pocket, set extract_pocket: False instead')
        if not self.extract_pocket:
            # the input IS the pocket: there is nothing to minimize and nothing to select
            if self.perform_mm_min and 'perform_mm_min' in self.given:
                self.warnings.append('extract_pocket: False and perform_mm_min: True cannot go '
                                     'together (the input is the pocket, not the complex); '
                                     'perform_mm_min is taken as False')
            self.perform_mm_min = False
            if self.pocket_keys:
                self.warnings.append('pocket_residues is not used with extract_pocket: False: '
                                     'the whole input PDB is the pocket; the list is ignored')
                self.pocket_keys = []
        if not self.perform_mm_min:
            # what a clash does depends on whether the pocket is optimized with the ligand
            if self.opt_in_pocket:
                risk = ('NNPs are implicitly reactive: a steric clash left in the input can turn '
                        'into real reactivity (a bond formed or broken) while the pocket and the '
                        'ligand are optimized together, and the energies then describe another '
                        'chemical species. Check valid_structure and the written structures of '
                        'any ligand whose numbers look odd')
            else:
                risk = ('NNPs are implicitly reactive: a steric clash left in the input is not '
                        'relaxed here (only the ligand is minimized, the pocket is not), so it '
                        'stays in the pocket + ligand single point as a very high energy, and '
                        'E_interaction and the binding proxy come out wrong. Compare '
                        'E_interaction across the ligands: one far from the others is the sign')
            self.warnings.append(
                'perform_mm_min: False -- the MM minimization is skipped, so the input protein '
                'and poses are taken as already minimized. ' + risk
                + '. Make sure the complexes were minimized beforehand')
        if self.perform_mm_min and self.pocket_keys:
            self.warnings.append('pocket_residues is used only with perform_mm_min: False; the '
                                 'pocket is selected from the ligands (rcut + d) and the list is '
                                 'ignored')
        self.cofactor_list = self._resolve_charges()
        self.engine = str(self.engine).lower()
        if self.engine not in ('batched', 'ase'):
            raise BindingSettingsError(f"engine must be 'batched' or 'ase', got {self.engine!r}")
        if self.rcut <= 0 or self.free_cutoff < 0:
            raise BindingSettingsError('rcut must be > 0 and free_cutoff >= 0')
        if str(self.model).lower() != 'aimnet':
            raise BindingSettingsError('model: --calc binding uses the registry models (model: aimnet); '
                                       'choose the gas model with model_name')
        # gas model
        try:
            key = mlip_registry.registry().canonical(str(self.model_name), 'gas')
        except mlip_registry.ModelError as err:
            raise BindingSettingsError(f'model_name: {err}') from None
        n = mlip_registry.n_members(key, 'gas')
        if not self.ensemble and n == 0:
            raise BindingSettingsError(f'model_name: {key} has no separate members: ensemble: False '
                                       f'is not available')
        if not self.ensemble and not 0 <= self.model_no < n:
            raise BindingSettingsError(f'model_no must be 0-{n - 1}, got {self.model_no}')
        self.model_name = key
        self.gas_key = key if self.ensemble else f'{key}:{self.model_no}'
        gas_level = mlip_registry.resolve(key).level
        if not mlip_registry.resolve(CPCM_MODEL).level.startswith(gas_level):
            self.warnings.append(f'the gas model {key} ({gas_level}) and the CPCM model (B97-3c/CPCM) '
                                 f'differ in level of theory: E_desolvation = E_gas - E_CPCM mixes two '
                                 f'methods')
        # the long-range terms: only the gas model is an aimnet2_pt model here (the CPCM
        # models are TorchScript and carry their own terms)
        self.gas_long_range = lr.resolve_long_range(self, [self.model_name], BindingSettingsError)
        self._resolve_paths()
        try:
            self.mm_settings()                      # checks the MM keys now, not per pair
        except Exception as err:                    # noqa: BLE001 (MMError)
            raise BindingSettingsError(f'MM settings: {err}') from None
        try:
            self.torch_device = resolve_device(self.device, self.gpuid or 0)
        except RuntimeError as err:
            raise BindingSettingsError(f'invalid device {self.device!r}: {err}') from err
        if self.torch_device.type == 'cuda' and not torch.cuda.is_available():
            raise BindingSettingsError(f'device {self.device!r} requested but CUDA is not available')
        if self.batchsize_atoms is None:
            if self.torch_device.type == 'cpu':
                import psutil
                self.batchsize_atoms = 1024 * max(1, int(psutil.virtual_memory().total / 1024 ** 3))
            else:
                self.batchsize_atoms = DEFAULT_GPU_BATCHSIZE_ATOMS

    def _resolve_charges(self):
        """perform_mm_min: False -- the charges the user gives. Returns [(resseq, name, charge)].

        protein_charge is the charge of the protein residues of the pocket; a cofactor is
        declared with its residue number, its residue name and its charge (0 if not given), and
        the pocket charge is protein_charge + the cofactor charges. Without a cofactor there is
        nothing to declare and the cofactor keys stay None."""
        given = {k: getattr(self, k) for k in ('protein_charge', 'cofactor_charge',
                                               'cofactor_residue_no', 'cofactor_residue_name')
                 if getattr(self, k) not in (None, '', [])}
        if self.perform_mm_min:
            if given:
                self.warnings.append(f'{", ".join(sorted(given))} '
                                     f'{"are" if len(given) > 1 else "is"} used only with '
                                     f'perform_mm_min: False (with the MM step the charges come '
                                     f'from the force field); ignored')
            return []

        def as_list(v):
            return [] if v in (None, '', []) else (list(v) if isinstance(v, (list, tuple)) else [v])

        nos, nms = as_list(self.cofactor_residue_no), as_list(self.cofactor_residue_name)
        qs = as_list(self.cofactor_charge)
        if bool(nos) != bool(nms):
            raise BindingSettingsError(
                'a cofactor needs both cofactor_residue_no and cofactor_residue_name '
                f'(got {"cofactor_residue_no" if nos else "cofactor_residue_name"} only)')
        if len(nos) != len(nms):
            raise BindingSettingsError(f'cofactor_residue_no has {len(nos)} entry/entries and '
                                       f'cofactor_residue_name {len(nms)}: give one name per number')
        if nos and not qs:
            qs = [0] * len(nos)
            self.warnings.append(f'cofactor_charge not given: the {len(nos)} cofactor(s) are taken '
                                 f'as neutral')
        if len(qs) == 1 and len(nos) > 1:
            raise BindingSettingsError(f'cofactor_charge has one value and there are {len(nos)} '
                                       f'cofactors: give one charge per cofactor')
        if nos and len(qs) != len(nos):
            raise BindingSettingsError(f'cofactor_charge has {len(qs)} value(s) for {len(nos)} '
                                       f'cofactor(s)')
        if not nos and qs and int(qs[0]) != 0:
            raise BindingSettingsError(f'cofactor_charge {qs[0]} without a cofactor: give '
                                       f'cofactor_residue_no and cofactor_residue_name too')
        try:
            cof = [(int(n), str(m).strip().upper(), int(q)) for n, m, q in zip(nos, nms, qs)]
        except (TypeError, ValueError) as err:
            raise BindingSettingsError(f'cofactor_residue_no / cofactor_charge must be whole '
                                       f'numbers: {err}') from None
        if self.protein_charge in (None, ''):
            raise BindingSettingsError(
                'perform_mm_min: False needs protein_charge: the charge of the protein residues '
                'of the pocket (the total charge of the pocket is protein_charge + '
                'cofactor_charge). Without the MM step PERGAMONN has no force field to take it '
                'from')
        try:
            self.protein_charge = int(self.protein_charge)
        except (TypeError, ValueError):
            raise BindingSettingsError(f'protein_charge must be a whole number, got '
                                       f'{self.protein_charge!r}') from None
        self.cofactor_charge = sum(q for _, _, q in cof) if cof else 0
        return cof

    def _resolve_paths(self):
        """in_path / in_dir -> the input folder, out_path / out_dir -> the output folder.

        Both default to the folder of the config YAML (input_files inside it for the inputs,
        its own stem for the outputs); see pergamonn.utilities.paths. The pairs are the
        <name>_protein.pdb + <name>_ligands.sdf files of the input folder, unless protein_pdb +
        in_mol or pairs name them one by one, and those names are taken from the input folder
        too. Every output -- the log, the results pickle and the structures -- is written
        straight into the output folder."""
        self.input_path, self.savedir = pth.resolve_io(
            self.in_path, self.in_dir, self.out_path, self.out_dir,
            config_file=self.config_file, calc='binding')
        named = bool(self.pairs or (self.protein_pdb and self.in_mol))
        pairs = []
        if not named and not self.perform_mm_min:
            pairs = self._conformation_pairs(self.input_path)
        elif not named:
            d = self.input_path
            if not os.path.isdir(d):
                raise BindingSettingsError(
                    f'the input folder does not exist: {d}. Name the files with protein_pdb + '
                    f'in_mol or with pairs, or point in_path / in_dir at the folder of the '
                    f'<name>_protein.pdb + <name>_ligands.sdf pairs')
            for pdb in sorted(glob.glob(os.path.join(d, '*_protein.pdb'))):
                name = os.path.basename(pdb)[:-len('_protein.pdb')]
                lig = next((p for p in (os.path.join(d, f'{name}_ligands.sdf'),
                                        os.path.join(d, f'{name}_ligand.sdf')) if os.path.isfile(p)), None)
                if lig is None:
                    self.warnings.append(f'{os.path.basename(pdb)}: no {name}_ligands.sdf; skipped')
                    continue
                cof = os.path.join(d, f'{name}_cofactor.sdf')
                pairs.append((pdb, lig, cof if os.path.isfile(cof) else None))
            if not pairs:
                raise BindingSettingsError(f'no <name>_protein.pdb + <name>_ligands.sdf pairs in {d}')
        elif self.pairs:
            for p in self.pairs:
                p = list(p) if isinstance(p, (list, tuple)) else [p]
                if len(p) not in (2, 3):
                    raise BindingSettingsError(f'pairs: each entry is [protein.pdb, ligands.sdf] or '
                                               f'[protein.pdb, ligands.sdf, cofactor.sdf], got {p}')
                pairs.append(tuple(pth.input_file(self.input_path, x) for x in p)
                             + ((None,) if len(p) == 2 else ()))
        else:
            pairs.append((pth.input_file(self.input_path, self.protein_pdb),
                          pth.input_file(self.input_path, self.in_mol),
                          pth.input_file(self.input_path, self.cofactor_sdf)
                          if self.cofactor_sdf else None))
        # binding reads SDF ligands only: it needs the bonds the file states (OpenFF
        # parametrization, rotatable bonds) and the pose the file holds.
        for _p in pairs:
            for _f in (_p[1], _p[2]):
                if _f:
                    mi.refuse_format('binding', mi.fmt_of(_f), BindingSettingsError)
        if not self.perform_mm_min:
            cof = sorted({os.path.basename(p[2]) for p in pairs if p[2]})
            if cof:
                raise BindingSettingsError(
                    f'perform_mm_min: False does not take a cofactor SDF ({", ".join(cof)}): the '
                    f'cofactor charge comes from the MM parametrization. Keep the cofactor in the '
                    f'minimized PDB instead and name its residue in pocket_residues')
        missing = [f for p in pairs for f in p if f is not None and not os.path.isfile(f)]
        if missing:
            raise BindingSettingsError('input file(s) not found: ' + ', '.join(missing))
        labels = [protein_label(p[0]) for p in pairs]
        if len(set(labels)) != len(labels):
            raise BindingSettingsError(f'the protein names must be unique (they name the outputs; a '
                                       f'trailing "_protein" is dropped): {labels}')
        self.pair_list = pairs
        if not self.pair_labels:                    # one key per input file, as the file is named
            self.pair_labels = [(protein_label(p[0]), None) for p in pairs]
        if not self.perform_mm_min and self.extract_pocket:   # every input holds the given pocket
            from pergamonn.protein_tools import pocket as pk
            for pdb, _lig, _cof in pairs:
                keys, missing, ambiguous = resolve_pocket_keys(pk.read_pdb(pdb), self.pocket_keys)
                if missing or ambiguous:
                    raise BindingSettingsError(
                        pocket_residue_error(pdb, missing, ambiguous, self.pocket_keys))
        self.picklefile = _under(self.savedir, self.pickle_out)
        if self.logfile:
            self.logfile = _under(self.savedir, self.logfile)
        self.structures_dir = self.savedir     # the structures go into the output folder itself

    def _conformation_pairs(self, d):
        """The input folder without the MM step -- <base>_protein_<n>.pdb + <base>_ligand_<n>.sdf.

        The inputs are conformations of ONE protein, so every file shares one <base>: a second
        base in the folder (bace next to tyk2) is an error, and so is a protein without its
        ligand file or a ligand file without its protein. The results are keyed <base>_<n>."""
        if not os.path.isdir(d):
            raise BindingSettingsError(f'the input folder does not exist: {d}')
        mode = 'extract_pocket: False' if not self.extract_pocket else 'perform_mm_min: False'
        pat = re.compile(r'^(?P<base>.+)_protein_(?P<n>\d+)\.pdb$')
        lig_pat = re.compile(r'^(?P<base>.+)_ligands?_(?P<n>\d+)\.sdf$')
        prot, bases = {}, {}
        for f in sorted(os.path.basename(x) for x in glob.glob(os.path.join(d, '*.pdb'))):
            m = pat.match(f)
            if not m:
                raise BindingSettingsError(
                    f'{f} does not follow the naming of {mode}; every PDB of '
                    f'{os.path.basename(d)} must be <base>_protein_<n>.pdb (conformations of one '
                    f'protein, numbered)')
            prot[(m.group('base'), int(m.group('n')))] = os.path.join(d, f)
            bases.setdefault(m.group('base'), []).append(f)
        if not prot:
            raise BindingSettingsError(
                f'no <base>_protein_<n>.pdb in {d}; {mode} expects conformations of one protein: '
                f'<base>_protein_1.pdb + <base>_ligand_1.sdf, _2, ...')
        ligs = {}
        for f in sorted(os.path.basename(x) for x in glob.glob(os.path.join(d, '*.sdf'))):
            m = lig_pat.match(f)
            if m:
                ligs[(m.group('base'), int(m.group('n')))] = os.path.join(d, f)
                bases.setdefault(m.group('base'), []).append(f)
        if len(bases) > 1:
            which = '; '.join(f'{b}: {", ".join(sorted(fs))}' for b, fs in sorted(bases.items()))
            raise BindingSettingsError(
                f'{os.path.basename(d)} holds {len(bases)} different proteins ({which}). '
                f'{mode} takes conformations of ONE protein (the same pocket is used for every '
                f'input), so keep one <base> per folder')
        lonely_p = sorted(k for k in prot if k not in ligs)
        lonely_l = sorted(k for k in ligs if k not in prot)
        if lonely_p or lonely_l:
            msg = []
            for b, n in lonely_p:
                msg.append(f'{b}_protein_{n}.pdb has no {b}_ligand_{n}.sdf')
            for b, n in lonely_l:
                msg.append(f'{os.path.basename(ligs[(b, n)])} has no {b}_protein_{n}.pdb')
            raise BindingSettingsError('unpaired input file(s): ' + '; '.join(msg))
        keys = sorted(prot, key=lambda k: k[1])
        # one results key for the whole set: the conformations of one protein belong together
        self.pair_labels = [(base, n) for base, n in keys]
        return [(prot[k], ligs[k], None) for k in keys]

    def mm_settings(self):
        from pergamonn.mm.complex_min import MMSettings
        return MMSettings(protein_ff=self.protein_ff, ligand_ff=self.ligand_ff,
                          charge_methods=self.charge_methods, implicit=self.implicit,
                          restrain=self.mm_restrain, k_restraint=self.mm_k_restraint,
                          tolerance=self.mm_tolerance, nsteps=self.mm_nsteps,
                          keep_water=self.keep_water, device=self.mm_device, gpuid=self.gpuid,
                          precision=self.mm_precision)


# ---------------------------------------------------------------------------------------------
def _kcal(e):
    return None if e is None else float(e) * HARTREE2KCAL


def _rmsd(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    return float(np.sqrt(((a @ r - b) ** 2).sum(1).mean()))


def single_points(fn, systems, batchsize_atoms):
    """Energies (Hartree) of systems [(numbers, xyz A, charge)], batched by size (smallest
    first, as many per model call as batchsize_atoms allows)."""
    order = sorted(range(len(systems)), key=lambda i: len(systems[i][0]))
    out = [None] * len(systems)
    dev = next(fn.parameters()).device
    k = 0
    while k < len(order):
        n_max = len(systems[order[k]][0])
        chunk = [order[k]]
        while k + len(chunk) < len(order):
            nxt = order[k + len(chunk)]
            n_max2 = max(n_max, len(systems[nxt][0]))
            if n_max2 * (len(chunk) + 1) > batchsize_atoms:
                break
            n_max = n_max2
            chunk.append(nxt)
        coord = padding_coords([[tuple(x) for x in systems[i][1]] for i in chunk], 0.0)
        numbers = padding_species([list(systems[i][0]) for i in chunk], 0)
        c = torch.as_tensor(np.asarray(coord), dtype=torch.float32, device=dev)
        z = torch.as_tensor(np.asarray(numbers), dtype=torch.long, device=dev)
        q = torch.as_tensor([float(systems[i][2]) for i in chunk], dtype=torch.float32, device=dev)
        with torch.enable_grad():
            e, _, _ = fn(c, z, q)
        for i, ei in zip(chunk, e.detach().cpu().numpy()):
            out[i] = float(ei) * EV2HARTREE
        k += len(chunk)
    return out


# ---------------------------------------------------------------------------------------------
class calc_binding:

    def __init__(self, config=None, config_dict=None, logfile=None, config_file=None):
        # The MM / MD packages, before anything else: the command line checks them too, but
        # this is the entry point of the Python API, and a BindingError here is clearer than
        # a ModuleNotFoundError from the first step that needs a force field.
        from pergamonn.utilities.environment import missing_mm, mm_missing_text
        gone = missing_mm()
        if gone:
            raise BindingSettingsError(mm_missing_text(gone))
        # config_file: where the config YAML lives, for the path defaults, when the
        # settings are handed over as a dict instead of a file (config_dict)
        self.config_file = config_file or config
        self.config, self.config_dict, self.logfile = config, config_dict, logfile
        self.settings = None

    def _load_settings(self):
        if self.config is not None:
            with open(self.config) as fh:
                cfg = yaml.safe_load(fh) or {}
            return BindingSettings.from_dict(cfg, logfile=self.logfile,
                                              config_file=self.config_file)
        if self.config_dict is not None:
            return BindingSettings.from_dict(self.config_dict, logfile=self.logfile,
                                              config_file=self.config_file)
        raise BindingSettingsError('no settings given; use --config settings.yaml')

    def run(self):
        try:
            self.settings = self._load_settings()
        except ValueError as err:                       # BindingSettingsError and _as_bool errors
            print(f'@ ERROR: {err}', flush=True)
            sys.exit(1)
        s = self.settings
        os.makedirs(s.savedir, exist_ok=True)
        os.makedirs(s.structures_dir, exist_ok=True)
        with contextlib.ExitStack() as stack:
            if s.logfile:
                os.makedirs(os.path.dirname(s.logfile), exist_ok=True)
                log = stack.enter_context(open(s.logfile, 'w'))
                stack.enter_context(contextlib.redirect_stdout(log))
            pergamonn_header()
            print_section_header(BANNER, self._print_config())
            print_environment()                        # machine and package versions
            benchmark.start('binding')   # times the parts listed in benchmark.PARTS
            tail = benchmark.tail()
            stack.callback(tail.print)                 # the log ends with TIMINGS, even on an error
            lw = mlip_registry.license_warning([s.gas_key])
            if lw:
                print(lw, flush=True)
                if sys.stdout is not sys.__stdout__:
                    print(lw, file=sys.__stdout__, flush=True)
            for msg in s.warnings:
                print(f'@ WARNING: {msg}', flush=True)
            import pergamonn.mm
            pergamonn.mm.set_verbosity(s.mm_verbose)   # library chatter of the MM step
            benchmark.stage('model load')
            self.gas_fn = load_engrad_fn(s.gas_key, s.torch_device, s.gas_long_range)
            self.cpcm_fn = load_engrad_fn(CPCM_MODEL, s.torch_device)
            self.nb_fn = load_engrad_fn(CPCM_NB_MODEL, s.torch_device) if s.opt_in_pocket else None
            results = {}
            for pair, (key, conf) in zip(s.pair_list, s.pair_labels):
                print(f'\n{"=" * 90}\nprotein {os.path.basename(pair[0])}, ligands {os.path.basename(pair[1])}'
                      + (f', cofactor {os.path.basename(pair[2])}' if pair[2] else '')
                      + (f' -> {key}, conformation {conf}' if conf is not None else ''), flush=True)
                block = self.process_pair(*pair, conformation=conf)
                dest = results.setdefault(key, {})
                for title, d in block.items():      # one key per protein: keep the titles apart
                    name = title
                    if name in dest:
                        name = f'{title}_{conf}' if conf is not None else f'{title}_2'
                        k = 2
                        while name in dest:
                            name, k = f'{title}_{conf}_{k}' if conf is not None else f'{title}_{k}', k + 1
                        print(f'@ WARNING: the ligand title {title!r} is already in the results of '
                              f'{key}; this one is kept as {name!r}', flush=True)
                    dest[name] = d
            timings = benchmark.finish()
            results[benchmark.RESULTS_KEY] = timings
            self.write_pickle(results)
            print(f'\nresults written to {s.picklefile}', flush=True)
            n_err = sum(1 for p in benchmark.results_only(results).values()
                        for d in p.values() if d.get('errors'))
            if n_err:
                print(f'@ WARNING: {n_err} ligand(s) have errors (see "errors" in the results)', flush=True)
            tail.print(timings)
        return results

    def _print_config(self):
        s = self.settings
        return {
            'pairs (protein, ligands, cofactor)': [' + '.join(os.path.basename(x) for x in p if x)
                                                   for p in s.pair_list],
            'gas model (E_PL, E_P, E_L)': mlip_registry.describe(s.gas_key),
            'gas D3 / Coulomb': lr.long_range_text(s, s.gas_long_range),
            'CPCM model (bound, local min)': mlip_registry.describe(CPCM_MODEL),
            'solvent': 'water (CPCM)',
            'pocket sphere': f'rcut {s.rcut} A + half the diagonal of the box over all ligands',
            'bound conformation': ('pocket optimization (free side chains within '
                                   f'{s.free_cutoff} A sphere, fmax {s.fmax_pocket} eV/A, '
                                   f'model {CPCM_NB_MODEL})' if s.opt_in_pocket else
                                   'restrained minimization of the ligand (rotatable heavy-atom '
                                   'torsions held)'),
            'optimizer engine': s.engine + ('' if s.engine != 'ase'
                                            else f' ({s.ase_optimizer.upper()})'),
            'torsions to hold': s.rotor_source,
            'MM minimization': ('yes' if s.perform_mm_min else
                                'no (perform_mm_min: False; the inputs are used as they are)'),
            'pocket extraction': ('yes' if s.extract_pocket else
                                  'no (extract_pocket: False; the input PDB is the pocket)'),
            'pocket residues': (f'from the ligands (rcut {s.rcut} + d)' if s.perform_mm_min else
                                residue_text(s.pocket_keys, limit=8) if s.extract_pocket else
                                'every residue of the input PDB'),
            **({'pocket charge': (f'{s.protein_charge:+d} (protein)'
                                  + (' + ' + ', '.join(f'{q:+d} ({nm} {no})'
                                                       for no, nm, q in s.cofactor_list)
                                     if s.cofactor_list else ', no cofactor'))}
               if not s.perform_mm_min else {}),
            'conformer fmax / frms (eV/A)': f'{s.fmax_conformer} / {s.frms_conformer}',
            'max steps': s.max_iter * s.opt_steps,
            'only interaction energy': s.only_inter,
            'MM': (f'{s.protein_ff} + {s.ligand_ff}, charges {"/".join(s.charge_methods) if not isinstance(s.charge_methods, str) else s.charge_methods}, '
                   f'implicit {s.implicit}, {s.mm_nsteps} steps, restraints {s.mm_restrain}, '
                   f'device {s.mm_device}'
                   + (', library INFO messages shown (mm_verbose)' if s.mm_verbose else '')),
            'NNP device': str(s.torch_device),
            'GPU number (gpuid)': s.gpuid if s.gpuid is not None else '- (chosen by the platform)',
            'batchsize (atoms)': s.batchsize_atoms,
            'model folders': ' then '.join(mlip_registry.model_dirs()),
            'output directory': s.savedir,
            'output pickle': os.path.basename(s.picklefile),
            'log file': os.path.basename(s.logfile) if s.logfile else '-',
        }

    # -----------------------------------------------------------------------------------------
    def _selection_from_residues(self, ref, protein_pdb):
        """A PocketSelection built from pocket_residues, exactly as given.

        pocket_extend, pocket_fill_gap and rcut play no part: the listed residues are the
        pocket. The residues are checked against every input PDB when the settings are read,
        so a failure here means the file changed since."""
        from pergamonn.protein_tools import pocket as pk
        keys, missing, ambiguous = resolve_pocket_keys(ref, self.settings.pocket_keys)
        if missing or ambiguous:
            raise BindingSettingsError(pocket_residue_error(protein_pdb, missing, ambiguous,
                                                            self.settings.pocket_keys))
        by_key = {tuple(r[:3]): i for i, r in enumerate(ref.residues)}
        xyz = np.vstack([ref.xyz[ref.residues[by_key[k]][4]] for k in keys])
        centre = (xyz.min(0) + xyz.max(0)) / 2
        # no sphere here: the residues are given, so radius / d / rcut have no value to report
        return pk.PocketSelection(keys, centre, None, None, None, len(keys))

    def _check_pocket_residues(self, ref, sel, protein_pdb):
        """What the pocket is made of: protein residues, water, and the declared cofactor(s).

        Anything else stops the run with a message naming the residues and the keys to give for
        them, since without the MM step PERGAMONN has no force field to charge them with."""
        from pergamonn.protein_tools import pocket as pk
        s = self.settings
        by_key = {tuple(r[:3]): i for i, r in enumerate(ref.residues)}
        declared = {(no, nm) for no, nm, _q in s.cofactor_list}
        found, unknown = set(), []
        for key in sel.keys:
            chain, seq, ic = key
            resn = ref.residues[by_key[key]][3].strip().upper()
            if (seq, resn) in declared:
                found.add((seq, resn))
            elif resn in pk.AMINO or resn in pk.WATER:
                continue
            else:
                unknown.append(f'{resn} {chain}:{seq}{ic}')
        pdb = os.path.basename(protein_pdb)
        absent = sorted(declared - found)
        msg = []
        if unknown:
            msg.append(
                f'the pocket of {pdb} holds residue(s) that are not protein and not declared as a '
                f'cofactor: {", ".join(unknown)}. Protein residues (protonation variants included: '
                f'ASH, GLH, LYN, HID, HIE, HIP, CYM, CYX, ACE, NME) and water are charged by '
                f'PERGAMONN; for anything else give cofactor_residue_no, cofactor_residue_name and '
                f'cofactor_charge (one per cofactor), because without the MM step there is no force '
                f'field to take its charge from')
        if absent:
            msg.append(
                f'the declared cofactor(s) {", ".join(f"{nm} {no}" for no, nm in absent)} are not '
                f'in the pocket of {pdb}: check cofactor_residue_no / cofactor_residue_name, and '
                f'that the residue is listed in pocket_residues')
        if msg:
            raise BindingSettingsError(' '.join(msg))
        return [(no, nm, q) for no, nm, q in s.cofactor_list]

    def _pair_as_pocket(self, protein_pdb, ligands_sdf, stem, mols, names, res, ok):
        """extract_pocket: False -- the input PDB is the pocket; the run starts at the energies.

        No MM, no selection: every residue of the file is the pocket. Open backbone atoms are
        capped here if the user has not capped them (H, or ACE / NME residues), the charge is
        protein_charge + the declared cofactor charges, and the poses are used as they are."""
        from pergamonn.protein_tools import pocket as pk
        from rdkit import Chem
        s = self.settings
        benchmark.stage('STEP 0-2 skipped: the input is the pocket')
        ref = pk.read_pdb(protein_pdb)
        pdb = os.path.basename(protein_pdb)
        print(f'STEP 0-2 skipped (extract_pocket: False): {pdb} is taken as the pocket, '
              f'{len(ref.residues)} residue(s), {len(ref)} atoms', flush=True)
        open_atoms = pk.open_backbone(ref)
        if open_atoms:
            ref, caps = pk.cap_structure(ref, open_atoms)
            print(f'@ WARNING: {pdb} has {len(caps)} open backbone atom(s) (no H and no ACE / NME '
                  f'next to them): PERGAMONN capped them with hydrogens at '
                  f'{", ".join(t for _i, t in caps[:6])}'
                  f'{" ..." if len(caps) > 6 else ""}. The capped pocket is what the models see '
                  f'and what is written to the structures; cap the input yourself if you want '
                  f'other caps (ACE / NME)', flush=True)
        else:
            caps = []
            print(f'{pdb}: the backbone is capped already (H, or ACE / NME); nothing added',
                  flush=True)
        sel = pk.PocketSelection([tuple(r[:3]) for r in ref.residues],
                                 (ref.xyz.min(0) + ref.xyz.max(0)) / 2, None, None, None,
                                 len(ref.residues))
        cof_list = self._check_pocket_residues(ref, sel, protein_pdb)
        q_cof = sum(q for _, _, q in cof_list)
        # the same cross-check as the other route: the side chains against protein_charge
        ss = set()
        for i, j in pk.inter_residue_bonds(ref):
            if ref.element[i] == 'S' and ref.element[j] == 'S':
                ss.update((int(ref.res_index[i]), int(ref.res_index[j])))
        declared = {(no, nm) for no, nm, _q in cof_list}
        skip = {r for r in range(len(ref.residues))
                if (ref.residues[r][1], ref.residues[r][3].strip().upper()) in declared}
        derived, odd = pk.derived_charge(ref, skip=skip, ss_bonded=ss)
        # the protonation states read from the side chains, where they differ from the name
        if odd:
            print(f'{pdb}: protonation read from the side chains: {pk.state_text(odd)}', flush=True)
        if derived != int(s.protein_charge):
            print(f'@ WARNING: protein_charge {s.protein_charge:+d}, but the side chains of '
                  f'{pdb} add up to {derived:+d} (the protonation of ASP/GLU/HIS/LYS/ARG/CYS/TYR, '
                  f'the termini and any ion). The given value is used; check the protonation of '
                  f'the input pocket if that is not what you expect', flush=True)
        pocket = pk.Pocket(ref, int(s.protein_charge) + q_cof,
                           [tuple(r[:4]) for r in ref.residues], caps, sel.centre,
                           None, None, None, len(ref.residues))
        print(f'pocket: {len(ref)} atoms, charge {pocket.charge:+d} '
              f'(protein_charge {s.protein_charge:+d}'
              + (f' + cofactor_charge {q_cof:+d}' if cof_list else '')
              + f'), {len(caps)} cap(s) added', flush=True)
        cofactors = [{'resname': nm, 'charge': q,
                      'n_atoms': int(sum(1 for x in ref.resname if x.strip().upper() == nm))}
                     for _no, nm, q in cof_list]
        free_keys = set()
        if s.opt_in_pocket:                 # the free side chains, around the poses themselves
            centre, _rad, d, _p1, _p2 = pk.ligand_sphere(
                [mols[i].GetConformer().GetPositions() for i in ok], 0.0)
            fr, _ = pk.select_residues(ref, centre, s.free_cutoff + d, extend=0, fill_gap=0,
                                       keep_water=s.keep_water)
            free_keys = {tuple(ref.residues[r][:3]) for r in fr}
            print(f'       free side chains: {len(free_keys)} residue(s) within R = '
                  f'{s.free_cutoff + d:.2f} A of the poses (free_cutoff {s.free_cutoff} + d)',
                  flush=True)
        data = {}
        for i in ok:
            data[i] = {'mm': None, 'full': ref, 'pocket': pocket, 'cofactors': cofactors,
                       'lig_xyz': np.asarray(mols[i].GetConformer().GetPositions()),
                       'lig_charge': Chem.GetFormalCharge(mols[i])}
        return self._finish_pair(stem, ligands_sdf, mols, names, res, ok, data, sel, None,
                                 free_keys, {nm for _no, nm, _q in cof_list})

    def _pair_without_mm(self, protein_pdb, ligands_sdf, stem, mols, names, res, ok):
        """perform_mm_min: False -- the input protein and poses are used as they are.

        No OpenMM: the pocket is the pocket_residues of this PDB, its charge comes from the
        side chains (pergamonn.protein_tools.pocket.residue_state), and the ligand
        coordinates are the ones in the SDF. One pocket serves every ligand of the file, since
        they all sit in the same protein conformation."""
        from pergamonn.protein_tools import pocket as pk
        from rdkit import Chem
        s = self.settings
        benchmark.stage('STEP 0 pocket from pocket_residues')
        ref = pk.read_pdb(protein_pdb)
        sel = self._selection_from_residues(ref, protein_pdb)
        print(f'STEP 0 pocket: {len(sel.keys)} residue(s) from pocket_residues, the same in every '
              f'input PDB: {residue_text(sel.keys)}', flush=True)
        print(f'STEP 1 MM minimization: skipped (perform_mm_min: False); {os.path.basename(protein_pdb)} '
              f'and the poses are used as they are', flush=True)
        cof_list = self._check_pocket_residues(ref, sel, protein_pdb)
        benchmark.stage('STEP 2 pocket extraction')
        by_key = {tuple(r[:3]): i for i, r in enumerate(ref.residues)}
        q_given = {k: q for k in sel.keys for no, nm, q in cof_list
                   if (k[1], ref.residues[by_key[k]][3].strip().upper()) == (no, nm)}
        try:
            pocket = pk.extract_pocket(ref, selection=sel, residue_charges=q_given or None)
        except pk.PocketError as err:
            msg = f'pocket of {os.path.basename(protein_pdb)}: {err}'
            print(f'@ WARNING: {msg}', flush=True)
            for n in names:
                res[n]['errors'].append(msg)
            return res
        # the charges are the user's: protein_charge + the declared cofactor charges. The sum of
        # the side-chain rules is only a cross-check (a typo, or an unexpected protonation)
        q_cof = sum(q for _, _, q in cof_list)
        derived = int(pocket.charge) - q_cof
        pocket.charge = int(s.protein_charge) + q_cof
        print(f'STEP 2 pocket: {len(pocket.structure)} atoms, charge {pocket.charge:+d} '
              f'(protein_charge {s.protein_charge:+d}'
              + (f' + cofactor_charge {q_cof:+d}' if cof_list else '')
              + f'), {len(pocket.caps)} caps (one pocket for all {len(ok)} ligand(s) of this '
              f'file)', flush=True)
        # the protonation states PERGAMONN reads from the side chains, where they differ from
        # the residue name (a pocket prepared by hand keeps HIS for HID, HIE and HIP alike)
        keep = {by_key[k] for k in sel.keys}
        _q, odd = pk.derived_charge(ref, skip=set(range(len(ref.residues))) - keep)
        if odd:
            print(f'pocket protonation read from the side chains: {pk.state_text(odd)}', flush=True)
        if derived != int(s.protein_charge):
            print(f'@ WARNING: protein_charge {s.protein_charge:+d}, but the side chains of the '
                  f'pocket of {os.path.basename(protein_pdb)} add up to {derived:+d} (the '
                  f'protonation of ASP/GLU/HIS/LYS/ARG/CYS/TYR, the termini and any ion). The '
                  f'given value is used; check the protonation of the PDB if that is not what '
                  f'you expect', flush=True)
        cofactors = [{'resname': nm, 'charge': q,
                      'n_atoms': int(sum(1 for x in pocket.structure.resname
                                         if x.strip().upper() == nm))}
                     for _no, nm, q in cof_list]
        data = {}
        for i in ok:
            data[i] = {'mm': None, 'full': ref, 'pocket': pocket, 'cofactors': cofactors,
                       'lig_xyz': np.asarray(mols[i].GetConformer().GetPositions()),
                       'lig_charge': Chem.GetFormalCharge(mols[i])}
        return self._finish_pair(stem, ligands_sdf, mols, names, res, ok, data, sel, None,
                                 set(), set())

    # -----------------------------------------------------------------------------------------
    def process_pair(self, protein_pdb, ligands_sdf, cofactor_sdf, conformation=None):
        from pergamonn.mm.complex_min import AMINO, ComplexMinimizer, MMError, read_sdf
        from pergamonn.protein_tools import pocket as pk
        from rdkit import Chem
        s = self.settings
        stem = protein_label(protein_pdb)
        benchmark.stage('read ligands' + (' + MM set-up of the protein' if s.perform_mm_min else ''))
        mols, titles = read_sdf(ligands_sdf)
        names = _unique(titles)
        res = {n: {'errors': []} for n in names}
        self._conformation = conformation           # written into every block of this pair
        ok = [i for i, m in enumerate(mols) if m is not None]
        for i, m in enumerate(mols):
            if m is None:
                res[names[i]]['errors'].append('the SDF entry could not be read')
            elif not any(a.GetAtomicNum() == 1 for a in m.GetAtoms()):
                res[names[i]]['errors'].append('no hydrogens in the input')
        ok = [i for i in ok if not res[names[i]]['errors']]
        if not ok:
            return res
        if not s.extract_pocket:
            return self._pair_as_pocket(protein_pdb, ligands_sdf, stem, mols, names, res, ok)
        if not s.perform_mm_min:
            return self._pair_without_mm(protein_pdb, ligands_sdf, stem, mols, names, res, ok)

        # STEP 0: one pocket selection for all ligands of the file, on the input protein
        mm_set = s.mm_settings()
        mm_set.cofactor_sdf = (cofactor_sdf,) if cofactor_sdf else ()
        try:
            cm = ComplexMinimizer(protein_pdb, mm_set)
        except (MMError, Exception) as err:                   # noqa: BLE001 (reported per ligand)
            msg = f'MM set-up of {os.path.basename(protein_pdb)} failed: {err}'
            print(f'@ WARNING: {msg}', flush=True)
            for n in names:
                res[n]['errors'].append(msg)
            return res
        print(f'protonation states: {{{", ".join(f"{k}: {len(v)}" for k, v in sorted(cm.states.items()))}}}'
              + (f'; caps renamed {cm.renamed_caps}' if cm.renamed_caps else '')
              + (f'; removed {cm.removed}' if cm.removed else '')
              + (f'; cofactors {[c["residue"] for c in cm.cofactors]}' if cm.cofactors else ''), flush=True)
        benchmark.stage('STEP 0 pocket selection')
        ref = cm.reference_structure()
        sel = pk.select_pocket(ref, [mols[i].GetConformer().GetPositions() for i in ok], s.rcut,
                               s.pocket_extend, s.pocket_fill_gap, s.keep_water)
        print(f'STEP 0 pocket: one sphere for {len(ok)} ligand(s): R = {sel.radius:.2f} A '
              f'(rcut {s.rcut} + d {sel.d:.2f}), {sel.n_direct} residues inside, {len(sel.keys)} '
              f'after extension / gap filling', flush=True)
        free_keys = set()
        if s.opt_in_pocket:
            fr, _ = pk.select_residues(ref, sel.centre, s.free_cutoff + sel.d, extend=0, fill_gap=0,
                                       keep_water=s.keep_water)
            free_keys = {tuple(ref.residues[r][:3]) for r in fr}
            print(f'       free side chains: {len(free_keys)} residue(s) within R = '
                  f'{s.free_cutoff + sel.d:.2f} A (free_cutoff {s.free_cutoff} + d)', flush=True)
        cof_names = {c['resname'] for c in cm.cofactors}

        # STEP 1 + 2: MM minimization and pocket of each complex (in memory)
        benchmark.stage('STEP 1 MM minimization + STEP 2 pocket')
        print('STEP 1 MM minimization + STEP 2 pocket', flush=True)
        data = {}
        for i in ok:
            n = names[i]
            try:
                r = cm.minimize(mols[i], n)
            except Exception as err:                       # noqa: BLE001 (kept in the results)
                res[n]['errors'].append(f'MM minimization failed: {err}')
                print(f'@ WARNING: {n}: MM minimization failed: {err}', flush=True)
                continue
            full = pk.structure_from_openmm(r['protein_topology'], r['protein_positions'], AMINO)
            rq = {(c, int(rid)): q for (c, rid), q in r['residue_charges'].items()}
            charges = {tuple(x[:3]): rq.get((x[0], x[1])) for x in full.residues}
            try:
                p = pk.extract_pocket(full, selection=sel, residue_charges={k: v for k, v in charges.items()
                                                                            if v is not None})
            except pk.PocketError as err:
                res[n]['errors'].append(f'pocket: {err}')
                continue
            cof_in = [{'resname': c['resname'],
                       'charge': Chem.GetFormalCharge(c['rdkit']),
                       'n_atoms': int(sum(1 for x in p.structure.resname if x == c['resname']))}
                      for c in cm.cofactors]
            data[i] = {'mm': r, 'full': full, 'pocket': p, 'lig_xyz': np.asarray(r['ligand_xyz']),
                       'lig_charge': Chem.GetFormalCharge(mols[i]), 'cofactors': cof_in}
            print(f'  {n:<20s} MM {r["E_mm_initial_kJmol"]:12.1f} -> {r["E_mm_final_kJmol"]:12.1f} kJ/mol '
                  f'[{r["platform"]}]  pocket {len(p.structure)} atoms, charge {p.charge:+d}, '
                  f'{len(p.caps)} caps', flush=True)
        ok = [i for i in ok if i in data]
        if not ok:
            return res

        return self._finish_pair(stem, ligands_sdf, mols, names, res, ok, data, sel, cm,
                                 free_keys, cof_names)

    def _finish_pair(self, stem, ligands_sdf, mols, names, res, ok, data, sel, cm,
                     free_keys, cof_names):
        """Everything after the pocket is known: the model checks, STEP 3-6, and the outputs.

        Shared by the MM route (process_pair) and perform_mm_min: False (_pair_without_mm), so
        the two differ only in how `data` was filled."""
        s = self.settings
        # model checks (elements, charges) on the systems each model sees
        benchmark.stage('model and charge checks')
        for i in ok:
            d = data[i]
            zl = [a.GetAtomicNum() for a in mols[i].GetAtoms()]
            zp = list(d['pocket'].numbers)
            errs = element_errors(self.gas_fn, [zp + zl], s.gas_key, [d['pocket'].charge + d['lig_charge']])
            errs += element_errors(self.cpcm_fn, [zl], CPCM_MODEL, [d['lig_charge']])
            # the models are closed-shell: an odd electron count means the charges do not add
            # up (a residue charge, the cofactor or the ligand), not an open-shell system
            for what, z, q in (('the pocket + ligand', zp + zl, d['pocket'].charge + d['lig_charge']),
                               ('the ligand', zl, d['lig_charge']), ('the pocket', zp, d['pocket'].charge)):
                if (sum(z) - q) % 2:
                    src = 'the MM residue charges' if s.perform_mm_min else 'the side chains'
                    errs.append(f'{what} has an odd number of electrons ({sum(z) - q}): the charges '
                                f'do not add up (pocket {d["pocket"].charge:+d} from {src}, ligand '
                                f'{d["lig_charge"]:+d} from the SDF), and the models are '
                                f'closed-shell. Check the protonation of the input protein and '
                                f'the ligand')
            for e in errs:
                if e:
                    res[names[i]]['errors'].append(e)
        ok = [i for i in ok if not res[names[i]]['errors']]
        if not ok:
            return res

        # STEP 3: bound conformation
        benchmark.stage('STEP 3 bound conformation')
        if s.opt_in_pocket:
            print(f'STEP 3 bound conformation: pocket optimization ({s.engine})', flush=True)
            self._pocket_opt(mols, data, ok, free_keys, cof_names)
        else:
            tors = self._torsions(ligands_sdf, mols, ok, names, res)
            ok = [i for i in ok if not res[names[i]]['errors']]
            if not ok:
                return res
            print(f'STEP 3 bound conformation: restrained minimization of the ligands in CPCM '
                  f'({s.engine}, rotatable heavy-atom torsions held, {s.rotor_source})', flush=True)
            self._restrained(mols, data, ok, tors)
        for i in ok:
            if data[i]['bound'].get('error'):
                res[names[i]]['errors'].append(f'bound conformation: {data[i]["bound"]["error"]}')
        ok = [i for i in ok if not res[names[i]]['errors']]

        # STEP 4: interaction energy, gas phase
        benchmark.stage('STEP 4 interaction energies, gas (PL, P, L)')
        print(f'STEP 4 interaction energy, gas phase ({s.gas_key})', flush=True)
        systems = []
        for i in ok:
            d = data[i]
            zl = np.array([a.GetAtomicNum() for a in mols[i].GetAtoms()])
            zp, xp, qp = d['pocket'].numbers, d['pocket_xyz'], d['pocket'].charge
            xl, ql = d['bound']['positions'], d['lig_charge']
            systems += [(np.concatenate([zp, zl]), np.vstack([xp, xl]), qp + ql), (zp, xp, qp), (zl, xl, ql)]
        e = single_points(self.gas_fn, systems, s.batchsize_atoms)
        for k, i in enumerate(ok):
            data[i]['E_PL'], data[i]['E_P'], data[i]['E_L'] = e[3 * k: 3 * k + 3]

        # STEP 5 (desolvation, bound ligand in CPCM) and STEP 6 (local minimum)
        if not s.only_inter:
            benchmark.stage('STEP 5 desolvation, bound ligand in CPCM')
            print(f'STEP 5 desolvation: E_gas(L) - E_CPCM(L) of the bound ligands ({CPCM_MODEL})', flush=True)
            if s.opt_in_pocket:                         # bound from the pocket: CPCM single point
                el = single_points(self.cpcm_fn, [(np.array([a.GetAtomicNum() for a in mols[i].GetAtoms()]),
                                                   data[i]['bound']['positions'], data[i]['lig_charge'])
                                                  for i in ok], s.batchsize_atoms)
                for i, v in zip(ok, el):
                    data[i]['E_L_cpcm'] = v
            else:
                for i in ok:
                    data[i]['E_L_cpcm'] = data[i]['bound']['energy']
            benchmark.stage('STEP 6 local minima of the ligands in CPCM')
            print('STEP 6 local minima of the bound ligands in CPCM (batched)', flush=True)
            loc = self._optimize(self.cpcm_fn, mols, [(i, data[i]['bound']['positions']) for i in ok],
                                 s.fmax_conformer, s.frms_conformer)
            for i, r in zip(ok, loc):
                data[i]['local'] = r

        # assemble, write structures
        benchmark.stage('assemble results + write structures')
        for i in ok:
            res[names[i]].update(self._assemble(mols[i], data[i], sel))
        self._write_structures(stem, mols, names, data, ok, cm)
        for i in ok:
            files = data[i].get('files', {})
            res[names[i]]['files'] = files
            cof_files = [v for k, v in files.items() if k.startswith('cofactor_')]
            if cof_files or 'cofactor' in res[names[i]]['mm']:   # no cofactor key without one
                res[names[i]]['mm']['cofactor'] = (cof_files[0] if len(cof_files) == 1 else
                                                   cof_files if cof_files else NO_COFACTOR)
        for i in ok:
            r = res[names[i]]
            if r.get('E_binding_proxy_kcal') is not None:
                print(f'  {names[i]:<20s} E_int {r["E_interaction_gas_kcal"]:9.2f}  E_desolv '
                      f'{r["E_desolvation_kcal"]:8.2f}  E_conf {r["E_conformation_kcal"]:7.2f}  '
                      f'E_binding_proxy {r["E_binding_proxy_kcal"]:9.2f} kcal/mol', flush=True)
            elif r.get('E_interaction_gas_kcal') is not None:
                print(f'  {names[i]:<20s} E_int {r["E_interaction_gas_kcal"]:9.2f} kcal/mol', flush=True)
        return res


    # -----------------------------------------------------------------------------------------
    def _optimize(self, fn, mols, jobs, fmax, frms, torsions=None):
        """Batched FIRE for ligands jobs [(mol index, positions)]; torsions: per job index lists
        held exactly (restrained) or None. One dict per job."""
        from rdkit import Chem
        from pergamonn.opt_tools.batched_optimizer import BatchOptimizer
        s = self.settings
        if not jobs:
            return []
        coord = padding_coords([[tuple(x) for x in pos] for _, pos in jobs], 0.0)
        numbers = padding_species([[a.GetAtomicNum() for a in mols[i].GetAtoms()] for i, _ in jobs], 0)
        charge = [Chem.GetFormalCharge(mols[i]) for i, _ in jobs]
        natoms = [mols[i].GetNumAtoms() for i, _ in jobs]
        restr = None
        if torsions is not None and any(torsions):
            dev = next(fn.parameters()).device
            pos_t = torch.as_tensor(np.asarray(coord), dtype=torch.float64, device=dev)
            restr = rs.RestraintSet('dihedral', torsions, pos_t, 20.0)
        opt = BatchOptimizer(fn, coord, numbers, charge, natoms, fmax=fmax, frms=frms,
                             max_steps=s.max_iter * s.opt_steps, report_every=s.opt_steps,
                             batchsize_atoms=s.batchsize_atoms, restraints=restr,
                             restraint_tol=s.restrain_tol_deg, exact=restr is not None)
        out = opt.run()
        res = []
        for j, (i, _) in enumerate(jobs):
            e = float(out['energy_hartree'][j])
            res.append({'positions': out['positions'][j, :natoms[j]] if np.isfinite(e) else None,
                        'energy': e if np.isfinite(e) else None,
                        'fmax': float(out['fmax_eV_per_A'][j]),
                        'converged': bool(out['converged'][j]),
                        'max_dev': (float(out['max_dev'][j]) if out['max_dev'] is not None
                                    and np.isfinite(out['max_dev'][j]) else None),
                        'error': out['errors'][j]})
        return res

    def _torsions(self, ligands_sdf, mols, ok, names, res):
        """Torsions to hold per ligand index, from rotor_source. A ligand whose list does not
        fit its molecule keeps the error and is dropped by the caller."""
        s = self.settings
        if s.rotor_source == 'openeye':
            oe = rs.oe_torsions(ligands_sdf)       # file order, one list per entry
            if len(oe) != len(mols):
                raise BindingSettingsError(f'OpenEye read {len(oe)} molecule(s) from '
                                           f'{os.path.basename(ligands_sdf)}, RDKit {len(mols)}')
            tors = {i: oe[i] for i in ok}
        else:
            tors = {i: rs.rdkit_torsions(mols[i]) for i in ok}
        for i in list(tors):
            if tors[i]:
                err = rs.validate_indices(tors[i], mols[i].GetNumAtoms(), 'dihedral')
                if err:
                    res[names[i]]['errors'].append(f'{s.rotor_source} torsions: {err}')
                    tors.pop(i)
        return tors

    def _restrained(self, mols, data, ok, tors):
        s = self.settings
        for i in ok:                      # nothing to hold: the step is a free minimization
            if not tors[i]:
                print(f'  {_name_of(mols[i], i):<20s} no rotatable heavy-atom torsion: the bound '
                      f'conformation is an unrestrained minimization in CPCM, so '
                      f'E_conformation is 0 by construction', flush=True)
        if s.engine == 'batched':
            out = self._optimize(self.cpcm_fn, mols, [(i, data[i]['lig_xyz']) for i in ok],
                                 s.fmax_conformer, s.frms_conformer, torsions=[tors[i] for i in ok])
        else:
            out = [self._ase_restrained(mols[i], data[i]['lig_xyz'], data[i]['lig_charge'], tors[i])
                   for i in ok]
        for i, r in zip(ok, out):
            r['n_torsions'] = len(tors[i])
            data[i]['bound'] = r
            data[i]['pocket_xyz'] = data[i]['pocket'].xyz

    def _ase_restrained(self, mol, xyz, charge, torsions):
        """engine: ase -- the bound conformation with ASE: LBFGS or BFGS (ase_optimizer)
        with exact FixInternals
        constraints on the rotatable heavy-atom torsions.

        `epsilon` is FixInternals' own threshold for its position projection. The torsions of
        one rotatable bond come as several dihedrals (every heavy-atom combination around the
        bond), which makes the constraint set nearly linearly dependent: the projection then
        fails at a tight epsilon with `FixInternals.adjust_positions did not converge`, and how
        tight is too tight depends on the geometry, not only on the number of torsions (one
        ligand fails with 4 constraints, another holds 6). So the run is repeated with epsilon
        x10 each time, up to EPSILON_TRIES attempts, as pergamonn.opt_tools does for
        --calc opt: the restraints are still held far inside restrain_tol_deg (deviations of
        1e-7 to 1e-2 degrees in the test ligands). The epsilon that worked is reported, and the
        deviation is checked against restrain_tol_deg by the caller."""
        from ase import Atoms
        from ase.constraints import FixInternals
        s = self.settings
        Optimizer, _ = ase_optimizer(s.ase_optimizer)
        err = None
        for k in range(EPSILON_TRIES if torsions else 1):
            eps = s.epsilon * 10 ** k
            atoms = Atoms(numbers=[a.GetAtomicNum() for a in mol.GetAtoms()],
                          positions=np.asarray(xyz))          # from the input pose every time
            atoms.calc = EnGradASE(self.cpcm_fn, charge)
            target = [atoms.get_dihedral(*map(int, t)) for t in torsions]
            if torsions:
                atoms.set_constraint(FixInternals(
                    dihedrals_deg=[[v, list(map(int, t))] for t, v in zip(torsions, target)],
                    epsilon=eps))
            try:
                conv = Optimizer(atoms, logfile=None).run(fmax=s.fmax_conformer,
                                                          steps=s.max_iter * s.opt_steps)
            except Exception as e:                            # noqa: BLE001 (next epsilon)
                err = f'{type(e).__name__}: {e}'
                continue
            f = atoms.get_forces()
            dev = max((abs((atoms.get_dihedral(*map(int, t)) - v + 180) % 360 - 180)
                       for t, v in zip(torsions, target)), default=0.0)
            if k:
                print(f'  {_name_of(mol, 0):<20s} ASE FixInternals needed epsilon {eps:.0e} '
                      f'({k + 1} attempts); torsions held to {dev:.1e} deg', flush=True)
            return {'positions': atoms.get_positions(),
                    'energy': atoms.get_potential_energy() * EV2HARTREE,
                    'fmax': float(np.linalg.norm(f, axis=1).max()), 'converged': bool(conv),
                    'max_dev': dev, 'epsilon': eps, 'error': None}
        return {'positions': None, 'energy': None, 'fmax': None, 'converged': False,
                'max_dev': None, 'epsilon': None,
                'error': (f'ASE FixInternals did not converge with epsilon up to '
                          f'{s.epsilon * 10 ** (EPSILON_TRIES - 1):.0e} ({EPSILON_TRIES} attempts): '
                          f'{err}. {len(torsions)} torsions over '
                          f'{len({tuple(sorted(t[1:3])) for t in torsions})} rotatable bonds; '
                          f'engine: batched holds them exactly')}

    def _pocket_opt(self, mols, data, ok, free_keys, cof_names):
        """Pocket + ligand optimized together (CPCM, neighbour-list model): the ligand and the
        side chains (all atoms but CA, C, N, O) of the amino acids within free_cutoff are free,
        everything else (backbone, other residues, cofactors, caps) is frozen."""
        from pergamonn.mm.complex_min import AMINO
        from pergamonn.opt_tools.batched_optimizer import BatchOptimizer
        s = self.settings
        jobs = []
        for i in ok:
            d = data[i]
            st = d['pocket'].structure
            free = np.zeros(len(st), dtype=bool)
            for k in range(len(st)):
                key = (st.chain[k], st.resseq[k], st.icode[k])
                if (key in free_keys and st.source[k] >= 0 and st.resname[k] in AMINO
                        and st.name[k] not in BACKBONE):
                    free[k] = True
            nl = mols[i].GetNumAtoms()
            z = np.concatenate([st.numbers, [a.GetAtomicNum() for a in mols[i].GetAtoms()]])
            x = np.vstack([st.xyz, d['lig_xyz']])
            frozen = np.concatenate([~free, np.zeros(nl, dtype=bool)])
            jobs.append((i, z, x, d['pocket'].charge + d['lig_charge'], frozen, len(st)))
            d['n_free'] = int(free.sum())
            d['free_mask'] = free
        if s.engine == 'batched':
            coord = padding_coords([[tuple(p) for p in j[2]] for j in jobs], 0.0)
            numbers = padding_species([list(j[1]) for j in jobs], 0)
            fr = padding_species([list(j[4]) for j in jobs], True)
            opt = BatchOptimizer(self.nb_fn, coord, numbers, [j[3] for j in jobs], [len(j[1]) for j in jobs],
                                 fmax=s.fmax_pocket, frms=s.frms_pocket, max_steps=s.max_iter * s.opt_steps,
                                 report_every=s.opt_steps, batchsize_atoms=s.batchsize_atoms,
                                 frozen=np.asarray(fr, dtype=bool))
            out = opt.run()
            for k, (i, z, x, q, frozen, npk) in enumerate(jobs):
                e = float(out['energy_hartree'][k])
                pos = out['positions'][k, :len(z)]
                data[i]['bound'] = {'positions': pos[npk:], 'energy_complex': e if np.isfinite(e) else None,
                                    'fmax': float(out['fmax_eV_per_A'][k]),
                                    'converged': bool(out['converged'][k]), 'error': out['errors'][k]}
                data[i]['pocket_xyz'] = pos[:npk]
        else:
            from ase import Atoms
            from ase.constraints import FixAtoms
            Optimizer, _ = ase_optimizer(s.ase_optimizer)
            for i, z, x, q, frozen, npk in jobs:
                atoms = Atoms(numbers=z, positions=x)
                atoms.calc = EnGradASE(self.nb_fn, q)
                atoms.set_constraint(FixAtoms(indices=np.where(frozen)[0]))
                try:
                    conv = Optimizer(atoms, logfile=None).run(fmax=s.fmax_pocket,
                                                              steps=s.max_iter * s.opt_steps)
                    pos = atoms.get_positions()
                    data[i]['bound'] = {'positions': pos[npk:], 'energy_complex': atoms.get_potential_energy()
                                        * EV2HARTREE, 'fmax': float(np.linalg.norm(atoms.get_forces(), axis=1).max()),
                                        'converged': bool(conv), 'error': None}
                    data[i]['pocket_xyz'] = pos[:npk]
                except Exception as err:                    # noqa: BLE001
                    data[i]['bound'] = {'positions': None, 'error': f'{type(err).__name__}: {err}'}
                    data[i]['pocket_xyz'] = x[:npk]

    # -----------------------------------------------------------------------------------------
    def _assemble(self, mol, d, sel):
        s = self.settings
        out = {}
        e_pl, e_p, e_l = d['E_PL'], d['E_P'], d['E_L']
        e_int = e_pl - e_p - e_l
        out.update({'E_PL_gas_hartrees': e_pl, 'E_P_gas_hartrees': e_p, 'E_L_gas_hartrees': e_l})
        # the block has the same keys whatever the settings: a step that did not run gives None
        loc = d.get('local') or {}
        e_cpcm = d.get('E_L_cpcm') if not s.only_inter else None
        e_loc = loc.get('energy') if not s.only_inter else None
        out['E_L_cpcm_hartrees'] = e_cpcm
        out['E_L_local_min_cpcm_hartrees'] = e_loc
        out['E_interaction_gas_hartrees'] = e_int
        out['E_interaction_gas_kcal'] = _kcal(e_int)
        e_des = e_l - e_cpcm if e_cpcm is not None else None
        e_conf = e_cpcm - e_loc if (e_cpcm is not None and e_loc is not None) else None
        proxy = e_int + e_des + e_conf if (e_des is not None and e_conf is not None) else None
        out['E_desolvation_hartrees'] = e_des
        out['E_desolvation_kcal'] = _kcal(e_des)
        out['E_conformation_hartrees'] = e_conf
        out['E_conformation_kcal'] = _kcal(e_conf)
        out['E_binding_proxy_hartrees'] = proxy
        out['E_binding_proxy_kcal'] = _kcal(proxy)
        if not s.only_inter:
            if e_conf is not None and _kcal(e_conf) < -0.01:
                d.setdefault('notes', []).append(
                    f'E_conformation {_kcal(e_conf):.3f} kcal/mol < 0: the local minimum is above the bound '
                    f'structure (convergence; fmax_conformer {s.fmax_conformer} eV/A)')
        p = d['pocket']
        b = d['bound']
        heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        out['ligand_charge'] = int(d['lig_charge'])
        out['pocket_charge'] = int(p.charge)
        out['n_atoms'] = {'PL': len(p.structure) + mol.GetNumAtoms(), 'P': len(p.structure),
                          'L': mol.GetNumAtoms()}
        out['models'] = {'gas': s.gas_key, 'cpcm': CPCM_MODEL,
                         **({'pocket_optimization': CPCM_NB_MODEL} if s.opt_in_pocket else {})}
        # the long-range settings of the gas model; every key is None when they could not be
        # applied, so the shape of the results does not depend on the model
        out['long_range'] = lr.long_range_block(s, s.gas_long_range)
        out['bound'] = {
            'method': 'pocket optimization' if s.opt_in_pocket else 'restrained minimization',
            'engine': s.engine,
            'converged': b.get('converged'),
            'fmax_eV_per_A': b.get('fmax'),
            'heavy_atom_rmsd_A': _rmsd(b['positions'][heavy], d['lig_xyz'][heavy]),
            # what that RMSD is measured against: the MM pose, or the input pose
            'rmsd_reference': 'MM-minimized pose' if s.perform_mm_min else 'input pose',
            'n_torsions_held': None, 'torsion_max_dev_deg': None, 'ase_epsilon': None,
            'n_free_pocket_atoms': None, 'max_move_free_pocket_atoms_A': None,
            'max_move_frozen_pocket_atoms_A': None,
        }
        if s.opt_in_pocket:
            move = np.linalg.norm(np.asarray(d['pocket_xyz']) - p.xyz, axis=1)
            fm = d['free_mask']
            out['bound'].update(
                n_free_pocket_atoms=d.get('n_free'),
                max_move_free_pocket_atoms_A=float(move[fm].max()) if fm.any() else 0.0,
                max_move_frozen_pocket_atoms_A=float(move[~fm].max()) if (~fm).any() else 0.0)
        else:
            out['bound'].update(n_torsions_held=b.get('n_torsions'),
                                torsion_max_dev_deg=b.get('max_dev'))
            if s.engine == 'ase':
                # the epsilon FixInternals needed (s.epsilon, or larger after a retry)
                out['bound']['ase_epsilon'] = b.get('epsilon')
            dev = b.get('max_dev')
            if dev is not None and dev > s.restrain_tol_deg:
                d.setdefault('notes', []).append(
                    f'the restrained torsions are held to {dev:.2e} deg, more than '
                    f'restrain_tol_deg {s.restrain_tol_deg}'
                    + (f' (ASE needed epsilon {b["epsilon"]:.0e}; engine: batched holds them '
                       f'exactly)' if s.engine == 'ase' and b.get('epsilon') else ''))
        out['local_min'] = {
            'converged': loc.get('converged'),
            'fmax_eV_per_A': loc.get('fmax'),
            'heavy_atom_rmsd_to_bound_A': (_rmsd(loc['positions'][heavy], b['positions'][heavy])
                                           if loc.get('positions') is not None else None),
        }
        mm = d['mm']
        # the cofactors that ended up inside the pocket: they are part of P
        cof = [c for c in d['cofactors'] if c['n_atoms']]
        q_cof = sum(c['charge'] for c in cof)
        n_cof = sum(c['n_atoms'] for c in cof)
        out['mm'] = {
            'performed': mm is not None,
            'charge_method': mm['charge_method'] if mm else None,
            'platform': mm['platform'] if mm else None,
            'cofactor': NO_COFACTOR,                        # the cofactor SDF, filled in once written
            'cofactor_charge': q_cof if cof else NO_COFACTOR,
            'protein_charge': int(p.charge) - q_cof,        # pocket charge without the cofactors
            'N_protein_atoms': len(p.structure) - n_cof,
            'N_cofactor_atoms': n_cof if cof else NO_COFACTOR,
        }
        out['pocket'] = {k: v for k, v in p.summary().items() if k not in ('n_caps', 'charge')}
        out['pocket']['rcut_A'] = sel.rcut
        out['pocket']['selection'] = ('ligand sphere (rcut + d)' if s.perform_mm_min else
                                      'pocket_residues' if s.extract_pocket else
                                      'the input PDB is the pocket (extract_pocket: False)')
        out['pocket']['residues'] = [f'{c}:{q}{i}' for c, q, i in sel.keys]
        out['pocket']['caps_added'] = len(p.caps)
        out['conformation'] = getattr(self, '_conformation', None)   # <n> of a numbered input
        out['notes'] = d.get('notes', [])
        return out

    def _write_structures(self, stem, mols, names, data, ok, cm):
        """All structures of a pair, once, at the end."""
        from rdkit import Chem
        from rdkit.Geometry import Point3D
        from pergamonn.protein_tools import pocket as pk
        s = self.settings
        tag = 'opt' if s.opt_in_pocket else 'min'
        cof = {c['resname']: c for c in cm.cofactors} if cm is not None else {}

        def sdf(mol, xyz, path, props=None):
            m = Chem.Mol(mol)
            conf = m.GetConformer()
            for a, p in enumerate(xyz):
                conf.SetAtomPosition(a, Point3D(*map(float, p)))
            for k, v in (props or {}).items():
                if v is not None:
                    m.SetProp(k, str(v))
            with Chem.SDWriter(path) as w:
                w.write(m)

        for i in ok:
            d, n = data[i], names[i]
            safe = ''.join(c if c.isalnum() or c in '-_.' else '_' for c in n)
            base = os.path.join(s.structures_dir, f'{stem}_{safe}')
            p = d['pocket']
            st = p.structure
            xyz = d.get('pocket_xyz', st.xyz)
            keep = [k for k in range(len(st)) if st.resname[k] not in cof]   # protein only
            sub = pk.Structure([st.record[k] for k in keep], [st.name[k] for k in keep],
                               [st.resname[k] for k in keep], [st.chain[k] for k in keep],
                               [st.resseq[k] for k in keep], [st.icode[k] for k in keep],
                               [st.element[k] for k in keep], np.asarray(xyz)[keep]).build_residues()
            files = {'pocket_pdb': pk.write_pdb(sub, f'{base}_pocket_{tag}.pdb',
                                                remarks=[f'{stem} {n}: pocket (protein only, H caps), '
                                                         + ('optimized' if s.opt_in_pocket else
                                                            'MM-minimized' if s.perform_mm_min else
                                                            'as given (perform_mm_min: False)')])}
            for rn, c in cof.items():                      # cofactor: from the pocket if inside, else MM
                idx = [k for k in range(len(st)) if st.resname[k] == rn]
                if idx:
                    cx = np.asarray(xyz)[idx]
                else:
                    full = d['full']
                    cx = full.xyz[[k for k in range(len(full)) if full.resname[k] == rn]]
                files[f'cofactor_{rn}_sdf'] = f'{base}_cofactor_{tag}.sdf' if len(cof) == 1 else \
                    f'{base}_cofactor_{rn}_{tag}.sdf'
                sdf(c['rdkit'], cx, files[f'cofactor_{rn}_sdf'])
            if d.get('bound', {}).get('positions') is not None:
                files['ligand_bound_sdf'] = f'{base}_ligand_bound.sdf'
                sdf(mols[i], d['bound']['positions'], files['ligand_bound_sdf'])
            if d.get('local', {}).get('positions') is not None:
                files['ligand_local_min_sdf'] = f'{base}_ligand_local_min.sdf'
                sdf(mols[i], d['local']['positions'], files['ligand_local_min_sdf'])
            d['files'] = {k: os.path.relpath(v, s.savedir) for k, v in files.items()}

    def write_pickle(self, results):
        s = self.settings
        data = {}
        if os.path.isfile(s.picklefile) and not s.overwrite_pickle:
            with open(s.picklefile, 'rb') as fh:
                data = pickle.load(fh)
        data.update(_plain(results))
        with open(s.picklefile, 'wb') as fh:
            pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)


def _plain(o):
    """Plain python copy of the results: numpy scalars and arrays become float/int/list, and
    anything else that is not a str/int/float/bool/None becomes its str(). The pickle then holds
    only built-in types, exactly what the JSON writer used to produce, so it can be read back
    without numpy, RDKit or PERGAMONN itself."""
    if isinstance(o, dict):
        return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return _plain(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if o is None or isinstance(o, (str, int, float, bool)):
        return o
    return str(o)


def _name_of(mol, i):
    return mol.GetProp('_Name') if mol.HasProp('_Name') and mol.GetProp('_Name') else f'molecule {i}'


def protein_label(pdb_path):
    """Name used in the outputs and the results: the PDB stem without '_protein'.

    tyk2_protein.pdb -> tyk2, tyk2_protein_2.pdb -> tyk2_2 (the numbered conformations of
    perform_mm_min: False), 1abc.pdb -> 1abc."""
    stem = Path(pdb_path).stem
    m = re.match(r'^(?P<base>.+)[-_][Pp]rotein(?P<tail>_\d+)?$', stem)
    if m and m.group('base'):
        return m.group('base') + (m.group('tail') or '')
    return stem


def _unique(titles):
    from collections import Counter
    c = Counter(titles)
    return [t if c[t] == 1 else f'{t}_{i}' for i, t in enumerate(titles)]

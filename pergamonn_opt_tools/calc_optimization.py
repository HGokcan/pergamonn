"""``--calc opt``: geometry optimization with AIMNet2 / ANI.

Two kinds of optimization:
  * local (full) optimization                          restrain: False
  * restrained optimization                            restrain: True
      - selected dihedrals / angles / bonds            restrain_dih / restrain_angle / restrain_bond
      - all rotatable torsions, found with RDKit       none of the above given
        (restraints.rdkit_torsions; rotor_source: openeye is optional)
    Targets are the values in the input structures.

Engines (`engine`, the old key restrain_engine is still read):
  * batched (default)  the batched FIRE optimizer (batched_optimizer.py): every molecule of
                       a file at once, on the CPU or a GPU. Restrained: stiff restraint
                       penalties with augmented-Lagrangian updates and an exact projection
                       (restraints.py), within restrain_tol_deg / restrain_tol_bond.
  * ase                ASE, one molecule at a time, on the CPU, with an ASE calculator around
                       the same model wrapper (pergamonn_mlip.engrad.EnGradASE):
                       local       LBFGS or BFGS (ase_optimizer), nothing constrained;
                                   convergence on fmax only
                                   (frms is a batched-engine criterion)
                       restrained  LBFGS or BFGS with exact FixInternals constraints
                                   (restrained_min_performer.py)

Models: one potential energy surface per run, gas (Egas) or CPCM (Esol), from
mlip_models/registry.yaml (missing files are downloaded on first use):
  gas ensemble of model_name (aimnet2-2025 (default), b973c or wb97m; AIMNet2 .pt, the mean
  of the 4 members) / one member (ensemble: False, model_no) / the CPCM ensemble
  (b973c_cpcm, water, .jpt); model_name: aimnet2-pd is a CPCM model itself (B97-3c/CPCM(THF),
  Pd complexes, mean of 4 .pt members), used as the CPCM potential; and with do_qbc each of the 4 members optimizes the molecules
  separately; E_std is the std of their 4 minimum energies.
  Molecules with elements the model does not support are not optimized (error_<label>).

Outputs (all in the output folder, out_path/out_dir): a pickle with per-molecule results,
the optimized structures (<stem>_local_min[_n].sdf or <stem>_restrained_min[_n].sdf), log.
Molecules that fail or do not converge are kept in the outputs with
Converged_<label>: False (and error_<label> when they failed).
"""
import contextlib
import glob
import os
import pickle
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
import yaml

from pergamonn_mlip import registry as mlip_registry
from pergamonn_mlip.engrad import EnGradASE, element_errors
from pergamonn_opt_tools.batched_instantaneous import (
    DEFAULT_GPU_BATCHSIZE_ATOMS, load_engrad_fn, padding_coords,
    padding_species, resolve_device)
from pergamonn_opt_tools.calc_instantaneous import (
    CPCM_MODEL, DEFAULT_GAS_MODEL, QBC_MODEL_NUMBERS, _as_bool, _under, gas_label, model_key,
    solvent_text)
from pergamonn_opt_tools import restraints as rs
from pergamonn_utilities import benchmark
from pergamonn_utilities import paths as pth
from pergamonn_utilities import long_range as lr
from pergamonn_utilities import mol_input as mi
from pergamonn_utilities.environment import print_environment
from pergamonn_utilities.ase_optimizers import ase_optimizer, check_ase_optimizer
from pergamonn_utilities.printing import pergamonn_header, print_section_header, stop
from pergamonn_utilities.units import EV2HARTREE, HARTREE2KCAL

BANNER = """
┌─┐┌─┐┌┬┐┬┌┬┐┬┌─┐┌─┐┌┬┐┬┌─┐┌┐┌
│ │├─┘ │ │││││┌─┘├─┤ │ ││ ││││
└─┘┴   ┴ ┴┴ ┴┴└─┘┴ ┴ ┴ ┴└─┘┘└┘
    """

YAML_KEYS = {
    'in_path': 'in_path', 'in_dir': 'in_dir',
    'in_mol': 'in_mol', 'in_sdf': 'in_mol',          # in_sdf: the old name of in_mol
    'charge': 'charge', 'in_charges': 'in_charges',
    'out_path': 'out_path', 'out_dir': 'out_dir',
    'logfile': 'logfile', 'pickle_out': 'pickle_out',
    'overwrite_pickle': 'overwrite_pickle',
    # the results file used to be JSON: the old key names are still read
    'json_out': 'pickle_out', 'overwrite_json': 'overwrite_pickle',
    'model': 'model', 'model_name': 'model_name',
    'Egas': 'egas', 'egas': 'egas', 'Esol': 'esol', 'esol': 'esol',
    'ensemble': 'ensemble', 'single_model': 'single_model', 'model_no': 'model_no',
    'do_qbc': 'do_qbc',
    'fmax': 'fmax', 'frms': 'frms', 'max_iter': 'max_iter', 'opt_steps': 'opt_steps',
    'device': 'device', 'gpuid': 'gpuid', 'batchsize_atoms': 'batchsize_atoms',
    'restrain': 'restrain', 'restrain_dih': 'restrain_dih',
    'restrain_angle': 'restrain_angle', 'restrain_bond': 'restrain_bond',
    'engine': 'engine', 'restrain_engine': 'engine',          # restrain_engine: the old name
    'rotor_source': 'rotor_source',
    'restrain_k_dih': 'restrain_k_dih', 'restrain_k_angle': 'restrain_k_angle',
    'restrain_k_bond': 'restrain_k_bond', 'restrain_tol_deg': 'restrain_tol_deg',
    'restrain_tol_bond': 'restrain_tol_bond', 'restrain_max_rounds': 'restrain_max_rounds',
    'epsilon': 'epsilon', 'keep_aselogs': 'keep_aselogs',
    'ase_optimizer': 'ase_optimizer',
    'gas_d3_range': 'gas_d3_range', 'gas_smoothing_fraction': 'gas_smoothing_fraction',
    'gas_lr_coulomb': 'gas_lr_coulomb',
    'check_structures': 'check_structures',
    'mult': 'mult', 'multiplicity': 'mult',
}
# keys of other calculation types that may appear in shared YAMLs
IGNORED_KEYS = {'pes', 'scan_step', 'scan_min_val', 'scan_max_val'}

BOOL_KEYS = ('overwrite_pickle', 'egas', 'esol', 'ensemble', 'do_qbc', 'restrain',
             'keep_aselogs', 'check_structures')


# What one model call costs on top of the atoms it evaluates, counted in padded atoms, used
# to group the molecules of a run into optimizer calls (calc_optimization._buckets). Grouping
# molecules of different sizes wastes work, because a call is padded to its largest molecule
# and the model evaluates (and masks) every padded slot; splitting them costs one more call.
# This constant is the exchange rate between the two: how many wasted padded atoms an extra
# call is worth. A conservative estimate -- measure it by timing a batch of n identical
# molecules against n calls of one, and taking the fixed part.
CALL_OVERHEAD_ATOMS = 256
# the dynamic program below is O(n^2); past this many molecules it only looks back this far,
# which leaves the partition near-optimal instead of exact
BUCKET_WINDOW = 2048


class OptSettingsError(ValueError):
    """Invalid or inconsistent settings for an optimization."""


@dataclass
class OptSettings:
    # where the inputs come from and where the outputs go (pergamonn_utilities.paths):
    # in_path / in_dir default to <folder of the config YAML>/input_files, and
    # out_path / out_dir to <folder of the config YAML>/<stem of the config YAML>
    in_path: str = None
    in_dir: str = None
    in_mol: list = field(default_factory=list)
    charge: object = None            # XYZ input only; SDF carries its own charge
    in_charges: str = None           # XYZ input only: a YAML of charge + mult per file
    out_path: str = None
    out_dir: str = None
    logfile: str = None
    pickle_out: str = 'pergamonn_optimization_results.pkl'
    overwrite_pickle: bool = False

    model: str = 'aimnet'
    model_name: str = DEFAULT_GAS_MODEL
    sol_model_name: str = CPCM_MODEL      # derived from model_name (not a YAML key)
    egas: bool = True
    esol: bool = False
    ensemble: bool = True
    single_model: object = None          # accepted for old YAMLs; derived from ensemble/do_qbc
    model_no: int = 0
    do_qbc: bool = False

    fmax: float = 0.003
    frms: float = 0.002
    max_iter: int = 100
    opt_steps: int = 50

    device: str = 'cpu'
    gpuid: int = 0
    batchsize_atoms: int = None
    # long-range terms of the aimnet2_pt models: aimnet adds D3 and Coulomb, the .pt file has
    # neither (pergamonn_utilities.long_range); the defaults ask for the whole D3 sum
    gas_d3_range: str = lr.DEFAULT_D3_RANGE              # full (no cutoff) | default (15 A)
    gas_smoothing_fraction: float = lr.DEFAULT_SMOOTHING   # taper width / cutoff; 0.0: none
    gas_lr_coulomb: str = lr.DEFAULT_LR_COULOMB           # simple | dsf | ewald | pme
    gas_long_range: object = None    # (cutoff, smoothing, method); filled by resolve()

    restrain: bool = False
    restrain_dih: list = None
    restrain_angle: list = None
    restrain_bond: list = None
    engine: str = 'batched'               # batched | ase (both local and restrained)
    rotor_source: str = 'rdkit'           # 'rdkit' (default) or 'openeye' (needs a licence)
    restrain_k_dih: float = 20.0          # eV/rad^2
    restrain_k_angle: float = 50.0        # eV/rad^2
    restrain_k_bond: float = 50.0         # eV/A^2
    restrain_tol_deg: float = 0.01
    restrain_tol_bond: float = 1.0e-4     # A
    restrain_max_rounds: int = 20
    epsilon: float = 1.0e-7               # ASE FixInternals tolerance
    ase_optimizer: str = 'lbfgs'          # engine: ase -- lbfgs | bfgs
    mult: int = None                      # spin multiplicity of every molecule (pergamonn_mlip.spin)
    keep_aselogs: bool = False
    check_structures: bool = True

    # filled by resolve()
    config_file: str = None         # the config YAML, when there is one (path defaults)
    input_path: str = None          # the resolved input folder
    savedir: str = None             # the resolved output folder: every output goes here
    min_dir: str = None             # = savedir (kept so the writing code reads the same)
    inpfiles: list = field(default_factory=list)
    input_fmt: str = None            # 'sdf' or 'xyz'
    charges_file: str = None
    input_warnings: list = field(default_factory=list)
    picklefile: str = None
    torch_device: object = None
    restraint_kind: str = None            # 'dihedral' | 'angle' | 'bond' | None
    restraint_indices: list = None        # None = all rotatable torsions
    warnings: list = field(default_factory=list)

    # ------------------------------------------------------------------
    @classmethod
    def from_yaml(cls, path, logfile=None):
        with open(path) as fh:
            config = yaml.safe_load(fh) or {}
        return cls.from_dict(config, logfile=logfile, config_file=path)

    @classmethod
    def from_dict(cls, config, logfile=None, config_file=None):
        s = cls()
        s.config_file = config_file
        config, old = pth.migrate_old_keys(config)      # inp_path / inp_dir, parentdir / inpdir / savedir
        s.warnings.extend(old)
        for key, value in config.items():
            if key in YAML_KEYS:
                setattr(s, YAML_KEYS[key], value)
            elif key in IGNORED_KEYS:
                s.warnings.append(f'{key!r} belongs to --calc pes and is ignored here')
            else:
                s.warnings.append(f'unknown setting {key!r} is ignored')
        if logfile is not None:
            s.logfile = logfile
        s.resolve()
        return s

    # ------------------------------------------------------------------
    def resolve(self):
        self._coerce_types()
        self._resolve_paths()
        self._resolve_models()
        self._resolve_restraints()
        self._resolve_device()

    def _coerce_types(self):
        try:
            for key in BOOL_KEYS:
                setattr(self, key, _as_bool(getattr(self, key), key))
            if self.single_model is not None:
                self.single_model = _as_bool(self.single_model, 'single_model')
        except ValueError as err:
            raise OptSettingsError(str(err)) from err
        if isinstance(self.in_mol, str):
            self.in_mol = [f.strip() for f in self.in_mol.split(',') if f.strip()]
        self.model = str(self.model).lower()
        self.model_name = str(self.model_name)
        self.ase_optimizer = check_ase_optimizer(self.ase_optimizer, OptSettingsError)
        self.engine = str(self.engine).lower()
        self.rotor_source = str(self.rotor_source).lower()
        try:
            for key in ('model_no', 'gpuid', 'max_iter', 'opt_steps', 'restrain_max_rounds'):
                setattr(self, key, int(float(getattr(self, key))))
            for key in ('fmax', 'frms', 'restrain_k_dih', 'restrain_k_angle', 'restrain_k_bond',
                        'restrain_tol_deg', 'restrain_tol_bond', 'epsilon',
                        'gas_smoothing_fraction'):
                setattr(self, key, float(getattr(self, key)))
            if self.batchsize_atoms is not None:
                self.batchsize_atoms = int(float(self.batchsize_atoms))
            if self.mult is not None:
                self.mult = int(float(self.mult))
        except (TypeError, ValueError) as err:
            raise OptSettingsError(f'invalid number in settings: {err}') from err
        if self.mult is not None and self.mult < 1:
            raise OptSettingsError(f'mult must be >= 1, got {self.mult}')
        if min(self.max_iter, self.opt_steps) < 1:
            raise OptSettingsError('max_iter and opt_steps must be >= 1')

    def _resolve_paths(self):
        """in_path / in_dir -> the input folder, out_path / out_dir -> the output folder.

        Both default to the folder of the config YAML (input_files inside it for the inputs,
        its own stem for the outputs); see pergamonn_utilities.paths. Every output -- the log,
        the results pickle, the optimized structures and the ASE logs -- is written straight
        into the output folder, so min_dir is the output folder itself."""
        self.input_path, self.savedir = pth.resolve_io(
            self.in_path, self.in_dir, self.out_path, self.out_dir,
            config_file=self.config_file, calc='opt')
        if not self.in_mol and not os.path.isdir(self.input_path):
            raise OptSettingsError(
                f'the input folder does not exist: {self.input_path}. Give the molecules '
                f'with in_mol, or point in_path / in_dir at the folder that holds them')
        (self.inpfiles, self.input_fmt), self.input_warnings = mi.select_input_files(
            self.input_path, self.in_mol, OptSettingsError)
        if not self.inpfiles:
            raise OptSettingsError(f'no .sdf or .xyz files found in {self.input_path}')
        self.charges_file = (pth.input_file(self.input_path, self.in_charges)
                             if self.in_charges else None)
        self.picklefile = _under(self.savedir, self.pickle_out)
        if self.logfile:
            self.logfile = _under(self.savedir, self.logfile)
        self.min_dir = self.savedir        # the structures go into the output folder itself

    def _resolve_models(self):
        if self.model not in ('aimnet', 'ani'):
            raise OptSettingsError(f"model must be 'aimnet' or 'ani', got {self.model!r}")
        if self.model == 'aimnet':
            self.model_name, phase = model_key(self.model_name, OptSettingsError)
            if phase == 'cpcm':                 # e.g. aimnet2-pd: the CPCM model is the potential
                if self.do_qbc:
                    raise OptSettingsError(f'model_name: {self.model_name} is a CPCM model without '
                                           f'gas-phase members: do_qbc is not available')
                self.egas, self.esol = False, True
                self.sol_model_name = self.model_name
            else:
                self.sol_model_name = CPCM_MODEL
                if mlip_registry.n_members(self.model_name, 'gas') == 0 and not self.esol and (
                        self.do_qbc or not self.ensemble):
                    raise OptSettingsError(
                        f'model_name: {self.model_name} is a single model (no ensemble members): '
                        f'do_qbc and ensemble: False are not available')
        if self.egas and self.esol:
            raise OptSettingsError('an optimization uses one potential: set either '
                                   'Egas: True (gas phase) or Esol: True (CPCM), not both')
        if not self.egas and not self.esol:
            self.egas = True
        if self.esol:
            if self.do_qbc:
                self.warnings.append('do_qbc is only available for gas-phase models; switched off')
            if not self.ensemble:
                self.warnings.append('the CPCM model is always the ensemble; ensemble: False ignored')
            self.do_qbc, self.ensemble = False, True
        if self.single_model is not None:
            derived = (not self.ensemble) and (not self.do_qbc)
            if self.single_model != derived:
                self.warnings.append(
                    f'single_model: {self.single_model} is ignored; the model choice follows '
                    f'ensemble: {self.ensemble} and do_qbc: {self.do_qbc}')
        if self.model == 'ani' and (self.esol or self.do_qbc or not self.ensemble):
            raise OptSettingsError('model: ani supports gas-phase optimization with the '
                                   'built-in ANI-2x ensemble only (no Esol, do_qbc or single model)')
        if not 0 <= self.model_no <= 3:
            raise OptSettingsError(f'model_no must be 0-3, got {self.model_no}')
        # the long-range settings, for the models this run will actually load
        self.gas_long_range = lr.resolve_long_range(
            self, [f for _, _, f, _ in model_plan(self)], OptSettingsError)

    def _resolve_restraints(self):
        given = {'dihedral': self.restrain_dih, 'angle': self.restrain_angle,
                 'bond': self.restrain_bond}
        given = {k: v for k, v in given.items() if v is not None}
        if self.engine not in ('batched', 'ase'):
            raise OptSettingsError(f"engine must be 'batched' or 'ase', got {self.engine!r}")
        if self.rotor_source not in ('rdkit', 'openeye'):
            raise OptSettingsError(f"rotor_source must be 'rdkit' or 'openeye', got {self.rotor_source!r}")
        if not self.restrain:
            if given:
                self.warnings.append('restrain_* indices are ignored because restrain is False')
            return
        if len(given) > 1:
            raise OptSettingsError('give only one of restrain_dih, restrain_angle, restrain_bond')
        if given:
            kind, idx = next(iter(given.items()))
            if not isinstance(idx, (list, tuple)) or not idx:
                raise OptSettingsError(f'restrain indices must be a list of lists, got {idx!r}')
            if all(isinstance(i, (int, float)) for i in idx):   # a single tuple given flat
                idx = [idx]
            try:
                idx = [[int(i) for i in t] for t in idx]
            except (TypeError, ValueError) as err:
                raise OptSettingsError(f'invalid restrain indices {idx!r}') from err
            n = rs.N_ATOMS[kind]
            for t in idx:
                if len(t) != n or len(set(t)) != n or min(t) < 0:
                    raise OptSettingsError(f'{kind} restraint {t} must have {n} different '
                                           f'atom indices >= 0 (0-based)')
            self.restraint_kind, self.restraint_indices = kind, idx
        else:
            self.restraint_kind, self.restraint_indices = 'dihedral', None
            if self.rotor_source == 'openeye' and not rs.openeye_available():
                raise OptSettingsError('rotor_source: openeye, but OpenEye is not installed or '
                                       'not licensed (set OE_LICENSE, or use rotor_source: rdkit)')
        if self.engine == 'ase' and self.model != 'aimnet':
            raise OptSettingsError('engine: ase is only available for model: aimnet')

    def _resolve_device(self):
        try:
            self.torch_device = resolve_device(self.device, self.gpuid)
        except RuntimeError as err:
            raise OptSettingsError(f'invalid device {self.device!r}: {err}') from err
        if self.torch_device.type == 'cuda' and not torch.cuda.is_available():
            raise OptSettingsError(f'device {self.device!r} requested but CUDA is not available')
        if self.engine == 'ase' and self.torch_device.type != 'cpu':
            self.warnings.append('engine: ase runs on the CPU; device is only used by the '
                                 'batched engine')
        if self.batchsize_atoms is None:
            if self.torch_device.type == 'cpu':
                total_gb = psutil.virtual_memory().total / 1024 ** 3
                self.batchsize_atoms = 1024 * max(1, int(total_gb))
            else:
                self.batchsize_atoms = DEFAULT_GPU_BATCHSIZE_ATOMS

    # ------------------------------------------------------------------
    @property
    def restraint_k(self):
        return {'dihedral': self.restrain_k_dih, 'angle': self.restrain_k_angle,
                'bond': self.restrain_k_bond}[self.restraint_kind]

    @property
    def restraint_tol(self):
        return self.restrain_tol_bond if self.restraint_kind == 'bond' else self.restrain_tol_deg


# ----------------------------------------------------------------------
def model_plan(s):
    """Models to optimize with, as (role, label, model, file_suffix) tuples.

    role: 'gas', 'sol' or 'qbc'; model: a registry name ('aimnet2-2025', 'aimnet2-2025:1',
    'b973c_cpcm', 'ani2x'). file_suffix is appended to the output SDF name ('' for ensembles,
    '_<n>' for single models, as in the original code). Files are downloaded when first loaded.
    """
    if s.model == 'ani':
        return [('gas', 'ani2x_gas', 'ani2x', '')]
    gas = s.model_name
    plan = []
    if s.esol:
        plan.append(('sol', mlip_registry.resolve(s.sol_model_name, 'cpcm').label, s.sol_model_name, ''))
    elif s.ensemble:
        plan.append(('gas', f'{gas_label(gas)}_gas', gas, ''))
    elif not s.do_qbc:
        plan.append(('gas', f'{gas_label(gas)}_gas_{s.model_no}', f'{gas}:{s.model_no}', f'_{s.model_no}'))
    if s.do_qbc:
        base = gas_label(gas)
        plan += [('qbc', f'{base}_gas_{i}', f'{gas}:{i}', f'_{i}') for i in QBC_MODEL_NUMBERS]
    return plan


def split_sdf_entries(text):
    """The entries of an SDF text, one string per '$$$$'-terminated entry.

    Each entry is parsed on its own, so a broken entry never takes its neighbours with it.
    A data item must end with a blank line; some programs leave it out before '$$$$', and
    RDKit then reads the next entries as part of the last data value (the next molecules
    disappear). The blank line is added where it is missing."""
    entries, block = [], []
    for line in text.splitlines():
        if line.strip() == '$$$$':
            entries.append(block)
            block = []
        else:
            block.append(line)
    if any(l.strip() for l in block):          # last entry without '$$$$'
        entries.append(block)
    out = []
    for b in entries:
        has_data = any(l.startswith('M  END') for l in b) and any(
            l.startswith('>') for l in b[next(i for i, l in enumerate(b) if l.startswith('M  END')):])
        if has_data and b and b[-1].strip():
            b = b + ['']
        out.append('\n'.join(b) + '\n$$$$\n')
    return out


def _label(mol, i):
    """Name of a molecule for the log lines."""
    if mol is not None and mol.HasProp('_Name') and mol.GetProp('_Name').strip():
        return mol.GetProp('_Name').strip()
    return f'molecule {i}'


def read_rdkit_molecules(path):
    """All molecules of an SDF with RDKit (hydrogens kept), one per '$$$$' entry, in file
    order. Unreadable entries are None."""
    from rdkit import Chem
    with open(path, errors='replace') as f:
        text = f.read()
    mols = []
    for entry in split_sdf_entries(text):
        sup = Chem.SDMolSupplier()
        sup.SetData(entry, removeHs=False)
        m = next(iter(sup), None) if len(sup) else None
        mols.append(m)
    return mols


def molecule_multiplicities(mols, default=None, errors=None):
    """Spin multiplicity per RDKit molecule (pergamonn_mlip.spin: SD property, YAML mult,
    an 'M  RAD' line); 1 for unreadable molecules. A bad SD value is put in errors (if given)."""
    from pergamonn_mlip.spin import rdkit_multiplicity
    out = []
    for i, m in enumerate(mols):
        if m is None:
            out.append(1)
            continue
        try:
            out.append(rdkit_multiplicity(m, default)[0])
        except ValueError as err:
            out.append(1)
            if errors is not None and errors[i] is None:
                errors[i] = str(err)
    return out


def molecule_keys(mols):
    """Unique keys: title, title_<i> for repeated titles, mol_<i> for empty or unreadable."""
    titles = [(m.GetProp('_Name').strip() if m is not None and m.HasProp('_Name') else '')
              for m in mols]
    counts = Counter(titles)
    keys, renamed = [], []
    for i, t in enumerate(titles):
        key = f'mol_{i}' if not t else (f'{t}_{i}' if counts[t] > 1 else t)
        if key != t:
            renamed.append((i, t, key))
        keys.append(key)
    return keys, renamed


def _clean(v):
    """Plain value for the results pickle (NaN -> None, numpy -> python)."""
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


# ----------------------------------------------------------------------
class calc_optimization:

    def __init__(self, config=None, config_dict=None, logfile=None, config_file=None):
        # config_file: where the config YAML lives, for the path defaults, when the
        # settings are handed over as a dict instead of a file (config_dict)
        self.config_file = config_file or config
        self.config = config
        self.config_dict = config_dict
        self.logfile = logfile
        self.settings = None
        self.plan = None

    def _load_settings(self):
        if self.config is not None:
            return OptSettings.from_yaml(self.config, logfile=self.logfile)
        if self.config_dict is not None:
            return OptSettings.from_dict(self.config_dict, logfile=self.logfile,
                                          config_file=self.config_file)
        raise OptSettingsError('no settings given; use --config settings.yaml')

    # ------------------------------------------------------------------
    def run(self):
        try:
            self.settings = self._load_settings()
            self.plan = model_plan(self.settings)
        except OptSettingsError as err:
            print(f'@ ERROR: {err}', file=sys.stdout, flush=True)
            sys.exit(1)

        s = self.settings
        os.makedirs(s.savedir, exist_ok=True)
        os.makedirs(s.min_dir, exist_ok=True)

        with contextlib.ExitStack() as stack:
            if s.logfile:
                os.makedirs(os.path.dirname(s.logfile), exist_ok=True)
                log = stack.enter_context(open(s.logfile, 'w'))
                stack.enter_context(contextlib.redirect_stdout(log))

            pergamonn_header()
            print_section_header(BANNER, self._print_config())
            print_environment()                        # machine and package versions
            benchmark.start('opt')   # times the parts listed in benchmark.PARTS
            tail = benchmark.tail()
            stack.callback(tail.print)                 # the log ends with TIMINGS, even on an error
            _lw = mlip_registry.license_warning([m[2] for m in self.plan])
            if _lw:
                print(_lw, flush=True)
                if sys.stdout is not sys.__stdout__:         # also on the terminal
                    print(_lw, file=sys.__stdout__, flush=True)
            for msg in s.warnings:
                print(f'@ WARNING: {msg}', flush=True)

            # every input is read and checked before a model is loaded, so an input problem
            # is on the screen before the first optimization (pergamonn_utilities.mol_input)
            # anything wrong with the inputs stops the run with '@ ERROR' here, where the
            # log already exists, rather than as a traceback
            try:
                molecules, dropped, info, warns = mi.read_inputs(
                    s.inpfiles, s.input_fmt, cfg_charge=s.charge, cfg_mult=s.mult,
                    charges_path=s.charges_file, perceive=True, err=OptSettingsError)
                mi.print_inputs(info, list(s.input_warnings) + warns, molecules, dropped)
                if not molecules:
                    raise OptSettingsError(
                        'no molecule of the input files can be optimized; see the warnings above')
                self._refuse_perceived_torsions(molecules)
                if s.input_fmt == 'xyz' and s.engine == 'ase' and s.restrain:
                    # _run_ase hands the input file to restrained_min_performer, which reads
                    # the SDF itself; the batched engine takes the molecules it is given.
                    raise OptSettingsError(
                        'engine: ase reads the input file itself and reads SDF only, so a '
                        'restrained optimization of XYZ input needs engine: batched (the default)')
            except (OptSettingsError, mi.MolInputError) as err:
                stop(err)
            # one optimization for the whole run: the molecules of every input file go into
            # the same calls, grouped by size (optimize / _buckets). The results are grouped
            # back by input file, so the pickle keeps the shape it has always had.
            per_model = self.optimize(molecules)
            per_mol = self._assemble(molecules, per_model)

            results, n_not_conv = {}, 0
            for rec, d in zip(molecules, per_mol):
                results.setdefault(rec.stem, {})[rec.key] = d
                n_not_conv += sum(1 for k, v in d.items()
                                  if k.startswith('Converged_') and not v)
            results[mi.RUN_KEY] = mi.run_metadata(s.inpfiles, s.input_fmt, molecules, dropped)

            timings = benchmark.finish()
            results[benchmark.RESULTS_KEY] = timings
            self.write_pickle(results)
            print(f'\nresults written to {s.picklefile}', flush=True)
            if n_not_conv:
                print(f'@ WARNING: {n_not_conv} optimization(s) did not converge or failed '
                      f'(see Converged_* / error_* in the results)', flush=True)
            tail.print(timings)
        return results

    # ------------------------------------------------------------------
    def _refuse_perceived_torsions(self, molecules):
        """Automatic rotatable-bond detection needs bond orders.

        An open-shell XYZ molecule has no valid closed-shell bond ordering, so its bonds are
        perceived as connectivity only and every bond looks single: RotatableBondSmarts would
        call conjugated and double bonds rotatable. Index-based restraints are unaffected.
        """
        s = self.settings
        if not (s.restrain and s.restraint_indices is None):
            return
        open_shell = [m.key for m in molecules if m.bonds == 'connectivity']
        if open_shell:
            raise OptSettingsError(
                f'restrained optimization of all rotatable torsions needs the bond orders of '
                f'the molecule, and an open-shell XYZ molecule cannot have them (its bonds '
                f'are perceived as connectivity only): {mi._names(open_shell)}. Give the '
                f'torsions with restrain_dih, or give the molecules as SDF')

    def _print_config(self):
        s = self.settings
        if not s.restrain:
            kind = 'local (full)'
        elif s.restraint_indices is None:
            kind = f'restrained: all rotatable torsions ({s.rotor_source})'
        else:
            kind = f'restrained: selected {s.restraint_kind}s {s.restraint_indices}'
        cfg = {
            'input directory': s.input_path,
            'input files': [os.path.basename(f) for f in s.inpfiles],
            'model': s.model,
            'potential': 'CPCM (implicit solvent)' if s.esol else 'gas phase',
            'solvent': solvent_text(s.sol_model_name) if s.esol else 'none (gas phase)',
            'models': [f'{label}: {mlip_registry.describe(f)}' for _, label, f, _ in self.plan],
            'D3 / Coulomb': lr.long_range_text(s, s.gas_long_range),
            'model folder': mlip_registry.model_dir(),
            'ensemble': s.ensemble,
            'do qbc': s.do_qbc,
            'optimization': kind,
        }
        cfg['engine'] = ('batched FIRE (all molecules at once)' if s.engine == 'batched'
                         else f'ASE {s.ase_optimizer.upper()} (one molecule at a time, CPU)')
        if s.restrain:
            if s.engine == 'batched':
                unit = 'eV/A^2' if s.restraint_kind == 'bond' else 'eV/rad^2'
                tol = 'A' if s.restraint_kind == 'bond' else 'deg'
                cfg['restraint k'] = f'{s.restraint_k} {unit}'
                cfg['restraint tolerance'] = f'{s.restraint_tol} {tol}, {s.restrain_max_rounds} rounds max'
            else:
                cfg['ASE epsilon'] = s.epsilon
        cfg.update({
            'fmax / frms': f'{s.fmax} / {s.frms} eV/A',
            'max steps': f'{s.max_iter * s.opt_steps} (max_iter x opt_steps)',
            'device': str(s.torch_device),
            'batchsize (atoms)': s.batchsize_atoms,
            'output directory': s.savedir,
            'output pickle': os.path.basename(s.picklefile),
            'log file': os.path.basename(s.logfile) if s.logfile else '-',
        })
        return cfg

    # ------------------------------------------------------------------
    def _restraint_lists(self, molecules):
        """Index lists and errors, one entry per molecule of the whole run.

        The lists are numbered within their own molecule, so they do not care how the
        molecules are grouped into optimizer calls. rotor_source: openeye is the one source
        that reads a file instead of a molecule, so it is called once per input file and its
        answers are put back in run order.
        """
        s = self.settings
        n = len(molecules)
        mols = [r.mol for r in molecules]
        errors = [None] * n
        if s.restraint_indices is not None:
            lists = [list(s.restraint_indices) if m is not None else None for m in mols]
        elif s.rotor_source == 'openeye':
            lists = [None] * n
            for path, idx in self._by_file(molecules).items():
                oe = rs.oe_torsions(path)
                if len(oe) != len(idx):
                    raise RuntimeError(f'OpenEye read {len(oe)} molecules from {path}, '
                                       f'RDKit {len(idx)}')
                for j, i in enumerate(idx):
                    lists[i] = oe[j] if mols[i] is not None else None
        else:
            lists = [rs.rdkit_torsions(m) if m is not None else None for m in mols]
        for i, (m, l) in enumerate(zip(mols, lists)):
            if m is not None and l:
                err = rs.validate_indices(l, m.GetNumAtoms(), s.restraint_kind)
                if err:
                    errors[i], lists[i] = err, None
        return lists, errors

    @staticmethod
    def _by_file(molecules):
        """{input file: run-wide indices of its molecules}, in file order."""
        out = {}
        for i, rec in enumerate(molecules):
            out.setdefault(rec.path, []).append(i)
        return out

    def optimize(self, molecules):
        """Optimize every molecule of the run, one optimizer call per size bucket per model.

        molecules: the pergamonn_utilities.mol_input.Molecule records of the whole run, in
        file order; they were read and checked in run(), so their charge and multiplicity are
        settled here (an XYZ molecule keeps the charge that was given for it, which is not
        the sum of its formal charges when the bonds are connectivity only).

        This used to be process_file(path): one optimizer call per input file, so a run over
        500 single-molecule XYZ files meant 500 optimizations of one molecule each and the
        batched optimizer had nothing to batch. The molecules of every file now go into the
        same calls, grouped by size (see _buckets).

        Returns [(role, label, res)] with res a run-wide list, one entry per molecule.
        """
        s = self.settings
        mols = [r.mol for r in molecules]
        labels = [f'{r.stem}:{r.key}' for r in molecules]   # keys repeat between files
        errors = [None] * len(mols)

        lists = None
        if s.restrain:
            lists, rerr = self._restraint_lists(molecules)
            errors = [e or r for e, r in zip(errors, rerr)]
        self._lists = lists
        self._mults = mults = [r.mult for r in molecules]
        self._charges = charges = [r.charge for r in molecules]

        per_model = []
        for role, label, model_file, suffix in self.plan:
            print(f'\n--- {label} ({model_file}) ---', flush=True)
            use_ase = s.engine == 'ase'
            engrad_fn = load_engrad_fn(model_file, 'cpu' if use_ase else s.torch_device,
                                       'ANI' if s.model == 'ani' else 'AIMNET', s.gas_long_range)
            elem = element_errors(engrad_fn, [[a.GetAtomicNum() for a in m.GetAtoms()]
                                              if m is not None else [] for m in mols], model_file,
                                  charges, mults)
            if use_ase:
                elem = [e or ('engine: ase is closed-shell only (multiplicity '
                              f'{mults[i]}); use engine: batched'
                              if mults[i] != 1 else None) for i, e in enumerate(elem)]
            for i, e in enumerate(elem):
                if e and errors[i] is None:
                    print(f'@ WARNING: {labels[i]}: {e}; not optimized', flush=True)
            errs = [errors[i] or elem[i] for i in range(len(mols))]
            left = [i for i in range(len(mols)) if errors[i] is None]
            if left and all(elem[i] for i in left):
                _msg = (f'@ ERROR: no molecule of this run can be computed with model '
                        f'{model_file} (unsupported elements, charge or multiplicity; see the '
                        f'warnings above)')
                print(_msg, flush=True)
                if sys.stdout is not sys.__stdout__:
                    print(_msg, file=sys.__stdout__, flush=True)
                sys.exit(1)
            if use_ase:
                res = self._run_ase_by_file(molecules, errs, engrad_fn, suffix)
            else:
                res = self._run_batched(molecules, errs, lists, engrad_fn, suffix)
            self._report_failures(molecules, res)
            per_model.append((role, label, res))
        return per_model

    def _buckets(self, mols, ok):
        """Run-wide indices grouped into the cheapest set of optimizer calls.

        padding_coords pads a call to its largest molecule and the model evaluates every
        padded slot, so the work of a call is count * largest, not the atoms it actually
        holds. Splitting a run into more calls cuts that padding and costs one fixed
        overhead per call (CALL_OVERHEAD_ATOMS). The cheapest partition is the one that
        minimises

            sum over calls of (count * largest + CALL_OVERHEAD_ATOMS * calls_needed)

        which is why this is not a rule of thumb about molecule sizes: a ratio cannot see how
        many molecules a bucket holds, and padding 1000 small molecules up to a medium one
        costs far more than padding one. Sorted by atom count, the best partition is always
        into runs of neighbours, so a dynamic program gives the exact optimum: cost[j] is the
        cheapest way to place the first j molecules, and cut[j] remembers where its last
        bucket starts.
        """
        s = self.settings
        order = sorted(ok, key=lambda k: mols[k].GetNumAtoms())
        if not order:
            return []
        sizes = [mols[i].GetNumAtoms() for i in order]
        n = len(order)
        limit = max(1, int(s.batchsize_atoms))
        overhead = float(CALL_OVERHEAD_ATOMS)

        def call_cost(i, j):
            """Padded atoms plus call overhead for the molecules order[i:j]."""
            width = sizes[j - 1]                    # sorted: the last one is the largest
            count = j - i
            per_call = max(1, limit // width)       # what BatchOptimizer fits in one call
            calls = -(-count // per_call)           # ceil
            return count * width + overhead * calls

        best = [0.0] + [float('inf')] * n
        cut = [0] * (n + 1)
        for j in range(1, n + 1):
            for i in range(j - 1, max(-1, j - 1 - BUCKET_WINDOW), -1):
                value = best[i] + call_cost(i, j)
                if value < best[j]:
                    best[j], cut[j] = value, i
        out, j = [], n
        while j > 0:
            out.append(order[cut[j]:j])
            j = cut[j]
        return out[::-1]

    def _report_failures(self, molecules, res):
        """Name the molecules that did not converge or failed.

        The optimizer reports counts over its batch, which is the whole run now, so the names
        would otherwise only be in the results pickle.
        """
        nc = [f'{m.stem}:{m.key}' for m, r in zip(molecules, res)
              if r.get('error') is None and r.get('positions') is not None
              and not r.get('converged')]
        bad = [f'{m.stem}:{m.key} ({r["error"]})' for m, r in zip(molecules, res)
               if r.get('error')]
        if nc:
            print(f'  not converged: {mi.names(nc)}', flush=True)
        if bad:
            print(f'  failed: {mi.names(bad)}', flush=True)

    # ------------------------------------------------------------------
    def _run_batched(self, molecules, errors, lists, engrad_fn, suffix):
        """Batched optimization of every readable molecule of the run with one model.

        One optimizer call per size bucket (_buckets), over the molecules of every input
        file; the structures are then written per input file, so what lands on disk does not
        depend on how the molecules were grouped.
        """
        mols = [r.mol for r in molecules]
        res = [dict(error=errors[i]) for i in range(len(mols))]
        ok = [i for i in range(len(mols)) if errors[i] is None]
        for bucket in self._buckets(mols, ok):
            self._optimize_bucket(mols, bucket, res, lists, engrad_fn)
        self._write_by_file(molecules, res, suffix)
        return res

    def _optimize_bucket(self, mols, bucket, res, lists, engrad_fn):
        """One BatchOptimizer call over the molecules of one bucket; fills res in place."""
        s = self.settings
        engine = 'ANI' if s.model == 'ani' else 'AIMNET'
        coord = padding_coords([[tuple(p) for p in mols[i].GetConformer().GetPositions()]
                                for i in bucket], 0.0)
        numbers = padding_species([[a.GetAtomicNum() for a in mols[i].GetAtoms()] for i in bucket],
                                  -1 if engine == 'ANI' else 0)
        charge = [self._charges[i] for i in bucket]
        natoms = [mols[i].GetNumAtoms() for i in bucket]
        restr = None
        if s.restrain:
            pos = torch.as_tensor(np.asarray(coord), dtype=torch.float64,
                                  device=next(engrad_fn.parameters()).device)
            restr = rs.RestraintSet(s.restraint_kind, [lists[i] or [] for i in bucket], pos,
                                    s.restraint_k)
        from pergamonn_opt_tools.batched_optimizer import BatchOptimizer
        opt = BatchOptimizer(engrad_fn, coord, numbers, charge, natoms,
                             mult=[self._mults[i] for i in bucket],
                             fmax=s.fmax, frms=s.frms,
                             max_steps=s.max_iter * s.opt_steps, report_every=s.opt_steps,
                             batchsize_atoms=s.batchsize_atoms, restraints=restr,
                             restraint_tol=s.restraint_tol if s.restrain else 0.0,
                             max_rounds=s.restrain_max_rounds)
        out = opt.run()
        for j, i in enumerate(bucket):
            r = res[i]
            r['positions'] = out['positions'][j, :natoms[j]]
            r['energy'] = out['energy_hartree'][j]
            r['fmax'] = out['fmax_eV_per_A'][j]
            r['converged'] = bool(out['converged'][j])
            r['error'] = out['errors'][j]
            if s.restrain:
                r['targets'] = restr.targets_for_report(j)

    def _write_by_file(self, molecules, res, suffix):
        """The output structures, one file per input file, whatever the buckets were."""
        for path, idx in self._by_file(molecules).items():
            self._finish_structures(path, [molecules[i].mol for i in idx],
                                    [res[i] for i in idx], suffix, idx)

    def _run_ase_by_file(self, molecules, errors, engrad_fn, suffix):
        """The ASE routes, per input file, with the results put back in run order.

        ASE optimizes one Atoms object at a time, and the restrained route hands the input
        file to restrained_min_performer, which reads it itself: neither can be batched, so
        the ASE engine keeps the per-file shape it has always had.
        """
        s = self.settings
        res = [None] * len(molecules)
        for path, idx in self._by_file(molecules).items():
            mols = [molecules[i].mol for i in idx]
            keys = [molecules[i].key for i in idx]
            errs = [errors[i] for i in idx]
            out = (self._run_ase(path, mols, keys, errs, engrad_fn, suffix, idx) if s.restrain
                   else self._run_ase_local(path, mols, errs, engrad_fn, suffix, idx))
            for j, i in enumerate(idx):
                res[i] = out[j]
        return res

    def _run_ase_local(self, path, mols, errors, engrad_fn, suffix, idx=None):
        """Local (unrestrained) optimization with ASE (LBFGS or BFGS, ase_optimizer), one
        molecule at a time, with an
        ASE calculator around the same model wrapper as the batched engine. Convergence is on
        fmax alone (frms is a criterion of the batched optimizer), and the structures are
        written by _finish_structures, exactly as for the batched engine."""
        from ase import Atoms
        from rdkit import Chem
        from pergamonn_mlip.spin import rdkit_multiplicity
        s = self.settings
        Optimizer, opt_name = ase_optimizer(s.ase_optimizer)
        idx = list(range(len(mols))) if idx is None else idx
        res = [dict(error=errors[i]) for i in range(len(mols))]
        max_steps = s.max_iter * s.opt_steps
        for i, m in enumerate(mols):
            if res[i]['error'] is not None or m is None:
                continue
            atoms = Atoms(numbers=[a.GetAtomicNum() for a in m.GetAtoms()],
                          positions=m.GetConformer().GetPositions())
            calc = EnGradASE(engrad_fn, self._charges[idx[i]])
            calc.set_mult(self._mults[idx[i]])
            atoms.calc = calc
            logfile = None
            if s.keep_aselogs:
                os.makedirs(s.min_dir, exist_ok=True)
                logfile = os.path.join(s.min_dir, f'{Path(path).stem}_{i}_ase_local{suffix}.log')
            t0 = perf_counter()
            try:
                opt = Optimizer(atoms, logfile=logfile)
                conv = opt.run(fmax=s.fmax, steps=max_steps)
                f = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
                res[i].update(energy=atoms.get_potential_energy() * EV2HARTREE, fmax=f,
                              converged=bool(conv) and f <= s.fmax, steps=opt.nsteps,
                              positions=atoms.get_positions())
                print(f'  {_label(m, i):<24s} {opt.nsteps:5d} steps, fmax {f:9.5f} eV/A, '
                      f'{"converged" if res[i]["converged"] else "NOT converged"}, '
                      f'{perf_counter() - t0:.1f} s', flush=True)
            except Exception as err:                       # noqa: BLE001 (kept per molecule)
                res[i]['error'] = f'ASE local optimization failed: {type(err).__name__}: {err}'
                print(f'@ WARNING: {_label(m, i)}: {res[i]["error"]}', flush=True)
        self._finish_structures(path, mols, res, suffix, idx)
        return res

    # ------------------------------------------------------------------
    def _run_ase(self, path, mols, keys, errors, engrad_fn, suffix, idx=None):
        """Restrained optimization with ASE (exact FixInternals constraints), one molecule at a
        time, with an ASE calculator around the same model wrapper as the batched engine."""
        s = self.settings
        from pergamonn_opt_tools.restrained_min_performer import perform_restrained_minimization
        out_sdf = os.path.join(s.min_dir, f'{Path(path).stem}_restrained_min{suffix}.sdf')
        cfg = {'in_sdf': str(path), 'nnp': 'aimnet', 'calculator': EnGradASE(engrad_fn),
               'epsilon': s.epsilon, 'keep_aselogs': s.keep_aselogs, 'bound_dir': s.min_dir,
               'fmax': s.fmax, 'outsdf': out_sdf, 'workdir': s.min_dir,
               'rotor_source': s.rotor_source, 'max_steps': s.max_iter * s.opt_steps,
               'ase_optimizer': s.ase_optimizer}
        if s.restraint_indices is not None:
            cfg[{'dihedral': 'restrain_dih', 'angle': 'restrain_ang',
                 'bond': 'restrain_bond'}[s.restraint_kind]] = s.restraint_indices
        titles = [m.GetProp('_Name') if m is not None else None for m in mols]
        dup = [t for t, c in Counter(titles).items() if t is not None and c > 1]
        if dup:
            print(f'@ WARNING: engine: ase matches results by title; repeated titles '
                  f'{dup} cannot be told apart', flush=True)
        min_dict, min_mols, _ = perform_restrained_minimization(in_config=cfg).run()
        pos_by_title = {m.GetProp('_Name'): m.GetConformer().GetPositions() for m in min_mols}
        vkey, ikey = {'dihedral': ('constrained_dih_values', 'constrained_dih'),
                      'angle': ('constrained_ang_values', 'constrained_ang'),
                      'bond': ('constrained_bond_values', 'constrained_bond')}[s.restraint_kind]
        res = []
        for i, m in enumerate(mols):
            r = dict(error=errors[i])
            t = titles[i]
            if r['error'] is None and t in min_dict:
                d = min_dict[t]
                r['energy'] = d['bound_energy_hartree']
                r['fmax'] = d['bound_final_fmax_eV/A']
                r['converged'] = bool(r['fmax'] <= s.fmax)
                r['targets'] = [float(v) for v in d.get(vkey, [])]
                r['indices'] = d.get(ikey, [])
                r['positions'] = pos_by_title.get(t)
            elif r['error'] is None:
                r['error'] = ('ASE restrained minimization failed or gave an invalid structure '
                              '(see *_error_in_run.sdf / *_invalid_results.sdf in the structures folder)')
            res.append(r)
        return res

    # ------------------------------------------------------------------
    def _finish_structures(self, path, mols, res, suffix, idx=None):
        """Restraint deviations, structure checks, and the output structures (batched engine).

        The output keeps the format of the input: an SDF in, an SDF out; an XYZ in, extended
        XYZ out (the bonds of an XYZ molecule are perceived, so writing them back as if the
        file had stated them would claim more than is known).
        """
        s = self.settings
        idx = list(range(len(mols))) if idx is None else idx
        tail = '_restrained_min' if s.restrain else '_local_min'
        if s.input_fmt == 'xyz':
            return self._finish_xyz(path, mols, res, suffix, tail, idx)
        from rdkit import Chem
        from rdkit.Geometry import Point3D
        out_sdf = os.path.join(s.min_dir, f'{Path(path).stem}{tail}{suffix}.sdf')
        with Chem.SDWriter(out_sdf) as w:
            for i, (m, r) in enumerate(zip(mols, res)):
                if m is None:
                    continue
                mol = Chem.Mol(m)
                if r.get('positions') is not None:
                    conf = mol.GetConformer()
                    for a, p in enumerate(r['positions']):
                        conf.SetAtomPosition(a, Point3D(*map(float, p)))
                for k, v in (('E_hartree', r.get('energy')), ('fmax_eV_per_A', r.get('fmax')),
                             ('Converged', r.get('converged', False)), ('error', r.get('error'))):
                    if v is not None:
                        mol.SetProp(k, str(v))
                w.write(mol)

    def _finish_xyz(self, path, mols, res, suffix, tail, idx):
        """<stem><tail>.xyz: the optimized structures as extended XYZ, one frame each.

        idx: the run-wide index of every molecule given, so the charge and the multiplicity
        come from the run's own lists and not from where a molecule sits inside this file.
        """
        s = self.settings
        out = os.path.join(s.min_dir, f'{Path(path).stem}{tail}{suffix}.xyz')
        frames = []
        for (m, r, k) in zip(mols, res, idx):
            if m is None:
                continue
            xyz = (r['positions'] if r.get('positions') is not None
                   else m.GetConformer().GetPositions())
            scalars = {'name': m.GetProp('_Name') if m.HasProp('_Name') else f'mol_{k}',
                       'charge': self._charges[k], 'mult': self._mults[k]}
            for key, value in (('E_hartree', r.get('energy')),
                               ('fmax_eV_per_A', r.get('fmax')),
                               ('Converged', r.get('converged', False)),
                               ('error', r.get('error'))):
                if value is not None:
                    scalars[key] = int(value) if isinstance(value, bool) else value
            frames.append(([a.GetAtomicNum() for a in m.GetAtoms()], xyz, scalars, ()))
        mi.write_xyz_frames(out, frames)

    def _assemble(self, molecules, per_model):
        """One dictionary per molecule of the run, in a fixed key order, in run order."""
        s = self.settings
        mols = [r.mol for r in molecules]
        lists = self._lists
        out = []
        for i in range(len(molecules)):
            d = {}
            for _, label, res in per_model:
                d[f'E_{label}_hartrees'] = _clean(res[i].get('energy', np.nan))
            for _, label, res in per_model:
                d[f'Converged_{label}'] = bool(res[i].get('converged', False))
            for _, label, res in per_model:
                d[f'fmax_{label}_eV_per_A'] = _clean(res[i].get('fmax', np.nan))
            if s.do_qbc:
                e = [res[i].get('energy') for role, _, res in per_model if role == 'qbc']
                if all(v is not None and np.isfinite(v) for v in e):
                    std = float(np.std(e))
                    d['E_std_hartrees'], d['E_std_kcal'] = std, std * HARTREE2KCAL
                else:
                    d['E_std_hartrees'] = d['E_std_kcal'] = None
            if s.restrain:
                ikey, vkey = rs.RESULT_KEYS[s.restraint_kind]
                first = next((res[i] for _, _, res in per_model if res[i].get('targets') is not None), {})
                idx = first.get('indices') or (lists[i] if lists and lists[i] is not None else [])
                d[vkey] = _clean(first.get('targets', []))
                d[ikey] = [list(map(int, t)) for t in idx]
                unit = 'A' if s.restraint_kind == 'bond' else 'deg'
                for _, label, res in per_model:
                    dev = None
                    pos, tg = res[i].get('positions'), res[i].get('targets')
                    if pos is not None and tg and idx:
                        dev = max(rs.np_deviation(s.restraint_kind,
                                                  rs.np_coordinate(s.restraint_kind, pos, t), v)
                                  for t, v in zip(idx, tg))
                    d[f'restraint_max_dev_{label}_{unit}'] = _clean(dev)
            if s.check_structures:
                for _, label, res in per_model:
                    d[f'valid_structure_{label}'] = self._valid(mols[i], res[i].get('positions'))
            if getattr(self, '_mults', None) and self._mults[i] != 1:
                d['multiplicity'] = self._mults[i]
            for _, label, res in per_model:
                if res[i].get('error'):
                    d[f'error_{label}'] = res[i]['error']
            out.append(d)
        return out

    def _valid(self, mol, positions):
        """Bond/clash check of an optimized structure (get_valid_mols), None if not possible."""
        if mol is None or positions is None:
            return None
        try:
            from rdkit import Chem
            from rdkit.Geometry import Point3D
            from pergamonn_utilities.get_unique_conformers import get_valid_mols
        except ImportError:
            return None
        m = Chem.Mol(mol)
        conf = m.GetConformer()
        for a, p in enumerate(positions):
            conf.SetAtomPosition(a, Point3D(*map(float, p)))
        try:
            return len(get_valid_mols([m], do_rms=False).run()) == 1
        except Exception:
            return None

    def write_pickle(self, results):
        s = self.settings
        data = {}
        if os.path.isfile(s.picklefile) and not s.overwrite_pickle:
            with open(s.picklefile, 'rb') as fh:
                data = pickle.load(fh)
            print(f'merging results into existing {s.picklefile}', flush=True)
        data.update(results)
        with open(s.picklefile, 'wb') as fh:
            pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)

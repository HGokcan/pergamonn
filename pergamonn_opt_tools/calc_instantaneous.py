"""``--calc instant``: single-point (instantaneous) properties with AIMNet2 / ANI.

For every molecule of every input file it can compute
  * the gas-phase energy (ensemble or a single model)        Egas
  * the CPCM (implicit solvent) energy                       Esol
  * the QBC uncertainty: std of the 4 gas-model energies     do_qbc
  * the solvation energy E(CPCM) - E(gas)                    compute_solvation
    (standard sign convention: negative = stabilised by the solvent; this is
    an electronic-energy difference, not a solvation free energy)
together with the atomic charges predicted by each model (AIMNet2 only).
Models (mlip_models/registry.yaml; missing files are downloaded on first use):
  gas   model_name: aimnet2-2025 (default), b973c or wb97m: AIMNet2 .pt files; the ensemble is
        the mean of the 4 members, member n alone with ensemble: False, model_no: n, and the
        4 members are the QBC models
  CPCM  b973c_cpcm (AIMNet2-CPCM, B97-3c/CPCM(water), .jpt), the CPCM model of every gas model;
        model_name: aimnet2-pd (AIMNet2-Pd, B97-3c/CPCM(THF), Pd complexes, no As; mean of 4 .pt
        members) is a CPCM model itself: Esol only (no gas energy, QBC or solvation energy)
Molecules with elements the model does not support are not computed; they get
error_<label> in the results. Only the batched evaluation (batched_instantaneous) is used; no ASE
calculators are involved. Results are written to a pickle file and to one ``<input>_result.sdf`` per input
file, both in the output folder.

YAML keys (defaults are those of ``InstantSettings``):
  inp_path, inp_dir | in_sdf, out_path, out_dir, logfile, pickle_out, overwrite_pickle,
  model (aimnet | ani), model_name (aimnet2-2025 | b973c | wb97m | aimnet2-nse | aimnet2-pd),
  ensemble, model_no,
  Egas, Esol, do_qbc, compute_solvation, write_forces,
  device (cpu | gpu | cuda | cuda:N), gpuid, batchsize_atoms,
  mult (spin multiplicity of every molecule; default: SD property 'multiplicity' of each
        molecule, else its radicals + 1; only aimnet2-nse uses it, the other models refuse
        multiplicity > 1)

Paths:
  the inputs are inp_path/inp_dir (default: input_files next to the config YAML), or the
  files of in_sdf inside it; every output goes into out_path/out_dir (default: the stem of
  the config YAML next to it). See pergamonn_utilities.paths.

Flag rules (applied in this order):
  compute_solvation  -> Egas and Esol on
  Egas off           -> Esol on, do_qbc off, ensemble on
  do_qbc             -> ensemble on
"""
import contextlib
import glob
import os
import pickle
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import psutil
import torch
import yaml

from pergamonn_mlip import registry as mlip_registry
from pergamonn_mlip.engrad import element_errors
from pergamonn_opt_tools.batched_instantaneous import (
    DEFAULT_GPU_BATCHSIZE_ATOMS, SD_SUFFIXES, compute_properties, load_engrad_fn,
    mol_charge, mol_numbers, mol_title, read_molecules, resolve_device, set_sd)
from pergamonn_utilities import benchmark
from pergamonn_utilities import paths as pth
from pergamonn_utilities import long_range as lr
from pergamonn_utilities.environment import print_environment
from pergamonn_utilities.printing import pergamonn_header, print_section_header
from pergamonn_utilities.units import HARTREE2KCAL

BANNER = """
┬┌┐┌┌─┐┌┬┐┌─┐┌┐┌┬┐┌─┐┌┐┌┌─┐┌─┐┬ ┬┌─┐  ┌─┐┬─┐┌─┐┌─┐┌─┐┬─┐┌┬┐┬┌─┐┌─┐
││││└─┐ │ ├─┤││││ ├─┤│││├┤ │ ││ │└─┐  ├─┘├┬┘│ │├─┘├┤ ├┬┘ │ │├┤ └─┐
┴┘└┘└─┘ ┴ ┴ ┴┘└┘┴ ┴ ┴┘└┘└─┘└─┘└─┘└─┘  ┴  ┴└─└─┘┴  └─┘┴└─ ┴ ┴└─┘└─┘
    """

# YAML key -> InstantSettings attribute
YAML_KEYS = {
    'inp_path': 'inp_path', 'inp_dir': 'inp_dir', 'in_sdf': 'in_sdf',
    'out_path': 'out_path', 'out_dir': 'out_dir', 'logfile': 'logfile',
    'pickle_out': 'pickle_out', 'overwrite_pickle': 'overwrite_pickle',
    # the results file used to be JSON: the old key names are still read
    'json_out': 'pickle_out', 'overwrite_json': 'overwrite_pickle',
    'model': 'model', 'model_name': 'model_name',
    'ensemble': 'ensemble', 'model_no': 'model_no',
    'Egas': 'egas', 'egas': 'egas', 'Esol': 'esol', 'esol': 'esol',
    'do_qbc': 'do_qbc', 'compute_solvation': 'compute_solvation',
    'write_forces': 'write_forces',
    'device': 'device', 'gpuid': 'gpuid', 'batchsize_atoms': 'batchsize_atoms',
    'mult': 'mult', 'multiplicity': 'mult',
    'gas_d3_range': 'gas_d3_range', 'gas_smoothing_fraction': 'gas_smoothing_fraction',
    'gas_lr_coulomb': 'gas_lr_coulomb',
}


# models (mlip_models/registry.yaml): model_name selects the model. A gas model (aimnet2-2025,
# b973c, wb97m, aimnet2-nse) is used with the CPCM model b973c_cpcm (B97-3c/CPCM(water)) for
# Esol; a CPCM model named in model_name (aimnet2-pd, B97-3c/CPCM(THF)) is the only model
DEFAULT_GAS_MODEL = 'aimnet2-2025'
CPCM_MODEL = 'b973c_cpcm'           # CPCM model of the gas models
QBC_MODEL_NUMBERS = (0, 1, 2, 3)


def gas_model_key(model_name, err=ValueError):
    """Registry name of the gas model for model_name (aliases allowed)."""
    try:
        key = mlip_registry.registry().canonical(model_name, 'gas')
    except mlip_registry.ModelError as e:
        raise err(str(e).replace('unknown gas model', 'model_name: unknown gas model')) from None
    if mlip_registry.resolve(key).engine == 'ani':
        raise err(f'model_name: {model_name} is ANI-2x; set model: ani instead')
    return key


def model_key(model_name, err=ValueError):
    """(registry name, phase) for model_name: a gas model, else a CPCM model (aliases allowed;
    a name that is both, like b973c, is the gas model)."""
    reg = mlip_registry.registry()
    try:
        reg.canonical(model_name, 'gas')
        return gas_model_key(model_name, err), 'gas'
    except mlip_registry.ModelError:
        pass
    try:
        return reg.canonical(model_name, 'cpcm'), 'cpcm'
    except mlip_registry.ModelError:
        raise err(f'model_name: unknown model {model_name!r}; available: '
                  f'{", ".join(n for n in reg.names() if n != "ani2x")}') from None


def solvent_text(model_key_):
    """'water', 'THF', ... for a CPCM model, 'none (gas phase)' for a gas model."""
    spec = mlip_registry.resolve(model_key_)
    return f'{spec.solvent} (CPCM)' if spec.solvent else 'none (gas phase)' 


def gas_label(model_key):
    return mlip_registry.resolve(model_key, 'gas').label


class InstantSettingsError(ValueError):
    """Invalid or inconsistent settings for an instantaneous calculation."""


def _under(base, path):
    """``path`` if it is absolute, otherwise ``base/path``."""
    path = os.path.expanduser(str(path))
    return path if os.path.isabs(path) else os.path.join(base, path)


def _as_bool(value, key):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ('true', 'false', 'yes', 'no'):
        return value.strip().lower() in ('true', 'yes')
    raise InstantSettingsError(f'{key} must be True or False, got {value!r}')


@dataclass
class InstantSettings:
    # where the inputs come from and where the outputs go (pergamonn_utilities.paths):
    # inp_path / inp_dir default to <folder of the config YAML>/input_files, and
    # out_path / out_dir to <folder of the config YAML>/<stem of the config YAML>
    inp_path: str = None
    inp_dir: str = None
    in_sdf: list = field(default_factory=list)
    out_path: str = None
    out_dir: str = None
    logfile: str = None
    pickle_out: str = 'pergamonn_instantaneous_results.pkl'
    overwrite_pickle: bool = False

    model: str = 'aimnet'
    model_name: str = DEFAULT_GAS_MODEL
    ensemble: bool = True
    model_no: int = 0

    egas: bool = True
    esol: bool = False
    do_qbc: bool = False
    compute_solvation: bool = False
    write_forces: bool = False

    device: str = 'cpu'
    gpuid: int = 0
    batchsize_atoms: int = None
    mult: int = None            # spin multiplicity of every molecule (see pergamonn_mlip.spin)
    sol_model_name: str = CPCM_MODEL    # derived from model_name (not a YAML key)
    # long-range terms of the aimnet2_pt models: aimnet adds D3 and Coulomb, the .pt file has
    # neither (pergamonn_utilities.long_range); the defaults ask for the whole D3 sum
    gas_d3_range: str = lr.DEFAULT_D3_RANGE              # full (no cutoff) | default (15 A)
    gas_smoothing_fraction: float = lr.DEFAULT_SMOOTHING   # taper width / cutoff; 0.0: none
    gas_lr_coulomb: str = lr.DEFAULT_LR_COULOMB           # simple | dsf | ewald | pme

    # filled by resolve()
    gas_long_range: object = None   # (cutoff, smoothing, method) handed to load_engrad_fn
    inpfiles: list = field(default_factory=list)
    config_file: str = None         # the config YAML, when there is one (path defaults)
    picklefile: str = None
    input_path: str = None          # the resolved input folder
    savedir: str = None             # the resolved output folder: every output goes here
    torch_device: object = None
    warnings: list = field(default_factory=list)

    # ------------------------------------------------------------------
    @classmethod
    def from_yaml(cls, path, logfile=None):
        with open(path) as fh:
            config = yaml.safe_load(fh) or {}
        return cls.from_dict(config, logfile=logfile, config_file=path)

    @classmethod
    def from_dict(cls, config, logfile=None, config_file=None):
        settings = cls()
        settings.config_file = config_file
        config, old = pth.migrate_old_keys(config)      # parentdir / inpdir / savedir / ...
        settings.warnings.extend(old)
        for key, value in config.items():
            if key in YAML_KEYS:
                setattr(settings, YAML_KEYS[key], value)
            else:
                settings.warnings.append(f'unknown setting {key!r} is ignored')
        if logfile is not None:        # command-line --logfile wins over the YAML
            settings.logfile = logfile
        settings.resolve()
        return settings

    # ------------------------------------------------------------------
    def resolve(self):
        self._coerce_types()
        self._resolve_paths()
        self._resolve_flags()
        self._resolve_device()

    def _coerce_types(self):
        for key in ('overwrite_pickle', 'ensemble', 'egas', 'esol', 'do_qbc',
                    'compute_solvation', 'write_forces'):
            setattr(self, key, _as_bool(getattr(self, key), key))
        if isinstance(self.in_sdf, str):
            self.in_sdf = [f.strip() for f in self.in_sdf.split(',') if f.strip()]
        self.model = str(self.model).lower()
        self.model_name = str(self.model_name)
        self.model_no = int(float(self.model_no))
        self.gpuid = int(float(self.gpuid))
        if self.batchsize_atoms is not None:
            self.batchsize_atoms = int(float(self.batchsize_atoms))
        if self.mult is not None:
            self.mult = int(float(self.mult))
            if self.mult < 1:
                raise InstantSettingsError(f'mult must be >= 1, got {self.mult}')

    def _resolve_paths(self):
        """inp_path / inp_dir -> the input folder, out_path / out_dir -> the output folder.

        Both default to the folder of the config YAML (input_files inside it for the inputs,
        its own stem for the outputs); see pergamonn_utilities.paths. Every output -- the log,
        the results pickle and the structures -- is written straight into the output folder."""
        self.input_path, self.savedir = pth.resolve_io(
            self.inp_path, self.inp_dir, self.out_path, self.out_dir,
            config_file=getattr(self, 'config_file', None), calc='instant')
        if self.in_sdf:
            self.inpfiles = [pth.input_file(self.input_path, f) for f in self.in_sdf]
            missing = [f for f in self.inpfiles if not os.path.isfile(f)]
            if missing:
                raise InstantSettingsError('input file(s) not found: ' + ', '.join(missing))
        else:
            if not os.path.isdir(self.input_path):
                raise InstantSettingsError(
                    f'the input folder does not exist: {self.input_path}. Give the molecules '
                    f'with in_sdf, or point inp_path / inp_dir at the folder that holds them')
            self.inpfiles = sorted(glob.glob(os.path.join(self.input_path, '*.sdf')))
            if not self.inpfiles:
                raise InstantSettingsError(f'no .sdf files found in {self.input_path}')
        self.picklefile = _under(self.savedir, self.pickle_out)
        if self.logfile:
            self.logfile = _under(self.savedir, self.logfile)

    def _resolve_flags(self):
        if self.model not in ('aimnet', 'ani'):
            raise InstantSettingsError(f"model must be 'aimnet' or 'ani', got {self.model!r}")

        if self.model == 'aimnet':
            self.model_name, phase = model_key(self.model_name, InstantSettingsError)
            if phase == 'cpcm':
                solv = mlip_registry.resolve(self.model_name).solvent
                if self.compute_solvation or self.do_qbc:
                    raise InstantSettingsError(
                        f'model_name: {self.model_name} is a CPCM model ({solv}) without a gas-phase '
                        f'model: compute_solvation and do_qbc are not available')
                self.egas, self.esol, self.ensemble = False, True, True
                self.sol_model_name = self.model_name
            else:
                self.sol_model_name = CPCM_MODEL
                n = mlip_registry.n_members(self.model_name, 'gas')
                if n == 0 and (self.do_qbc or (self.egas and not self.ensemble)):
                    raise InstantSettingsError(
                        f'model_name: {self.model_name} is a single model (no ensemble members): '
                        f'do_qbc and ensemble: False are not available')
                if n and not 0 <= self.model_no < n:
                    raise InstantSettingsError(f'model_no must be 0-{n - 1}, got {self.model_no}')

        if self.compute_solvation:
            self.esol = True
            self.egas = True
        if not self.egas:
            self.esol = True
            self.do_qbc = False
            self.ensemble = True
        if self.do_qbc:
            self.ensemble = True

        if self.model == 'ani' and (self.esol or self.do_qbc):
            raise InstantSettingsError(
                'model: ani supports gas-phase energies only '
                '(set Egas: True, Esol: False, do_qbc: False, compute_solvation: False)')
        if self.model == 'aimnet' and self.esol and not self.ensemble:
            self.warnings.append('ensemble: False only applies to the gas model; '
                                 'the CPCM model is always the ensemble')
        if self.model == 'aimnet' and self.compute_solvation:
            gas_level = mlip_registry.resolve(self.model_name, 'gas').level
            sol_level = mlip_registry.resolve(self.sol_model_name, 'cpcm').level
            if not sol_level.startswith(gas_level):
                self.warnings.append(f'compute_solvation: the gas model {self.model_name} ({gas_level}) '
                                     f'and the CPCM model ({sol_level}) are not at the same level of '
                                     f'theory; E_solvation mixes two methods')
        # the long-range settings, for the models this run will actually load
        self.gas_long_range = lr.resolve_long_range(
            self, [m for _, _, m in model_plan(self)], InstantSettingsError)

    def _resolve_device(self):
        try:
            self.torch_device = resolve_device(self.device, self.gpuid)
        except RuntimeError as err:
            raise InstantSettingsError(f'invalid device {self.device!r}: {err}') from err
        if self.torch_device.type == 'cuda' and not torch.cuda.is_available():
            raise InstantSettingsError(f'device {self.device!r} requested but CUDA is not available')
        if self.batchsize_atoms is None:
            if self.torch_device.type == 'cpu':
                # ~1024 atoms per GB of RAM
                total_gb = psutil.virtual_memory().total / 1024 ** 3
                self.batchsize_atoms = 1024 * max(1, int(total_gb))
            else:
                self.batchsize_atoms = DEFAULT_GPU_BATCHSIZE_ATOMS


# ----------------------------------------------------------------------
def model_plan(settings):
    """Models to evaluate, in order, as (role, label, model) tuples.

    role is 'sol', 'gas' or 'qbc'; label is used in the output keys, e.g. E_<label>_hartrees;
    model is a registry name ('aimnet2-2025', 'aimnet2-2025:0', 'b973c_cpcm', 'ani2x').
    Order: solvent, gas, then the 4 QBC gas models (the members of the gas ensemble).
    Model files are downloaded when they are first loaded.
    """
    if settings.model == 'ani':
        return [('gas', 'ani2x_gas', 'ani2x')]

    gas = settings.model_name
    plan = []
    if settings.esol:
        sol = settings.sol_model_name
        plan.append(('sol', mlip_registry.resolve(sol, 'cpcm').label, sol))
    if not settings.egas and not settings.do_qbc:
        return plan
    base = gas_label(gas)
    if settings.egas:
        # one member carries its number in the label, as --calc opt does it, so a single-member
        # result is never mistaken for an ensemble one: E_<model>_gas_<n>_hartrees
        plan.append(('gas', f'{base}_gas' if settings.ensemble else f'{base}_gas_{settings.model_no}',
                     gas if settings.ensemble else f'{gas}:{settings.model_no}'))
    if settings.do_qbc:
        plan += [('qbc', f'{base}_gas_{i}', f'{gas}:{i}') for i in QBC_MODEL_NUMBERS]
    return plan


def molecule_keys(mols):
    """Unique keys for the molecules of one file: the title, made unique if needed.

    Empty titles become mol_<index>; repeated titles get _<index> appended.
    Returns (keys, renamed) where renamed lists (index, title, key) changes.
    """
    # Open Babel version:  titles = [mol.title.strip() for mol in mols]
    titles = [mol_title(mol) for mol in mols]
    counts = Counter(titles)
    keys, renamed = [], []
    for i, title in enumerate(titles):
        if not title:
            key = f'mol_{i}'
        elif counts[title] > 1:
            key = f'{title}_{i}'
        else:
            key = title
        if key != title:
            renamed.append((i, title, key))
        keys.append(key)
    return keys, renamed


# ----------------------------------------------------------------------
def _gives_charges(model_key):
    """True for models that predict atomic charges (AIMNet2), False for MACE."""
    try:
        return mlip_registry.resolve(model_key).engine != 'mace'
    except (mlip_registry.ModelError, ValueError):
        return True


def _mean_props(props_list):
    """Mean of compute_properties results of the ensemble members (= the ensemble)."""
    n = len(props_list)
    m = len(props_list[0]['energy_hartree'])
    out = {'energy_hartree': [sum(p['energy_hartree'][j] for p in props_list) / n for j in range(m)],
           'forces_eV_per_A': [sum(p['forces_eV_per_A'][j] for p in props_list) / n for j in range(m)],
           'charges': [sum(p['charges'][j] for p in props_list) / n for j in range(m)]}
    out['fmax_eV_per_A'] = [float(np.linalg.norm(f, axis=-1).max()) for f in out['forces_eV_per_A']]
    return out


class calc_instantaneous:

    def __init__(self, config=None, config_dict=None, logfile=None, config_file=None):
        # config_file: where the config YAML lives, for the path defaults, when the
        # settings are handed over as a dict instead of a file (config_dict)
        self.config_file = config_file or config
        self.config = config
        self.config_dict = config_dict
        self.logfile = logfile
        self.settings = None
        self.plan = None

    # ------------------------------------------------------------------
    def _load_settings(self):
        if self.config is not None:
            return InstantSettings.from_yaml(self.config, logfile=self.logfile)
        if self.config_dict is not None:
            return InstantSettings.from_dict(self.config_dict, logfile=self.logfile,
                                              config_file=self.config_file)
        raise InstantSettingsError('no settings given; use --config settings.yaml')

    def run(self):
        try:
            self.settings = self._load_settings()
            self.plan = model_plan(self.settings)
        except InstantSettingsError as err:
            print(f'@ ERROR: {err}', file=sys.stdout, flush=True)
            sys.exit(1)

        s = self.settings
        os.makedirs(s.savedir, exist_ok=True)

        with contextlib.ExitStack() as stack:
            if s.logfile:
                os.makedirs(os.path.dirname(s.logfile), exist_ok=True)
                log = stack.enter_context(open(s.logfile, 'w'))
                stack.enter_context(contextlib.redirect_stdout(log))

            pergamonn_header()
            print_section_header(BANNER, self._print_config())
            print_environment()                        # machine and package versions
            benchmark.start('instant')   # times the parts listed in benchmark.PARTS
            tail = benchmark.tail()
            stack.callback(tail.print)                 # the log ends with TIMINGS, even on an error
            _lw = mlip_registry.license_warning([m[2] for m in self.plan])
            if _lw:
                print(_lw, flush=True)
                if sys.stdout is not sys.__stdout__:         # also on the terminal
                    print(_lw, file=sys.__stdout__, flush=True)
            for msg in s.warnings:
                print(f'@ WARNING: {msg}', flush=True)

            results = {}
            for path in s.inpfiles:
                print(f'processing {path}', flush=True)
                results[Path(path).stem] = self.process_file(path)

            timings = benchmark.finish()
            results[benchmark.RESULTS_KEY] = timings
            self.write_pickle(results)
            print(f'results written to {s.picklefile}', flush=True)
            tail.print(timings)

        return results

    # ------------------------------------------------------------------
    def _print_config(self):
        s = self.settings
        labels = {role: [lab for r, lab, _ in self.plan if r == role] for role in ('sol', 'gas', 'qbc')}
        files = {role: [f for r, _, f in self.plan if r == role] for role in ('sol', 'gas', 'qbc')}
        cfg = {
            'input directory': s.input_path,
            'input files': [os.path.basename(f) for f in s.inpfiles],
            'model': s.model,
            'egas': s.egas,
            'esol': s.esol,
            'compute solvation': s.compute_solvation,
            'ensemble': s.ensemble,
            'do qbc': s.do_qbc,
        }
        if labels['sol']:
            cfg['solvent model'] = mlip_registry.describe(files['sol'][0])
            cfg['solvent'] = solvent_text(files['sol'][0])
        else:
            cfg['solvent'] = 'none (gas phase)'
        if labels['gas']:
            cfg['gas model'] = mlip_registry.describe(files['gas'][0])
        if labels['qbc']:
            cfg['qbc models'] = files['qbc']
        cfg['D3 / Coulomb'] = lr.long_range_text(s, s.gas_long_range)
        cfg['model folder'] = mlip_registry.model_dir()
        cfg['multiplicity'] = (f'{s.mult} for every molecule' if s.mult is not None else
                               "SD property 'multiplicity', else radicals + 1")
        cfg.update({
            'device': str(s.torch_device),
            'batchsize (atoms)': s.batchsize_atoms,
            'output directory': s.savedir,
            'output pickle': os.path.basename(s.picklefile),
            'log file': os.path.basename(s.logfile) if s.logfile else '-',
        })
        return cfg

    # ------------------------------------------------------------------
    def process_file(self, path):
        """Compute all requested properties for one input file.

        Returns {molecule_key: {property: value}} and writes <stem>_result.<ext>.
        """
        s = self.settings
        engine = 'ANI' if s.model == 'ani' else 'AIMNET'

        mols = read_molecules(path)
        if not mols:
            print(f'@ WARNING: no molecules read from {path}', flush=True)
            return {}

        keys, renamed = molecule_keys(mols)
        for i, title, key in renamed:
            print(f'@ WARNING: molecule {i} in {os.path.basename(path)} '
                  f'(title {title!r}) is stored as {key!r}', flush=True)

        per_mol = [dict() for _ in mols]
        errors = [dict() for _ in mols]
        energies = {}
        # Open Babel version:
        #     numbers = [[a.atomicnum for a in m.atoms] for m in mols]
        #     charges = [m.charge for m in mols]
        #     from pergamonn_mlip.spin import pybel_multiplicity
        #         mults.append(pybel_multiplicity(m, s.mult)[0])
        # rdkit_multiplicity is the same logic without the mol-block round trip: the SD
        # property, then the YAML mult, then the radicals of the structure.
        numbers = [mol_numbers(m) for m in mols]
        charges = [mol_charge(m) for m in mols]
        from pergamonn_mlip.spin import rdkit_multiplicity
        mults = []
        for i, m in enumerate(mols):
            try:
                mults.append(rdkit_multiplicity(m, s.mult)[0])
            except ValueError as err:
                mults.append(1)
                errors[i]['error_multiplicity'] = str(err)
        # the 4 QBC models are the members of the gas ensemble: they are computed first, and
        # the ensemble is their mean (no second evaluation of the same networks)
        order = sorted(range(len(self.plan)), key=lambda k: self.plan[k][0] != 'qbc')
        member_props = {}
        computed = {}
        for k in order:
            role, label, model_key = self.plan[k]
            engrad_fn = load_engrad_fn(model_key, s.torch_device, engine, s.gas_long_range)
            errs = element_errors(engrad_fn, numbers, model_key, charges, mults)
            ok = [i for i, e in enumerate(errs) if e is None and 'error_multiplicity' not in errors[i]]
            for i, e in enumerate(errs):
                if e is not None:
                    print(f'@ WARNING: {keys[i]}: {e}', flush=True)
            if mols and all(e is not None for e in errs):
                _msg = (f'@ ERROR: no molecule of {os.path.basename(path)} can be computed with model '
                        f'{model_key} (unsupported elements, charge or multiplicity; see the warnings above)')
                print(_msg, flush=True)
                if sys.stdout is not sys.__stdout__:
                    print(_msg, file=sys.__stdout__, flush=True)
                sys.exit(1)
            for i, e in enumerate(errs):
                if e is not None:
                    errors[i][f'error_{label}'] = e
            spec = getattr(engrad_fn, 'spec', None)
            members = ([f'{spec.name}:{j}' for j in range(len(spec.members))]
                       if spec is not None and spec.member_no is None and len(spec.members) > 1 else [])
            if members and all(m in member_props for m in members):
                got = [member_props[m] for m in members]
                props = _mean_props(got) if all(p is not None for p in got) else None
            else:
                props = compute_properties([mols[i] for i in ok], engrad_fn, engine=engine,
                                           batchsize_atoms=s.batchsize_atoms,
                                           mults=[mults[i] for i in ok]) if ok else None
            if role == 'qbc':
                member_props[model_key] = props
            computed[label] = (ok, props)
        for role, label, model_key in self.plan:
            ok, props = computed[label]
            energies[label] = [None] * len(mols)
            for j, i in enumerate(ok):
                energies[label][i] = props['energy_hartree'][j]
            for i, d in enumerate(per_mol):
                j = ok.index(i) if i in ok else None
                d[f'E_{label}_hartrees'] = props['energy_hartree'][j] if j is not None else None
                if engine == 'AIMNET' and _gives_charges(model_key):
                    d[f'atomic_charges_{label}'] = ([float(q) for q in props['charges'][j]]
                                                    if j is not None else None)
                if s.write_forces:
                    d[f'fmax_{label}_eV_per_A'] = props['fmax_eV_per_A'][j] if j is not None else None
                    d[f'forces_{label}_eV_per_A'] = (props['forces_eV_per_A'][j].tolist()
                                                     if j is not None else None)

        qbc_labels = [label for role, label, _ in self.plan if role == 'qbc']
        sol_label = next((label for role, label, _ in self.plan if role == 'sol'), None)
        gas_label = next((label for role, label, _ in self.plan if role == 'gas'), None)

        for i, d in enumerate(per_mol):
            if s.do_qbc:
                e = [energies[label][i] for label in qbc_labels]
                std = float(np.std(e)) if all(v is not None for v in e) else None
                d['Egas_std_hartrees'] = std
                d['Egas_std_kcal'] = std * HARTREE2KCAL if std is not None else None
            if s.compute_solvation:
                # E_solvation = E(CPCM) - E(gas); negative = favourable.
                # (pergamonn_binding reports the opposite sign: there
                #  E_gas - E_cpcm is the ligand desolvation penalty.)
                es, eg = energies[sol_label][i], energies[gas_label][i]
                de = es - eg if es is not None and eg is not None else None
                d['E_solvation_hartrees'] = de
                d['E_solvation_kcal'] = de * HARTREE2KCAL if de is not None else None
            if mults[i] != 1:
                d['multiplicity'] = mults[i]
            d.update(errors[i])
        n_err = sum(1 for e in errors if e)
        if n_err:
            print(f'@ WARNING: {n_err} molecule(s) in {os.path.basename(path)} could not be computed '
                  f'with every model: unsupported elements or multiplicity (see error_* in the results)',
                  flush=True)

        self.write_structures(path, mols, per_mol)
        return dict(zip(keys, per_mol))

    def write_structures(self, path, mols, per_mol):
        """Write the input molecules with all results as SD properties.

        Open Babel version (it wrote the input format back, whatever it was):

            fmt = src.suffix.lstrip('.').lower()
            out = os.path.join(self.settings.savedir, f'{src.stem}_result{src.suffix}')
            with open(out, 'w') as fh:
                for mol, props in zip(mols, per_mol):
                    for key, val in props.items():
                        if val is not None:
                            mol.data[key] = val
                    fh.write(mol.write(fmt))
        """
        from rdkit import Chem
        src = Path(path)
        suffix = src.suffix if src.suffix.lower() in SD_SUFFIXES else '.sdf'
        if suffix != src.suffix:
            print(f'@ WARNING: the results of {src.name} are written as SDF '
                  f'({src.stem}_result.sdf): SD properties need an SD file', flush=True)
        out = os.path.join(self.settings.savedir, f'{src.stem}_result{suffix}')
        with Chem.SDWriter(out) as w:
            for mol, props in zip(mols, per_mol):
                m = Chem.Mol(mol)          # the caller's molecules are left alone
                for key, val in props.items():
                    if val is not None:
                        set_sd(m, key, val)
                w.write(m)

    def write_pickle(self, results):
        """Write results; merge into an existing file unless overwrite_pickle is set."""
        s = self.settings
        data = {}
        if os.path.isfile(s.picklefile) and not s.overwrite_pickle:
            with open(s.picklefile, 'rb') as fh:
                data = pickle.load(fh)
            print(f'merging results into existing {s.picklefile}', flush=True)
        data.update(results)
        with open(s.picklefile, 'wb') as fh:
            pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)

"""``--calc lcse``: ligand conformational strain energy (LCSE) with AIMNet2 (CPCM).

LCSE = E(bound) - E(reference), always on the AIMNet2 CPCM ensemble (implicit water):

  bound       the bound (input) pose, optimized with ALL rotatable heavy-atom torsions
              held at their input values (bonds, angles and the hydrogen torsions relax;
              restraints.rdkit_torsions, as the original code)
  local       lcse_type: local  - reference = full (unrestrained) minimization of the
              bound pose: the nearest minimum. No conformer generation. This is the
              strain used later in binding energies.
  global      lcse_type: global (default) - reference = global minimum from a conformer
              search; the local LCSE is reported as well.

Global minimum search (one batch for all ligands of a file):
  1. conformers per unique ligand (canonical isomeric SMILES: same graph, protonation
     and stereochemistry), conformer_engine: rdkit (ETKDGv3, default) or omega
     (OpenEye, licence needed), at most nconf_max (default 1000); conformers with broken
     or new bonds or another stereochemistry are discarded. The local minima of the bound
     poses are added to the pool, so the global minimum is never above them.
  2. stage 1: FIRE to fmax_1 / frms_1 (0.003 / 0.002 eV/A); nearly converged structures
     (forces below pre_fmax_1 / pre_frms_1) more than pre_emax_1 (10 kcal/mol) above the
     lowest conformer of the same ligand are removed early; conformers within emax_1
     (5 kcal/mol) of the lowest go on.
  3. stage 2: FIRE to fmax_2 / frms_2 (0.0003 / 0.0002 eV/A), early removal with
     pre_fmax_2 / pre_frms_2 / pre_emax_2 (3 kcal/mol); the lowest valid structure (same
     bonds and stereochemistry as the bound ligand) is the global minimum.
  The bound and local-minimum optimizations use the stage-2 convergence (fmax_2 / frms_2),
  so both ends of the strain energy are converged equally tightly.
These are the defaults of the two-stage protocol of the original LCSE work.

Outputs (all in the output folder, out_path/out_dir): a pickle (one block per ligand), SDFs
of the bound, local-minimum and global-minimum structures, log. Nothing is dropped: ligands that fail
stay in the results with errors.
"""
import contextlib
import os
import pickle
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml

from pergamonn.lcse import conformer_generator as cg
from pergamonn.opt_tools import restraints as rs
from pergamonn.opt_tools.batched_instantaneous import (
    DEFAULT_GPU_BATCHSIZE_ATOMS, load_engrad_fn, padding_coords,
    padding_species, resolve_device)
from pergamonn.mlip import registry as mlip_registry
from pergamonn.mlip.engrad import element_errors
from pergamonn.opt_tools.calc_instantaneous import _as_bool, _under

# model_name -> registry name of the CPCM model, for the names the first version took; any
# other name is resolved in the registry and has to be a CPCM model (see _resolve_model).
# model_name -> registry name (mlip_models/registry.yaml) of the CPCM model; LCSE always uses
# a CPCM model, at present the AIMNet2-CPCM ensemble (B97-3c/CPCM(water), .jpt)
CPCM_MODELS = {'b973c': 'b973c_cpcm'}
from pergamonn.opt_tools.calc_optimization import _clean, molecule_keys, read_rdkit_molecules
from pergamonn.utilities import benchmark
from pergamonn.utilities import paths as pth
from pergamonn.utilities import long_range as lr
from pergamonn.utilities import mol_input as mi
from pergamonn.utilities.environment import print_environment
from pergamonn.utilities.printing import pergamonn_header, print_section_header
from pergamonn.utilities.units import HARTREE2KCAL, KCAL2EV

BANNER = """
┬  ┌─┐┌─┐┌─┐
│  │  └─┐├┤
┴─┘└─┘└─┘└─┘
    """
SOLVENT_MODEL_WARNING = (
    'Ligand conformational energy should be computed with a model that is trained with '
    'implicit solvent like AIMNet2-CPCM. If you want to compute strain energy in gas phase you '
    'can employ Auto3D package from Isayev Lab (https://github.com/isayevlab/Auto3D_pkg)')

KEYS = ['in_path', 'in_dir', 'in_mol', 'out_path', 'out_dir', 'logfile', 'pickle_out',
        'overwrite_pickle', 'keep_conformers', 'model', 'model_name', 'cpcm_model', 'device', 'gpuid',
        'batchsize_atoms', 'lcse_type', 'conformer_engine', 'nconf_max', 'conformer_rms',
        'conformer_seed', 'omega_use_gpu', 'restrain_tol_deg', 'opt_steps',
        'fmax_1', 'frms_1', 'pre_fmax_1', 'pre_frms_1', 'pre_emax_1', 'emax_1', 'max_iter_1',
        'fmax_2', 'frms_2', 'pre_fmax_2', 'pre_frms_2', 'pre_emax_2', 'emax_2', 'max_iter_2']
# the results file used to be JSON: the old key names are still read, without a warning
RENAMED = {'json_out': 'pickle_out', 'overwrite_json': 'overwrite_pickle',
           'in_sdf': 'in_mol'}          # in_sdf: the old name of in_mol
# keys of the original strain code, read as the stage-1 settings
OLD_ALIASES = {'fmax': 'fmax_1', 'frms': 'frms_1', 'pre_fmax': 'pre_fmax_1',
               'pre_frms': 'pre_frms_1', 'pre_emax': 'pre_emax_1', 'emax': 'emax_1',
               'max_iter': 'max_iter_1', 'out_json': 'pickle_out'}
# keys of the original strain code that have no meaning any more
OLD_IGNORED = {'workdir', 'bound_dir', 'global_dir', 'local_dir', 'confdir', 'epsilon',
               'keep_aselogs', 'clean_conf', 'clean_all', 'conformer_device', 'calc_type',
               'write_strain_json'}


class LcseSettingsError(ValueError):
    """Invalid settings for --calc lcse."""


@dataclass
class LcseSettings:
    # where the inputs come from and where the outputs go (pergamonn.utilities.paths):
    # in_path / in_dir default to <folder of the config YAML>/input_files, and
    # out_path / out_dir to <folder of the config YAML>/<stem of the config YAML>
    in_path: str = None
    in_dir: str = None
    in_mol: list = field(default_factory=list)
    out_path: str = None
    out_dir: str = None
    logfile: str = None
    pickle_out: str = 'pergamonn_lcse_results.pkl'
    overwrite_pickle: bool = False
    keep_conformers: bool = False

    model: str = 'aimnet'
    model_name: str = 'b973c'
    cpcm_model: bool = False   # True: model_name is a CPCM model the registry does not
                               # mark as one (the only way past the CPCM check)
    device: str = 'cpu'
    gpuid: int = 0
    batchsize_atoms: int = None

    lcse_type: str = 'global'
    conformer_engine: str = 'rdkit'
    nconf_max: int = 1000
    conformer_rms: float = 0.3
    conformer_seed: int = 42
    omega_use_gpu: bool = False

    restrain_tol_deg: float = 0.01
    opt_steps: int = 50
    fmax_1: float = 0.003
    frms_1: float = 0.002
    pre_fmax_1: float = 0.01
    pre_frms_1: float = 0.005
    pre_emax_1: float = 10.0
    emax_1: float = 5.0
    max_iter_1: int = 100
    fmax_2: float = 0.0003
    frms_2: float = 0.0002
    pre_fmax_2: float = 0.001
    pre_frms_2: float = 0.005
    pre_emax_2: float = 3.0
    emax_2: float = 2.0
    max_iter_2: int = 200

    # filled by resolve()
    inpfiles: list = field(default_factory=list)
    input_fmt: str = None
    input_warnings: list = field(default_factory=list)
    picklefile: str = None
    model_file: str = None
    torch_device: object = None
    warnings: list = field(default_factory=list)
    config_file: str = None        # the config YAML, when there is one (path defaults)
    input_path: str = None         # the resolved input folder
    savedir: str = None            # the resolved output folder: every output goes here
    structures_dir: str = None     # = savedir (kept so the writing code reads the same)
    _ignored_model_keys: list = field(default_factory=list)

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
        for key, value in (config or {}).items():
            if key in KEYS:
                setattr(s, key, value)
            elif key in RENAMED:
                setattr(s, RENAMED[key], value)
            elif key in OLD_ALIASES:
                setattr(s, OLD_ALIASES[key], value)
                s.warnings.append(f'{key!r} (old strain key) is read as {OLD_ALIASES[key]!r}')
            elif key in OLD_IGNORED:
                s.warnings.append(f'{key!r} (old strain key) is not used any more and is ignored')
            elif key in ('Egas', 'egas', 'Esol', 'esol', 'ensemble', 'do_qbc', 'single_model',
                         'model_no',
                         # LCSE always uses the AIMNet2-CPCM TorchScript model, whose D3 and
                         # Coulomb terms are inside the model file: nothing to configure
                         'gas_d3_range', 'gas_smoothing_fraction', 'gas_lr_coulomb'):
                s._ignored_model_keys.append(f'{key}: {value}')
            else:
                s.warnings.append(f'unknown setting {key!r} is ignored')
        if logfile is not None:
            s.logfile = logfile
        s.resolve()
        return s

    def resolve(self):
        try:
            for k in ('overwrite_pickle', 'keep_conformers', 'omega_use_gpu'):
                setattr(self, k, _as_bool(getattr(self, k), k))
            for k in ('gpuid', 'nconf_max', 'conformer_seed', 'opt_steps', 'max_iter_1', 'max_iter_2'):
                setattr(self, k, int(float(getattr(self, k))))
            for k in ('conformer_rms', 'restrain_tol_deg', 'fmax_1', 'frms_1', 'pre_fmax_1',
                      'pre_frms_1', 'pre_emax_1', 'emax_1', 'fmax_2', 'frms_2', 'pre_fmax_2',
                      'pre_frms_2', 'pre_emax_2', 'emax_2'):
                setattr(self, k, float(getattr(self, k)))
            if self.batchsize_atoms is not None:
                self.batchsize_atoms = int(float(self.batchsize_atoms))
        except (TypeError, ValueError) as err:
            raise LcseSettingsError(f'invalid value in settings: {err}') from err
        self.lcse_type = str(self.lcse_type).strip().lower()
        if self.lcse_type not in ('global', 'local'):
            raise LcseSettingsError(f"lcse_type must be 'global' or 'local', got {self.lcse_type!r}")
        self.conformer_engine = str(self.conformer_engine).strip().lower()
        if self.conformer_engine not in ('rdkit', 'omega'):
            raise LcseSettingsError(f"conformer_engine must be 'rdkit' or 'omega', got "
                                    f"{self.conformer_engine!r}")
        if self.lcse_type == 'global' and self.conformer_engine == 'omega' and not cg.omega_available():
            raise LcseSettingsError('conformer_engine: omega, but OpenEye is not installed or not '
                                    'licensed (set OE_LICENSE, or use conformer_engine: rdkit)')
        if self.nconf_max < 1:
            raise LcseSettingsError('nconf_max must be >= 1')
        if min(self.opt_steps, self.max_iter_1, self.max_iter_2) < 1:
            raise LcseSettingsError('opt_steps, max_iter_1 and max_iter_2 must be >= 1')
        if str(self.model).lower() != 'aimnet':
            self._ignored_model_keys.insert(0, f'model: {self.model}')
            self.model = 'aimnet'
        if self._ignored_model_keys:
            self.warnings.insert(0, SOLVENT_MODEL_WARNING)
            self.warnings.insert(1, 'ignored: ' + ', '.join(self._ignored_model_keys)
                                 + '; the AIMNet2 CPCM ensemble is used')
        self.model_name = str(self.model_name)
        self._resolve_model()
        self._resolve_paths()
        try:
            self.torch_device = resolve_device(self.device, self.gpuid)
        except RuntimeError as err:
            raise LcseSettingsError(f'invalid device {self.device!r}: {err}') from err
        if self.batchsize_atoms is None:
            if self.torch_device.type == 'cpu':
                import psutil
                self.batchsize_atoms = 1024 * max(1, int(psutil.virtual_memory().total / 1024 ** 3))
            else:
                self.batchsize_atoms = DEFAULT_GPU_BATCHSIZE_ATOMS

    def _resolve_model(self):
        """The model of an LCSE run has to be a CPCM model.

        A ligand conformational strain energy is the energy of the input pose above the global
        minimum, both in implicit solvent: that is what the quantity means, and what the
        published numbers it is compared against were computed with. A gas-phase model gives a
        different quantity under the same name, so --calc lcse stops instead of quietly
        computing it.

        The registry says which models are CPCM (phase: cpcm). For a model this version does
        not know as one -- a CPCM MACE model, say -- cpcm_model: True in the config file is the
        way to say so; the run then goes ahead and the log records that the claim came from the
        config, not from the registry.
        """
        from pergamonn.mlip import registry as mlip_registry
        if self.model_name in CPCM_MODELS:          # b973c -> b973c_cpcm, as before
            self.model_file = CPCM_MODELS[self.model_name]
            return
        try:
            spec = mlip_registry.resolve(self.model_name)
        except Exception as err:                                         # noqa: BLE001
            raise LcseSettingsError(f'model_name {self.model_name!r} is not a model of '
                                    f'mlip_models/registry.yaml ({err})') from None
        if spec.phase != 'cpcm' and not _as_bool(self.cpcm_model, 'cpcm_model'):
            cpcm = ', '.join(mlip_registry.registry().names('cpcm')) or 'none'
            raise LcseSettingsError(
                f'--calc lcse needs a CPCM model: a ligand strain energy is the energy of the '
                f'input pose above the global minimum, both in implicit solvent, so a '
                f'{spec.phase}-phase model computes a different quantity under the same name. '
                f'{self.model_name!r} is a {spec.phase} model. The CPCM models of the registry '
                f'are: {cpcm}. If {self.model_name!r} really is a CPCM model that this version '
                f'does not know as one, set cpcm_model: True')
        if spec.phase != 'cpcm':
            self.warnings.append(
                f'cpcm_model: True -- {self.model_name!r} is a {spec.phase} model in the '
                f'registry and is used as a CPCM model because the config file says so')
        self.model_file = spec.name

    def _resolve_paths(self):
        """in_path / in_dir -> the input folder, out_path / out_dir -> the output folder.

        Both default to the folder of the config YAML (input_files inside it for the inputs,
        its own stem for the outputs); see pergamonn.utilities.paths. Every output -- the log,
        the results pickle, the bound / local / global structures and the conformers -- is
        written straight into the output folder."""
        import glob
        self.input_path, self.savedir = pth.resolve_io(
            self.in_path, self.in_dir, self.out_path, self.out_dir,
            config_file=self.config_file, calc='lcse')
        names = (self.in_mol if isinstance(self.in_mol, list)
                 else [f.strip() for f in str(self.in_mol).split(',') if f.strip()])
        if not names and not os.path.isdir(self.input_path):
            raise LcseSettingsError(
                f'the input folder does not exist: {self.input_path}. Give the ligands '
                f'with in_mol, or point in_path / in_dir at the folder that holds them')
        (self.inpfiles, self.input_fmt), self.input_warnings = mi.select_input_files(
            self.input_path, names, LcseSettingsError)
        if not self.inpfiles:
            raise LcseSettingsError(f'no .sdf files found in {self.input_path}')
        # lcse needs the bonds the file states (conformer generation, rotatable bonds,
        # strain): XYZ bonds would be perceived from the coordinates.
        mi.refuse_xyz('lcse', self.input_fmt, LcseSettingsError)
        self.picklefile = _under(self.savedir, self.pickle_out)
        if self.logfile:
            self.logfile = _under(self.savedir, self.logfile)
        self.structures_dir = self.savedir     # the structures go into the output folder itself


# ---------------------------------------------------------------------------
def _rmsd(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    return float(np.sqrt(((a @ r - b) ** 2).sum(1).mean()))


def mol_properties(mol, smiles=None):
    """Molecular descriptors of the bound ligand (RDKit), as in the original strain results."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
    p = OrderedDict()
    p['smiles'] = smiles or Chem.MolToSmiles(Chem.RemoveHs(mol))
    try:
        p['formula'] = rdMolDescriptors.CalcMolFormula(mol)
        p['inchikey'] = Chem.inchi.MolToInchiKey(mol)
        p['n_heavy'] = mol.GetNumHeavyAtoms()
        p['n_rotatable'] = rdMolDescriptors.CalcNumRotatableBonds(mol)
        p['aromatic_proportion'] = len(list(mol.GetAromaticAtoms())) / max(1, mol.GetNumHeavyAtoms())
        p['n_aromatic_rings'] = Lipinski.NumAromaticRings(mol)
        p['n_aliphatic_rings'] = Lipinski.NumAliphaticRings(mol)
        p['n_aliphatic_heterocycles'] = rdMolDescriptors.CalcNumAliphaticHeterocycles(mol)
        p['n_aliphatic_carbocycles'] = rdMolDescriptors.CalcNumAliphaticCarbocycles(mol)
        p['n_acceptors'] = Lipinski.NumHAcceptors(mol)
        p['n_donors'] = Lipinski.NumHDonors(mol)
        bt = [b.GetBondType().name for b in mol.GetBonds()]
        for name in ('SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC'):
            p[f'n_{name.lower()}_bonds'] = bt.count(name)
        p['mol_weight'] = Descriptors.MolWt(mol)
    except Exception as err:                      # descriptors are information only
        p['error'] = f'{type(err).__name__}: {err}'
    return p


def _hartree_kcal(e):
    return (None, None) if e is None or not np.isfinite(e) else (float(e), float(e) * HARTREE2KCAL)


# ---------------------------------------------------------------------------
class calc_lcse:

    def __init__(self, config=None, config_dict=None, logfile=None, config_file=None):
        # config_file: where the config YAML lives, for the path defaults, when the
        # settings are handed over as a dict instead of a file (config_dict)
        self.config_file = config_file or config
        self.config, self.config_dict, self.logfile = config, config_dict, logfile
        self.settings = None
        self.engrad_fn = None

    def _load_settings(self):
        if self.config is not None:
            with open(self.config) as fh:
                cfg = yaml.safe_load(fh) or {}
            return LcseSettings.from_dict(cfg, logfile=self.logfile,
                                           config_file=self.config_file)
        if self.config_dict is not None:
            return LcseSettings.from_dict(self.config_dict, logfile=self.logfile,
                                           config_file=self.config_file)
        raise LcseSettingsError('no settings given; use --config settings.yaml')

    def run(self):
        try:
            self.settings = self._load_settings()
        except LcseSettingsError as err:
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
            benchmark.start('lcse')   # times the parts listed in benchmark.PARTS
            tail = benchmark.tail()
            stack.callback(tail.print)                 # the log ends with TIMINGS, even on an error
            for msg in s.warnings:
                print(f'@ WARNING: {msg}', flush=True)
            self.engrad_fn = load_engrad_fn(s.model_file, s.torch_device, 'AIMNET')
            results = {}
            for path in s.inpfiles:
                print(f'\nprocessing {path}', flush=True)
                results[Path(path).stem] = self.process_file(path)
            timings = benchmark.finish()
            results[benchmark.RESULTS_KEY] = timings
            self.write_pickle(results)
            print(f'\nresults written to {s.picklefile}', flush=True)
            n_err = sum(1 for f in benchmark.results_only(results).values()
                        for d in f.values() if d.get('errors'))
            if n_err:
                print(f'@ WARNING: {n_err} ligand(s) have errors (see "errors" in the results)', flush=True)
            tail.print(timings)
        return results

    def _print_config(self):
        s = self.settings
        cfg = {
            'input directory': s.input_path,
            'input files': [os.path.basename(f) for f in s.inpfiles],
            'model': mlip_registry.describe(s.model_file),
            'solvent': f'{mlip_registry.resolve(s.model_file).solvent} (CPCM)',
            'model folders': ' then '.join(mlip_registry.model_dirs()),
            # the CPCM model is TorchScript: its long-range terms cannot be set from PERGAMONN
            'D3 / Coulomb': lr.long_range_text(s, None),
            'LCSE type': ('global: bound - global minimum (conformer search); local LCSE also reported'
                          if s.lcse_type == 'global' else 'local: bound - local minimum of the bound pose'),
            'bound structure': f'all rotatable heavy-atom torsions held (tolerance {s.restrain_tol_deg} deg), '
                               f'fmax / frms {s.fmax_2} / {s.frms_2} eV/A',
            'local minimum': f'unrestrained, fmax / frms {s.fmax_2} / {s.frms_2} eV/A',
        }
        if s.lcse_type == 'global':
            cfg.update({
                'conformers': f'{s.conformer_engine}, at most {s.nconf_max}, RMS {s.conformer_rms} A'
                              + (f', seed {s.conformer_seed}' if s.conformer_engine == 'rdkit' else ''),
                'stage 1': f'fmax / frms {s.fmax_1} / {s.frms_1} eV/A, early removal at forces '
                           f'< {s.pre_fmax_1} / {s.pre_frms_1} and > {s.pre_emax_1} kcal/mol, '
                           f'keep {s.emax_1} kcal/mol, {s.max_iter_1 * s.opt_steps} steps max',
                'stage 2': f'fmax / frms {s.fmax_2} / {s.frms_2} eV/A, early removal at forces '
                           f'< {s.pre_fmax_2} / {s.pre_frms_2} and > {s.pre_emax_2} kcal/mol, '
                           f'window {s.emax_2} kcal/mol, {s.max_iter_2 * s.opt_steps} steps max',
            })
        cfg.update({
            'device': str(s.torch_device),
            'batchsize (atoms)': s.batchsize_atoms,
            'output directory': s.savedir,
            'output pickle': os.path.basename(s.picklefile),
            'log file': os.path.basename(s.logfile) if s.logfile else '-',
        })
        return cfg

    # ------------------------------------------------------------------
    def _optimize(self, mols, jobs, fmax, frms, max_steps, restraints=None, groups=None,
                  purge=None, quiet=False):
        """Batched FIRE for jobs [(mol index, positions)]; restraints: per job torsion lists
        (held exactly from the start), or None. Returns one dict per job."""
        s = self.settings
        if not jobs:
            return [], None
        from io import StringIO
        from rdkit import Chem
        from pergamonn.opt_tools.batched_optimizer import BatchOptimizer
        coord = padding_coords([[tuple(x) for x in pos] for _, pos in jobs], 0.0)
        numbers = padding_species([[a.GetAtomicNum() for a in mols[i].GetAtoms()] for i, _ in jobs], 0)
        charge = [Chem.GetFormalCharge(mols[i]) for i, _ in jobs]
        natoms = [mols[i].GetNumAtoms() for i, _ in jobs]
        restr = None
        if restraints is not None:
            dev = next(self.engrad_fn.parameters()).device
            pos_t = torch.as_tensor(np.asarray(coord), dtype=torch.float64, device=dev)
            restr = rs.RestraintSet('dihedral', restraints, pos_t, 20.0)
        opt = BatchOptimizer(self.engrad_fn, coord, numbers, charge, natoms, fmax=fmax, frms=frms,
                             max_steps=max_steps, report_every=s.opt_steps,
                             batchsize_atoms=s.batchsize_atoms, restraints=restr,
                             restraint_tol=s.restrain_tol_deg, exact=restraints is not None,
                             groups=groups, purge=purge, out=StringIO() if quiet else sys.stdout)
        out = opt.run()
        res = []
        for j, (i, _) in enumerate(jobs):
            e = float(out['energy_hartree'][j])
            res.append({'positions': out['positions'][j, :natoms[j]] if np.isfinite(e) else None,
                        'energy': e if np.isfinite(e) else None,
                        'fmax': float(out['fmax_eV_per_A'][j]),
                        'converged': bool(out['converged'][j]),
                        'purged': bool(out['purged'][j]),
                        'max_dev': float(out['max_dev'][j]) if out['max_dev'] is not None else None,
                        'error': out['errors'][j]})
        return res, out

    def _check(self, i, positions):
        """(valid, reason) for a structure of ligand i: same bonds and stereochemistry."""
        if positions is None:
            return False, 'no structure'
        ok, why = self._checks[i](positions)
        if not ok:
            return False, why
        if cg.stereo_key(self._mols[i], positions) != self._keys_smiles[i]:
            return False, 'stereochemistry or bonding pattern differs from the bound ligand'
        return True, None

    # ------------------------------------------------------------------
    def process_file(self, path):
        s = self.settings
        from rdkit import Chem
        mols = read_rdkit_molecules(path)
        keys, renamed = molecule_keys(mols)
        for i, title, key in renamed:
            print(f'@ WARNING: molecule {i} (title {title!r}) is stored as {key!r}', flush=True)
        n = len(mols)
        errors = [[] for _ in range(n)]
        ok = []
        self._mols, self._checks, self._keys_smiles = mols, [None] * n, [None] * n
        for i, m in enumerate(mols):
            if m is None:
                errors[i].append('could not be read by RDKit')
                continue
            if m.GetNumConformers() == 0 or not m.GetConformer().Is3D():
                errors[i].append('no 3D coordinates')
                continue
            if any(a.GetAtomicNum() == 1 for a in m.GetAtoms()) is False:
                errors[i].append('no hydrogens in the input; LCSE needs explicit hydrogens')
                continue
            from pergamonn.mlip.spin import sdf_multiplicity
            try:
                mult, _, note = sdf_multiplicity(m)
            except ValueError as err:
                errors[i].append(str(err))
                continue
            if note:                       # a multiplicity that was assumed, not read
                print(f'@ WARNING: {keys[i]}: {note}', flush=True)
            if mult != 1:
                # An open-shell molecule has no LCSE as this package defines it: the strain is
                # measured against a conformer search with a closed-shell CPCM model, and
                # neither the model nor the search handles radicals.
                why = (f'--calc lcse does not support open-shell molecules (multiplicity '
                       f'{mult}): the strain is measured with a closed-shell CPCM model. The '
                       f'molecule is dropped')
                print(f'@ WARNING: {keys[i]}: {why}', flush=True)
                errors[i].append(why)
                continue
            # elements: the CPCM model is closed-shell, and charged molecules may be refused
            elem = element_errors(self.engrad_fn, [[a.GetAtomicNum() for a in m.GetAtoms()]],
                                  s.model_file, [Chem.GetFormalCharge(m)], [mult])[0]
            if elem:
                errors[i].append(elem)
                continue
            self._checks[i] = cg.structure_check(m)
            self._keys_smiles[i] = cg.stereo_key(m)
            ok.append(i)
        inp = {i: np.array(mols[i].GetConformer().GetPositions()) for i in ok}
        res = {i: {} for i in ok}

        # 1. bound: all rotatable heavy-atom torsions held at their input values
        print(f'\n=== bound structures: {len(ok)} ligand(s), rotatable heavy-atom torsions held ===',
              flush=True)
        tors = {i: rs.rdkit_torsions(mols[i]) for i in ok}
        bound, _ = self._optimize(mols, [(i, inp[i]) for i in ok], s.fmax_2, s.frms_2,
                                  s.max_iter_2 * s.opt_steps, restraints=[tors[i] for i in ok])
        for i, r in zip(ok, bound):
            r['valid'], r['why'] = self._check(i, r['positions'])
            res[i]['bound'] = r

        # 2. local minimum: unrestrained minimization from the bound structure
        print(f'\n=== local minima: unrestrained minimization of the bound structures ===', flush=True)
        start = [(i, res[i]['bound']['positions'] if res[i]['bound']['positions'] is not None else inp[i])
                 for i in ok]
        local, _ = self._optimize(mols, start, s.fmax_2, s.frms_2, s.max_iter_2 * s.opt_steps)
        for (i, _), r in zip(start, local):
            r['valid'], r['why'] = self._check(i, r['positions'])
            if r['positions'] is not None and res[i]['bound']['positions'] is not None:
                heavy = [a.GetIdx() for a in mols[i].GetAtoms() if a.GetAtomicNum() > 1]
                r['rmsd'] = _rmsd(r['positions'][heavy], res[i]['bound']['positions'][heavy])
            res[i]['local'] = r

        # 3. global minimum
        if s.lcse_type == 'global' and ok:
            self._global(mols, keys, ok, res, path)

        self._write_structures(path, mols, keys, ok, res)
        return self._assemble(mols, keys, ok, res, errors)

    def _global(self, mols, keys, ok, res, path):
        s = self.settings
        groups = OrderedDict()                       # canonical isomeric SMILES -> ligand indices
        for i in ok:
            groups.setdefault(self._keys_smiles[i], []).append(i)
        print(f'\n=== global minima: {len(groups)} unique ligand(s) for {len(ok)} input structure(s) ===',
              flush=True)
        pool, info = [], {}                          # pool: (group id, ligand index, positions, source)
        for g, (smi, members) in enumerate(groups.items()):
            rep = members[0]
            gi = {'members': members, 'errors': []}
            confs, report = cg.generate_conformers(mols[rep], s.conformer_engine, s.nconf_max,
                                                   s.conformer_rms, s.conformer_seed, s.omega_use_gpu)
            valid = [c for c in confs if self._check(rep, c)[0]]
            print(f'  {keys[rep]}: {report}; {len(valid)} valid (bonds and stereochemistry)', flush=True)
            gi.update(n_generated=len(confs), n_valid=len(valid), report=report)
            for k, c in enumerate(valid):
                pool.append((g, rep, c, f'conformer {k}'))
            for i in members:                        # the local minima of the bound poses
                lp = res[i]['local']
                if lp['positions'] is not None and lp['valid']:
                    pool.append((g, i, lp['positions'], f'local minimum of {keys[i]}'))
            if not any(p[0] == g for p in pool):
                gi['errors'].append('no valid starting structure for the global search')
            info[g] = gi

        # stage 1
        print(f'\n--- stage 1: {len(pool)} structure(s) ---', flush=True)
        r1, _ = self._optimize(mols, [(p[1], p[2]) for p in pool], s.fmax_1, s.frms_1,
                               s.max_iter_1 * s.opt_steps, groups=[p[0] for p in pool],
                               purge=dict(fmax=s.pre_fmax_1, frms=s.pre_frms_1,
                                          de=s.pre_emax_1 * KCAL2EV))
        keep = []
        for g, gi in info.items():
            idx = [k for k, p in enumerate(pool) if p[0] == g]
            gi['n_stage1_converged'] = sum(r1[k]['converged'] for k in idx)
            gi['n_stage1_removed_early'] = sum(r1[k]['purged'] for k in idx)
            cand = [k for k in idx if r1[k]['energy'] is not None and not r1[k]['purged']
                    and self._check(pool[k][1], r1[k]['positions'])[0]]
            conv = [k for k in cand if r1[k]['converged']] or cand
            if conv:
                emin = min(r1[k]['energy'] for k in conv)
                sel = [k for k in conv if (r1[k]['energy'] - emin) * HARTREE2KCAL <= s.emax_1]
                keep += sel
            gi['n_stage2'] = sum(1 for k in keep if pool[k][0] == g)

        # stage 2
        print(f'\n--- stage 2: {len(keep)} structure(s) within {s.emax_1} kcal/mol ---', flush=True)
        r2, _ = self._optimize(mols, [(pool[k][1], r1[k]['positions']) for k in keep], s.fmax_2,
                               s.frms_2, s.max_iter_2 * s.opt_steps, groups=[pool[k][0] for k in keep],
                               purge=dict(fmax=s.pre_fmax_2, frms=s.pre_frms_2,
                                          de=s.pre_emax_2 * KCAL2EV))
        final = {}
        for g, gi in info.items():
            rows = [(k, r) for k, r in zip(keep, r2) if pool[k][0] == g]
            cand = [(k, r) for k, r in rows if r['energy'] is not None and not r['purged']
                    and self._check(pool[k][1], r['positions'])[0]]
            conv = [(k, r) for k, r in cand if r['converged']]
            use = conv or cand
            # the local minima (converged to the same criteria) are always candidates
            for i in gi['members']:
                lp = res[i]['local']
                if lp['energy'] is not None and lp['valid'] and (lp['converged'] or not conv):
                    use.append((None, dict(lp, source_local=i)))
            if not use:
                gi['errors'].append('no valid converged structure after stage 2')
                final[g] = None
                continue
            k, best = min(use, key=lambda kr: kr[1]['energy'])
            emin = best['energy']
            gi['n_within_emax_2'] = sum(1 for kk, r in use if kk is not None
                                        and (r['energy'] - emin) * HARTREE2KCAL <= s.emax_2)
            gi['source'] = pool[k][3] if k is not None else f'local minimum of {keys[best["source_local"]]}'
            final[g] = best
            if s.keep_conformers:
                self._write_conformers(path, mols, pool[rows[0][0]][1] if rows else gi['members'][0],
                                       g, [(pool[kk][3], rr) for kk, rr in rows])
        for g, gi in info.items():
            for i in gi['members']:
                res[i]['global'] = final[g]
                res[i]['global_info'] = dict(gi, shared_with=[keys[m] for m in gi['members'] if m != i])

    # ------------------------------------------------------------------
    def _set_positions(self, mol, positions):
        from rdkit import Chem
        from rdkit.Geometry import Point3D
        m = Chem.Mol(mol)
        if positions is not None:
            conf = m.GetConformer()
            for a, p in enumerate(positions):
                conf.SetAtomPosition(a, Point3D(*map(float, p)))
        return m

    def _write_structures(self, path, mols, keys, ok, res):
        s = self.settings
        from rdkit import Chem
        stem = Path(path).stem
        parts = [('bound', 'bound'), ('local', 'local_min')]
        if s.lcse_type == 'global':
            parts.append(('global', 'global_min'))
        for part, tail in parts:
            out = os.path.join(s.structures_dir, f'{stem}_lcse_{tail}.sdf')
            with Chem.SDWriter(out) as w:
                for i in ok:
                    r = res[i].get(part)
                    m = self._set_positions(mols[i], r['positions'] if r else None)
                    m.SetProp('_Name', keys[i])
                    if r:
                        for k, v in (('E_hartree', r.get('energy')), ('fmax_eV_per_A', r.get('fmax')),
                                     ('Converged', r.get('converged')), ('valid_structure', r.get('valid'))):
                            if v is not None:
                                m.SetProp(k, f'{v:.10f}' if isinstance(v, float) else str(v))
                    else:
                        m.SetProp('error', 'not computed')
                    w.write(m)

    def _write_conformers(self, path, mols, i, g, rows):
        from rdkit import Chem
        out = os.path.join(self.settings.structures_dir,
                           f'{Path(path).stem}_lcse_conformers_{g}.sdf')
        with Chem.SDWriter(out) as w:
            for src, r in sorted(rows, key=lambda x: x[1]['energy'] if x[1]['energy'] is not None else 1e9):
                m = self._set_positions(mols[i], r['positions'])
                m.SetProp('_Name', f'{mols[i].GetProp("_Name")} {src}')
                for k, v in (('E_hartree', r['energy']), ('Converged', r['converged'])):
                    if v is not None:
                        m.SetProp(k, str(v))
                w.write(m)

    def _assemble(self, mols, keys, ok, res, errors):
        s = self.settings
        from rdkit import Chem
        out = OrderedDict()
        for i, key in enumerate(keys):
            d = OrderedDict()
            d['lcse_type'] = s.lcse_type
            d['model'] = s.model_file
            if mols[i] is not None:
                d['charge'] = Chem.GetFormalCharge(mols[i])
            errs = list(errors[i])
            if i not in res:
                d['lcse_local_hartrees'] = d['lcse_local_kcal'] = None
                if s.lcse_type == 'global':
                    d['lcse_global_hartrees'] = d['lcse_global_kcal'] = None
                if mols[i] is not None:
                    d['properties'] = mol_properties(mols[i])
                d['errors'] = errs
                out[key] = d
                continue
            b, lo = res[i]['bound'], res[i]['local']
            eb = b['energy'] if b['converged'] and b['valid'] else None
            if b['energy'] is None or not b['converged'] or not b['valid']:
                errs.append('bound: ' + (b['error'] or b['why'] or 'not converged'))
            el = lo['energy'] if lo['converged'] and lo['valid'] else None
            if lo['energy'] is None or not lo['converged'] or not lo['valid']:
                errs.append('local minimum: ' + (lo['error'] or lo['why'] or 'not converged'))
            ll = (eb - el) if eb is not None and el is not None else None
            d['lcse_local_hartrees'], d['lcse_local_kcal'] = _hartree_kcal(ll)
            if s.lcse_type == 'global':
                gl = res[i].get('global')
                eg = gl['energy'] if gl else None
                lg = (eb - eg) if eb is not None and eg is not None else None
                d['lcse_global_hartrees'], d['lcse_global_kcal'] = _hartree_kcal(lg)
                if gl is not None and not gl['converged']:
                    errs.append('global minimum: lowest valid structure did not converge')
            d['bound'] = OrderedDict([
                ('E_hartrees', _clean(b['energy'])), ('converged', b['converged']),
                ('fmax_eV_per_A', _clean(b['fmax'])), ('valid_structure', b['valid']),
                ('n_torsions_held', len(rs.rdkit_torsions(mols[i]))),
                ('torsion_max_dev_deg', _clean(b['max_dev'])),
                ('torsions', [list(map(int, t)) for t in rs.rdkit_torsions(mols[i])])])
            d['local_min'] = OrderedDict([
                ('E_hartrees', _clean(lo['energy'])), ('converged', lo['converged']),
                ('fmax_eV_per_A', _clean(lo['fmax'])), ('valid_structure', lo['valid']),
                ('heavy_atom_rmsd_to_bound_A', _clean(lo.get('rmsd')))])
            if s.lcse_type == 'global':
                gl, gi = res[i].get('global'), res[i].get('global_info', {})
                d['global_min'] = OrderedDict([
                    ('E_hartrees', _clean(gl['energy']) if gl else None),
                    ('converged', bool(gl['converged']) if gl else False),
                    ('fmax_eV_per_A', _clean(gl['fmax']) if gl else None),
                    ('source', gi.get('source')),
                    ('conformer_engine', s.conformer_engine),
                    ('n_conformers_generated', gi.get('n_generated')),
                    ('n_conformers_valid', gi.get('n_valid')),
                    ('n_stage1_converged', gi.get('n_stage1_converged')),
                    ('n_stage1_removed_early', gi.get('n_stage1_removed_early')),
                    ('n_stage2', gi.get('n_stage2')),
                    ('n_within_emax_2', gi.get('n_within_emax_2')),
                    ('shared_with', gi.get('shared_with', []))])
                errs += [f'global: {e}' for e in gi.get('errors', [])]
            for name in ('lcse_local_kcal', 'lcse_global_kcal'):
                v = d.get(name)
                if v is not None and v < -0.01:
                    errs.append(f'{name} is negative ({v:.3f}): the reference is above the bound '
                                f'structure; check the convergence')
            d['properties'] = mol_properties(self._set_positions(mols[i], b['positions']),
                                             self._keys_smiles[i])
            if errs:
                d['errors'] = errs
            out[key] = d
        return out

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

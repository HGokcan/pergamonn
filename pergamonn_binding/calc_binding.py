"""``--calc binding``: a proxy for the protein-ligand binding energy from NNP energies.

For every protein-ligand pair (a protein PDB and an SDF of ligands / poses, optionally a
cofactor SDF), all in memory; structures are written once, at the end:

  STEP 0  pocket residues: the box over ALL ligands of the SDF, its sphere (R = rcut + half the
          box diagonal, rcut 8 A) and the residues inside it (extended and gap-filled along the
          chains), selected once on the input protein (pergamonn_protein_tools.pocket)
  STEP 1  MM minimization of each protein-ligand(-cofactor) complex with OpenMM
          (pergamonn_mm.complex_min): protonation from the input hydrogens, GAFF2 + NAGL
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
          (local minimum: unrestrained minimization in CPCM, starting at the bound ligand
          by default or at the post-MM ligand if local_start: post_mm)
  STEP 7  E_binding_proxy = E_interaction + E_desolvation + E_conformation
  only_inter: True stops after step 4 (no desolvation, conformation or proxy).

Optimizers: the batched optimizers (CPU or GPU) by default; engine: ase uses ASE (LBFGS with
FixInternals for the restrained ligand, BFGS with FixAtoms for the pocket) instead.
The restrained ASE optimizer can also be set to BFGS. This does not change the local FIRE optimizer.

Outputs (savedir/structures_dir), XXX = protein PDB name without a trailing '_protein'
(tyk2_protein.pdb -> tyk2), Y = ligand / pose name:
  XXX_Y_pocket_min.pdb (or _pocket_opt.pdb)  the pocket, protein residues only, capped
  XXX_Y_cofactor_min.sdf (or _opt.sdf)       the cofactor, if any
  XXX_Y_ligand_bound.sdf                     the bound ligand
  XXX_Y_ligand_local_min.sdf                 its local minimum in CPCM
and the results pickle (savedir/pickle_out): {XXX: {Y: {energies, details}}}.
"""
import contextlib
import glob
import os
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml

from pergamonn_mlip import registry as mlip_registry
from pergamonn_mlip.engrad import EnGradASE, element_errors, load_engrad_fn
from pergamonn_opt_tools import restraints as rs
from pergamonn_opt_tools.batched_instantaneous import (
    DEFAULT_GPU_BATCHSIZE_ATOMS, padding_coords, padding_species, resolve_device)
from pergamonn_opt_tools.calc_instantaneous import _as_bool, _under
from pergamonn_utilities import benchmark
from pergamonn_utilities.environment import print_environment
from pergamonn_utilities.printing import pergamonn_header, print_section_header
from pergamonn_utilities.units import EV2HARTREE, HARTREE2KCAL

# no cofactor: the cofactor entries of the results are None (not NaN, so a reader can test
# them with "is None" and they survive a round trip through any format)
NO_COFACTOR = None
CPCM_MODEL = 'b973c_cpcm'
CPCM_NB_MODEL = 'b973c_cpcm_nb'
# engine: ase -- attempts with FixInternals' epsilon multiplied by 10 each time (as
# pergamonn_opt_tools.restrained_min_performer does for --calc opt)
EPSILON_TRIES = 7
BACKBONE = {'CA', 'C', 'N', 'O'}

BANNER = """
┌┐ ┬┌┐┌┌┬┐┬┌┐┌┌─┐  ┌─┐┌┐┌┌─┐┬─┐┌─┐┬ ┬  ┌─┐┬─┐┌─┐─┐ ┬┬ ┬
├┴┐││││ │││││││ ┬  ├┤ │││├┤ ├┬┘│ ┬└┬┘  ├─┘├┬┘│ │┌┴┬┘└┬┘
└─┘┴┘└┘─┴┘┴┘└┘└─┘  └─┘┘└┘└─┘┴└─└─┘ ┴   ┴  ┴└─└─┘┴ └─ ┴
    """


class BindingSettingsError(ValueError):
    """Invalid settings for --calc binding."""


@dataclass
class BindingSettings:
    # input: a folder of pairs, or one pair, or a list of pairs
    parentdir: str = None
    inpdir: str = None               # <name>_protein.pdb + <name>_ligands.sdf [+ <name>_cofactor.sdf]
    protein_pdb: str = None          # one pair: protein_pdb + in_sdf [+ cofactor_sdf]
    in_sdf: str = None
    cofactor_sdf: str = None
    pairs: list = None               # [[protein.pdb, ligands.sdf(, cofactor.sdf)], ...]
    savedir: str = None
    logfile: str = None
    pickle_out: str = 'pergamonn_binding_results.pkl'
    overwrite_pickle: bool = False
    structures_dir: str = 'binding_structures'

    # NNP models
    model: str = 'aimnet'
    model_name: str = 'aimnet2-2025'          # gas-phase model: E(PL), E(P), E(L)
    ensemble: bool = True
    model_no: int = 0
    gas_d3_range: str = 'default'             # default | full (all gas pairs in a finite pocket)
    device: str = 'cpu'                       # NNP: cpu | gpu | cuda | cuda:N
    gpuid: int = None                         # GPU number, NNP (cuda:N) and MM (DeviceIndex)
    batchsize_atoms: int = None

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
    rotor_source: str = 'rdkit'               # rdkit | openeye (licensed)
    ase_restrained_optimizer: str = 'lbfgs'   # lbfgs | bfgs; only for the restrained ASE step
    local_start: str = 'bound'                # bound | post_mm; local optimizer otherwise unchanged
    fmax_conformer: float = 0.03              # eV/A, bound (restrained) and local minimization
    frms_conformer: float = 0.015             # eV/A
    max_iter: int = 500                       # max steps = max_iter * opt_steps
    opt_steps: int = 50
    restrain_tol_deg: float = 0.01
    epsilon: float = 1.0e-7                   # engine: ase, FixInternals projection threshold
    only_inter: bool = False

    # MM step (pergamonn_mm.complex_min.MMSettings)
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
    picklefile: str = None
    torch_device: object = None
    gas_key: str = None
    warnings: list = field(default_factory=list)

    @classmethod
    def from_dict(cls, config, logfile=None):
        s = cls()
        names = {f for f in cls.__dataclass_fields__ if f not in ('pair_list', 'picklefile', 'torch_device',
                                                                 'gas_key', 'warnings')}
        for key, value in (config or {}).items():
            # the results file used to be JSON: the old key names are still read
            k = {'Egas': None, 'egas': None, 'Esol': None, 'esol': None, 'do_qbc': None,
                 'json_out': 'pickle_out', 'overwrite_json': 'overwrite_pickle'}.get(key, key)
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
                      'mm_verbose'):
                setattr(self, k, _as_bool(getattr(self, k), k))
            for k in ('rcut', 'free_cutoff', 'fmax_pocket', 'frms_pocket', 'fmax_conformer',
                      'frms_conformer', 'restrain_tol_deg', 'epsilon', 'mm_k_restraint',
                      'mm_tolerance'):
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
        self.engine = str(self.engine).lower()
        if self.engine not in ('batched', 'ase'):
            raise BindingSettingsError(f"engine must be 'batched' or 'ase', got {self.engine!r}")
        for field_name, choices in [('rotor_source', ('rdkit', 'openeye')),
                                    ('ase_restrained_optimizer', ('lbfgs', 'bfgs')),
                                    ('local_start', ('bound', 'post_mm')),
                                    ('gas_d3_range', ('default', 'full'))]:
            value = str(getattr(self, field_name)).lower()
            if value not in choices:
                raise BindingSettingsError(f'{field_name} must be one of {choices}, got {value!r}')
            setattr(self, field_name, value)
        if self.ase_restrained_optimizer == 'bfgs' and (self.engine != 'ase' or self.opt_in_pocket):
            raise BindingSettingsError('ase_restrained_optimizer: bfgs requires engine: ase and '
                                       'opt_in_pocket: false')
        if self.rotor_source == 'openeye':
            if self.opt_in_pocket:
                raise BindingSettingsError('rotor_source: openeye requires opt_in_pocket: false')
            if not rs.openeye_available():
                raise BindingSettingsError('rotor_source: openeye requires licensed OpenEye OEChem')
        if self.only_inter and self.local_start != 'bound':
            raise BindingSettingsError('local_start: post_mm requires the full score (only_inter: false)')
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
        if self.gas_d3_range == 'full' and (self.ensemble or key != 'aimnet2-2025'):
            raise BindingSettingsError('gas_d3_range: full requires model_name: aimnet2-2025 and '
                                       'ensemble: false')
        gas_level = mlip_registry.resolve(key).level
        if not mlip_registry.resolve(CPCM_MODEL).level.startswith(gas_level):
            self.warnings.append(f'the gas model {key} ({gas_level}) and the CPCM model (B97-3c/CPCM) '
                                 f'differ in level of theory: E_desolvation = E_gas - E_CPCM mixes two '
                                 f'methods')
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

    def _resolve_paths(self):
        self.parentdir = os.path.abspath(_under(os.getcwd(), self.parentdir or '.'))
        pairs = []
        if self.inpdir:
            d = _under(self.parentdir, self.inpdir)
            if not os.path.isdir(d):
                raise BindingSettingsError(f'inpdir does not exist: {d}')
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
                pairs.append(tuple(_under(self.parentdir, x) for x in p) + ((None,) if len(p) == 2 else ()))
        elif self.protein_pdb and self.in_sdf:
            pairs.append((_under(self.parentdir, self.protein_pdb), _under(self.parentdir, self.in_sdf),
                          _under(self.parentdir, self.cofactor_sdf) if self.cofactor_sdf else None))
        else:
            raise BindingSettingsError('give the input with inpdir (folder of <name>_protein.pdb + '
                                       '<name>_ligands.sdf [+ <name>_cofactor.sdf] pairs), with '
                                       'protein_pdb + in_sdf [+ cofactor_sdf], or with pairs')
        missing = [f for p in pairs for f in p if f is not None and not os.path.isfile(f)]
        if missing:
            raise BindingSettingsError('input file(s) not found: ' + ', '.join(missing))
        labels = [protein_label(p[0]) for p in pairs]
        if len(set(labels)) != len(labels):
            raise BindingSettingsError(f'the protein names must be unique (they name the outputs; a '
                                       f'trailing "_protein" is dropped): {labels}')
        self.pair_list = pairs
        self.savedir = _under(self.parentdir, self.savedir) if self.savedir else self.parentdir
        self.picklefile = _under(self.savedir, self.pickle_out)
        if self.logfile:
            self.logfile = _under(self.savedir, self.logfile)
        self.structures_dir = _under(self.savedir, self.structures_dir)

    def mm_settings(self):
        from pergamonn_mm.complex_min import MMSettings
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

    def __init__(self, config=None, config_dict=None, logfile=None):
        self.config, self.config_dict, self.logfile = config, config_dict, logfile
        self.settings = None

    def _load_settings(self):
        if self.config is not None:
            with open(self.config) as fh:
                cfg = yaml.safe_load(fh) or {}
            return BindingSettings.from_dict(cfg, logfile=self.logfile)
        if self.config_dict is not None:
            return BindingSettings.from_dict(self.config_dict, logfile=self.logfile)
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
            import pergamonn_mm
            pergamonn_mm.set_verbosity(s.mm_verbose)   # library chatter of the MM step
            benchmark.stage('model load')
            if s.gas_d3_range == 'full':
                from pergamonn_binding.prepared_energy import make_gas
                self.gas_fn = make_gas(s.gas_key, s.torch_device, s.gas_d3_range)
            else:
                self.gas_fn = load_engrad_fn(s.gas_key, s.torch_device)
            self.cpcm_fn = load_engrad_fn(CPCM_MODEL, s.torch_device)
            self.nb_fn = load_engrad_fn(CPCM_NB_MODEL, s.torch_device) if s.opt_in_pocket else None
            results = {}
            for pair in s.pair_list:
                stem = protein_label(pair[0])
                print(f'\n{"=" * 90}\nprotein {os.path.basename(pair[0])}, ligands {os.path.basename(pair[1])}'
                      + (f', cofactor {os.path.basename(pair[2])}' if pair[2] else ''), flush=True)
                results[stem] = self.process_pair(*pair)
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
            'gas D3 range': s.gas_d3_range,
            'CPCM model (bound, local min)': mlip_registry.describe(CPCM_MODEL),
            'solvent': 'water (CPCM)',
            'pocket sphere': f'rcut {s.rcut} A + half the diagonal of the box over all ligands',
            'bound conformation': ('pocket optimization (free side chains within '
                                   f'{s.free_cutoff} A sphere, fmax {s.fmax_pocket} eV/A, '
                                   f'model {CPCM_NB_MODEL})' if s.opt_in_pocket else
                                   f'restrained minimization of the ligand ({s.rotor_source} torsions held)'),
            'optimizer engine': s.engine,
            'torsion source': s.rotor_source if not s.opt_in_pocket else 'not used',
            'ASE restrained optimizer': (s.ase_restrained_optimizer if s.engine == 'ase'
                                         and not s.opt_in_pocket else 'not used'),
            'local relaxation starts from': s.local_start if not s.only_inter else 'not used',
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
            'model folder': mlip_registry.model_dir(),
            'output directory': s.savedir,
            'structures': os.path.relpath(s.structures_dir, s.savedir),
            'output pickle': os.path.basename(s.picklefile),
            'log file': os.path.basename(s.logfile) if s.logfile else '-',
        }

    # -----------------------------------------------------------------------------------------
    def process_pair(self, protein_pdb, ligands_sdf, cofactor_sdf):
        from pergamonn_mm.complex_min import AMINO, ComplexMinimizer, MMError, read_sdf
        from pergamonn_protein_tools import pocket as pk
        from rdkit import Chem
        s = self.settings
        stem = protein_label(protein_pdb)
        benchmark.stage('read ligands + MM set-up of the protein')
        mols, titles = read_sdf(ligands_sdf)
        names = _unique(titles)
        res = {n: {'errors': []} for n in names}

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
        ok = [i for i, m in enumerate(mols) if m is not None]
        for i, m in enumerate(mols):
            if m is None:
                res[names[i]]['errors'].append('the SDF entry could not be read')
            elif not any(a.GetAtomicNum() == 1 for a in m.GetAtoms()):
                res[names[i]]['errors'].append('no hydrogens in the input')
        ok = [i for i in ok if not res[names[i]]['errors']]
        if not ok:
            return res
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
                    errs.append(f'{what} has an odd number of electrons ({sum(z) - q}): the charges '
                                f'do not add up (pocket {d["pocket"].charge:+d} from the MM residue '
                                f'charges, ligand {d["lig_charge"]:+d} from the SDF), and the models '
                                f'are closed-shell. Check the protonation of the input protein and '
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
            print(f'STEP 3 bound conformation: restrained minimization of the ligands in CPCM '
                  f'({s.engine}, {s.rotor_source} torsions held)', flush=True)
            self._restrained(mols, data, ok, ligands_sdf)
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
            print(f'STEP 6 local minima in CPCM (batched, starting from {s.local_start})', flush=True)
            starts = [(i, data[i]['lig_xyz'] if s.local_start == 'post_mm'
                       else data[i]['bound']['positions']) for i in ok]
            loc = self._optimize(self.cpcm_fn, mols, starts,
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
        from pergamonn_opt_tools.batched_optimizer import BatchOptimizer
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

    def _restrained(self, mols, data, ok, ligands_sdf=None):
        s = self.settings
        if s.rotor_source == 'openeye':
            # Perceive on the original SDF records; no conformer generation, hydrogen
            # addition, or second serialization that might alter atom/bond ordering.
            from openeye import oechem
            oe_quartets = rs.oe_torsions(ligands_sdf, get_ring=True)
            if len(oe_quartets) != len(mols):
                raise BindingSettingsError('OEChem and RDKit returned different SDF record counts; '
                                           'cannot match torsions to the ligand poses')
            stream = oechem.oemolistream(str(ligands_sdf))
            tors = {}
            requested = set(ok)
            try:
                for i, oe_mol in enumerate(stream.GetOEMols()):
                    if i not in requested:
                        continue
                    mol = mols[i]
                    oe_atoms = [(a.GetIdx(), a.GetAtomicNum()) for a in oe_mol.GetAtoms()]
                    rd_atoms = [(a.GetIdx(), a.GetAtomicNum()) for a in mol.GetAtoms()]
                    oe_bonds = {tuple(sorted((b.GetBgnIdx(), b.GetEndIdx()))) for b in oe_mol.GetBonds()}
                    rd_bonds = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()}
                    err = ('OEChem and RDKit atom indexing or connectivity differs'
                           if oe_atoms != rd_atoms or oe_bonds != rd_bonds else
                           rs.validate_indices(oe_quartets[i], mol.GetNumAtoms(), 'dihedral'))
                    if err:
                        data[i]['bound'] = {'error': f'OpenEye torsions: {err}'}
                    else:
                        tors[i] = oe_quartets[i]
            finally:
                stream.close()
            if any(i not in tors and 'bound' not in data[i] for i in ok):
                raise BindingSettingsError('OEChem did not supply the expected ligand records')
            ok = [i for i in ok if i in tors]
        else:
            tors = {i: rs.rdkit_torsions(mols[i]) for i in ok}
        for i in ok:                      # nothing to hold: the step is a free minimization
            if not tors[i]:
                print(f'  {_name_of(mols[i], i):<20s} no torsions to hold: the bound '
                      f'conformation is an unrestrained minimization in CPCM', flush=True)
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
        """engine: ase -- the bound conformation with ASE: LBFGS or BFGS with exact FixInternals
        constraints on the rotatable heavy-atom torsions.

        `epsilon` is FixInternals' own threshold for its position projection. The torsions of
        one rotatable bond come as several dihedrals (every heavy-atom combination around the
        bond), which makes the constraint set nearly linearly dependent: the projection then
        fails at a tight epsilon with `FixInternals.adjust_positions did not converge`, and how
        tight is too tight depends on the geometry, not only on the number of torsions (one
        ligand fails with 4 constraints, another holds 6). So the run is repeated with epsilon
        x10 each time, up to EPSILON_TRIES attempts, as pergamonn_opt_tools does for
        --calc opt: the restraints are still held far inside restrain_tol_deg (deviations of
        1e-7 to 1e-2 degrees in the test ligands). The epsilon that worked is reported, and the
        deviation is checked against restrain_tol_deg by the caller."""
        from ase import Atoms
        from ase.constraints import FixInternals
        from ase.optimize import BFGS, LBFGS
        s = self.settings
        optimizer = BFGS if s.ase_restrained_optimizer == 'bfgs' else LBFGS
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
                conv = optimizer(atoms, logfile=None).run(fmax=s.fmax_conformer,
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
        from pergamonn_mm.complex_min import AMINO
        from pergamonn_opt_tools.batched_optimizer import BatchOptimizer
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
            from ase.optimize import BFGS
            for i, z, x, q, frozen, npk in jobs:
                atoms = Atoms(numbers=z, positions=x)
                atoms.calc = EnGradASE(self.nb_fn, q)
                atoms.set_constraint(FixAtoms(indices=np.where(frozen)[0]))
                try:
                    conv = BFGS(atoms, logfile=None).run(fmax=s.fmax_pocket, steps=s.max_iter * s.opt_steps)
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
        if not s.only_inter:
            e_cpcm = d['E_L_cpcm']
            loc = d['local']
            e_loc = loc['energy']
            out['E_L_cpcm_hartrees'] = e_cpcm
            out['E_L_local_min_cpcm_hartrees'] = e_loc
        out['E_interaction_gas_hartrees'] = e_int
        out['E_interaction_gas_kcal'] = _kcal(e_int)
        if not s.only_inter:
            e_des = e_l - e_cpcm
            e_conf = e_cpcm - e_loc if e_loc is not None else None
            out['E_desolvation_hartrees'] = e_des
            out['E_desolvation_kcal'] = _kcal(e_des)
            out['E_conformation_hartrees'] = e_conf
            out['E_conformation_kcal'] = _kcal(e_conf)
            proxy = e_int + e_des + e_conf if e_conf is not None else None
            out['E_binding_proxy_hartrees'] = proxy
            out['E_binding_proxy_kcal'] = _kcal(proxy)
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
        out['gas_d3_range'] = s.gas_d3_range
        out['bound'] = {'method': 'pocket optimization' if s.opt_in_pocket else 'restrained minimization',
                        'engine': s.engine, 'converged': b.get('converged'), 'fmax_eV_per_A': b.get('fmax'),
                        'heavy_atom_rmsd_to_mm_A': _rmsd(b['positions'][heavy], d['lig_xyz'][heavy])}
        if s.opt_in_pocket:
            move = np.linalg.norm(np.asarray(d['pocket_xyz']) - p.xyz, axis=1)
            fm = d['free_mask']
            out['bound'].update(
                n_free_pocket_atoms=d.get('n_free'),
                max_move_free_pocket_atoms_A=float(move[fm].max()) if fm.any() else 0.0,
                max_move_frozen_pocket_atoms_A=float(move[~fm].max()) if (~fm).any() else 0.0)
        else:
            out['bound'].update(rotor_source=s.rotor_source, n_torsions_held=b.get('n_torsions'),
                                torsion_max_dev_deg=b.get('max_dev'))
            if s.engine == 'ase':
                # the epsilon FixInternals needed (s.epsilon, or larger after a retry)
                out['bound']['ase_epsilon'] = b.get('epsilon')
                out['bound']['ase_optimizer'] = s.ase_restrained_optimizer
            dev = b.get('max_dev')
            if dev is not None and dev > s.restrain_tol_deg:
                d.setdefault('notes', []).append(
                    f'the restrained torsions are held to {dev:.2e} deg, more than '
                    f'restrain_tol_deg {s.restrain_tol_deg}'
                    + (f' (ASE needed epsilon {b["epsilon"]:.0e}; engine: batched holds them '
                       f'exactly)' if s.engine == 'ase' and b.get('epsilon') else ''))
        if not s.only_inter:
            loc = d['local']
            out['local_min'] = {'start': s.local_start, 'converged': loc['converged'],
                                'fmax_eV_per_A': loc['fmax'],
                                'heavy_atom_rmsd_to_bound_A': (_rmsd(loc['positions'][heavy], b['positions'][heavy])
                                                               if loc['positions'] is not None else None)}
        mm = d['mm']
        # the cofactors that ended up inside the pocket: they are part of P
        cof = [c for c in d['cofactors'] if c['n_atoms']]
        q_cof = sum(c['charge'] for c in cof)
        n_cof = sum(c['n_atoms'] for c in cof)
        out['mm'] = {
            'charge_method': mm['charge_method'],
            'platform': mm['platform'],
            'cofactor': NO_COFACTOR,                        # the cofactor SDF, filled in once written
            'cofactor_charge': q_cof if cof else NO_COFACTOR,
            'protein_charge': int(p.charge) - q_cof,        # pocket charge without the cofactors
            'N_protein_atoms': len(p.structure) - n_cof,
            'N_cofactor_atoms': n_cof if cof else NO_COFACTOR,
        }
        out['pocket'] = {k: v for k, v in p.summary().items() if k not in ('n_caps', 'charge')}
        out['pocket']['rcut_A'] = sel.rcut
        out['notes'] = d.get('notes', [])
        return out

    def _write_structures(self, stem, mols, names, data, ok, cm):
        """All structures of a pair, once, at the end."""
        from rdkit import Chem
        from rdkit.Geometry import Point3D
        from pergamonn_protein_tools import pocket as pk
        s = self.settings
        tag = 'opt' if s.opt_in_pocket else 'min'
        cof = {c['resname']: c for c in cm.cofactors}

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
                                                         f'{"optimized" if s.opt_in_pocket else "MM-minimized"}'])}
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
    """Name used in the outputs and the results: the PDB stem without a trailing '_protein'
    (tyk2_protein.pdb -> tyk2, 1abc.pdb -> 1abc)."""
    stem = Path(pdb_path).stem
    for suffix in ('_protein', '-protein'):
        if stem.lower().endswith(suffix) and len(stem) > len(suffix):
            return stem[:-len(suffix)]
    return stem


def _unique(titles):
    from collections import Counter
    c = Counter(titles)
    return [t if c[t] == 1 else f'{t}_{i}' for i, t in enumerate(titles)]

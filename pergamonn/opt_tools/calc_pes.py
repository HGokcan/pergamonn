"""``--calc pes``: relaxed potential energy surface scans with AIMNet2 / ANI.

A scan fixes one or two internal coordinates of the same kind (dihedrals,
angles or bonds) on a grid of values and optimizes everything else:

    restrain_dih:   [[6, 7, 8, 2]]                   1D torsion scan
    restrain_dih:   [[6, 7, 8, 2], [6, 7, 9, 4]]     2D torsion scan
    restrain_angle: [[6, 7, 8]]   /  restrain_bond: [[7, 8]]
    scan_min_val / scan_max_val / scan_step          one number for all coordinates,
                                                     or one per coordinate: [-180, 0]
Grid: values min, min + step, ... <= max (floats allowed). For a dihedral that
covers the full circle (max - min >= 360) the last value, equal to the first
one modulo 360, is dropped and the grid is periodic. A 2D grid is the product
of both value lists, in row-major order (first coordinate outer).

Each grid point is a restrained optimization with the batched optimizer
(batched_optimizer.py); the targets are the grid values, and all points of all
molecules run in one batch. pes_constraint:
  exact    (default) the scan coordinates are held exactly from the first step
           (SHAKE-like projection + FIRE on the projected forces). The starts
           already sit at the grid values, so no penalty rounds are needed; this
           is much faster for strained points (small angles, short bonds).
  penalty  restraint penalties with augmented-Lagrangian rounds, finished with the
           exact projection if they stall (as --calc opt).

Starting structures (pes_start):
  independent  every point starts from the input structure with the scan
               coordinates set to the grid values (RDKit).
  relaxed      the point nearest the input values starts from the input; the
               others follow in waves, each from the optimized structure of an
               already finished neighbour (a classic relaxed scan).
  lowest       (default) independent, then up to pes_max_sweeps sweeps. A sweep
               walks outward from the lowest point (like relaxed) and restarts every
               point from its lowest already-visited neighbour; a converged energy
               lower by more than pes_improve_tol_kcal is kept. A lower conformer
               found at one point spreads over the whole grid; this removes the jumps
               of points that ended in another conformer.
pes_preopt (default mmff): before the NNP, the input structure is MMFF94-optimized,
               and every structure started from it is set to its grid values and
               relaxed with MMFF with the scan coordinates fixed; the NNP restrained
               optimization then starts from that MMFF structure. Restarts from
               neighbours (relaxed, lowest sweeps) start from NNP structures and skip
               MMFF. pes_preopt: None starts the NNP directly from the input. Molecules
               without MMFF parameters skip it with a warning.
pes_jitter (default 0.05 A): every start built from the input is displaced at
               random (normal distribution, fixed seed per molecule and grid point)
               before the scan coordinates are set and MMFF / the NNP relax it. A
               symmetric input (e.g. CF3 groups exactly staggered) is a saddle point
               with zero force along the symmetry-breaking motion; without the
               displacement the optimizer can stop there. 0 switches it off.
If RDKit cannot set a coordinate (e.g. a ring bond), the start keeps its value
and the restraint pulls it to the target.

Nothing is dropped: every grid point appears in the results pickle and the SDF, with
Converged False and an error when it failed.

Outputs (all in the output folder, out_path/out_dir):
  pickle  {file stem: {molecule: {"scan": ..., "results": {model label: arrays in
        point order}, "qbc": ...}}}
  SDF   <stem>_<molecule>_pes<suffix>.sdf, one entry per grid point
  PNG   <stem>_<molecule>_pes*.png (pes_plot, needs matplotlib)
"""
import contextlib
import io
import itertools
import os
import pickle
import re
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from pergamonn.opt_tools import restraints as rs
from pergamonn.mlip import registry as mlip_registry
from pergamonn.mlip.engrad import element_errors
from pergamonn.opt_tools.batched_instantaneous import (
    load_engrad_fn, padding_coords, padding_species)
from pergamonn.opt_tools.calc_instantaneous import _as_bool
from pergamonn.opt_tools.calc_instantaneous import solvent_text
from pergamonn.opt_tools.calc_optimization import (
    YAML_KEYS as OPT_YAML_KEYS, OptSettings, OptSettingsError, _clean, model_plan,
    molecule_keys, read_rdkit_molecules)
from pergamonn.utilities import benchmark
from pergamonn.utilities import paths as pth
from pergamonn.utilities import long_range as lr
from pergamonn.utilities import mol_input as mi
from pergamonn.utilities.environment import print_environment
from pergamonn.utilities.printing import pergamonn_header, print_section_header, stop
from pergamonn.utilities.units import HARTREE2KCAL

BANNER = """
┌─┐┌─┐┌─┐  ┌─┐┌─┐┌─┐┌┐┌
├─┘├┤ └─┐  └─┐│  ├─┤│││
┴  └─┘└─┘  └─┘└─┘┴ ┴┘└┘
    """

PES_KEYS = {
    'pes': 'pes', 'scan_step': 'scan_step', 'scan_min_val': 'scan_min_val',
    'scan_max_val': 'scan_max_val', 'pes_start': 'pes_start', 'pes_preopt': 'pes_preopt',
    'pes_max_sweeps': 'pes_max_sweeps', 'pes_improve_tol_kcal': 'pes_improve_tol_kcal',
    'pes_plot': 'pes_plot', 'pes_constraint': 'pes_constraint', 'pes_jitter': 'pes_jitter',
}
# opt keys that make no sense for a scan
NOT_FOR_PES = {'rotor_source', 'epsilon', 'keep_aselogs'}
START_MODES = ('independent', 'relaxed', 'lowest')
UNIT = {'dihedral': 'deg', 'angle': 'deg', 'bond': 'A'}
EPS = 1.0e-6


def _num_list(value, key, n):
    """scalar or list of n numbers -> list of n floats."""
    if value is None:
        raise OptSettingsError(f'{key} is required for --calc pes')
    vals = value if isinstance(value, (list, tuple)) else [value]
    try:
        vals = [float(v) for v in vals]
    except (TypeError, ValueError) as err:
        raise OptSettingsError(f'{key} must be a number or a list of numbers, got {value!r}') from err
    if len(vals) == 1:
        vals = vals * n
    if len(vals) != n:
        raise OptSettingsError(f'{key} has {len(vals)} values but {n} scan coordinate(s) are given')
    return vals


@dataclass
class PesSettings(OptSettings):
    CALC = 'pes'          # a scan starts from a geometry somebody meant: no SMILES input

    pickle_out: str = 'pergamonn_pes_results.pkl'
    restrain: bool = True
    pes: object = True
    scan_step: object = None
    scan_min_val: object = None
    scan_max_val: object = None
    pes_start: str = 'lowest'
    pes_preopt: object = 'mmff'
    pes_max_sweeps: int = 3
    pes_improve_tol_kcal: float = 0.01
    pes_plot: object = True
    pes_constraint: str = 'exact'
    pes_jitter: float = 0.05              # A; random displacement of starts built from the input

    # filled by resolve()
    grid_values: list = None          # per coordinate, list of values
    periodic: list = None             # per coordinate, bool

    @classmethod
    def from_yaml(cls, path, logfile=None):
        import yaml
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
            if key in PES_KEYS:
                setattr(s, PES_KEYS[key], value)
            elif key in NOT_FOR_PES:
                s.warnings.append(f'{key!r} is not used by --calc pes and is ignored')
            elif key in OPT_YAML_KEYS:
                setattr(s, OPT_YAML_KEYS[key], value)
            else:
                s.warnings.append(f'unknown setting {key!r} is ignored')
        if logfile is not None:
            s.logfile = logfile
        s.resolve()
        return s

    def resolve(self):
        try:
            self.restrain = _as_bool(self.restrain, 'restrain')
            self.pes = _as_bool(self.pes, 'pes')
            self.pes_plot = _as_bool(self.pes_plot, 'pes_plot')
        except ValueError as err:
            raise OptSettingsError(str(err)) from err
        if not self.pes:
            self.warnings.append('pes: False is ignored by --calc pes')
        if not self.restrain:
            self.warnings.append('restrain: False is ignored; a scan always restrains the scan coordinates')
        self.restrain = True
        super().resolve()      # the scan structures and plots go into the output folder
        if self.restraint_indices is None:
            raise OptSettingsError('give the scan coordinate(s) with restrain_dih, restrain_angle '
                                   'or restrain_bond (1 or 2 index lists)')
        if not 1 <= len(self.restraint_indices) <= 2:
            raise OptSettingsError(f'a scan has 1 or 2 coordinates, got '
                                   f'{len(self.restraint_indices)}: {self.restraint_indices}')
        if self.engine != 'batched':
            raise OptSettingsError('--calc pes uses the batched engine only (engine: batched; the '
                                   'old key restrain_engine is read as engine)')
        self.pes_start = str(self.pes_start).strip().lower()
        if self.pes_start not in START_MODES:
            raise OptSettingsError(f'pes_start must be one of {START_MODES}, got {self.pes_start!r}')
        pre = self.pes_preopt
        pre = None if pre in (None, False) or str(pre).strip().lower() in ('none', 'false', '') \
            else str(pre).strip().lower()
        if pre not in (None, 'mmff'):
            raise OptSettingsError(f"pes_preopt must be 'mmff' (default) or None, got {self.pes_preopt!r}")
        self.pes_preopt = pre
        try:
            self.pes_jitter = 0.0 if self.pes_jitter in (None, False) else float(self.pes_jitter)
        except (TypeError, ValueError) as err:
            raise OptSettingsError(f'pes_jitter must be a number (A), got {self.pes_jitter!r}') from err
        if self.pes_jitter < 0:
            raise OptSettingsError(f'pes_jitter must be >= 0 A, got {self.pes_jitter}')
        if self.pes_jitter > 0.3:
            self.warnings.append(f'pes_jitter: {self.pes_jitter} A is large; 0.01-0.1 A is enough '
                                 f'to break the symmetry')
        self.pes_constraint = str(self.pes_constraint).strip().lower()
        if self.pes_constraint not in ('exact', 'penalty'):
            raise OptSettingsError(f"pes_constraint must be 'exact' or 'penalty', got {self.pes_constraint!r}")
        try:
            self.pes_max_sweeps = int(float(self.pes_max_sweeps))
            self.pes_improve_tol_kcal = float(self.pes_improve_tol_kcal)
        except (TypeError, ValueError) as err:
            raise OptSettingsError(f'invalid number in pes settings: {err}') from err
        if self.pes_max_sweeps < 0:
            raise OptSettingsError('pes_max_sweeps must be >= 0')
        self._resolve_grid()

    def _resolve_grid(self):
        kind, n = self.restraint_kind, len(self.restraint_indices)
        lo = _num_list(self.scan_min_val, 'scan_min_val', n)
        hi = _num_list(self.scan_max_val, 'scan_max_val', n)
        st = _num_list(self.scan_step, 'scan_step', n)
        self.grid_values, self.periodic = [], []
        for c, (a, b, h) in enumerate(zip(lo, hi, st)):
            if h <= 0:
                raise OptSettingsError(f'scan_step must be > 0, got {h}')
            if b < a:
                raise OptSettingsError(f'scan_max_val ({b}) is smaller than scan_min_val ({a})')
            m = int(np.floor((b - a) / h + EPS))
            vals = [round(a + i * h, 10) for i in range(m + 1)]
            periodic = False
            if kind == 'dihedral' and b - a >= 360.0 - EPS:
                # keep one full circle; values beyond it repeat earlier ones
                vals = [v for v in vals if v < a + 360.0 - EPS]
                periodic = abs(len(vals) * h - 360.0) < 1e-6
                if not periodic:
                    self.warnings.append(f'coordinate {c + 1}: scan_step {h} does not divide 360; '
                                         f'the grid is not treated as periodic')
            if kind == 'angle' and (min(vals) <= 0.0 or max(vals) > 180.0):
                raise OptSettingsError(f'angle values must be in (0, 180] degrees, got {a}..{b}')
            if kind == 'bond' and min(vals) <= 0.0:
                raise OptSettingsError(f'bond lengths must be > 0, got {a}..{b}')
            self.grid_values.append(vals)
            self.periodic.append(periodic)
        npts = int(np.prod([len(v) for v in self.grid_values]))
        if npts > 20000:
            raise OptSettingsError(f'{npts} grid points; reduce the range or increase scan_step')


# ----------------------------------------------------------------------
class Grid:
    """Grid points, neighbours and distances of a 1D or 2D scan."""

    def __init__(self, values, periodic, angular_wrap=None):
        self.values = values
        # wrap differences by 360 (dihedrals), also for grids that are not a full circle
        self.wrap = angular_wrap if angular_wrap is not None else list(periodic)
        self.periodic = periodic
        self.shape = tuple(len(v) for v in values)
        self.index = list(itertools.product(*[range(n) for n in self.shape]))
        self.points = [[values[c][i] for c, i in enumerate(ix)] for ix in self.index]
        self.flat = {ix: p for p, ix in enumerate(self.index)}

    def __len__(self):
        return len(self.points)

    def neighbours(self, p):
        out = []
        ix = self.index[p]
        for c, n in enumerate(self.shape):
            for d in (-1, 1):
                j = ix[c] + d
                if self.periodic[c]:
                    j %= n
                elif not 0 <= j < n:
                    continue
                q = self.flat[ix[:c] + (j,) + ix[c + 1:]]
                if q != p and q not in out:
                    out.append(q)
        return out

    def nearest(self, vals):
        """Grid point nearest to the coordinate values vals (in grid steps)."""
        best, bd = 0, np.inf
        for p, pt in enumerate(self.points):
            d = 0.0
            for c, (v, g) in enumerate(zip(vals, pt)):
                x = v - g
                if self.wrap[c]:
                    x = (x + 180.0) % 360.0 - 180.0
                h = (self.values[c][1] - self.values[c][0]) if len(self.values[c]) > 1 else 1.0
                d += abs(x) / h
            if d < bd:
                best, bd = p, d
        return best

    def bfs_waves(self, root):
        dist = {root: 0}
        dq = deque([root])
        while dq:
            p = dq.popleft()
            for q in self.neighbours(p):
                if q not in dist:
                    dist[q] = dist[p] + 1
                    dq.append(q)
        waves = {}
        for p, d in dist.items():
            waves.setdefault(d, []).append(p)
        return [sorted(waves[d]) for d in sorted(waves)]


def _safe(name):
    return re.sub(r'[^A-Za-z0-9._-]+', '_', str(name)).strip('_') or 'mol'


def _fmt(v):
    return f'{v:g}'


# ----------------------------------------------------------------------
# starting structures (RDKit / MMFF)
# ----------------------------------------------------------------------
def set_scan_coordinates(mol, positions, kind, idx_lists, values):
    """Positions with the scan coordinates set to values (RDKit).

    Returns (positions (n,3), n_not_set). A coordinate RDKit cannot set (ring
    bond, atoms not bonded as required) keeps its value."""
    from rdkit import Chem
    from rdkit.Chem import rdMolTransforms as T
    from rdkit.Geometry import Point3D
    m = Chem.Mol(mol)
    conf = m.GetConformer()
    for a, p in enumerate(positions):
        conf.SetAtomPosition(a, Point3D(*map(float, p)))
    failed = 0
    for t, v in zip(idx_lists, values):
        try:
            if kind == 'dihedral':
                T.SetDihedralDeg(conf, *t, float(v))
            elif kind == 'angle':
                T.SetAngleDeg(conf, *t, float(v))
            else:
                T.SetBondLength(conf, *t, float(v))
        except (ValueError, RuntimeError):
            failed += 1
    return np.array(conf.GetPositions()), failed


def mmff_optimize(mol, positions, kind=None, idx_lists=None, values=None, max_its=2000):
    """MMFF minimization, with the scan coordinates fixed when given.

    Returns positions, or None if MMFF has no parameters for the molecule."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D
    m = Chem.Mol(mol)
    conf = m.GetConformer()
    for a, p in enumerate(positions):
        conf.SetAtomPosition(a, Point3D(*map(float, p)))
    # MMFF needs atom types, so it needs bond orders and a sanitized molecule. An
    # open-shell XYZ molecule has connectivity only, and RDKit raises there instead of
    # returning None, so both outcomes mean the same thing: no MMFF for this molecule.
    try:
        mp = AllChem.MMFFGetMoleculeProperties(m)
        if mp is None:
            return None
        ff = AllChem.MMFFGetMoleculeForceField(m, mp, ignoreInterfragInteractions=False)
    except (RuntimeError, ValueError):
        return None
    if ff is None:
        return None
    if kind is not None:
        for t, v in zip(idx_lists, values):
            v = float(v)
            if kind == 'dihedral':
                ff.MMFFAddTorsionConstraint(*t, False, v, v, 1.0e5)
            elif kind == 'angle':
                ff.MMFFAddAngleConstraint(*t, False, v, v, 1.0e5)
            else:
                ff.MMFFAddDistanceConstraint(*t, False, v, v, 1.0e5)
    ff.Initialize()
    ff.Minimize(maxIts=max_its)
    return np.array(m.GetConformer().GetPositions())


def structure_valid(mol, positions):
    """Bond/clash check (get_valid_mols); None if not possible."""
    if positions is None:
        return None
    try:
        from rdkit import Chem
        from rdkit.Geometry import Point3D
        from pergamonn.utilities.get_unique_conformers import get_valid_mols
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


# ----------------------------------------------------------------------
class calc_pes:

    def __init__(self, config=None, config_dict=None, logfile=None, config_file=None):
        # config_file: where the config YAML lives, for the path defaults, when the
        # settings are handed over as a dict instead of a file (config_dict)
        self.config_file = config_file or config
        self.config = config
        self.config_dict = config_dict
        self.logfile = logfile
        self.settings = None
        self.plan = None
        self.grid = None

    def _load_settings(self):
        if self.config is not None:
            return PesSettings.from_yaml(self.config, logfile=self.logfile)
        if self.config_dict is not None:
            return PesSettings.from_dict(self.config_dict, logfile=self.logfile,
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
        self.grid = Grid(s.grid_values, s.periodic,
                         [s.restraint_kind == 'dihedral'] * len(s.grid_values))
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
            benchmark.start('pes')   # times the parts listed in benchmark.PARTS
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
            # is on the screen before the first grid point (pergamonn.utilities.mol_input)
            # anything wrong with the inputs stops the run with '@ ERROR' here, where the
            # log already exists, rather than as a traceback
            try:
                molecules, dropped, info, warns = mi.read_inputs(
                    s.inpfiles, s.input_fmt, cfg_charge=s.charge, cfg_mult=s.mult,
                    charges_path=s.charges_file, perceive=True, err=OptSettingsError)
                mi.print_inputs(info, list(s.input_warnings) + warns, molecules, dropped)
                if not molecules:
                    raise OptSettingsError(
                        'no molecule of the input files can be scanned; see the warnings above')
            except (OptSettingsError, mi.MolInputError) as err:
                stop(err)
            by_file = {}
            for rec in molecules:
                by_file.setdefault(rec.path, []).append(rec)

            results, n_bad = {}, 0
            for path in s.inpfiles:
                recs = by_file.get(path)
                if not recs:
                    continue
                print(f'\nprocessing {path}', flush=True)
                file_res = self.process_file(path, recs)
                results[Path(path).stem] = file_res
                for block in file_res.values():
                    for r in block['results'].values():
                        n_bad += sum(1 for c in r['Converged'] if not c)

            if s.pes_plot:
                self._plot(results)                    # before the write, so it is timed too
            results[mi.RUN_KEY] = mi.run_metadata(s.inpfiles, s.input_fmt, molecules, dropped)

            timings = benchmark.finish()
            results[benchmark.RESULTS_KEY] = timings
            self.write_pickle(results)
            print(f'\nresults written to {s.picklefile}', flush=True)
            if n_bad:
                print(f'@ WARNING: {n_bad} grid point(s) did not converge or failed '
                      f'(Converged / errors in the results)', flush=True)
            tail.print(timings)
        return results

    def _print_config(self):
        s = self.settings
        g = self.grid
        coords = [f'{s.restraint_kind} {t}: {_fmt(v[0])} .. {_fmt(v[-1])} '
                  f'({len(v)} values{", periodic" if p else ""})'
                  for t, v, p in zip(s.restraint_indices, s.grid_values, s.periodic)]
        unit = 'eV/A^2' if s.restraint_kind == 'bond' else 'eV/rad^2'
        return {
            'input directory': s.input_path,
            'input files': [os.path.basename(f) for f in s.inpfiles],
            'model': s.model,
            'potential': 'CPCM (implicit solvent)' if s.esol else 'gas phase',
            'solvent': solvent_text(s.sol_model_name) if s.esol else 'none (gas phase)',
            'models': [f'{label}: {mlip_registry.describe(f)}' for _, label, f, _ in self.plan],
            'D3 / Coulomb': lr.long_range_text(s, s.gas_long_range),
            'model folders': ' then '.join(mlip_registry.model_dirs()),
            'do qbc': s.do_qbc,
            'scan': f'{len(s.restraint_indices)}D, {len(g)} grid points',
            'coordinates': coords,
            'starting structures': s.pes_start + (f' (up to {s.pes_max_sweeps} sweeps, '
                                                  f'{s.pes_improve_tol_kcal} kcal/mol)'
                                                  if s.pes_start == 'lowest' else ''),
            'start jitter': (f'{s.pes_jitter} A (random displacement of starts built from the '
                             f'input, fixed seed)' if s.pes_jitter > 0 else 'off'),
            'MMFF pre-optimization': ('yes: MMFF94 on the input, then constrained MMFF at each grid '
                                      'value, before the NNP' if s.pes_preopt else 'no'),
            'scan coordinates held': ('exactly (constraint projection from the first step)'
                                      if s.pes_constraint == 'exact' else
                                      f'by penalties, k = {s.restraint_k} {unit}, '
                                      f'{s.restrain_max_rounds} rounds max'),
            'restraint tolerance': f'{s.restraint_tol} {UNIT[s.restraint_kind]}',
            'fmax / frms': f'{s.fmax} / {s.frms} eV/A',
            'max steps': f'{s.max_iter * s.opt_steps} (max_iter x opt_steps)',
            'device': str(s.torch_device),
            'batchsize (atoms)': s.batchsize_atoms,
            'output directory': s.savedir,
            'output pickle': os.path.basename(s.picklefile),
            'plots': 'yes' if s.pes_plot else 'no',
            'log file': os.path.basename(s.logfile) if s.logfile else '-',
        }

    # ------------------------------------------------------------------
    def process_file(self, path, molecules):
        """Scan the molecules of one input file.

        molecules: the pergamonn.utilities.mol_input.Molecule records of this file, read and
        checked in run(); their charge is the one that was given for an XYZ molecule, not a
        sum of perceived formal charges.
        """
        s, g = self.settings, self.grid
        mols = [r.mol for r in molecules]
        keys = [r.key for r in molecules]
        errors = [None] * len(mols)
        for i, m in enumerate(mols):
            if m is not None:
                errors[i] = rs.validate_indices(s.restraint_indices, m.GetNumAtoms(), s.restraint_kind)
                if errors[i]:
                    print(f'@ WARNING: {keys[i]}: {errors[i]}; all grid points are reported as failed',
                          flush=True)

        engine = 'ANI' if s.model == 'ani' else 'AIMNET'
        self._mults = [r.mult for r in molecules]
        self._charges = charges = [r.charge for r in molecules]
        pre_ok = [i for i in range(len(mols)) if errors[i] is None]
        for _, label, model_file, _ in self.plan:   # elements and multiplicity every model supports
            fn = load_engrad_fn(model_file, s.torch_device, engine, s.gas_long_range)
            for i, e in enumerate(element_errors(
                    fn, [[a.GetAtomicNum() for a in m.GetAtoms()] if m is not None else []
                         for m in mols], model_file, charges, self._mults)):
                if e and errors[i] is None:
                    errors[i] = e
                    print(f'@ WARNING: {keys[i]}: {e}; all grid points are reported as failed',
                          flush=True)

        ok = [i for i in range(len(mols)) if errors[i] is None]
        if pre_ok and not [i for i in pre_ok if errors[i] is None]:
            _msg = (f'@ ERROR: no molecule of {os.path.basename(path)} can be computed with model '
                    f'{", ".join(m[2] for m in self.plan)} (unsupported elements, charge or multiplicity; see the warnings above)')
            print(_msg, flush=True)
            if sys.stdout is not sys.__stdout__:
                print(_msg, file=sys.__stdout__, flush=True)
            sys.exit(1)
        inputs = self._input_structures(mols, keys, ok)
        roots = {i: g.nearest([rs.np_coordinate(s.restraint_kind, inputs[i], t)
                               for t in s.restraint_indices]) for i in ok}

        per_model = []
        for role, label, model_file, suffix in self.plan:
            print(f'\n=== {label} ({model_file}): {len(ok)} molecule(s) x {len(g)} point(s), '
                  f'start: {s.pes_start} ===', flush=True)
            engine = 'ANI' if s.model == 'ani' else 'AIMNET'
            engrad_fn = load_engrad_fn(model_file, s.torch_device, engine, s.gas_long_range)
            res = {i: [None] * len(g) for i in ok}
            if ok:
                if s.pes_start == 'relaxed':
                    self._scan_relaxed(engrad_fn, engine, mols, inputs, roots, ok, res)
                else:
                    self._scan_independent(engrad_fn, engine, mols, inputs, ok, res)
                    if s.pes_start == 'lowest':
                        self._sweeps(engrad_fn, engine, mols, ok, res)
            for i in ok:
                for r in res[i]:
                    if r is not None and r.get('positions') is not None and s.check_structures:
                        r['valid'] = structure_valid(mols[i], r['positions'])
            self._write_structures(path, mols, keys, errors, res, suffix)
            per_model.append((role, label, suffix, res))
            del engrad_fn

        return self._assemble(path, keys, errors, roots, per_model)

    def _input_structures(self, mols, keys, ok):
        s = self.settings
        out = {}
        self._mmff_ok, self._input_starts = {}, {}
        for i in ok:
            pos = np.array(mols[i].GetConformer().GetPositions())
            self._mmff_ok[i] = s.pes_preopt == 'mmff'
            if s.pes_preopt == 'mmff':
                p = mmff_optimize(mols[i], self._jitter(pos, i, -1, len(pos)))
                if p is None:
                    self._mmff_ok[i] = False
                    print(f'@ WARNING: {keys[i]}: no MMFF parameters; pes_preopt: mmff is skipped '
                          f'for this molecule', flush=True)
                else:
                    pos = p
            out[i] = pos
        return out

    def _jitter(self, pos, i, p, natoms):
        """pos displaced by pes_jitter (A, normal distribution per Cartesian component).
        The seed depends only on the molecule and the grid point (p = -1 for the input
        structure itself), so a run is reproducible and every model gets the same start."""
        if self.settings.pes_jitter <= 0:
            return pos
        rng = np.random.default_rng([12345, i, p + 1])
        return pos + self.settings.pes_jitter * rng.standard_normal((natoms, 3))

    def _start(self, mol, positions, p, from_input, i):
        """Starting positions for grid point p from positions."""
        s = self.settings
        if from_input and (i, p) in self._input_starts:      # same start for every model
            return self._input_starts[(i, p)]
        vals = self.grid.points[p]
        if from_input:                 # break any symmetry of the input (a saddle with zero force)
            positions = self._jitter(positions, i, p, mol.GetNumAtoms())
        pos, nfail = set_scan_coordinates(mol, positions, s.restraint_kind, s.restraint_indices, vals)
        if from_input and s.pes_preopt == 'mmff' and self._mmff_ok.get(i):
            q = mmff_optimize(mol, pos, s.restraint_kind, s.restraint_indices, vals)
            if q is None:
                self._mmff_ok[i] = False
            else:
                pos = q
        if from_input:
            self._input_starts[(i, p)] = (pos, nfail)
        return pos, nfail

    # ------------------------------------------------------------------
    def _optimize(self, engrad_fn, engine, mols, jobs, quiet=False):
        """Restrained optimization of jobs [(mol i, point p, start positions)] in one batch.

        quiet: only a one-line summary instead of the optimizer's progress log."""
        s, g = self.settings, self.grid
        if not jobs:
            return []
        from rdkit import Chem
        from pergamonn.opt_tools.batched_optimizer import BatchOptimizer
        coord = padding_coords([[tuple(x) for x in pos] for _, _, pos in jobs], 0.0)
        numbers = padding_species([[a.GetAtomicNum() for a in mols[i].GetAtoms()] for i, _, _ in jobs],
                                  -1 if engine == 'ANI' else 0)
        charge = [self._charges[i] for i, _, _ in jobs]
        natoms = [mols[i].GetNumAtoms() for i, _, _ in jobs]
        dev = next(engrad_fn.parameters()).device
        pos_t = torch.as_tensor(np.asarray(coord), dtype=torch.float64, device=dev)
        restr = rs.RestraintSet(s.restraint_kind, [s.restraint_indices] * len(jobs), pos_t,
                                s.restraint_k, targets=[g.points[p] for _, p, _ in jobs])
        opt = BatchOptimizer(engrad_fn, coord, numbers, charge, natoms,
                             mult=[self._mults[i] for i, _, _ in jobs],
                             fmax=s.fmax, frms=s.frms, max_steps=s.max_iter * s.opt_steps,
                             report_every=s.opt_steps, batchsize_atoms=s.batchsize_atoms,
                             restraints=restr, restraint_tol=s.restraint_tol,
                             max_rounds=s.restrain_max_rounds,
                             out=io.StringIO() if quiet else sys.stdout,
                             exact=s.pes_constraint == 'exact')
        out = opt.run()
        if quiet:
            print(f'  {len(jobs)} optimization(s): {int(np.sum(out["converged"]))} converged, '
                  f'{sum(e is not None for e in out["errors"])} failed', flush=True)
        res = []
        for j in range(len(jobs)):
            e = float(out['energy_hartree'][j])
            res.append({
                'positions': out['positions'][j, :natoms[j]] if np.isfinite(e) else None,
                'energy': e,
                'fmax': float(out['fmax_eV_per_A'][j]),
                'converged': bool(out['converged'][j]),
                'max_dev': float(out['max_dev'][j]),
                'error': out['errors'][j],
            })
        return res

    def _scan_independent(self, engrad_fn, engine, mols, inputs, ok, res):
        jobs, nfail = [], 0
        for i in ok:
            for p in range(len(self.grid)):
                pos, nf = self._start(mols[i], inputs[i], p, True, i)
                nfail += nf
                jobs.append((i, p, pos))
        self._warn_not_set(nfail)
        print(f'\nindependent starts: {len(jobs)} optimization(s)', flush=True)
        for (i, p, _), r in zip(jobs, self._optimize(engrad_fn, engine, mols, jobs)):
            r['start_from'] = None
            res[i][p] = r

    def _scan_relaxed(self, engrad_fn, engine, mols, inputs, roots, ok, res):
        g = self.grid
        waves = {i: g.bfs_waves(roots[i]) for i in ok}
        nw = max(len(w) for w in waves.values())
        nfail = 0
        for k in range(nw):
            jobs, origin = [], []
            for i in ok:
                if k >= len(waves[i]):
                    continue
                for p in waves[i][k]:
                    src = None
                    if k > 0:
                        cands = [q for q in g.neighbours(p)
                                 if res[i][q] is not None and res[i][q]['positions'] is not None]
                        conv = [q for q in cands if res[i][q]['converged']]
                        pool = conv or cands
                        if pool:
                            src = min(pool, key=lambda q: res[i][q]['energy'])
                    base = inputs[i] if src is None else res[i][src]['positions']
                    pos, nf = self._start(mols[i], base, p, src is None, i)
                    nfail += nf
                    jobs.append((i, p, pos))
                    origin.append(src)
            print(f'\nrelaxed scan, wave {k + 1}/{nw}: {len(jobs)} optimization(s)', flush=True)
            for (i, p, _), src, r in zip(jobs, origin,
                                         self._optimize(engrad_fn, engine, mols, jobs, quiet=k > 0)):
                r['start_from'] = src
                res[i][p] = r
        self._warn_not_set(nfail)

    def _sweeps(self, engrad_fn, engine, mols, ok, res):
        """pes_start: lowest. Each sweep walks outward from the lowest converged point
        (waves, as a relaxed scan) and restarts every point from its lowest neighbour
        that is closer to that point; a converged result lower by more than
        pes_improve_tol_kcal replaces the current one. A lower conformer found at one
        point therefore spreads over the whole grid in one sweep."""
        s, g = self.settings, self.grid
        tol = s.pes_improve_tol_kcal / HARTREE2KCAL
        for sweep in range(1, s.pes_max_sweeps + 1):
            plan = {}
            for i in ok:
                conv = [p for p in range(len(g)) if res[i][p]['converged']]
                if conv:
                    seed = min(conv, key=lambda p: res[i][p]['energy'])
                    waves = g.bfs_waves(seed)
                    dist = {p: k for k, w in enumerate(waves) for p in w}
                    plan[i] = (waves, dist)
            if not plan:
                break
            nw = max(len(w) for w, _ in plan.values())
            n_better = n_jobs = 0
            print(f'\nsweep {sweep}/{s.pes_max_sweeps}: outward from the lowest point, '
                  f'{nw - 1} wave(s)', flush=True)
            for k in range(1, nw):
                jobs, origin = [], []
                for i, (waves, dist) in plan.items():
                    if k >= len(waves):
                        continue
                    for p in waves[k]:
                        cands = [q for q in g.neighbours(p) if dist[q] < k
                                 and res[i][q]['converged'] and res[i][q]['positions'] is not None]
                        if not cands:
                            continue
                        q = min(cands, key=lambda q: res[i][q]['energy'])
                        pos, _ = self._start(mols[i], res[i][q]['positions'], p, False, i)
                        jobs.append((i, p, pos))
                        origin.append(q)
                if not jobs:
                    continue
                n_jobs += len(jobs)
                new = self._optimize(engrad_fn, engine, mols, jobs, quiet=True)
                for (i, p, _), q, r in zip(jobs, origin, new):
                    cur = res[i][p]
                    if r['converged'] and ((not cur['converged']) or r['energy'] < cur['energy'] - tol):
                        r['start_from'] = q
                        res[i][p] = r
                        n_better += 1
            print(f'sweep {sweep}: {n_jobs} restart(s), {n_better} point(s) improved', flush=True)
            if not n_better:
                break

    def _warn_not_set(self, nfail):
        if nfail:
            print(f'@ WARNING: RDKit could not set {nfail} scan coordinate value(s) in the starting '
                  f'structures (ring bond or unbonded atoms); the restraints pull them to the '
                  f'targets instead', flush=True)

    # ------------------------------------------------------------------
    def _point_title(self, p):
        return ' '.join(_fmt(v) for v in self.grid.points[p])

    def _write_structures(self, path, mols, keys, errors, res, suffix):
        """One file of grid structures per molecule, in the format of the input.

        An XYZ input gives extended XYZ out: the bonds of an XYZ molecule are perceived, so
        writing an SDF would claim the file had stated them.
        """
        s, g = self.settings, self.grid
        from rdkit import Chem
        from rdkit.Geometry import Point3D
        e_min = {i: min([r['energy'] for r in res[i] if r and r['converged']] or [np.nan])
                 for i in res}
        if s.input_fmt == 'xyz':
            return self._write_structures_xyz(path, mols, keys, errors, res, suffix, e_min)
        for i, m in enumerate(mols):
            if m is None:
                continue
            out_sdf = os.path.join(s.min_dir, f'{Path(path).stem}_{_safe(keys[i])}_pes{suffix}.sdf')
            with Chem.SDWriter(out_sdf) as w:
                for p in range(len(g)):
                    r = res.get(i, [None] * len(g))[p] or {}
                    mol = Chem.Mol(m)
                    if r.get('positions') is not None:
                        conf = mol.GetConformer()
                        for a, x in enumerate(r['positions']):
                            conf.SetAtomPosition(a, Point3D(*map(float, x)))
                    mol.SetProp('_Name', f'{keys[i]} {self._point_title(p)}')
                    mol.SetProp('point', str(p))
                    for c, v in enumerate(g.points[p]):
                        mol.SetProp(f'scan_{c + 1}_{UNIT[s.restraint_kind]}', _fmt(v))
                    e = r.get('energy')
                    props = [('E_hartree', e),
                             ('dE_kcal', (e - e_min[i]) * HARTREE2KCAL
                              if e is not None and i in e_min and np.isfinite(e - e_min[i]) else None),
                             ('Converged', r.get('converged', False)),
                             ('error', r.get('error') or errors[i] or
                              (None if r else 'not optimized'))]
                    for k, v in props:
                        if v is not None:
                            mol.SetProp(k, f'{v:.10f}' if isinstance(v, float) else str(v))
                    w.write(mol)

    def _write_structures_xyz(self, path, mols, keys, errors, res, suffix, e_min):
        """<stem>_<molecule>_pes.xyz: one extended-XYZ frame per grid point."""
        s, g = self.settings, self.grid
        for i, m in enumerate(mols):
            if m is None:
                continue
            out = os.path.join(s.min_dir, f'{Path(path).stem}_{_safe(keys[i])}_pes{suffix}.xyz')
            numbers = [a.GetAtomicNum() for a in m.GetAtoms()]
            frames = []
            for p in range(len(g)):
                r = res.get(i, [None] * len(g))[p] or {}
                xyz = (r['positions'] if r.get('positions') is not None
                       else m.GetConformer().GetPositions())
                scalars = {'name': f'{keys[i]} {self._point_title(p)}',
                           'charge': self._charges[i], 'mult': self._mults[i],
                           'point': p}
                for c, v in enumerate(g.points[p]):
                    scalars[f'scan_{c + 1}_{UNIT[s.restraint_kind]}'] = _fmt(v)
                e = r.get('energy')
                for key, value in (('E_hartree', e),
                                   ('dE_kcal', (e - e_min[i]) * HARTREE2KCAL
                                    if e is not None and i in e_min
                                    and np.isfinite(e - e_min[i]) else None),
                                   ('Converged', int(bool(r.get('converged', False)))),
                                   ('error', r.get('error') or errors[i]
                                    or (None if r else 'not optimized'))):
                    if value is not None:
                        scalars[key] = value
                frames.append((numbers, xyz, scalars, ()))
            mi.write_xyz_frames(out, frames)

    def _assemble(self, path, keys, errors, roots, per_model):
        s, g = self.settings, self.grid
        unit = UNIT[s.restraint_kind]
        out = {}
        for i, key in enumerate(keys):
            block = {
                'scan': {
                    'kind': s.restraint_kind,
                    'unit': unit,
                    'indices': [list(map(int, t)) for t in s.restraint_indices],
                    'values': [list(v) for v in s.grid_values],
                    'periodic': list(s.periodic),
                    'shape': list(g.shape),
                    'order': 'row-major, first coordinate outer' if len(g.shape) == 2 else 'scan order',
                    'points': [list(p) for p in g.points],
                },
                'pes_start': s.pes_start,
                'pes_preopt': s.pes_preopt,
                'pes_jitter_A': s.pes_jitter,
                'start_point': roots.get(i),
                'results': {},
            }
            if self._mults[i] != 1:
                block['multiplicity'] = self._mults[i]
            if errors[i]:
                block['error'] = errors[i]
            for role, label, suffix, res in per_model:
                rows = res.get(i, [None] * len(g))
                e = [r['energy'] if r else np.nan for r in rows]
                conv = [bool(r and r['converged']) for r in rows]
                ec = [x for x, c in zip(e, conv) if c and np.isfinite(x)]
                emin = min(ec) if ec else np.nan
                d = {
                    'E_hartrees': _clean(e),
                    'dE_kcal': _clean([(x - emin) * HARTREE2KCAL for x in e]),
                    'Converged': conv,
                    'fmax_eV_per_A': _clean([r['fmax'] if r else np.nan for r in rows]),
                    f'restraint_max_dev_{unit}': _clean([r['max_dev'] if r else np.nan for r in rows]),
                    'start_from': [r.get('start_from') if r else None for r in rows],
                }
                if s.check_structures:
                    d['valid_structure'] = [r.get('valid') if r else None for r in rows]
                errs = [(r.get('error') if r else (errors[i] or 'not optimized')) for r in rows]
                if any(errs):
                    d['errors'] = errs
                if ec:
                    p = int(np.nanargmin([x if c else np.nan for x, c in zip(e, conv)]))
                    d['minimum'] = {'point': p, 'values': list(g.points[p]), 'E_hartrees': float(e[p])}
                else:
                    d['minimum'] = None
                d['structures'] = os.path.relpath(
                    os.path.join(s.min_dir, f'{Path(path).stem}_{_safe(key)}_pes{suffix}.sdf'), s.savedir)
                block['results'][label] = d
            if s.do_qbc:
                qbc = [res.get(i, [None] * len(g)) for role, _, _, res in per_model if role == 'qbc']
                std = []
                for p in range(len(g)):
                    vals = [rows[p]['energy'] if rows[p] else np.nan for rows in qbc]
                    std.append(float(np.std(vals)) if all(np.isfinite(vals)) else np.nan)
                block['qbc'] = {'models': [lab for role, lab, _, _ in per_model if role == 'qbc'],
                                'E_std_hartrees': _clean(std),
                                'E_std_kcal': _clean([x * HARTREE2KCAL for x in std])}
            out[key] = block
        return out

    # ------------------------------------------------------------------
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

    def _plot(self, results):
        try:
            from pergamonn.utilities.plot_pes import plot_results
        except ImportError as err:
            print(f'@ WARNING: no plots ({err}); install matplotlib or set pes_plot: False', flush=True)
            return
        try:
            files = plot_results(results, self.settings.min_dir)
        except Exception as err:                       # a plot must never cost the results
            print(f'@ WARNING: no plots ({type(err).__name__}: {err})', flush=True)
            return
        print(f'{len(files)} plot(s) written to {self.settings.min_dir}', flush=True)

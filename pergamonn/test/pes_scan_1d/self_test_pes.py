"""Self-test of --calc pes (calc_pes.py) on model potentials: no AIMNet / ANI model.

Needs torch, numpy and RDKit (matplotlib for check 9). Run from anywhere:
    python test/pes_scan/self_test_pes.py

The model potentials act on hexafluoroacetone (input_files/hexafluoroacetone.sdf next to this
file): harmonic bonds and 1-3 pairs at their input lengths (zero at any rigid CF3
rotation), plus
    V(phi) = A (1 + cos 3 phi)          on the dihedral O6-C7-C8-F2 (phi)
so a relaxed scan of phi must give exactly V(phi). Checks
  1. grid: full dihedral circle (no repeated 180), periodic neighbours, float steps
     (bond 1.0..1.5 / 0.1 -> 6 values), 2D order, nearest point, waves
  2. settings errors stop with OptSettingsError (3 coordinates, no coordinates,
     engine: ase and the old restrain_engine: ase, bad pes_start, angle > 180, missing
     scan_step, step <= 0)
  3. RestraintSet(targets=...) holds the given values (wrapped dihedral)
  4. 1D dihedral scan, pes_start independent / relaxed / lowest: all 36 points
     converged, dE == V(phi) - min V within 0.02 kcal/mol, restraints within tolerance,
     JSON arrays of 36, SDF with 36 entries; pes_constraint: penalty (penalty rounds
     instead of exact constraints) and pes_preopt: mmff (MMFF starts) give the same
     profile
  5. trap: a second CF3 rotor (O6-C7-C9-F3, psi) has a shallow well at the input
     (psi = 180) that disappears for |phi| > 90 and a deep well near psi = 0:
     independent leaves |phi| < 90 in the shallow well (+0.4 eV); lowest must
     bring every point to the deep well (dE == V + W_deep, W_deep found numerically)
  6. nothing dropped: the potential fails (NaN) at phi = 0; that point is in the
     JSON (E null, Converged False, error) and in the SDF, the others converge
  7. 2D dihedral scan (both CF3 rotors, 60 deg grid): dE == V(phi1) + V(phi2)
  8. bond / angle scans: converged, restraints within tolerance, the lowest point is
     the grid point nearest the input value
  9. plots (if matplotlib is installed): PNG files for 1D and 2D scans
 10. pes_jitter: with a potential whose input value is a maximum with zero force,
     pes_jitter 0 leaves every point on it and 0.05 A brings every point to the
     minimum, with the scan coordinates still on the grid and a reproducible result
Exit code 0 if everything passes.
"""
import contextlib
import io
import pickle
import math
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))  # holds pergamonn/

import numpy as np
import torch

from pergamonn.opt_tools import calc_pes as cp
from pergamonn.opt_tools import restraints as rs
from pergamonn.opt_tools.calc_optimization import OptSettingsError
from pergamonn.utilities.units import EV2KCAL, HARTREE2EV

SDF = os.path.join(HERE, 'input_files', 'hexafluoroacetone.sdf')
FAILS = []
PHI = [6, 7, 8, 2]          # O6=C7-C8-F2
PSI = [6, 7, 9, 3]          # O6=C7-C9-F3 (180 deg in the input)
PSI2 = [6, 7, 9, 4]
A = 0.1                     # eV


def check(ok, msg):
    print(('  PASS ' if ok else '  FAIL ') + msg, flush=True)
    if not ok:
        FAILS.append(msg)


def read_sdf(path):
    lines = open(path).read().split('\n')
    na, nb = int(lines[3][:3]), int(lines[3][3:6])
    xyz = np.array([[float(l[0:10]), float(l[10:20]), float(l[20:30])] for l in lines[4:4 + na]])
    bonds = [(int(l[:3]) - 1, int(l[3:6]) - 1) for l in lines[4 + na:4 + na + nb]]
    return xyz, bonds


XYZ, BONDS = read_sdf(SDF)
NAT = len(XYZ)


def V(phi_deg, a=A):
    return a * (1.0 + np.cos(3.0 * np.radians(phi_deg)))


def trap_deep(phi_deg):
    """Lowest W(psi) of the trap potential at each phi (numerically, psi grid of 0.01 deg)."""
    psi = np.radians(np.arange(-180.0, 180.0, 0.01))[None, :]
    c = np.cos(np.radians(np.asarray(phi_deg, dtype=float)))[:, None]
    h = 0.05 + 0.1 * (1 + c) / 2
    t = 0.1 * np.clip(-c, 0, None) ** 2
    return (-0.2 * np.cos(psi) + h * np.sin(psi) ** 2 + t * np.sin(psi)).min(axis=1)


class Toy(torch.nn.Module):
    """Harmonic bonds + 1-3 pairs, torsion terms, optional trap and NaN region.

    torsions: list of (indices, amplitude eV) with A (1 + cos 3 x)
    trap: second rotor psi with W = -0.2 cos psi + h(phi) sin^2 psi + t(phi) sin psi (eV),
          h = 0.05 + 0.1 (1 + cos phi) / 2, t = 0.1 max(0, -cos phi)^2: a shallow well at
          psi = 180 only for |phi| < 90 (W = +0.2 there), and a tilt that pushes psi off
          180 for |phi| > 90 (so the optimizer cannot stop on the flat top)
    nan_below: energy NaN when |phi| < nan_below deg
    saddle: + 0.1 cos 3(psi - psi_input) eV, a maximum with zero force at the input"""

    def __init__(self, torsions=((PHI, A),), trap=False, nan_below=None, saddle=False):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        nb = {i: set() for i in range(NAT)}
        for i, j in BONDS:
            nb[i].add(j)
            nb[j].add(i)
        pairs = set(tuple(sorted(b)) for b in BONDS)
        for c in range(NAT):
            for i in nb[c]:
                for j in nb[c]:
                    if i < j:
                        pairs.add((i, j))
        pi, pj = np.array(sorted(pairs)).T
        self.i, self.j = torch.as_tensor(pi), torch.as_tensor(pj)
        self.r0 = torch.as_tensor(np.linalg.norm(XYZ[pi] - XYZ[pj], axis=1), dtype=torch.float64)
        self.torsions, self.trap, self.nan_below = list(torsions), trap, nan_below
        # saddle: 0.1 cos 3(psi - psi_input) eV on O6-C7-C9-F3: the input value is a maximum
        # with exactly zero force, like the top of a CF3 rotation barrier
        self.saddle = saddle
        self.psi0 = math.radians(rs.np_coordinate('dihedral', XYZ, PSI))

    def _dih(self, x, idx):
        B = len(x)
        return rs.dihedrals(x, torch.tensor([[idx]]).expand(B, 1, 4))[:, 0]

    def forward(self, coord, numbers, charge):
        x = coord.to(torch.float64).detach().requires_grad_(True)
        with torch.enable_grad():
            real = (numbers[:, self.i] > 0) & (numbers[:, self.j] > 0)
            d = (x[:, self.i] - x[:, self.j]).norm(dim=-1)
            e = torch.where(real, 5.0 * (d - self.r0) ** 2, torch.zeros_like(d)).sum(-1)
            for idx, a in self.torsions:
                e = e + a * (1.0 + torch.cos(3.0 * self._dih(x, idx)))
            phi = self._dih(x, PHI)
            if self.trap:
                psi = self._dih(x, PSI)
                c = torch.cos(phi)
                h = 0.05 + 0.1 * (1.0 + c) / 2.0
                tilt = 0.1 * torch.clamp(-c, min=0.0) ** 2
                e = e - 0.2 * torch.cos(psi) + h * torch.sin(psi) ** 2 + tilt * torch.sin(psi)
            if self.saddle:
                e = e + 0.1 * torch.cos(3.0 * (self._dih(x, PSI) - self.psi0))
            if self.nan_below is not None:
                bad = torch.cos(phi) > math.cos(math.radians(self.nan_below))
                e = torch.where(bad, torch.full_like(e, float('nan')), e)
            g = torch.autograd.grad(e.sum(), x)[0]
        return e, -g.to(coord.dtype), torch.zeros_like(coord[..., 0])


# ---------------------------------------------------------------------------
def run_scan(tmp, name, potentials, **cfg):
    """Run calc_pes with a model potential instead of AIMNet; returns (block, savedir).

    potentials: {label: Toy}, one gas-phase potential."""
    labels = list(potentials)
    cp.model_plan = lambda s: [('gas', lab, lab, '') for lab in labels]
    cp.load_engrad_fn = lambda f, dev, eng, lr=None: potentials[f]
    savedir = os.path.join(tmp, name)
    # out_path / out_dir name the output folder (pergamonn/utilities/paths.py)
    config = {'in_sdf': SDF, 'out_path': tmp, 'out_dir': name,
              'pickle_out': f'{name}.pkl', 'logfile': f'{name}.log',
              'overwrite_pickle': True, 'pes_plot': False, 'check_structures': False, 'fmax': 0.002,
              'pes_preopt': None, 'pes_jitter': 0.0}   # exact input geometry for the model potentials
    config.update(cfg)
    calc = cp.calc_pes(config_dict=config)
    with contextlib.redirect_stdout(io.StringIO()):
        calc.run()
    with open(os.path.join(savedir, f'{name}.pkl'), 'rb') as fh:
        data = pickle.load(fh)
    return data['hexafluoroacetone']['12695'], savedir


def sdf_entries(path):
    return open(path).read().count('$$$$')


def grid_check():
    print('1. grid')
    s = cp.PesSettings.from_dict({'in_sdf': SDF, 'restrain_dih': [PHI], 'scan_min_val': -180,
                                  'scan_max_val': 180, 'scan_step': 10})
    v = s.grid_values[0]
    check(len(v) == 36 and v[0] == -180 and v[-1] == 170 and s.periodic == [True],
          f'dihedral -180..180 step 10: {len(v)} values {v[0]}..{v[-1]}, periodic {s.periodic}')
    g = cp.Grid(s.grid_values, s.periodic, [True])
    check(sorted(g.neighbours(0)) == [1, 35] and sorted(g.neighbours(35)) == [0, 34],
          'periodic neighbours wrap around (-180 <-> 170)')
    check(g.nearest([179.0]) == 0 and g.nearest([-176.0]) == 0 and g.nearest([300.0]) == 12,
          'nearest point wraps (179 and -176 -> -180, 300 -> -60)')
    w = g.bfs_waves(18)
    check(len(w) == 19 and w[1] == [17, 19] and w[-1] == [0], f'waves from 0 deg: {len(w)} waves, last {w[-1]}')
    s = cp.PesSettings.from_dict({'in_sdf': SDF, 'restrain_bond': [[7, 8]], 'scan_min_val': 1.0,
                                  'scan_max_val': 1.5, 'scan_step': 0.1})
    check(s.grid_values[0] == [1.0, 1.1, 1.2, 1.3, 1.4, 1.5] and s.periodic == [False],
          f'bond 1.0..1.5 step 0.1: {s.grid_values[0]}')
    s = cp.PesSettings.from_dict({'in_sdf': SDF, 'restrain_dih': [PHI, PSI2], 'scan_min_val': [-60, 0],
                                  'scan_max_val': [60, 90], 'scan_step': [60, 45]})
    g = cp.Grid(s.grid_values, s.periodic, [True, True])
    check(g.shape == (3, 3) and g.points[:4] == [[-60, 0], [-60, 45], [-60, 90], [0, 0]]
          and s.periodic == [False, False],
          f'2D per-coordinate ranges: shape {g.shape}, row-major (first coordinate outer)')
    check(sorted(g.neighbours(4)) == [1, 3, 5, 7] and sorted(g.neighbours(0)) == [1, 3],
          '2D neighbours (4 inside, 2 in a corner of a non-periodic grid)')
    s = cp.PesSettings.from_dict({'in_sdf': SDF, 'restrain_dih': [PHI], 'scan_min_val': -180,
                                  'scan_max_val': 180, 'scan_step': 25})
    check(not s.periodic[0] and any('does not divide 360' in w for w in s.warnings),
          'step 25 (does not divide 360): not periodic, with a warning')


def settings_check():
    print('2. settings errors')
    base = {'in_sdf': SDF, 'restrain_dih': [PHI], 'scan_min_val': -180, 'scan_max_val': 180, 'scan_step': 30}
    bad = {
        'three coordinates': {'restrain_dih': [PHI, PSI2, [6, 7, 8, 0]]},
        'no coordinates': {'restrain_dih': None},
        'engine: ase': {'engine': 'ase'},
        'restrain_engine: ase (the old key)': {'restrain_engine': 'ase'},
        'pes_start: fastest': {'pes_start': 'fastest'},
        'pes_preopt: uff': {'pes_preopt': 'uff'},
        'angle up to 210': {'restrain_dih': None, 'restrain_angle': [[6, 7, 8]],
                            'scan_min_val': 90, 'scan_max_val': 210},
        'missing scan_step': {'scan_step': None},
        'scan_step 0': {'scan_step': 0},
        'max < min': {'scan_min_val': 10, 'scan_max_val': 0},
        'two kinds': {'restrain_bond': [[7, 8]]},
        'pes_constraint: soft': {'pes_constraint': 'soft'},
        'pes_jitter: -0.1': {'pes_jitter': -0.1},
    }
    for what, change in bad.items():
        cfg = dict(base)
        cfg.update(change)
        cfg = {k: v for k, v in cfg.items() if v is not None}
        try:
            cp.PesSettings.from_dict(cfg)
            check(False, f'{what}: accepted')
        except OptSettingsError as err:
            check(True, f'{what}: {str(err).splitlines()[0]}')
    check(cp.PesSettings.from_dict(base).pes_preopt == 'mmff'
          and cp.PesSettings.from_dict(dict(base, pes_preopt=None)).pes_preopt is None,
          'pes_preopt: mmff by default, None switches it off')
    check(cp.PesSettings.from_dict(base).pes_jitter == 0.05
          and cp.PesSettings.from_dict(dict(base, pes_jitter=0)).pes_jitter == 0.0,
          'pes_jitter: 0.05 A by default, 0 switches it off')
    s = cp.PesSettings.from_dict(dict(base, restrain=False, rotor_source='rdkit'))
    check(s.restrain and any('restrain: False' in w for w in s.warnings)
          and any('rotor_source' in w for w in s.warnings),
          'restrain: False and rotor_source are ignored with warnings')


def targets_check():
    print('3. RestraintSet targets')
    pos = torch.as_tensor(XYZ[None].repeat(2, 0), dtype=torch.float64)
    r = rs.RestraintSet('dihedral', [[PHI], [PHI]], pos, 20.0, targets=[[-170.0], None])
    t0, t1 = r.targets_for_report(0)[0], r.targets_for_report(1)[0]
    phi0 = rs.np_coordinate('dihedral', XYZ, PHI)
    check(abs(t0 - 190.0) < 1e-9 and abs(t1 - phi0) < 1e-9,
          f'explicit target -170 -> {t0:.6f} (0-360), no target -> input value {t1:.4f}')


def profile_err(block, label, expected):
    r = block['results'][label]
    d = np.array([np.nan if x is None else x for x in r['dE_kcal']])
    return float(np.nanmax(np.abs(d - expected))), r


def scan1d_check(tmp):
    print('4. 1D dihedral scan, every pes_start')
    phis = np.arange(-180, 180, 10.0)
    exp = (V(phis) - V(phis).min()) * EV2KCAL
    for mode in ('independent', 'relaxed', 'lowest'):
        block, sd = run_scan(tmp, f'scan1d_{mode}', {'toy': Toy()}, restrain_dih=[PHI],
                             scan_min_val=-180, scan_max_val=180, scan_step=10, pes_start=mode)
        err, r = profile_err(block, 'toy', exp)
        n = len(block['scan']['points'])
        lens = {k: len(v) for k, v in r.items() if isinstance(v, list)}
        check(n == 36 and set(lens.values()) == {36}, f'{mode}: 36 points, every array has 36 entries')
        check(all(r['Converged']), f"{mode}: {sum(r['Converged'])}/36 converged")
        check(err < 0.02, f'{mode}: |dE - V(phi)| max {err:.4f} kcal/mol (< 0.02)')
        dev = max(x for x in r['restraint_max_dev_deg'] if x is not None)
        check(dev <= 0.01, f'{mode}: restraint deviation max {dev:.1e} deg (<= 0.01)')
        check(sdf_entries(os.path.join(sd, r['structures'])) == 36, f'{mode}: SDF has 36 entries')
        sf = r['start_from']
        if mode == 'independent':
            check(all(x is None for x in sf), 'independent: every point started from the input')
        if mode == 'relaxed':
            root = block['start_point']
            check(sf[root] is None and sum(x is None for x in sf) == 1 and root == 24,
                  f'relaxed: only the start point ({root}, 60 deg = input) started from the input')
        check(r['minimum'] is not None and r['minimum']['values'][0] in (-60, 60, 180),
              f"{mode}: minimum at {r['minimum']['values'][0]} deg")
        log = open(os.path.join(sd, f'scan1d_{mode}.log')).read()
        check('held exactly from the start' in log, f'{mode}: scan coordinates held exactly (pes_constraint: exact, the default)')
    block, sd = run_scan(tmp, 'scan1d_penalty', {'toy': Toy()}, restrain_dih=[PHI], scan_min_val=-180,
                         scan_max_val=180, scan_step=10, pes_start='independent', pes_constraint='penalty')
    err, r = profile_err(block, 'toy', exp)
    dev = max(x for x in r['restraint_max_dev_deg'] if x is not None)
    log = open(os.path.join(sd, 'scan1d_penalty.log')).read()
    check(all(r['Converged']) and err < 0.02 and dev <= 0.01 and 'restraint round' in log,
          f'pes_constraint: penalty: 36/36 converged with penalty rounds, |dE - V(phi)| max {err:.4f} '
          f'kcal/mol, deviation {dev:.1e} deg')
    block, sd = run_scan(tmp, 'scan1d_mmff', {'toy': Toy()}, restrain_dih=[PHI], scan_min_val=-180,
                         scan_max_val=180, scan_step=10, pes_start='independent', pes_preopt='mmff')
    err, r = profile_err(block, 'toy', exp)
    log = open(os.path.join(sd, 'scan1d_mmff.log')).read()
    check(all(r['Converged']) and err < 0.02 and block['pes_preopt'] == 'mmff'
          and any(l.startswith('MMFF pre-optimization') and ': yes' in l for l in log.splitlines())
          and 'no MMFF parameters' not in log,
          f'pes_preopt: mmff: MMFF starts, 36/36 converged on the NNP stand-in, |dE - V(phi)| max {err:.4f} kcal/mol')


def trap_check(tmp):
    print('5. trap: lowest finds the deep well that independent misses')
    phis = np.arange(-180, 180, 10.0)
    e_deep = V(phis) + trap_deep(phis)
    exp = (e_deep - e_deep.min()) * EV2KCAL
    ind, _ = run_scan(tmp, 'trap_independent', {'toy': Toy(trap=True)}, restrain_dih=[PHI],
                      scan_min_val=-180, scan_max_val=180, scan_step=10, pes_start='independent')
    low, _ = run_scan(tmp, 'trap_lowest', {'toy': Toy(trap=True)}, restrain_dih=[PHI],
                      scan_min_val=-180, scan_max_val=180, scan_step=10, pes_start='lowest',
                      pes_max_sweeps=3)
    d_ind = np.array(ind['results']['toy']['dE_kcal'], dtype=float)
    inner = np.abs(phis) < 85
    jump = float(np.median(d_ind[inner] - exp[inner]))
    check(abs(jump - 0.4 * EV2KCAL) < 0.1,
          f'independent: points with |phi| < 90 stay in the shallow well (+{jump:.2f} kcal/mol, '
          f'expected +{0.4 * EV2KCAL:.2f})')
    err, r = profile_err(low, 'toy', exp)
    check(all(r['Converged']) and err < 0.02,
          f'lowest: every point in the deep well, |dE - (V + W_deep)| max {err:.4f} kcal/mol')
    e_ind = np.array(ind['results']['toy']['E_hartrees'], dtype=float)
    e_low = np.array(r['E_hartrees'], dtype=float)
    check(bool(np.all(e_low <= e_ind + 1e-7)), 'lowest is never higher than independent')


def nan_check(tmp):
    print('6. nothing dropped: the potential fails at phi = 0')
    block, sd = run_scan(tmp, 'nan_point', {'toy': Toy(nan_below=5.0)}, restrain_dih=[PHI],
                         scan_min_val=-180, scan_max_val=180, scan_step=10, pes_start='independent')
    r = block['results']['toy']
    p0 = block['scan']['points'].index([0])
    others = [c for i, c in enumerate(r['Converged']) if i != p0]
    check(r['E_hartrees'][p0] is None and r['Converged'][p0] is False and r['dE_kcal'][p0] is None,
          'phi = 0: E null, Converged False')
    check(bool(r.get('errors')) and r['errors'][p0], f"phi = 0: error {r.get('errors', [None] * 36)[p0]!r}")
    check(all(others), f'the other 35 points converged ({sum(others)})')
    text = open(os.path.join(sd, r['structures'])).read()
    check(text.count('$$$$') == 36 and 'non-finite' in text, 'the SDF keeps the failed point (36 entries, with its error)')


def scan2d_check(tmp):
    print('7. 2D dihedral scan')
    toy = Toy(torsions=((PHI, A), (PSI2, 0.05)))
    block, _ = run_scan(tmp, 'scan2d', {'toy': toy}, restrain_dih=[PHI, PSI2],
                        scan_min_val=-180, scan_max_val=180, scan_step=60, pes_start='lowest')
    pts = np.array(block['scan']['points'], dtype=float)
    e = V(pts[:, 0]) + V(pts[:, 1], 0.05)
    err, r = profile_err(block, 'toy', (e - e.min()) * EV2KCAL)
    check(block['scan']['shape'] == [6, 6] and len(r['E_hartrees']) == 36, '6 x 6 grid, 36 points')
    check(all(r['Converged']) and err < 0.02, f'|dE - V(phi1) - V(phi2)| max {err:.4f} kcal/mol')


def bond_angle_check(tmp):
    print('8. bond and angle scans')
    for kind, key, idx, lo, hi, step in (('bond', 'restrain_bond', [7, 8], 1.3, 1.7, 0.1),
                                         ('angle', 'restrain_angle', [6, 7, 8], 100, 140, 10)):
        block, _ = run_scan(tmp, f'scan_{kind}', {'toy': Toy(torsions=())}, **{key: [idx]},
                            scan_min_val=lo, scan_max_val=hi, scan_step=step, pes_start='lowest')
        r = block['results']['toy']
        unit = 'A' if kind == 'bond' else 'deg'
        tol = 1e-4 if kind == 'bond' else 0.01
        dev = max(r[f'restraint_max_dev_{unit}'])
        q0 = rs.np_coordinate(kind, XYZ, idx)
        vals = block['scan']['values'][0]
        near = vals[int(np.argmin([abs(v - q0) for v in vals]))]
        check(all(r['Converged']) and dev <= tol,
              f'{kind}: {len(vals)} points converged, restraint deviation {dev:.1e} {unit}')
        check(r['minimum']['values'][0] == near,
              f"{kind}: lowest point {r['minimum']['values'][0]} = grid value nearest the input {q0:.3f}")


def jitter_check(tmp):
    print('10. pes_jitter: a start on a saddle point (zero force by symmetry)')
    phis = np.arange(-180, 180, 30.0)
    out = {}
    for jit in (0.0, 0.05):
        block, sd = run_scan(tmp, f'saddle_{jit}', {'toy': Toy(saddle=True)}, restrain_dih=[PHI],
                             scan_min_val=-180, scan_max_val=180, scan_step=30,
                             pes_start='independent', pes_jitter=jit)
        r = block['results']['toy']
        e_ev = np.array(r['E_hartrees'], dtype=float) * HARTREE2EV
        out[jit] = (e_ev - V(phis), r, block)
    stuck, r0, _ = out[0.0]
    free, r1, b1 = out[0.05]
    check(all(r0['Converged']) and float(np.max(np.abs(stuck - 0.1))) < 1e-3,
          f'pes_jitter 0: every point stays on the saddle (+0.1 eV), as the optimizer sees no force')
    check(all(r1['Converged']) and float(np.max(np.abs(free + 0.1))) < 1e-3,
          f'pes_jitter 0.05 A: every point leaves the saddle for the minimum (-0.1 eV), '
          f'largest error {float(np.max(np.abs(free + 0.1))) * 1000:.2f} meV')
    dev = max(r1['restraint_max_dev_deg'])
    check(dev <= 0.01 and b1['pes_jitter_A'] == 0.05,
          f'with the displacement the scan coordinates still end on the grid values ({dev:.1e} deg)')
    b2, _ = run_scan(tmp, 'saddle_again', {'toy': Toy(saddle=True)}, restrain_dih=[PHI],
                     scan_min_val=-180, scan_max_val=180, scan_step=30, pes_start='independent',
                     pes_jitter=0.05)
    same = np.allclose(np.array(b2['results']['toy']['E_hartrees'], dtype=float),
                       np.array(r1['E_hartrees'], dtype=float), atol=1e-10, rtol=0)
    check(same, 'the displacement uses a fixed seed: a second run gives the same energies')


def plot_check(tmp):
    print('9. plots')
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print('  SKIP matplotlib is not installed')
        return
    for name, cfg in (('plot1d', dict(restrain_dih=[PHI], scan_step=30)),
                      ('plot2d', dict(restrain_dih=[PHI, PSI2], scan_step=90))):
        block, sd = run_scan(tmp, name, {'toy': Toy()}, scan_min_val=-180, scan_max_val=180,
                             pes_start='independent', pes_plot=True, **cfg)
        # the plots are written into the output folder itself
        pngs = [f for f in os.listdir(sd) if f.endswith('.png')]
        check(len(pngs) == 1, f'{name}: {pngs}')


def main():
    tmp = tempfile.mkdtemp(prefix='pergamonn_pes_selftest_')
    try:
        grid_check()
        settings_check()
        targets_check()
        scan1d_check(tmp)
        trap_check(tmp)
        nan_check(tmp)
        scan2d_check(tmp)
        bond_angle_check(tmp)
        jitter_check(tmp)
        plot_check(tmp)
    except Exception:
        import traceback
        traceback.print_exc()
        FAILS.append('exception')
    finally:
        if FAILS:
            print(f'(outputs kept in {tmp})')
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f'\n{"ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED"}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()

"""Self-test of the restraints and the batched restrained optimizer.

Needs torch + numpy only (RDKit is used for check 6 if it is installed).
No AIMNet model: a model potential stands in for the NNP.

Run from anywhere:
    python test/restrained_optimization/self_test_restrained_opt.py

Checks
  1. restraint targets on jmc_23 (../lcse/input_files/jmc_23.sdf): torch and numpy
     values equal the targets the original ASE tests wrote to their JSON
  2. restraint forces == finite-difference gradients (dihedral, angle, bond)
  3. molecules with fewer restraints (padding) and an exactly linear angle
     give finite forces, and no force on a molecule without restraints
  4. restrained optimization of a batch of 3 distorted jmc_23 copies on a model
     potential that pulls the restrained coordinates away from their targets:
     all converge, restrained values end within the tolerance (re-checked with
     numpy), and the unrestrained copy does move (so the restraint is what holds)
  4b. two torsions about each of two bonds, tolerance 0.001 deg: penalty rounds stall,
     the exact constraint projection (SHAKE + projected FIRE) finishes the job
  5. a tolerance that cannot be reached in max_rounds: the molecules are kept
     with converged=False and their final deviation is reported
  6. (RDKit) all rotatable torsions of jmc_23: 11, as in the original all-torsion run
Exit code 0 if everything passes.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))  # holds pergamonn/

import numpy as np
import torch

from pergamonn.opt_tools import restraints as rs
from pergamonn.opt_tools.batched_optimizer import BatchOptimizer

torch.manual_seed(0)
FAILS = []
K = {'dihedral': 20.0, 'angle': 50.0, 'bond': 50.0}          # calc_optimization defaults
TOL = {'dihedral': 0.01, 'angle': 0.01, 'bond': 1e-4}
# restraints of the YAML tests and the targets in the original JSON files
RESTRAINTS = {'dihedral': ([0, 4, 12, 3], 183.1275411598576),
              'angle': ([3, 12, 4], 127.73450015355),
              'bond': ([0, 4], 1.4774567777095875)}


def check(ok, msg):
    print(('  PASS ' if ok else '  FAIL ') + msg, flush=True)
    if not ok:
        FAILS.append(msg)


def read_sdf(path):
    """Coordinates and bonds (0-based) of the first molecule of a V2000 SDF."""
    lines = open(path).read().split('\n')
    na, nb = int(lines[3][:3]), int(lines[3][3:6])
    xyz = np.array([[float(l[0:10]), float(l[10:20]), float(l[20:30])] for l in lines[4:4 + na]])
    bonds = [(int(l[:3]) - 1, int(l[3:6]) - 1) for l in lines[4 + na:4 + na + nb]]
    return xyz, bonds


XYZ, BONDS = read_sdf(os.path.join(HERE, '..', 'lcse', 'input_files', 'jmc_23.sdf'))
NAT = len(XYZ)


def targets_check():
    print('1. restraint targets on jmc_23 vs the original JSON')
    pos = torch.as_tensor(XYZ[None], dtype=torch.float64)
    for kind, (idx, ref) in RESTRAINTS.items():
        q = rs.COORD_FN[kind](pos, torch.tensor([[idx]]))[0, 0].item()
        q = math.degrees(q) % 360.0 if kind == 'dihedral' else (math.degrees(q) if kind == 'angle' else q)
        r = rs.RestraintSet(kind, [[idx]], pos, K[kind]).targets_for_report(0)[0]
        n = rs.np_coordinate(kind, XYZ, idx)
        check(max(abs(q - ref), abs(r - ref), abs(n - ref)) < 1e-6,
              f'{kind} {idx}: torch {q:.6f}, reported {r:.6f}, numpy {n:.6f}, original {ref:.6f}')


def gradient_check():
    print('2. restraint forces vs finite differences')
    pos0 = torch.as_tensor(XYZ[None], dtype=torch.float64)
    for kind, idx in (('dihedral', [[0, 4, 12, 3], [1, 0, 4, 12]]),
                      ('angle', [[3, 12, 4], [0, 4, 12]]),
                      ('bond', [[0, 4], [3, 12]])):
        r = rs.RestraintSet(kind, [idx], pos0, K[kind])
        r.shift[:] = 0.05                       # non-zero shift so the gradient is not zero
        pos = pos0 + 0.05 * torch.randn_like(pos0)
        rows = torch.tensor([0])
        _, f = r.forces(pos, rows)
        h, err = 1e-6, 0.0
        for a in sorted({i for t in idx for i in t}):
            for c in range(3):
                p1, p2 = pos.clone(), pos.clone()
                p1[0, a, c] += h
                p2[0, a, c] -= h
                fd = -(r.energy(p1, rows) - r.energy(p2, rows)).item() / (2 * h)
                err = max(err, abs(fd - f[0, a, c].item()))
        check(err < 1e-5, f'{kind}: max |analytic - finite difference| = {err:.2e} eV/A')


def padding_check():
    print('3. padded and degenerate restraints give finite forces')
    pos = torch.as_tensor(np.stack([XYZ, XYZ]), dtype=torch.float64)
    pos = pos + 0.01 * torch.randn_like(pos)
    for kind, lists in (('dihedral', [[[0, 4, 12, 3], [1, 0, 4, 12]], []]),
                        ('angle', [[[3, 12, 4]], []]),
                        ('bond', [[[0, 4]], []])):
        r = rs.RestraintSet(kind, lists, pos, K[kind])
        r.shift[:] = 0.1
        _, f = r.forces(pos, torch.arange(2))
        check(bool(torch.isfinite(f).all()) and float(f[1].abs().max()) == 0.0
              and float(f[0].abs().max()) > 0.0,
              f'{kind}: finite forces, none on the molecule without restraints')
    lin = torch.zeros(1, 3, 3, dtype=torch.float64)
    lin[0, 1, 0], lin[0, 2, 0] = 1.0, 2.0      # exactly linear angle
    r = rs.RestraintSet('angle', [[[0, 1, 2]]], lin, 10.0)
    r.shift[:] = 0.1
    _, f = r.forces(lin, torch.tensor([0]))
    check(bool(torch.isfinite(f).all()), 'linear (180 deg) angle restraint: finite forces')


class ToyPotential(torch.nn.Module):
    """Model potential for jmc_23: harmonic bonds (SDF bonds) and 1-3 pairs at their
    input lengths, plus terms that pull each restrained coordinate away from its
    target: 1 - cos(phi - phi0 - 40 deg) on 0-4-12-3, (theta - theta0 - 8 deg)^2 on 3-12-4,
    (r - r0 - 0.06 A)^2 on 0-4. Padded atoms (number 0) do not interact.
    forward(coord, numbers, charge) -> (E eV, F eV/A, zeros), like the EnGrad wrappers."""

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        nb = {i: set() for i in range(NAT)}
        for i, j in BONDS:
            nb[i].add(j)
            nb[j].add(i)
        pairs = set(tuple(sorted(b)) for b in BONDS)
        for c in range(NAT):                         # 1-3 pairs keep the angles
            for i in nb[c]:
                for j in nb[c]:
                    if i < j:
                        pairs.add((i, j))
        pi, pj = np.array(sorted(pairs)).T
        self.i, self.j = torch.as_tensor(pi), torch.as_tensor(pj)
        self.r0 = torch.as_tensor(np.linalg.norm(XYZ[pi] - XYZ[pj], axis=1), dtype=torch.float64)
        x = torch.as_tensor(XYZ[None], dtype=torch.float64)
        self.q0 = {k: rs.COORD_FN[k](x, torch.tensor([[RESTRAINTS[k][0]]]))[0, 0].item() for k in RESTRAINTS}

    def forward(self, coord, numbers, charge):
        x = coord.to(torch.float64).detach().requires_grad_(True)
        B = len(x)
        with torch.enable_grad():
            real = (numbers[:, self.i] > 0) & (numbers[:, self.j] > 0)
            d = (x[:, self.i] - x[:, self.j]).norm(dim=-1)
            e = torch.where(real, 5.0 * (d - self.r0) ** 2, torch.zeros_like(d)).sum(-1)
            phi = rs.dihedrals(x, torch.tensor([[RESTRAINTS['dihedral'][0]]]).expand(B, 1, 4))[:, 0]
            e = e + 0.3 * (1.0 - torch.cos(phi - self.q0['dihedral'] - math.radians(40.0)))
            th = rs.angles(x, torch.tensor([[RESTRAINTS['angle'][0]]]).expand(B, 1, 3))[:, 0]
            e = e + 2.0 * (th - self.q0['angle'] - math.radians(8.0)) ** 2
            r = rs.bonds(x, torch.tensor([[RESTRAINTS['bond'][0]]]).expand(B, 1, 2))[:, 0]
            e = e + 5.0 * (r - self.q0['bond'] - 0.06) ** 2
            g = torch.autograd.grad(e.sum(), x)[0]
        return e, -g.to(coord.dtype), torch.zeros_like(coord[..., 0])


def make_batch(nmol=3, seed=1):
    """nmol copies of jmc_23, slightly distorted (same atoms, no padding)."""
    rng = np.random.default_rng(seed)
    pad = np.stack([XYZ + 0.03 * rng.standard_normal(XYZ.shape) for _ in range(nmol)])
    num = np.full((nmol, NAT), 6, dtype=np.int64)
    return [NAT] * nmol, pad, num


def run_opt(natoms, pad, num, **kw):
    opt = BatchOptimizer(ToyPotential(), pad, num, np.zeros(len(natoms)), natoms,
                         out=open(os.devnull, 'w'), **kw)
    return opt.run()


def restrained_check():
    print('4. restrained optimization of 3 jmc_23 copies (model potential pulls against the restraints)')
    for kind, (idx, _) in RESTRAINTS.items():
        natoms, pad, num = make_batch()
        idx_lists = [[idx], [idx], []]               # copy 2 is not restrained
        r = rs.RestraintSet(kind, idx_lists, torch.as_tensor(pad, dtype=torch.float64), K[kind])
        out = run_opt(natoms, pad, num, fmax=0.003, frms=0.002, max_steps=5000,
                      restraints=r, restraint_tol=TOL[kind], max_rounds=20)
        unit = 'A' if kind == 'bond' else 'deg'
        check(bool(out['converged'].all()), f"{kind}: all 3 converged after {out['rounds']} round(s), "
                                             f"steps {out['steps'].tolist()}")
        dev = [rs.np_deviation(kind, rs.np_coordinate(kind, out['positions'][b], idx),
                               rs.np_coordinate(kind, pad[b], idx)) for b in range(3)]
        check(max(dev[:2]) <= TOL[kind] and np.nanmax(out['max_dev'][:2]) <= TOL[kind],
              f'{kind}: restrained copies end {max(dev[:2]):.1e} {unit} from the target (tolerance {TOL[kind]})')
        moved = {'dihedral': 5.0, 'angle': 1.0, 'bond': 0.01}[kind]
        check(dev[2] > moved, f'{kind}: the unrestrained copy moved {dev[2]:.3g} {unit} (> {moved}), '
                              f'so the restraint is what holds the others')


def coupled_check():
    print('4b. two torsions about each of two bonds (coupled): exact constraint projection')
    idx = [[0, 4, 12, 3], [11, 4, 12, 3], [1, 0, 4, 12], [1, 0, 4, 11]]
    natoms, pad, num = make_batch()
    r = rs.RestraintSet('dihedral', [idx, idx, []], torch.as_tensor(pad, dtype=torch.float64), K['dihedral'])
    out = run_opt(natoms, pad, num, fmax=0.003, frms=0.002, max_steps=5000,
                  restraints=r, restraint_tol=1e-3, max_rounds=3)
    check(bool(out['converged'].all()), f"all 3 converged (steps {out['steps'].tolist()})")
    dev = max(rs.np_deviation('dihedral', rs.np_coordinate('dihedral', out['positions'][b], t),
                              rs.np_coordinate('dihedral', pad[b], t)) for b in range(2) for t in idx)
    check(dev <= 1e-3, f'restrained copies end {dev:.1e} deg from the targets (tolerance 0.001)')
    check(np.all(np.isfinite(out['fmax_eV_per_A'])) and np.nanmax(out['fmax_eV_per_A']) <= 0.003,
          f"final (projected) fmax {np.round(out['fmax_eV_per_A'], 5).tolist()} <= 0.003")


def unreachable_check():
    print('5. tolerance not reached within max_rounds (exact projection switched off)')
    natoms, pad, num = make_batch()
    idx = RESTRAINTS['dihedral'][0]
    r = rs.RestraintSet('dihedral', [[idx]] * 3, torch.as_tensor(pad, dtype=torch.float64), K['dihedral'])
    out = run_opt(natoms, pad, num, fmax=0.003, frms=0.002, max_steps=5000,
                  restraints=r, restraint_tol=1e-12, max_rounds=1, polish=False)
    check(len(out['converged']) == 3 and not out['converged'].any(),
          'all 3 returned with converged=False')
    check(np.all(np.isfinite(out['max_dev'])) and np.all(out['max_dev'] > 1e-12),
          f"their deviations are reported: {np.round(out['max_dev'], 5).tolist()} deg")
    check(np.all(np.isfinite(out['energy_hartree'])), 'their energies are reported')


def torsions_check():
    print('6. all rotatable torsions (RDKit) of jmc_23')
    try:
        from rdkit import Chem
    except ImportError:
        print('  SKIP RDKit is not installed')
        return
    expected = {'jmc_23': 11}
    for f in ('jmc_23.sdf',):
        for mol in Chem.SDMolSupplier(os.path.join(HERE, '..', 'lcse', 'input_files', f), removeHs=False):
            name = mol.GetProp('_Name')
            n = len(rs.rdkit_torsions(mol))
            check(n == expected.get(name), f'{f}/{name}: {n} torsions (original run: {expected.get(name)})')


if __name__ == '__main__':
    print(f'torch {torch.__version__}, numpy {np.__version__}')
    targets_check()
    gradient_check()
    padding_check()
    restrained_check()
    coupled_check()
    unreachable_check()
    torsions_check()
    print('\nRESULT:', 'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED')
    sys.exit(1 if FAILS else 0)

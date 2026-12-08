"""Self-test of the batched local optimizer (needs only torch + numpy).

    python self_test_local_opt.py

No AIMNet model or RDKit is needed: a small model potential (harmonic springs
between atom pairs of a jmc_23 fragment, plus a weak dihedral term) stands in
for the NNP. Checks
  1. a padded batch of 3 molecules (13, 12, 11 atoms) converges: fmax and frms
     below the criteria, padded atoms never move
  2. results do not depend on how the batch is split into model calls
     (batchsize_atoms) or on the order of the molecules
  3. molecules that cannot converge within max_steps are kept, converged=False,
     with their last energy
  4. a molecule whose energy becomes non-finite is reported as failed and does
     not stop the others
Exit code 0 if everything passes.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))  # holds pergamonn/

import numpy as np
import torch

from pergamonn.opt_tools.batched_optimizer import BatchOptimizer
from pergamonn.opt_tools.restraints import dihedrals
from pergamonn.utilities.units import HARTREE2KCAL

torch.manual_seed(0)
FAILS = []


def check(ok, msg):
    print(('  PASS ' if ok else '  FAIL ') + msg, flush=True)
    if not ok:
        FAILS.append(msg)


JMC23 = np.array([
    [-3.2903, 22.5712, -29.5240], [-3.9512, 21.4417, -30.2846], [-5.2236, 21.5776, -30.7963],
    [-5.0428, 23.4848, -28.5513], [-3.8034, 22.6727, -28.2003], [-5.8549, 22.6966, -30.5104],
    [-6.6233, 23.1127, -31.4734], [-7.3061, 24.3125, -31.0819], [-6.6810, 25.6070, -31.2470],
    [-7.3610, 26.6914, -30.6610], [-8.5786, 26.4874, -30.0280], [-9.1897, 25.2347, -29.8853],
    [-4.2811, 23.8846, -29.4573]])


class ToyPotential(torch.nn.Module):
    """Springs (k=20 eV/A^2) between atom pairs closer than 2.5 A in jmc_23, relaxed at
    97% of that length, plus 0.5*(1-cos(phi-1)) eV on torsion 1-0-4-3. Padded atoms
    (number 0) do not interact. A molecule whose first atom has number 99 returns NaN.
    forward(coord, numbers, charge) -> (E eV, F eV/A, zeros) like the EnGrad wrappers."""

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        d = np.linalg.norm(JMC23[:, None] - JMC23[None], axis=-1)
        i, j = np.where(np.triu(d < 2.5, 1))
        self.i, self.j = torch.as_tensor(i), torch.as_tensor(j)
        self.r0 = torch.as_tensor(0.97 * d[i, j], dtype=torch.float64)
        self.tor = torch.tensor([[[1, 0, 4, 3]]])

    def forward(self, coord, numbers, charge):
        x = coord.to(torch.float64).detach().requires_grad_(True)
        with torch.enable_grad():
            real = (numbers[:, self.i] > 0) & (numbers[:, self.j] > 0)
            d = (x[:, self.i] - x[:, self.j]).norm(dim=-1)
            e = torch.where(real, 10.0 * (d - self.r0) ** 2, torch.zeros_like(d)).sum(-1)
            phi = dihedrals(x, self.tor.expand(len(x), 1, 4))[:, 0]
            e = e + 0.5 * (1.0 - torch.cos(phi - 1.0))
            g = torch.autograd.grad(e.sum(), x)[0]
        bad = numbers[:, 0] == 99
        e = torch.where(bad, torch.full_like(e, float('nan')), e)
        return e, -g.to(coord.dtype), torch.zeros_like(coord[..., 0])


def make_batch(sizes=(13, 12, 11), seed=1):
    rng = np.random.default_rng(seed)
    N = max(sizes)
    pad = np.zeros((len(sizes), N, 3))
    num = np.zeros((len(sizes), N), dtype=np.int64)
    for b, n in enumerate(sizes):
        pad[b, :n] = JMC23[:n] + 0.05 * rng.standard_normal((n, 3))
        num[b, :n] = 6
    return list(sizes), pad, num


def run(natoms, pad, num, **kw):
    opt = BatchOptimizer(ToyPotential(), pad, num, np.zeros(len(natoms)), natoms,
                         out=open(os.devnull, 'w'), **kw)
    return opt.run()


def converge_check():
    print('1. padded batch converges')
    natoms, pad, num = make_batch()
    out = run(natoms, pad, num, fmax=0.003, frms=0.002, max_steps=5000)
    check(out['converged'].all(), f"all converged (steps {out['steps'].tolist()})")
    check(np.all(out['fmax_eV_per_A'] <= 0.003), f"fmax {np.round(out['fmax_eV_per_A'], 5).tolist()} <= 0.003")
    padded = [(b, n) for b, n in enumerate(natoms) if n < pad.shape[1]]   # the largest molecule has no padding
    moved = any(np.abs(out['positions'][b, n:] - pad[b, n:]).max() > 0 for b, n in padded)
    check(not moved, f'padded atoms did not move ({len(padded)} padded molecule(s))')
    return out


def independence_check(ref):
    print('2. results independent of batch splitting and molecule order')
    natoms, pad, num = make_batch()
    out = run(natoms, pad, num, fmax=0.003, frms=0.002, max_steps=5000, batchsize_atoms=13)  # 1 molecule per call
    de = np.abs(out['energy_hartree'] - ref['energy_hartree']).max() * HARTREE2KCAL
    check(de < 1e-6, f'one molecule per model call: max |dE| {de:.1e} kcal/mol')
    order = [2, 0, 1]
    out2 = run([natoms[i] for i in order], pad[order], num[order], fmax=0.003, frms=0.002, max_steps=5000)
    de = np.abs(out2['energy_hartree'] - ref['energy_hartree'][order]).max() * HARTREE2KCAL
    check(de < 1e-6, f'molecules in another order: max |dE| {de:.1e} kcal/mol')


def unconverged_check():
    print('3. molecules that do not converge are kept')
    natoms, pad, num = make_batch()
    out = run(natoms, pad, num, fmax=1e-9, frms=1e-9, max_steps=20)
    check(len(out['converged']) == 3 and not out['converged'].any(), 'all 3 returned with converged=False')
    check(np.all(np.isfinite(out['energy_hartree'])), 'their last energies are reported')
    check(np.all(out['steps'] == 20), f"each took max_steps steps: {out['steps'].tolist()}")


def failure_check():
    print('4. a failing molecule does not stop the others')
    natoms, pad, num = make_batch()
    num[1, 0] = 99                                     # molecule 1 returns NaN energies
    out = run(natoms, pad, num, fmax=0.003, frms=0.002, max_steps=5000)
    check(out['errors'][1] == 'non-finite energy or forces' and not out['converged'][1],
          f"molecule 1 failed: {out['errors'][1]!r}")
    check(out['converged'][0] and out['converged'][2], 'molecules 0 and 2 still converged')


if __name__ == '__main__':
    print(f'torch {torch.__version__}, numpy {np.__version__}')
    ref = converge_check()
    independence_check(ref)
    unconverged_check()
    failure_check()
    print('\nRESULT:', 'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED')
    sys.exit(1 if FAILS else 0)

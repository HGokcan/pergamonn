"""Batching: the molecules of every input file go into the same calls, and the grouping
does not change the answer.

--calc instant evaluates every molecule of every input file in one call per model, sorted by
atom count (calc_instantaneous._batched); --calc opt optimizes them in one call per size
call (calc_optimization._buckets, which groups them to minimise padded atoms plus
CALL_OVERHEAD_ATOMS per call). Before that a run over 500 one-molecule
files meant 500 calls of one molecule each and the batched engine had nothing to batch.

Grouping molecules together must not move a number. padding_coords pads a call to its largest
molecule, so a molecule that sits next to a bigger one carries padded atoms the model has to
mask out exactly; and the optimizer's per-molecule state has to stay per molecule. The checks
here run the same input twice with different groupings and compare:

  1. single points (instant):      bit-identical
  2. unrestrained optimization:    bit-identical, one bucket or one per molecule
  3. restrained optimization:      within tolerance, not bit-identical -- the
     augmented-Lagrangian penalty rounds are a batch-level loop, so a molecule batched with
     stragglers gets more rounds than one optimized alone. The restraints are still held to
     ~1e-9 degrees either way; the molecules stop at marginally different points on the
     constraint surface. This is older than the batching change (two molecules in one SDF
     already shared the rounds), so it is checked, not called a failure.
  4. whatever the grouping, the results are grouped back per input file and one structure
     file is written per input file.

Model-free: a stand-in potential (a harmonic well per atom) stands in for the NNP, so this
suite needs no model file and runs in seconds. The inputs are written in a temporary folder:
molecules of deliberately different sizes, so the buckets actually differ.

Run from this folder:   python self_test_batching.py
"""
import contextlib
import io
import os
import pickle
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))

import numpy as np                                                       # noqa: E402
import torch                                                             # noqa: E402

from pergamonn.opt_tools import calc_instantaneous as ci                 # noqa: E402
from pergamonn.opt_tools import calc_optimization as co                  # noqa: E402

N_FAIL = 0
TOL_HARTREE = 1.0e-5      # restrained: the penalty rounds are shared inside a batch
TOL_DEV_DEG = 1.0e-2      # how far the restraint deviations of the two groupings may differ


def check(ok, text):
    global N_FAIL
    print(f'  {"PASS" if ok else "FAIL"} {text}', flush=True)
    N_FAIL += not ok
    return ok


# ---------------------------------------------------------------------------
# the stand-in potential: E = 0.001 * sum r^2 + 0.5 * sum Z + q, masked on the padding
# ---------------------------------------------------------------------------
class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, coord, numbers, charge, *rest):
        c = coord.float()
        mask = (numbers > 0).float()
        e = ((c ** 2).sum(-1) * mask).sum(-1) * 0.001 + (numbers.float() * mask).sum(-1) * 0.5
        return e + charge, -2.0e-3 * c * mask.unsqueeze(-1), torch.zeros_like(c[..., 0])


def patch(module):
    """A stand-in model and no element check, so no model file is needed."""
    module.load_engrad_fn = lambda key, dev='cpu', engine='AIMNET', lr=None: Toy()
    module.element_errors = lambda fn, numbers, key, charges=None, mults=None: [None] * len(numbers)
    module.mlip_registry.license_warning = lambda keys: None


# ---------------------------------------------------------------------------
# inputs of deliberately different sizes
# ---------------------------------------------------------------------------
XYZ = {
    'water.xyz': """3
water charge=0 mult=1
O   0.000000   0.000000   0.117300
H   0.000000   0.757200  -0.469200
H   0.000000  -0.757200  -0.469200
""",
    'methane.xyz': """5
methane charge=0 mult=1
C   0.000000   0.000000   0.000000
H   0.629118   0.629118   0.629118
H  -0.629118  -0.629118   0.629118
H  -0.629118   0.629118  -0.629118
H   0.629118  -0.629118  -0.629118
""",
    'ethanol.xyz': """9
ethanol charge=0 mult=1
C  -0.748000  -0.015000   0.024000
C   0.558000   0.420000  -0.561000
O   1.596000  -0.465000  -0.219000
H  -1.293000  -0.692000  -0.640000
H  -1.413000   0.850000   0.065000
H  -0.605000  -0.501000   0.991000
H   0.440000   0.515000  -1.649000
H   0.880000   1.409000  -0.205000
H   2.456000  -0.093000  -0.567000
""",
    'acetate.xyz': """7
acetate charge=-1 mult=1
C  -0.000000   0.000000   0.000000
C   1.520000   0.000000   0.000000
O   2.150000   1.090000   0.000000
O   2.150000  -1.090000   0.000000
H  -0.400000   1.020000   0.000000
H  -0.400000  -0.510000   0.880000
H  -0.400000  -0.510000  -0.880000
""",
}


def write_inputs(folder):
    """The XYZ inputs, and the same molecules as one multi-molecule SDF.

    The SDF is built from the XYZ files with RDKit bond perception, so both formats hold the
    same geometries and the two paths are comparable. It goes in a folder of its own: a
    folder holding both formats is read as SDF (pergamonn.utilities.mol_input), which is the
    documented behaviour and not what this suite wants to exercise here.
    """
    os.makedirs(folder, exist_ok=True)
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdDetermineBonds
    RDLogger.DisableLog('rdApp.*')
    mols = []
    for name, text in XYZ.items():
        with open(os.path.join(folder, name), 'w') as fh:
            fh.write(text)
        mol = Chem.MolFromXYZBlock(text)
        charge = -1 if 'charge=-1' in text else 0
        rdDetermineBonds.DetermineBonds(mol, charge=charge)
        mol.SetProp('_Name', os.path.splitext(name)[0])
        mols.append(mol)
    RDLogger.EnableLog('rdApp.*')
    sdf_dir = os.path.join(os.path.dirname(folder), 'sdf_files')
    os.makedirs(sdf_dir, exist_ok=True)
    sdf = os.path.join(sdf_dir, 'all.sdf')
    with Chem.SDWriter(sdf) as w:
        for mol in mols:
            w.write(mol)
    return sdf


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------
def run(module, folder, out, **cfg):
    """One calculation with the stand-in potential; returns the results dict."""
    patch(module)
    base = {'in_path': os.path.dirname(folder), 'in_dir': os.path.basename(folder),
            'out_path': os.path.dirname(folder), 'out_dir': out, 'model_name': 'wb97m',
            'overwrite_pickle': True, 'check_structures': False}
    base.update(cfg)
    runner = (ci.calc_instantaneous if module is ci else co.calc_optimization)
    with contextlib.redirect_stdout(io.StringIO()):
        return runner(config_dict=base, config_file=os.path.join(folder, 'x.yaml')).run()


def molecules_of(results):
    """[(file stem, molecule key, values)] of a results dict, without the run's own records."""
    return [(f, m, d) for f, mols in results.items() if not f.startswith(('_', 'tim'))
            for m, d in mols.items()]


def energies(results, label):
    return {(f, m): d.get(f'E_{label}_hartrees') for f, m, d in molecules_of(results)}


# ---------------------------------------------------------------------------
def instant_check(folder):
    print('1. single points: sorting by atom count moves nothing')
    a = run(ci, folder, 'inst_sorted')
    # the unsorted reference: the same call without _batched's sort
    plain = ci.calc_instantaneous._batched

    def unsorted(self, mols, engrad_fn, engine, mults, charges):
        # the same signature as _batched, charges included: the reference has to hand the
        # model the same charges, or it would not be the same calculation
        if not mols:
            return None
        return ci.compute_properties(mols, engrad_fn, engine=engine,
                                     batchsize_atoms=self.settings.batchsize_atoms,
                                     mults=mults, charges=charges)
    ci.calc_instantaneous._batched = unsorted
    try:
        b = run(ci, folder, 'inst_unsorted')
    finally:
        ci.calc_instantaneous._batched = plain
    ea, eb = energies(a, 'wb97m_gas'), energies(b, 'wb97m_gas')
    check(set(ea) == set(eb) and len(ea) == len(XYZ),
          f'{len(ea)} molecule(s) in both runs, same keys')
    worst = max(abs(ea[k] - eb[k]) for k in ea)
    check(worst == 0.0, f'sorted and unsorted energies are bit-identical (max |dE| {worst:.1e})')


LIGANDS = os.path.join(HERE, '..', 'lcse', 'input_files')      # molecules with real torsions


def copy_ligands(folder):
    """The two ligand SDFs of the lcse suite, for the restrained check.

    water, methane, ethanol and acetate have no rotatable torsion between them (every heavy
    neighbour is terminal), so a restrained run over them restrains nothing and would pass
    the check without exercising it. test/restrained_optimization reads the same files.
    """
    os.makedirs(folder, exist_ok=True)
    got = []
    for name in ('jmc_23.sdf', 'lig_test.sdf'):
        src = os.path.join(LIGANDS, name)
        if os.path.isfile(src):
            shutil.copy(src, os.path.join(folder, name))
            got.append(name)
    return got


def opt_check(folder, restrain, label):
    print(f'{2 if not restrain else 3}. {label}: one bucket or one per molecule moves '
          f'{"nothing" if not restrain else "almost nothing"}')
    overhead = co.CALL_OVERHEAD_ATOMS
    try:
        # Deliberately few steps. The stand-in potential is a harmonic well per atom, so
        # its only minimum is every atom at the origin: left to run, a restrained
        # optimization pulls the molecule into a collapsed geometry where the torsions stop
        # meaning anything and the deviations grow instead of shrinking. The point of this
        # check is that the two groupings do the same thing, not that a toy potential
        # converges, so both runs take the same few steps from the same start.
        steps = {'max_iter': 3, 'opt_steps': 20}
        # a call that costs everything makes one bucket of the run; a call that costs
        # nothing makes every molecule its own bucket (no padding at all)
        co.CALL_OVERHEAD_ATOMS = 10 ** 9
        a = run(co, folder, f'opt_one_{int(restrain)}', restrain=restrain, **steps)
        co.CALL_OVERHEAD_ATOMS = 0
        b = run(co, folder, f'opt_many_{int(restrain)}', restrain=restrain, **steps)
    finally:
        co.CALL_OVERHEAD_ATOMS = overhead
    ea, eb = energies(a, 'wb97m_gas'), energies(b, 'wb97m_gas')
    worst = max(abs(ea[k] - eb[k]) for k in ea)
    if restrain:
        check(worst < TOL_HARTREE,
              f'one bucket and one bucket per size agree to {worst:.1e} hartree '
              f'(< {TOL_HARTREE:.0e}; the penalty rounds are shared inside a batch)')
        dev = {(f, m): d[k] for f, m, d in molecules_of(a) for k in d
               if k.startswith('restraint_max_dev_') and d[k] is not None}
        dev_b = {(f, m): d[k] for f, m, d in molecules_of(b) for k in d
                 if k.startswith('restraint_max_dev_') and d[k] is not None}
        if dev and set(dev) == set(dev_b):
            gap = max(abs(dev[k] - dev_b[k]) for k in dev)
            check(gap < TOL_DEV_DEG,
                  f'the restraint deviations agree between the two groupings to {gap:.1e} deg '
                  f'(< {TOL_DEV_DEG}); the deviations themselves are {max(dev.values()):.2e} deg '
                  f'at most, which these few steps have not driven down')
        else:
            check(False, 'the restraint deviations were not reported for the same molecules '
                         'in both groupings')
        n_t = sum(len(d.get('constrained_dih') or []) for _, _, d in molecules_of(a))
        check(n_t > 0, f'{n_t} torsion(s) were restrained across the run')
    else:
        check(worst == 0.0, f'one bucket and one bucket per size are bit-identical '
                            f'(max |dE| {worst:.1e})')
    conv_a = {k: d.get('Converged_wb97m_gas') for k, _, d in
              [((f, m), None, d) for f, m, d in molecules_of(a)]}
    conv_b = {k: d.get('Converged_wb97m_gas') for k, _, d in
              [((f, m), None, d) for f, m, d in molecules_of(b)]}
    check(conv_a == conv_b, 'the same molecules converged in both groupings')


def _fake(n):
    """A molecule with n atoms and nothing else: _buckets only reads the atom count."""
    from rdkit import Chem
    m = Chem.RWMol()
    for _ in range(n):
        m.AddAtom(Chem.Atom(6))
    return m.GetMol()


def _cost(partition, limit, overhead):
    """What a partition costs: padded atoms plus one overhead per model call."""
    total = 0.0
    for bucket in partition:
        width, count = max(bucket), len(bucket)
        per_call = max(1, limit // width)
        total += count * width + overhead * (-(-count // per_call))
    return total


def _cheapest(sizes, limit, overhead):
    """The cheapest partition, by trying every one of them (sorted, contiguous runs)."""
    import itertools
    s = sorted(sizes)
    n = len(s)
    best, arg = None, None
    for cuts in itertools.chain.from_iterable(
            itertools.combinations(range(1, n), k) for k in range(n)):
        partition, prev = [], 0
        for c in list(cuts) + [n]:
            partition.append(s[prev:c])
            prev = c
        value = _cost(partition, limit, overhead)
        if best is None or value < best - 1e-9:
            best, arg = value, partition
    return best, arg


def buckets_check(folder):
    print('4. the buckets themselves: the partition is the cheapest one')
    limit = 24576
    calc = co.calc_optimization.__new__(co.calc_optimization)
    calc.settings = type('S', (), {'batchsize_atoms': limit})()

    def buckets(sizes):
        mols = [_fake(n) for n in sizes]
        got = calc._buckets(mols, list(range(len(mols))))
        return [[mols[i].GetNumAtoms() for i in b] for b in got]

    # against brute force, with the shipped overhead: the dynamic program has to find the
    # optimum, not something close to it
    for sizes in ([3, 5, 7, 9], [3, 10, 30, 100], [20, 22, 25, 28, 45],
                  [3] * 8 + [150], [5] * 20 + [30], [7], [40, 41]):
        got = buckets(sizes)
        best, arg = _cheapest(sizes, limit, co.CALL_OVERHEAD_ATOMS)
        mine = _cost(got, limit, co.CALL_OVERHEAD_ATOMS)
        label = (str(sizes) if len(sizes) < 8
                 else f'{sizes[0]} x {len(sizes) - 1} + {sizes[-1]}')
        ok = abs(mine - best) < 1e-9
        check(ok, f'{label} -> {[len(b) for b in got]}: cost {mine:.0f}, '
                  f'cheapest {best:.0f}' + ('' if ok else f' ({arg})'))

    # the two cases a size ratio cannot get right, because it cannot see how many molecules
    # a bucket holds: one small molecule next to a medium one is worth grouping, twenty are not
    check(buckets([5, 30]) == [[5, 30]],
          'one small molecule and one medium one: grouped (the padding costs less than a '
          'second call)')
    check(buckets([5] * 20 + [30]) == [[5] * 20, [30]],
          'twenty small molecules and one medium one: split (the padding no longer does)')
    check(calc._buckets([], []) == [], 'no molecule to optimize: no bucket')

    # and what the call overhead itself does, which is the only thing to tune
    overhead = co.CALL_OVERHEAD_ATOMS
    try:
        co.CALL_OVERHEAD_ATOMS = 0
        check(buckets([3, 10, 30, 100]) == [[3], [10], [30], [100]],
              'a call that costs nothing: no padding at all, one bucket per molecule')
        co.CALL_OVERHEAD_ATOMS = 10 ** 9
        check(buckets([3, 10, 30, 100]) == [[3, 10, 30, 100]],
              'a call that costs everything: one bucket')
    finally:
        co.CALL_OVERHEAD_ATOMS = overhead


def grouping_check(folder, sdf):
    print('5. the output does not depend on the grouping')
    out = 'opt_files'
    res = run(co, folder, out, restrain=False, max_iter=1, opt_steps=5)
    savedir = os.path.join(os.path.dirname(folder), out)
    files = sorted(f for f in os.listdir(savedir) if f.endswith('.xyz'))
    check(len(files) == len(XYZ),
          f'one structure file per input file ({len(files)}): {files}')
    stems = {f for f, _, _ in molecules_of(res)}
    check(stems == {os.path.splitext(n)[0] for n in XYZ},
          f'the results are grouped by input file: {sorted(stems)}')
    run_meta = res['_run']['inputs']
    check(set(run_meta) == set(XYZ),
          f'the _run metadata names every input file ({len(run_meta)})')
    # the same molecules as one SDF: one file in, one file out, same molecules in it
    sdf_res = run(co, os.path.dirname(sdf), 'opt_sdf', restrain=False,
                  max_iter=1, opt_steps=5)
    got = sorted(m for _, m, _ in molecules_of(sdf_res))
    check(got == sorted(os.path.splitext(n)[0] for n in XYZ),
          f'one SDF of the same molecules: {got}')


def main():
    folder = os.path.join(tempfile.mkdtemp(prefix='pergamonn_batching_'), 'input_files')
    try:
        sdf = write_inputs(folder)
        instant_check(folder)
        opt_check(folder, False, 'unrestrained optimization')
        ligands = os.path.join(os.path.dirname(folder), 'ligands')
        names = copy_ligands(ligands)
        if names:
            opt_check(ligands, True, 'restrained optimization')
        else:
            print('3. restrained optimization: skipped, '
                  f'{os.path.relpath(LIGANDS, HERE)} not found')
        buckets_check(folder)
        grouping_check(folder, sdf)
    finally:
        shutil.rmtree(os.path.dirname(folder), ignore_errors=True)
    print(f'\nSUMMARY: {N_FAIL} failed check(s)')
    print('ALL PASSED' if not N_FAIL else 'FAILED')
    sys.exit(1 if N_FAIL else 0)


if __name__ == '__main__':
    main()

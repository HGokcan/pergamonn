"""Compare the batched optimizer with ASE on the same runs (local or restrained).

    python compare_engines.py [TEST_DIR] [--kind restrained|local] [--tol-kcal 0.1]
                              [--tol-rmsd 0.1] [--json engine_comparison.json]
                              [--tests NAME ...]   (default: every <name>_ase.yaml in TEST_DIR)

TEST_DIR (the folder of a test suite; no default when this script is in test/) holds pairs of runs made by a test runner:
<name>/ (engine: batched) and <name>_ase/ (engine: ase), same molecules and models, and the
same restraints for --kind restrained. --kind local compares local (unrestrained) runs, whose
structures are <stem>_local_min*.sdf in the output folder and which have no restrained
coordinates;
--kind restrained (default) uses <stem>_restrained_min*.sdf of the output folder.

For every molecule and model of every pair:
  dE      E(batched) - E(ASE), kcal/mol (NNP energies at the two restrained minima;
          negative = the batched run ended lower)
  RMSD    between the two final structures after optimal superposition, heavy atoms, A
          (all-atom RMSD is also written: it includes free rotations of methyl / OH / NH
          hydrogens on flat parts of the surface, which say little about the restraint)
  dev     largest deviation of the restrained coordinates from their targets in each
          run (deg or A): ASE holds them exactly, batched within restrain_tol_*
  Converged flags and errors of both runs, and the wall time of each run (from the
  runner's .last_run_summary.tsv, if present)
A row is OK when both runs converged, |dE| <= --tol-kcal and RMSD <= --tol-rmsd.
error_mol_* pairs are listed for information only (the original ASE run failed on that
molecule); they do not count in the summary or the exit code.

Writes the table to the terminal and, for the dashboard, to TEST_DIR/engine_comparison.json.
Exit code 1 if a row is not OK or a pair cannot be compared.
"""
import argparse
import glob
import json
import pickle
import os
import sys
from datetime import datetime

import numpy as np

# the package itself, for pergamonn.utilities.units (one source for every conversion);
# this script sits in test/, so the package is one level up
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pergamonn.utilities.units import HARTREE2KCAL
HERE = os.path.dirname(os.path.abspath(__file__))


# the run's own records in a results pickle, not input files: 'timings' holds the
# benchmark table, '_run' what was read from every input file (charges, multiplicities,
# the molecules that were dropped) -- pergamonn.utilities.mol_input.RUN_KEY
SKIP_KEYS = ('timings', '_run')


def read_sdf(path):
    """{title: ((n,3) coordinates, (n,) heavy-atom mask)} from a V2000 SDF (no RDKit needed)."""
    out, lines, i = {}, open(path).read().split('\n'), 0
    while i + 3 < len(lines):
        title, counts = lines[i].strip(), lines[i + 3]
        if not counts.strip():
            break
        n = int(counts[:3])
        block = lines[i + 4:i + 4 + n]
        xyz = np.array([[float(l[0:10]), float(l[10:20]), float(l[20:30])] for l in block])
        heavy = np.array([l[31:34].strip() != 'H' for l in block])
        out.setdefault(title, (xyz, heavy))
        while i < len(lines) and lines[i].strip() != '$$$$':
            i += 1
        i += 1
    return out


def rmsd(a, b):
    """RMSD after optimal superposition (Kabsch)."""
    a, b = a - a.mean(0), b - b.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    s[-1] *= np.sign(np.linalg.det(u @ vt))
    return float(np.sqrt(max((a ** 2).sum() + (b ** 2).sum() - 2 * s.sum(), 0.0) / len(a)))


def model_labels(mol):
    return [k[2:-9] for k in mol if k.startswith('E_') and k.endswith('_hartrees') and k != 'E_std_hartrees']


def sdf_suffix(label):
    """b973c_gas -> '', b973c_gas_2 -> '_2' (file suffix of the structures of that model)."""
    last = label.rsplit('_', 1)[-1]
    return '_' + last if last.isdigit() else ''


def structures(run_dir, stem, label, cache, kind='restrained'):
    # every output of a run is in its output folder itself (pergamonn/utilities/paths.py)
    tail = '_local_min' if kind == 'local' else '_restrained_min'
    path = os.path.join(run_dir, f'{stem}{tail}{sdf_suffix(label)}.sdf')
    if path not in cache:
        cache[path] = read_sdf(path) if os.path.isfile(path) else {}
    return cache[path]


def seconds(test_dir):
    out = {}
    tsv = os.path.join(test_dir, '.last_run_summary.tsv')
    if os.path.isfile(tsv):
        for line in open(tsv):
            p = line.rstrip('\n').split('\t')
            if len(p) >= 3 and p[1].isdigit() and p[0] in ('PASS', 'FAIL'):
                out[p[2][:-5] if p[2].endswith('.yaml') else p[2]] = int(p[1])
    return out


def num(v):
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else v


def compare_pair(test_dir, name, tol_e, tol_r, kind='restrained'):
    bdir, adir = os.path.join(test_dir, name), os.path.join(test_dir, name + '_ase')
    bj, aj = os.path.join(bdir, name + '.pkl'), os.path.join(adir, name + '_ase.pkl')
    missing = [p for p in (bj, aj) if not os.path.isfile(p)]
    if missing:
        return None, 'not compared: missing ' + ', '.join(os.path.relpath(p, test_dir) for p in missing)
    with open(bj, 'rb') as fb, open(aj, 'rb') as fa:
        b, a = pickle.load(fb), pickle.load(fa)
    b = {k: v for k, v in b.items() if k not in SKIP_KEYS}             # not input files
    a = {k: v for k, v in a.items() if k not in SKIP_KEYS}
    rows, cache = [], {}
    for stem in sorted(set(b) | set(a)):
        for title in list(dict.fromkeys(list(b.get(stem, {})) + list(a.get(stem, {})))):
            mb, ma = b.get(stem, {}).get(title, {}), a.get(stem, {}).get(title, {})
            for lab in dict.fromkeys(model_labels(mb) + model_labels(ma)):
                eb, ea = num(mb.get(f'E_{lab}_hartrees')), num(ma.get(f'E_{lab}_hartrees'))
                unit = next((k.rsplit('_', 1)[1] for k in list(mb) + list(ma)
                             if k.startswith(f'restraint_max_dev_{lab}_')), '')
                xb = structures(bdir, stem, lab, cache, kind).get(title)
                xa = structures(adir, stem, lab, cache, kind).get(title)
                r = r_all = None
                if xb is not None and xa is not None and len(xb[0]) == len(xa[0]):
                    r_all = rmsd(xb[0], xa[0])
                    r = rmsd(xb[0][xb[1]], xa[0][xb[1]])        # heavy atoms
                de = (eb - ea) * HARTREE2KCAL if eb is not None and ea is not None else None
                cb, ca = bool(mb.get(f'Converged_{lab}')), bool(ma.get(f'Converged_{lab}'))
                why = [w for w, bad in (
                    ('batched not converged', not cb), ('ASE not converged', not ca),
                    ('energy missing', de is None), (f'|dE| > {tol_e} kcal/mol', de is not None and abs(de) > tol_e),
                    ('structure missing', r is None), (f'RMSD > {tol_r} A', r is not None and r > tol_r)) if bad]
                ok = not why
                rows.append({
                    'file': stem, 'molecule': title, 'model': lab,
                    'E_batched_hartree': eb, 'E_ase_hartree': ea, 'dE_kcal': de, 'rmsd_A': r,
                    'rmsd_all_A': r_all,
                    'dev_batched': num(mb.get(f'restraint_max_dev_{lab}_{unit}')),
                    'dev_ase': num(ma.get(f'restraint_max_dev_{lab}_{unit}')), 'dev_unit': unit,
                    'converged_batched': cb, 'converged_ase': ca,
                    'error_batched': mb.get(f'error_{lab}'), 'error_ase': ma.get(f'error_{lab}'),
                    'n_restraints': len(mb.get('constrained_dih') or mb.get('constrained_ang')
                                        or mb.get('constrained_bond') or []),
                    'ok': bool(ok), 'why': '; '.join(why)})
    return rows, None


def fmt(v, f):
    w = ''.join(ch for ch in f.split('.')[0] if ch.isdigit())
    return format('-', f'>{w}') if v is None and w else ('-' if v is None else format(v, f))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('test_dir', help='the test suite folder with the run pairs')
    ap.add_argument('--kind', choices=('restrained', 'local'), default='restrained',
                    help='which runs to compare: restrained (default) or local')
    ap.add_argument('--tol-kcal', type=float, default=0.1, help='|dE| tolerance, kcal/mol (default 0.1)')
    ap.add_argument('--tol-rmsd', type=float, default=0.1, help='RMSD tolerance, A (default 0.1)')
    ap.add_argument('--json', default='engine_comparison.json', help='output file inside test_dir')
    ap.add_argument('--tests', nargs='*', help='batched test names to compare (the runner passes the pairs it ran)')
    a = ap.parse_args()

    names = a.tests or sorted(os.path.basename(p)[:-9] for p in glob.glob(os.path.join(a.test_dir, '*_ase.yaml')))
    secs = seconds(a.test_dir)
    tests, failed = [], False
    print(f'batched vs ASE, {a.kind} optimization   (dE = E_batched - E_ASE; OK: both converged, '
          f'|dE| <= {a.tol_kcal} kcal/mol, RMSD <= {a.tol_rmsd} A)')
    for name in names:
        rows, why = compare_pair(a.test_dir, name, a.tol_kcal, a.tol_rmsd, a.kind)
        info = name.startswith('error_mol')
        t = {'test': name, 'seconds_batched': secs.get(name), 'seconds_ase': secs.get(name + '_ase'),
             'rows': rows or [], 'note': why, 'info': info}
        tests.append(t)
        print(f'\n{name}{"   (information only)" if info else ""}   time batched {fmt(t["seconds_batched"], "d")} s, ASE {fmt(t["seconds_ase"], "d")} s')
        if why:
            print('    ' + why)
            failed |= not info
            continue
        print(f'    {"molecule":<30} {"model":<14} {"dE kcal/mol":>11} {"RMSD A":>8} {"all-atom":>8} '
              f'{"dev batched":>12} {"dev ASE":>10}  conv b/a   result')
        for r in rows:
            print(f'    {(r["file"] + "/" + r["molecule"])[:30]:<30} {r["model"]:<14} {fmt(r["dE_kcal"], "11.4f")} '
                  f'{fmt(r["rmsd_A"], "8.4f")} {fmt(r["rmsd_all_A"], "8.4f")} {fmt(r["dev_batched"], "12.1e")} {fmt(r["dev_ase"], "10.1e")}  '
                  f'{str(r["converged_batched"])[0]}/{str(r["converged_ase"])[0]}        '
                  f'{"OK" if r["ok"] else "CHECK (" + r["why"] + ")"}'
                  + (f'  batched error: {r["error_batched"]}' if r['error_batched'] else '')
                  + (f'  ASE error: {r["error_ase"]}' if r['error_ase'] else ''))
            failed |= not (r['ok'] or info)

    allrows = [r for t in tests if not t['info'] for r in t['rows']]
    de = [abs(r['dE_kcal']) for r in allrows if r['dE_kcal'] is not None]
    rm = [r['rmsd_A'] for r in allrows if r['rmsd_A'] is not None]
    tb = sum(t['seconds_batched'] or 0 for t in tests if t['rows'] and not t['info'])
    ta = sum(t['seconds_ase'] or 0 for t in tests if t['rows'] and not t['info'])
    summary = {
        'n_tests': sum(not t['info'] for t in tests),
        'n_compared': sum(bool(t['rows']) for t in tests if not t['info']),
        'n_rows': len(allrows), 'n_ok': sum(r['ok'] for r in allrows),
        'max_abs_dE_kcal': max(de) if de else None, 'mean_abs_dE_kcal': float(np.mean(de)) if de else None,
        'max_rmsd_A': max(rm) if rm else None, 'mean_rmsd_A': float(np.mean(rm)) if rm else None,
        'batched_lower': sum(r['dE_kcal'] < 0 for r in allrows if r['dE_kcal'] is not None),
        'seconds_batched': tb, 'seconds_ase': ta, 'kind': a.kind,
        'tol_kcal': a.tol_kcal, 'tol_rmsd': a.tol_rmsd}
    print(f'\nSUMMARY: {summary["n_ok"]}/{summary["n_rows"]} OK over {summary["n_compared"]}/{summary["n_tests"]} test pairs; '
          f'max |dE| {fmt(summary["max_abs_dE_kcal"], ".4f")} kcal/mol, max RMSD {fmt(summary["max_rmsd_A"], ".4f")} A; '
          f'time batched {tb} s, ASE {ta} s')
    out = {'generated': datetime.now().astimezone().isoformat(timespec='seconds'),
           'summary': summary, 'tests': tests}
    with open(os.path.join(a.test_dir, a.json), 'w') as fh:
        json.dump(out, fh, indent=1)
    print(f'written: {os.path.join(a.test_dir, a.json)}')
    return 1 if failed or not allrows else 0


if __name__ == '__main__':
    sys.exit(main())

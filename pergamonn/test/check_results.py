"""Result checks of PERGAMONN test runs (instant, opt, pes); run from a suite folder.

    python ../check_results.py --calc instant|opt|pes --tests NAME [NAME ...]

NAME is a YAML stem (NAME.yaml in the current folder). The settings come from the YAML, the
results from the output folder of the YAML (out_path/out_dir, defaulting to its own stem
next to it). Checks (no comparison with earlier runs):

  all     every input molecule is in the JSON (nothing dropped); no error_* / error entries
  instant every E_<label>_hartrees is a finite number; AIMNet2 charges sum to the molecular
          charge (+-0.02 e); with do_qbc: the gas ensemble = mean of the 4 members and
          Egas_std = their std; with compute_solvation: E_solvation = E(CPCM) - E(gas) and < 0
          for these neutral polar molecules
  opt     every model converged with fmax <= the YAML fmax; energies finite; restrained runs:
          every restrained coordinate within restrain_tol_deg / restrain_tol_bond of its target
          (ASE: within 100 x epsilon of the target, as FixInternals holds it)
  pes     every grid point converged; restraint deviation within the tolerance at every point;
          dE_kcal >= 0 with 0 at the reported minimum; with pes_preopt / pes_start: lowest the
          highest point < 30 kcal/mol (no jump into another conformer of the CF3 rotors)
"""
import argparse
import glob
import pickle
import math
import os
import sys

import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from pergamonn.utilities import paths as pth          # noqa: E402

N_FAIL = 0


# the run's own records in a results pickle, not input files: 'timings' holds the
# benchmark table, '_run' what was read from every input file (charges, multiplicities,
# the molecules that were dropped) -- pergamonn.utilities.mol_input.RUN_KEY
SKIP_KEYS = ('timings', '_run')


def check(ok, msg):
    global N_FAIL
    print(f'  {"PASS" if ok else "FAIL"} {msg}', flush=True)
    N_FAIL += not ok
    return ok


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def folders(name, cfg):
    """(input folder, output folder) of NAME.yaml, as every --calc resolves them."""
    return pth.resolve_io(cfg.get('in_path', cfg.get('inp_path')), cfg.get('in_dir', cfg.get('inp_dir')), cfg.get('out_path'),
                          cfg.get('out_dir'), config_file=os.path.abspath(f'{name}.yaml'))


def input_counts(name, cfg, run=None):
    """{file stem: how many molecules the results should hold} for the inputs of a YAML.

    An SDF holds one molecule per '$$$$'; an XYZ file holds exactly one; a .smi holds one
    per row, not counting blank lines and '#' comments. Molecules the run
    dropped (the electron-parity check, an entry RDKit cannot read) are subtracted, from the
    '_run' metadata of the pickle: a drop is reported and recorded, not silent, so the count
    still has to add up.
    """
    indir = folders(name, cfg)[0]
    named = cfg.get('in_mol') or cfg.get('in_sdf')          # in_sdf: the old name of in_mol
    if named:
        files = [pth.input_file(indir, f.strip())
                 for f in (named if isinstance(named, list) else str(named).split(','))
                 if str(f).strip()]
    else:
        files = (sorted(glob.glob(os.path.join(indir, '*.sdf')))
                 or sorted(glob.glob(os.path.join(indir, '*.xyz')))
                 or sorted(glob.glob(os.path.join(indir, '*.smi'))))
    dropped = {f: len(v.get('dropped') or [])
               for f, v in ((run or {}).get('inputs') or {}).items()}
    out = {}
    for f in files:
        base = os.path.basename(f)
        if base.lower().endswith('.xyz'):
            n = 1
        elif base.lower().endswith('.smi'):
            # one molecule per row; blank lines and '#' comments are not rows
            with open(f) as fh:
                n = sum(1 for l in fh if l.strip() and not l.lstrip().startswith('#'))
        else:
            with open(f) as fh:
                n = sum(1 for l in fh if l.strip() == '$$$$')
        out[os.path.splitext(base)[0]] = n - dropped.get(base, 0)
    return out


def load(name):
    cfg = yaml.safe_load(open(f'{name}.yaml')) or {}
    # pickle_out is the results file; json_out is its old key name
    path = os.path.join(folders(name, cfg)[1],
                        cfg.get('pickle_out') or cfg.get('json_out', ''))
    if not os.path.isfile(path):
        check(False, f'{name}: results file {path} not found')
        return cfg, None, {}
    with open(path, 'rb') as fh:
        data = pickle.load(fh)
    # timings and _run are the run's own records, not input files
    return (cfg, {k: v for k, v in data.items() if k not in SKIP_KEYS},
            data.get('_run') or {})


def expects_errors(name):
    """An expect_warning_* test runs something the code is meant to warn about, so an error_*
    entry is a result rather than a failure and the entries that carry one are exempt from the
    checks below. Allowed, not required: a warning can also be a molecule dropped while the
    input was read (the parity check), which leaves no entry at all -- the count check above
    is what covers that one. The run still has to finish, and the runner checks the warning
    itself is in the log."""
    return os.path.basename(name).startswith('expect_warning_')


def common(name, cfg, data, run=None):
    counts = input_counts(name, cfg, run)
    for stem, n in counts.items():
        got = len(data.get(stem, {}))
        check(got == n, f'{name}: {stem}: {got}/{n} input molecules in the results (nothing dropped)')
    bad = [(f'{stem}/{key}', k) for stem, mols in data.items() for key, d in mols.items()
           for k in d if k.startswith('error')]
    if expects_errors(name):
        check(True, f'{name}: {len(bad)} expected error entr(y/ies)'
                    + (f': {bad}' if bad else ' (the warning was a drop while reading)'))
    else:
        check(not bad, f'{name}: no errors' + (f': {bad}' if bad else ''))


# ---------------------------------------------------------------------------
def instant(name, cfg, data):
    for stem, mols in data.items():
        for key, d in mols.items():
            # a molecule the models refused has a reason instead of energies, and in an
            # expect_warning_* test that is the point of the test
            if expects_errors(name) and any(k.startswith('error') for k in d):
                check(True, f'{name}: {key}: refused, with the reason in the results')
                continue
            e = {k: v for k, v in d.items() if k.startswith('E_') and k.endswith('_hartrees')}
            check(e and all(finite(v) for v in e.values()),
                  f'{name}: {key}: {len(e)} energies, all finite')
            # the atomic charges sum to the charge of the molecule, which is not always 0:
            # the results carry it, and older pickles that do not held neutral molecules
            total = d.get('charge', 0) or 0
            for k, q in d.items():
                if k.startswith('atomic_charges_') and q:
                    check(abs(sum(q) - total) < 0.02,
                          f'{name}: {key}: {k} sum {sum(q):+.4f} e (charge {total:+d})')
            members = sorted(k for k in e if k[:-len('_hartrees')].rsplit('_', 1)[-1].isdigit())
            if cfg.get('do_qbc') and len(members) == 4:
                ens = members[0].rsplit('_', 2)[0] + '_hartrees'
                vals = [e[m] for m in members]
                mean = sum(vals) / 4
                std = math.sqrt(sum((v - mean) ** 2 for v in vals) / 4)
                check(ens in e and abs(e[ens] - mean) < 1e-9,
                      f'{name}: {key}: gas ensemble = mean of the 4 QBC members')
                check(abs(d.get('Egas_std_hartrees', -1) - std) < 1e-12,
                      f'{name}: {key}: Egas_std {d.get("Egas_std_kcal", float("nan")):.3f} kcal/mol = '
                      f'std of the 4 members')
            if cfg.get('compute_solvation'):
                gas = [v for k, v in e.items() if k.endswith('_gas_hartrees')]
                sol = [v for k, v in e.items() if 'cpcm' in k]
                es = d.get('E_solvation_hartrees')
                check(len(gas) == 1 and len(sol) == 1 and finite(es) and abs(es - (sol[0] - gas[0])) < 1e-12
                      and es < 0,
                      f'{name}: {key}: E_solvation = E(CPCM) - E(gas) = {d.get("E_solvation_kcal", float("nan")):.2f} '
                      f'kcal/mol (< 0)')


def opt(name, cfg, data):
    fmax = float(cfg.get('fmax', 0.003))
    # engine is the current key, restrain_engine the old one (both are read by the settings)
    ase = str(cfg.get('engine', cfg.get('restrain_engine', 'batched'))).lower() == 'ase'
    for stem, mols in data.items():
        for key, d in mols.items():
            conv = {k: v for k, v in d.items() if k.startswith('Converged_')}
            check(conv and all(conv.values()), f'{name}: {key}: converged ({", ".join(conv) or "none"})')
            for k, v in d.items():
                if k.startswith('fmax_') and not ase:
                    check(finite(v) and v <= fmax * 1.0001, f'{name}: {key}: {k} {v:.5f} <= {fmax}')
                if k.startswith('E_') and k.endswith('_hartrees'):
                    check(finite(v), f'{name}: {key}: {k} finite')
            if cfg.get('restrain'):
                devs = {k: v for k, v in d.items() if k.startswith('restraint_max_dev_')}
                for k, v in devs.items():
                    unit = k.rsplit('_', 1)[-1]
                    tol = (float(cfg.get('restrain_tol_bond', 1e-4)) if unit == 'A'
                           else float(cfg.get('restrain_tol_deg', 0.01)))
                    if ase:
                        tol = max(tol, 100 * float(cfg.get('epsilon', 1e-7)))
                    n = sum(len(d.get(c, [])) for c in d if c.startswith('constrained_') and not c.endswith('values'))
                    if v is None:
                        check(n == 0, f'{name}: {key}: no restrained coordinate (none found)')
                    else:
                        check(v <= tol, f'{name}: {key}: {n} restrained coordinate(s) within {v:.1e} {unit} '
                                        f'(tolerance {tol:g})')


def pes(name, cfg, data):
    for stem, mols in data.items():
        for key, b in mols.items():
            unit = b.get('scan', {}).get('unit', '')
            tol = float(cfg.get('restrain_tol_bond', 1e-4)) if unit == 'A' else float(cfg.get('restrain_tol_deg', 0.01))
            for label, r in (b.get('results') or {}).items():
                conv = r.get('Converged', [])
                check(conv and all(conv), f'{name}: {key}: {label}: {sum(map(bool, conv))}/{len(conv)} points converged')
                dev = [x for x in r.get(f'restraint_max_dev_{unit}', []) if x is not None]
                check(dev and max(dev) <= tol, f'{name}: {key}: {label}: scan coordinates within '
                                               f'{max(dev) if dev else float("nan"):.1e} {unit} (tolerance {tol:g})')
                de = [x for x in r.get('dE_kcal', []) if x is not None]
                check(de and min(de) >= -1e-9 and abs(min(de)) < 1e-9,
                      f'{name}: {key}: {label}: dE_kcal >= 0, 0 at the minimum {(r.get("minimum") or {}).get("values")}')
                if unit == 'deg' and de:
                    check(max(de) < 30, f'{name}: {key}: {label}: highest point {max(de):.2f} kcal/mol (< 30)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--calc', required=True, choices=['instant', 'opt', 'pes'])
    ap.add_argument('--tests', nargs='+', required=True)
    a = ap.parse_args()
    fn = {'instant': instant, 'opt': opt, 'pes': pes}[a.calc]
    for name in a.tests:
        print(name)
        cfg, data, run = load(name)
        if data is None:
            continue
        common(name, cfg, data, run)
        fn(name, cfg, data)
    print(f'SUMMARY: {len(a.tests)} test(s) checked, {N_FAIL} failed check(s)')
    sys.exit(1 if N_FAIL else 0)


if __name__ == '__main__':
    main()

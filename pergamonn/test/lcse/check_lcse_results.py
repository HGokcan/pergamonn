"""Checks on the results of the --calc lcse tests (run by test_lcse.sh after the tests).

    python check_lcse_results.py [--tests NAME ...]     (default: every test with a JSON)

For every test that produced a JSON:
  nothing dropped     every entry of the input SDF(s) is in the JSON
  bound               converged, valid, held torsions within 0.01 deg
  local minimum       converged, valid, local LCSE >= -0.01 kcal/mol
  global (global LCSE) converged, global LCSE >= local LCSE - 0.01 kcal/mol (the local minima
                      are in the conformer pool), poses of the same ligand share one global
                      minimum (same energy, shared_with), stage counts consistent
  structures          the bound / local / global SDFs have one entry per readable ligand
Test-specific checks:
  global_*_lig_test   NTM_2B7N_B_1002: global LCSE 1.31 +- 0.10 kcal/mol (value of the
                      original strain test and of the first lcse run)
  bad_inputs_local    NTM computed without errors; the ligand without hydrogens and the
                      unreadable entry are in the JSON with errors
Exit code 1 if a check fails.
"""
import argparse
import glob
import os
import sys as _sys
import pickle
import sys

import yaml

_sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from pergamonn.utilities import paths as pth          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FAILS = []


# the run's own records in a results pickle, not input files: 'timings' holds the
# benchmark table, '_run' what was read from every input file (charges, multiplicities,
# the molecules that were dropped) -- pergamonn.utilities.mol_input.RUN_KEY
SKIP_KEYS = ('timings', '_run')


def check(ok, msg):
    print(('  PASS ' if ok else '  FAIL ') + msg)
    if not ok:
        FAILS.append(msg)


def _results_name(cfg):
    """Results file of a test YAML (pickle_out; json_out is the old key name)."""
    return str(cfg.get('pickle_out') or cfg.get('json_out'))


def n_entries(path):
    return open(path).read().count('$$$$')


def out_folder(name, cfg):
    """The output folder of <name>.yaml, as every --calc resolves it."""
    return pth.resolve_io(cfg.get('in_path', cfg.get('inp_path')), cfg.get('in_dir', cfg.get('inp_dir')), cfg.get('out_path'),
                          cfg.get('out_dir'),
                          config_file=os.path.join(HERE, f'{name}.yaml'))[1]


def check_test(name, cfg):
    indir, savedir = pth.resolve_io(cfg.get('in_path', cfg.get('inp_path')), cfg.get('in_dir', cfg.get('inp_dir')), cfg.get('out_path'),
                                    cfg.get('out_dir'),
                                    config_file=os.path.join(HERE, f'{name}.yaml'))
    with open(os.path.join(savedir, _results_name(cfg)), 'rb') as fh:
        data = pickle.load(fh)
    data = {k: v for k, v in data.items() if k not in SKIP_KEYS}    # not input files
    named = cfg.get('in_mol') or cfg.get('in_sdf')      # in_sdf: the old name of in_mol
    files = [str(f).strip() for f in (named if isinstance(named, list)
                                      else str(named).split(','))]
    lcse_type = str(cfg.get('lcse_type', 'global')).lower()
    print(f'{name} (lcse_type {lcse_type})')
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        block = data.get(stem, {})
        n_in = n_entries(pth.input_file(indir, f))   # the inputs come from the input folder
        check(len(block) == n_in, f'{stem}: {len(block)}/{n_in} input entries in the JSON (nothing dropped)')
        good = {k: d for k, d in block.items() if not d.get('errors')}
        if name.startswith('bad_inputs'):
            errs = {k: d.get('errors', []) for k, d in block.items()}
            check(list(good) == ['NTM_2B7N_B_1002'], f'only NTM_2B7N_B_1002 computed: {list(good)}')
            check(any('no hydrogens' in ' '.join(e) for e in errs.values()),
                  'the ligand without hydrogens is reported ("no hydrogens")')
            check(any('could not be read' in ' '.join(e) for e in errs.values()),
                  'the unreadable entry is reported ("could not be read")')
        else:
            check(len(good) == len(block), f'{stem}: no ligand with errors '
                  f'({[k for k in block if k not in good]})')
        for key, d in good.items():
            b, lo = d['bound'], d['local_min']
            dev = b.get('torsion_max_dev_deg') or 0.0
            check(b['converged'] and b['valid_structure'] and dev <= 0.01,
                  f'{key}: bound converged, valid, {b["n_torsions_held"]} torsions held within '
                  f'{dev:.1e} deg')
            check(lo['converged'] and lo['valid_structure'] and d['lcse_local_kcal'] >= -0.01,
                  f'{key}: local minimum converged, local LCSE {d["lcse_local_kcal"]:.3f} kcal/mol')
            check('smiles' in d.get('properties', {}) and 'NPR1' not in d.get('properties', {}),
                  f'{key}: properties with smiles, without NPR1/NPR2')
            if lcse_type == 'global':
                g = d['global_min']
                check(g['converged'] and d['lcse_global_kcal'] >= d['lcse_local_kcal'] - 0.01,
                      f'{key}: global minimum converged ({g["source"]}), global LCSE '
                      f'{d["lcse_global_kcal"]:.3f} >= local {d["lcse_local_kcal"]:.3f} kcal/mol')
                check(g['n_conformers_valid'] <= g['n_conformers_generated'] <= int(cfg.get('nconf_max', 1000)),
                      f'{key}: {g["n_conformers_generated"]} conformers generated (<= nconf_max), '
                      f'{g["n_conformers_valid"]} valid, {g["n_stage2"]} in stage 2')
                for other in g.get('shared_with', []):
                    if other in good:
                        check(good[other]['global_min']['E_hartrees'] == g['E_hartrees'],
                              f'{key} and {other}: the same global minimum (one conformer search)')
        if lcse_type == 'global' and name.endswith('lig_test') and 'NTM_2B7N_B_1002' in good:
            v = good['NTM_2B7N_B_1002']['lcse_global_kcal']
            check(abs(v - 1.31) <= 0.10, f'NTM_2B7N_B_1002: global LCSE {v:.3f} kcal/mol (1.31 +- 0.10)')
        sdir = savedir            # the structures are in the output folder itself
        n_ok = sum(1 for d in block.values() if 'bound' in d)
        parts = ['bound', 'local_min'] + (['global_min'] if lcse_type == 'global' else [])
        for part in parts:
            p = os.path.join(sdir, f'{stem}_lcse_{part}.sdf')
            check(os.path.isfile(p) and n_entries(p) == n_ok,
                  f'{stem}_lcse_{part}.sdf: {n_entries(p) if os.path.isfile(p) else 0} entries ({n_ok} expected)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tests', nargs='*')
    a = ap.parse_args()
    n = 0
    for y in sorted(glob.glob(os.path.join(HERE, '*.yaml'))):
        name = os.path.basename(y)[:-5]
        if name.startswith('expect_error') or (a.tests and name not in a.tests):
            continue
        cfg = yaml.safe_load(open(y))
        if not os.path.isfile(os.path.join(out_folder(name, cfg), _results_name(cfg))):
            continue
        check_test(name, cfg)
        n += 1
    print(f'\nSUMMARY: {n} test(s) checked, {len(FAILS)} failed check(s)')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()

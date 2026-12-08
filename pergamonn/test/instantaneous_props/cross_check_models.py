"""Cross-check of PergamoNN energies against the packages that own the models.

Two groups, water.sdf and ethanol.sdf of input_files/ in both:

  aimnet2-2025:0   PergamoNN (cross_aimnet2_2025_m0.yaml) vs aimnetcentral's own
                   AIMNet2Calculator on the same .pt file, with the same long-range settings
                   that PergamoNN asks for (gas_d3_range: full -> no D3 cutoff, no taper;
                   gas_lr_coulomb: simple). The reference is evaluated a second time with
                   aimnet's own defaults (D3 cut off at 15 A, taper from 12 A) to show that the
                   setting is really applied: on these small molecules nothing is beyond 15 A,
                   so both references must agree with each other as well, which is what makes
                   the comparison meaningful rather than a tautology.
  mace-off24       PergamoNN (cross_mace_off24.yaml) vs mace-torch's own MACECalculator on an
                   ASE Atoms object, float64 on the CPU, same model file.

Nothing is computed twice on the PergamoNN side: the energies come from the pickles the two
YAML runs wrote. The reference side loads the model itself, so the packages have to be
installed (aimnet, mace-torch); a missing package is a SKIP, not a failure.

Writes the table to the terminal and, for the dashboard, to cross_check.json next to this
script (the dashboard shows it as its own section of the suite).

Run from this folder, after the two YAML runs:

    python cross_check_models.py                      both groups
    python cross_check_models.py --tests cross_mace_off24
    python cross_check_models.py --tol-hartree 1e-5   a looser tolerance

Tolerance: 2e-6 hartree (0.0013 kcal/mol) by default. The two paths run the same model on the
same coordinates, so the only differences are the batching (PergamoNN packs the molecules of a
file into one call) and float32 arithmetic inside the AIMNet2 .pt models.
"""
import argparse
import glob
import json
import os
import pickle
import sys
from datetime import datetime

import numpy as np
import yaml
from rdkit import Chem

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))

from pergamonn.mlip import registry as mlip_registry                      # noqa: E402
from pergamonn.utilities import paths as pth                              # noqa: E402
from pergamonn.utilities.units import EV2HARTREE, HARTREE2KCAL            # noqa: E402

TESTS = ('cross_aimnet2_2025_m0', 'cross_mace_off24')
TOL_HARTREE = 2.0e-6                 # 0.0013 kcal/mol
FAILS = []


# the run's own records in a results pickle, not input files: 'timings' holds the
# benchmark table, '_run' what was read from every input file (charges, multiplicities,
# the molecules that were dropped) -- pergamonn.utilities.mol_input.RUN_KEY
SKIP_KEYS = ('timings', '_run')


def check(ok, text):
    print(f'  {"PASS" if ok else "FAIL"}  {text}', flush=True)
    if not ok:
        FAILS.append(text)


def molecules(indir):
    """{file stem: [(atomic numbers, coordinates, charge)]} of every SDF of the input folder."""
    out = {}
    for path in (sorted(glob.glob(os.path.join(indir, '*.sdf')))
                 or sorted(glob.glob(os.path.join(indir, '*.xyz')))):
        mols = []
        for m in Chem.SDMolSupplier(path, removeHs=False, sanitize=True):
            if m is None:
                continue
            mols.append((np.array([a.GetAtomicNum() for a in m.GetAtoms()], dtype=np.int64),
                         np.asarray(m.GetConformer().GetPositions(), dtype=np.float64),
                         Chem.GetFormalCharge(m)))
        out[os.path.splitext(os.path.basename(path))[0]] = mols
    return out


def pergamonn_energies(name):
    """{file stem: [energy in hartree]} and the label, from the pickle of <name>.yaml."""
    cfg = yaml.safe_load(open(os.path.join(HERE, f'{name}.yaml'))) or {}
    indir, outdir = pth.resolve_io(cfg.get('in_path', cfg.get('inp_path')), cfg.get('in_dir', cfg.get('inp_dir')),
                                   cfg.get('out_path'), cfg.get('out_dir'),
                                   config_file=os.path.join(HERE, f'{name}.yaml'))
    path = os.path.join(outdir, cfg.get('pickle_out') or 'pergamonn_instantaneous_results.pkl')
    if not os.path.isfile(path):
        raise FileNotFoundError(f'{os.path.relpath(path, HERE)} not found: run '
                                f'{name}.yaml first (bash test_instant.sh)')
    with open(path, 'rb') as fh:
        data = {k: v for k, v in pickle.load(fh).items() if k not in SKIP_KEYS}
    out, label = {}, None
    for stem, mols in data.items():
        es = []
        for d in mols.values():
            keys = [k for k in d if k.startswith('E_') and k.endswith('_hartrees')]
            if len(keys) != 1:
                raise ValueError(f'{stem}: expected one energy per molecule, got {keys}')
            label = keys[0][2:-len('_hartrees')]
            es.append(d[keys[0]])
        out[stem] = es
    return out, label, indir, cfg


# ---------------------------------------------------------------------------------------------
def aimnet_reference(model_key, mols, long_range):
    """Energies (hartree) from aimnetcentral's own AIMNet2Calculator, one molecule per call.

    long_range: (d3 cutoff A, smoothing fraction, coulomb method), or None for aimnet's own
    defaults. The .pt models hold no dispersion or long-range Coulomb: the calculator adds
    them, which is what these settings control."""
    from aimnet.calculators import AIMNet2Calculator
    path = mlip_registry.ensure_files(mlip_registry.resolve(model_key))[0]
    calc = AIMNet2Calculator(os.path.abspath(path), device='cpu')
    if long_range:
        cutoff, smoothing, method = long_range
        if getattr(calc, 'has_external_dftd3', False):
            calc.set_dftd3_cutoff(cutoff=float(cutoff), smoothing_fraction=float(smoothing))
        if getattr(calc, 'has_external_coulomb', False):
            calc.set_lrcoulomb_method(method)
    out = []
    for numbers, coord, charge in mols:
        res = calc.eval({'coord': coord.astype(np.float32), 'numbers': numbers,
                         'charge': np.array([float(charge)], dtype=np.float32)}, forces=False)
        e = res['energy']
        out.append(float(np.asarray(e.detach().cpu() if hasattr(e, 'detach') else e).reshape(-1)[0])
                   * EV2HARTREE)
    return out


def mace_reference(model_key, mols):
    """Energies (hartree) from mace-torch's own MACECalculator on an ASE Atoms object."""
    from ase import Atoms
    from mace.calculators import MACECalculator
    path = mlip_registry.ensure_files(mlip_registry.resolve(model_key))[0]
    calc = MACECalculator(model_paths=os.path.abspath(path), device='cpu',
                          default_dtype='float64')
    out = []
    for numbers, coord, _charge in mols:
        atoms = Atoms(numbers=numbers, positions=coord)
        atoms.calc = calc
        out.append(float(atoms.get_potential_energy()) * EV2HARTREE)
    return out


# ---------------------------------------------------------------------------------------------
def run_group(name, tol):
    """Prints the comparison and returns the record of this group for the JSON."""
    print(f'\n[{name}]', flush=True)
    group = {'test': name, 'package': None, 'model': None, 'label': None,
             'tol_hartree': tol, 'rows': [], 'note': None}
    try:
        ours, label, indir, cfg = pergamonn_energies(name)
    except (FileNotFoundError, ValueError) as err:
        check(False, f'{name}: {err}')
        group['note'] = str(err)
        return group
    mols = molecules(indir)
    key = str(cfg.get('model_name'))
    if cfg.get('ensemble') is False:
        key = f'{key}:{int(cfg.get("model_no", 0))}'
    aimnet = name.startswith('cross_aimnet')
    pkg = 'aimnetcentral (aimnet)' if aimnet else 'mace-torch'
    try:
        if aimnet:
            # the settings PergamoNN asks for by default: the whole D3 sum, Coulomb over
            # every pair (pergamonn/utilities/long_range.py)
            ref = {s: aimnet_reference(key, m, (1.0e6, 0.0, 'simple')) for s, m in mols.items()}
            # the same reference with aimnet's own defaults: on molecules this small nothing
            # sits beyond the 15 A cutoff, so it must come out the same
            ref_dflt = {s: aimnet_reference(key, m, None) for s, m in mols.items()}
        else:
            ref = {s: mace_reference(key, m) for s, m in mols.items()}
            ref_dflt = None
    except ImportError as err:
        print(f'  SKIP {pkg} is not installed ({err})', flush=True)
        group['note'] = f'skipped: {pkg} is not installed'
        return group
    except Exception as err:                                      # noqa: BLE001
        check(False, f'{name}: the {pkg} reference failed: {type(err).__name__}: {err}')
        group['note'] = f'the {pkg} reference failed: {type(err).__name__}: {err}'
        return group
    group.update(package=pkg, model=key, label=label)

    print(f'  model {key} ({label}), reference: {pkg}')
    print(f'  {"molecule":22} {"PergamoNN (hartree)":>22} {"reference":>22} '
          f'{"difference":>14} {"kcal/mol":>12}')
    for stem in sorted(ours):
        if stem not in ref:
            check(False, f'{stem}: in the results but not in the input folder')
            continue
        if len(ours[stem]) != len(ref[stem]):
            check(False, f'{stem}: {len(ours[stem])} energies vs {len(ref[stem])} in the reference')
            continue
        for i, (a, b) in enumerate(zip(ours[stem], ref[stem])):
            d = a - b
            print(f'  {f"{stem}[{i}]":22} {a:22.10f} {b:22.10f} {d:14.2e} '
                  f'{d * HARTREE2KCAL:12.6f}')
            check(abs(d) < tol, f'{stem}[{i}]: PergamoNN = {pkg} to {abs(d):.1e} hartree '
                                f'({abs(d) * HARTREE2KCAL:.2e} kcal/mol, tolerance {tol:.0e})')
            group['rows'].append({'file': stem, 'molecule': i, 'E_pergamonn_hartree': a,
                                  'E_reference_hartree': b, 'd_hartree': d,
                                  'd_kcal': d * HARTREE2KCAL, 'ok': bool(abs(d) < tol)})
        if ref_dflt is not None:
            worst = max(abs(x - y) for x, y in zip(ref[stem], ref_dflt[stem]))
            for r in group['rows']:
                if r['file'] == stem:
                    r['d_aimnet_default_hartree'] = worst
            check(worst < tol, f'{stem}: the reference is the same with aimnet\'s own D3 cutoff '
                               f'(15 A) as with none ({worst:.1e} hartree): nothing in this '
                               f'molecule reaches the cutoff, so the comparison is about the '
                               f'model and not about the settings')
    return group


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--tests', nargs='*', default=None, help=f'default: {" ".join(TESTS)}')
    ap.add_argument('--tol-hartree', type=float, default=TOL_HARTREE)
    ap.add_argument('--json', default='cross_check.json',
                    help='written next to this script, for the dashboard')
    a = ap.parse_args()
    names = a.tests or list(TESTS)
    bad = [n for n in names if n not in TESTS]
    if bad:
        sys.exit(f'unknown test(s) {bad}; choose from {TESTS}')
    groups = [run_group(name, a.tol_hartree) for name in names]
    rows = [r for g in groups for r in g['rows']]
    worst = max((abs(r['d_hartree']) for r in rows), default=None)
    out = {'generated': datetime.now().astimezone().isoformat(timespec='seconds'),
           'summary': {'n_groups': len(groups), 'n_rows': len(rows),
                       'n_ok': sum(r['ok'] for r in rows), 'n_failed_checks': len(FAILS),
                       'tol_hartree': a.tol_hartree, 'max_abs_d_hartree': worst,
                       'max_abs_d_kcal': worst * HARTREE2KCAL if worst is not None else None},
           'groups': groups}
    with open(os.path.join(HERE, a.json), 'w') as fh:
        json.dump(out, fh, indent=1)
    print(f'\nSUMMARY: {len(names)} group(s) checked, {len(FAILS)} failed check(s); '
          f'written: {a.json}', flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()

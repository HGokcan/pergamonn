"""Cross-check of PergamoNN's local optimizations against the packages that own the models.

Two groups, over every molecule of input_files/ (water, ethanol, 3-nitrotyrosine):

  local_aimnet2_2025_m0_dir   aimnet2-2025:0 vs aimnetcentral (AIMNet2Calculator, and its ASE
                              calculator AIMNet2ASE for the independent optimization)
  local_mace_off24_dir        mace-off24 vs mace-torch (MACECalculator)

Nothing is recomputed on the PergamoNN side: the energies come from the pickle and the
geometries from the optimized SDFs those runs wrote. Two checks per molecule:

  energy     the package's energy of the structure PergamoNN converged to, against the energy
             PergamoNN reports for it. This is a pure single point on a fixed geometry, so it
             has to agree to float32 noise (2e-6 hartree): a disagreement means the wrapper,
             the units or the long-range terms are wrong, not the optimizer.
  minimum    an independent optimization with the package's own calculator and ASE's LBFGS,
             from the same input geometry to the same fmax, compared with PergamoNN's result:
             energy within 0.1 kcal/mol and heavy-atom RMSD within 0.1 A (the tolerances
             compare_engines.py uses for batched vs ASE). Two optimizers do
             not take the same path, so this is a loose "same minimum" check, not an equality;
             a molecule that ends in another minimum shows up here.

A package that is not installed, or an ASE that is missing, is a SKIP, not a failure.
The table also goes to cross_check_opt.json, which the test dashboard renders.

Run from this folder, after the two YAML runs (bash test_local_opt.sh):

    python cross_check_opt.py                               both groups
    python cross_check_opt.py --tests local_mace_off24_dir
    python cross_check_opt.py --no-optimize                 the energy check only (quick)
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

TESTS = ('local_aimnet2_2025_m0_dir', 'local_mace_off24_dir')
TOL_HARTREE = 2.0e-6          # the energy check: float32 noise, 0.0013 kcal/mol
# the minimum check: the same tolerances compare_engines.py uses for batched vs ASE, since the
# question is the same one -- did two different optimizers land in the same basin
TOL_KCAL = 0.1                # kcal/mol
TOL_RMSD = 0.1                # A, heavy atoms
FAILS = []


# the run's own records in a results pickle, not input files: 'timings' holds the
# benchmark table, '_run' what was read from every input file (charges, multiplicities,
# the molecules that were dropped) -- pergamonn.utilities.mol_input.RUN_KEY
SKIP_KEYS = ('timings', '_run')


def check(ok, text):
    print(f'  {"PASS" if ok else "FAIL"}  {text}', flush=True)
    if not ok:
        FAILS.append(text)


def sdf_molecules(path):
    """[(name, atomic numbers, coordinates, charge)] of an SDF file."""
    out = []
    for m in Chem.SDMolSupplier(path, removeHs=False, sanitize=True):
        if m is None:
            continue
        out.append((m.GetProp('_Name') or os.path.splitext(os.path.basename(path))[0],
                    np.array([a.GetAtomicNum() for a in m.GetAtoms()], dtype=np.int64),
                    np.asarray(m.GetConformer().GetPositions(), dtype=np.float64),
                    Chem.GetFormalCharge(m)))
    return out


def rmsd_heavy(numbers, a, b):
    """RMSD of the heavy atoms, as the structures are (no superposition: both come from the
    same input geometry, so the comparison is of the displacement each optimizer made)."""
    heavy = np.asarray(numbers) > 1
    return float(np.sqrt(((a[heavy] - b[heavy]) ** 2).sum(1).mean()))


def settings_of(name):
    cfg = yaml.safe_load(open(os.path.join(HERE, f'{name}.yaml'))) or {}
    indir, outdir = pth.resolve_io(cfg.get('in_path', cfg.get('inp_path')), cfg.get('in_dir', cfg.get('inp_dir')), cfg.get('out_path'),
                                   cfg.get('out_dir'),
                                   config_file=os.path.join(HERE, f'{name}.yaml'))
    return cfg, indir, outdir


def pergamonn_results(name):
    """({stem: {molecule: {...}}}, label, suffix) of a run made earlier."""
    cfg, indir, outdir = settings_of(name)
    path = os.path.join(outdir, cfg.get('pickle_out') or 'pergamonn_optimization_results.pkl')
    if not os.path.isfile(path):
        raise FileNotFoundError(f'{os.path.relpath(path, HERE)} not found: run {name}.yaml '
                                f'first (bash test_local_opt.sh)')
    with open(path, 'rb') as fh:
        data = {k: v for k, v in pickle.load(fh).items() if k not in SKIP_KEYS}
    label = None
    for mols in data.values():
        for d in mols.values():
            keys = [k for k in d if k.startswith('E_') and k.endswith('_hartrees')]
            if len(keys) != 1:
                raise ValueError(f'{name}: expected one energy per molecule, got {keys}')
            label = keys[0][2:-len('_hartrees')]
    # the structures of one member carry its number, as the labels do
    suffix = f'_{cfg["model_no"]}' if cfg.get('ensemble') is False else ''
    return data, label, suffix, cfg, indir, outdir


# ---------------------------------------------------------------------------------------------
def aimnet_tools(model_key, long_range=(1.0e6, 0.0, 'simple')):
    """(energy function, ASE calculator factory) from aimnetcentral, with the long-range
    settings PergamoNN asks for."""
    from aimnet.calculators import AIMNet2Calculator
    path = os.path.abspath(mlip_registry.ensure_files(mlip_registry.resolve(model_key))[0])

    def configured():
        calc = AIMNet2Calculator(path, device='cpu')
        cutoff, smoothing, method = long_range
        if getattr(calc, 'has_external_dftd3', False):
            calc.set_dftd3_cutoff(cutoff=float(cutoff), smoothing_fraction=float(smoothing))
        if getattr(calc, 'has_external_coulomb', False):
            calc.set_lrcoulomb_method(method)
        return calc

    calc = configured()

    def energy(numbers, coord, charge):
        res = calc.eval({'coord': coord.astype(np.float32), 'numbers': numbers,
                         'charge': np.array([float(charge)], dtype=np.float32)}, forces=False)
        e = res['energy']
        return float(np.asarray(e.detach().cpu() if hasattr(e, 'detach') else e).reshape(-1)[0]) \
            * EV2HARTREE

    def ase_calc(charge):
        from aimnet.calculators import AIMNet2ASE
        c = AIMNet2ASE(path, charge=float(charge))
        lr = getattr(c, 'base_calc', None) or getattr(c, 'calc', None)
        if lr is not None:
            cutoff, smoothing, method = long_range
            if getattr(lr, 'has_external_dftd3', False):
                lr.set_dftd3_cutoff(cutoff=float(cutoff), smoothing_fraction=float(smoothing))
            if getattr(lr, 'has_external_coulomb', False):
                lr.set_lrcoulomb_method(method)
        return c

    return energy, ase_calc


def mace_tools(model_key):
    """(energy function, ASE calculator factory) from mace-torch."""
    from mace.calculators import MACECalculator
    from ase import Atoms
    path = os.path.abspath(mlip_registry.ensure_files(mlip_registry.resolve(model_key))[0])
    calc = MACECalculator(model_paths=path, device='cpu', default_dtype='float64')

    def energy(numbers, coord, _charge):
        atoms = Atoms(numbers=numbers, positions=coord)
        atoms.calc = calc
        return float(atoms.get_potential_energy()) * EV2HARTREE

    return energy, (lambda _charge: calc)


def optimize(ase_calc, numbers, coord, charge, fmax):
    """(energy in hartree, coordinates) of an independent ASE LBFGS optimization."""
    from ase import Atoms
    from ase.optimize import LBFGS
    atoms = Atoms(numbers=numbers, positions=coord)
    atoms.calc = ase_calc(charge)
    opt = LBFGS(atoms, logfile=None)
    opt.run(fmax=float(fmax), steps=2000)
    return float(atoms.get_potential_energy()) * EV2HARTREE, np.asarray(atoms.positions)


# ---------------------------------------------------------------------------------------------
def run_group(name, tol_h, tol_kcal, tol_rmsd, do_opt):
    print(f'\n[{name}]', flush=True)
    group = {'test': name, 'package': None, 'model': None, 'label': None, 'rows': [],
             'tol_hartree': tol_h, 'tol_kcal': tol_kcal, 'tol_rmsd': tol_rmsd, 'note': None}
    try:
        data, label, suffix, cfg, indir, outdir = pergamonn_results(name)
    except (FileNotFoundError, ValueError) as err:
        check(False, f'{name}: {err}')
        group['note'] = str(err)
        return group
    key = str(cfg.get('model_name'))
    if cfg.get('ensemble') is False:
        key = f'{key}:{int(cfg.get("model_no", 0))}'
    aimnet = not key.startswith('mace')
    pkg = 'aimnetcentral (aimnet)' if aimnet else 'mace-torch'
    try:
        energy, ase_calc = aimnet_tools(key) if aimnet else mace_tools(key)
    except ImportError as err:
        print(f'  SKIP {pkg} is not installed ({err})', flush=True)
        group['note'] = f'skipped: {pkg} is not installed'
        return group
    except Exception as err:                                          # noqa: BLE001
        check(False, f'{name}: the {pkg} reference failed: {type(err).__name__}: {err}')
        group['note'] = f'the {pkg} reference failed: {type(err).__name__}: {err}'
        return group
    group.update(package=pkg, model=key, label=label)
    fmax = float(cfg.get('fmax', 0.003))

    print(f'  model {key} ({label}), reference: {pkg}, fmax {fmax} eV/A')
    print(f'  {"molecule":20} {"E PergamoNN (Ha)":>19} {"E reference (Ha)":>19} {"d (Ha)":>10}'
          + ('' if not do_opt else f' {"dE min (kcal)":>14} {"RMSD (A)":>9}'))
    for stem in sorted(data):
        opt_sdf = os.path.join(outdir, f'{stem}_local_min{suffix}.sdf')
        inp_sdf = os.path.join(indir, f'{stem}.sdf')
        if not os.path.isfile(opt_sdf):
            check(False, f'{stem}: {os.path.basename(opt_sdf)} not found in the output folder')
            continue
        final, start = sdf_molecules(opt_sdf), sdf_molecules(inp_sdf)
        for i, (title, numbers, coord, charge) in enumerate(final):
            d = data[stem].get(title, {})
            ours = d.get(f'E_{label}_hartrees')
            if ours is None:
                check(False, f'{stem}/{title}: no energy in the results')
                continue
            ref = energy(numbers, coord, charge)
            row = {'file': stem, 'molecule': title, 'E_pergamonn_hartree': ours,
                   'E_reference_hartree': ref, 'd_hartree': ours - ref,
                   'd_kcal': (ours - ref) * HARTREE2KCAL,
                   'ok_energy': bool(abs(ours - ref) < tol_h),
                   'dE_min_kcal': None, 'rmsd_A': None, 'ok_minimum': None}
            line = (f'  {title[:20]:20} {ours:19.10f} {ref:19.10f} {ours - ref:10.2e}')
            if do_opt and i < len(start):
                e_ref, x_ref = optimize(ase_calc, start[i][1], start[i][2], start[i][3], fmax)
                row['dE_min_kcal'] = (ours - e_ref) * HARTREE2KCAL
                row['rmsd_A'] = rmsd_heavy(numbers, coord, x_ref)
                row['ok_minimum'] = bool(abs(row['dE_min_kcal']) < tol_kcal
                                         and row['rmsd_A'] < tol_rmsd)
                line += f' {row["dE_min_kcal"]:14.4f} {row["rmsd_A"]:9.4f}'
            print(line, flush=True)
            check(row['ok_energy'], f'{stem}/{title}: the {pkg} energy of the optimized structure '
                                    f'= PergamoNN to {abs(row["d_hartree"]):.1e} hartree '
                                    f'({abs(row["d_kcal"]):.2e} kcal/mol, tolerance {tol_h:.0e})')
            if row['ok_minimum'] is not None:
                check(row['ok_minimum'], f'{stem}/{title}: an independent {pkg} + ASE LBFGS '
                                         f'optimization reaches the same minimum '
                                         f'(dE {row["dE_min_kcal"]:+.4f} kcal/mol < {tol_kcal}, '
                                         f'heavy-atom RMSD {row["rmsd_A"]:.4f} A < {tol_rmsd})')
            group['rows'].append(row)
    return group


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--tests', nargs='*', default=None, help=f'default: {" ".join(TESTS)}')
    ap.add_argument('--tol-hartree', type=float, default=TOL_HARTREE)
    ap.add_argument('--tol-kcal', type=float, default=TOL_KCAL)
    ap.add_argument('--tol-rmsd', type=float, default=TOL_RMSD)
    ap.add_argument('--no-optimize', action='store_true',
                    help='only the energy check (no independent optimization)')
    ap.add_argument('--json', default='cross_check_opt.json',
                    help='written next to this script, for the dashboard')
    a = ap.parse_args()
    names = a.tests or list(TESTS)
    bad = [n for n in names if n not in TESTS]
    if bad:
        sys.exit(f'unknown test(s) {bad}; choose from {TESTS}')
    groups = [run_group(n, a.tol_hartree, a.tol_kcal, a.tol_rmsd, not a.no_optimize)
              for n in names]
    rows = [r for g in groups for r in g['rows']]
    worst_e = max((abs(r['d_hartree']) for r in rows), default=None)
    worst_m = max((abs(r['dE_min_kcal']) for r in rows if r['dE_min_kcal'] is not None),
                  default=None)
    worst_r = max((r['rmsd_A'] for r in rows if r['rmsd_A'] is not None), default=None)
    out = {'generated': datetime.now().astimezone().isoformat(timespec='seconds'),
           'summary': {'n_groups': len(groups), 'n_rows': len(rows),
                       'n_ok_energy': sum(r['ok_energy'] for r in rows),
                       'n_ok_minimum': sum(bool(r['ok_minimum']) for r in rows),
                       'n_minimum_checked': sum(r['ok_minimum'] is not None for r in rows),
                       'n_failed_checks': len(FAILS), 'tol_hartree': a.tol_hartree,
                       'tol_kcal': a.tol_kcal, 'tol_rmsd': a.tol_rmsd,
                       'max_abs_d_hartree': worst_e,
                       'max_abs_d_kcal': worst_e * HARTREE2KCAL if worst_e is not None else None,
                       'max_abs_dE_min_kcal': worst_m, 'max_rmsd_A': worst_r},
           'groups': groups}
    with open(os.path.join(HERE, a.json), 'w') as fh:
        json.dump(out, fh, indent=1)
    print(f'\nSUMMARY: {len(names)} group(s) checked, {len(FAILS)} failed check(s); '
          f'written: {a.json}', flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()

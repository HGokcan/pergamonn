"""Table of the single-point energies of every model run on water.sdf (water_*.yaml).

    python print_energies.py water_aimnet2_2025_m0 water_aimnet2_nse ...   (YAML stems)

Absolute energies of different models are not comparable (different references: AIMNet2
fits total energies, MACE adds fitted atomic reference energies); the table shows that every
model ran and what it gives. Each row is checked to be a finite number.
"""
import pickle
import math
import os
import sys

import yaml

import sys as _sys
_sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from pergamonn.utilities import paths as pth          # noqa: E402

# the package itself, for pergamonn.utilities.units (one source for every conversion)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from pergamonn.utilities.units import HARTREE2EV, HARTREE2KCAL


def main(names):
    rows, n_fail = [], 0
    for name in names:
        cfg = yaml.safe_load(open(f'{name}.yaml')) or {}
        model = cfg.get('model_name', 'aimnet2-2025') + (
            f':{cfg.get("model_no", 0)}' if cfg.get('ensemble') is False else '')
        # pickle_out is the results file; json_out is its old key name
        outdir = pth.resolve_io(cfg.get('in_path', cfg.get('inp_path')), cfg.get('in_dir', cfg.get('inp_dir')), cfg.get('out_path'),
                                cfg.get('out_dir'),
                                config_file=os.path.abspath(f'{name}.yaml'))[1]
        path = os.path.join(outdir, cfg.get('pickle_out') or cfg.get('json_out', ''))
        try:
            with open(path, 'rb') as fh:
                mol = next(iter(pickle.load(fh)['water'].values()))
        except (OSError, KeyError, StopIteration, ValueError, pickle.UnpicklingError) as err:
            rows.append((model, '-', None, f'no result ({err})'))
            n_fail += 1
            continue
        for key, e in mol.items():
            if key.startswith('E_') and key.endswith('_hartrees'):
                ok = isinstance(e, (int, float)) and math.isfinite(e)
                n_fail += not ok
                rows.append((model, key[2:-len('_hartrees')], e, '' if ok else 'not a finite number'))
    print(f'water.sdf: single-point energies')
    print(f'  {"model":<16} {"label":<20} {"E (hartree)":>16} {"E (eV)":>16} {"E (kcal/mol)":>16}')
    for model, label, e, note in rows:
        if e is None or not isinstance(e, (int, float)):
            print(f'  {model:<16} {label:<20} {note}')
        else:
            print(f'  {model:<16} {label:<20} {e:16.8f} {e * HARTREE2EV:16.6f} {e * HARTREE2KCAL:16.4f}'
                  + (f'  {note}' if note else ''))
    print(f'  {"PASS" if n_fail == 0 else "FAIL"} {len(rows)} energies, {n_fail} missing or not finite')
    print(f'SUMMARY: {len(rows)} model energies, {n_fail} problem(s)')
    return 1 if n_fail else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))

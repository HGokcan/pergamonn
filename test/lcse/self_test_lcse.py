"""Self-test of --calc lcse building blocks (no AIMNet model).

Needs torch, numpy, RDKit and PyYAML. Run from anywhere:
    python test/lcse/self_test_lcse.py

Checks
  1. settings: defaults (CPCM ensemble, lcse_type global, conformer_engine rdkit,
     nconf_max 1000, the two-stage protocol numbers), old strain keys read as stage-1
     settings, gas-phase keys / model: ani -> the solvent-model warning (not an error),
     invalid settings -> LcseSettingsError
  2. structure checks: the input ligands pass; a stretched bond and a clash are caught;
     the mirror image of a chiral ligand (5RP) gets another stereo key; protonation
     states get different keys
  3. RDKit conformers: at most nconf_max, every conformer keeps the bonds and the
     stereochemistry of the input, reproducible with the same seed
  4. early removal in the batched optimizer, per molecule: on a model double-well
     potential, conformers stuck in the high well are removed only when another
     conformer of the SAME molecule is much lower
  5. properties: smiles inside "properties", no NPR1 / NPR2
Exit code 0 if everything passes.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))   # package root

import numpy as np
import torch

from pergamonn_lcse import conformer_generator as cg
from pergamonn_lcse import calc_lcse as cl

LIG = os.path.join(HERE, 'input_files', 'lig_test.sdf')
FAILS = []


def check(ok, msg):
    print(('  PASS ' if ok else '  FAIL ') + msg, flush=True)
    if not ok:
        FAILS.append(msg)


def ligands():
    from rdkit import Chem
    return {m.GetProp('_Name'): m for m in Chem.SDMolSupplier(LIG, removeHs=False)}


def settings_check():
    print('1. settings')
    s = cl.LcseSettings.from_dict({'in_sdf': LIG})
    check(s.model_file == cl.CPCM_MODELS['b973c'] and s.lcse_type == 'global'
          and s.conformer_engine == 'rdkit' and s.nconf_max == 1000,
          f'defaults: {s.model_file}, lcse_type {s.lcse_type}, {s.conformer_engine}, nconf_max {s.nconf_max}')
    two = (s.fmax_1, s.frms_1, s.pre_fmax_1, s.pre_frms_1, s.pre_emax_1, s.emax_1, s.max_iter_1,
           s.fmax_2, s.frms_2, s.pre_fmax_2, s.pre_frms_2, s.pre_emax_2, s.emax_2, s.max_iter_2)
    check(two == (0.003, 0.002, 0.01, 0.005, 10.0, 5.0, 100, 0.0003, 0.0002, 0.001, 0.005, 3.0, 2.0, 200),
          'two-stage defaults = the values of the original LCSE work')
    s = cl.LcseSettings.from_dict({'in_sdf': LIG, 'fmax': 0.004, 'pre_emax': 8, 'out_json': 'x.pkl',
                                   'bound_dir': 'min_bound'})
    check(s.fmax_1 == 0.004 and s.pre_emax_1 == 8.0 and s.pickle_out == 'x.pkl'
          and any('bound_dir' in w for w in s.warnings),
          'old strain keys: fmax / pre_emax / out_json read as stage-1 settings, bound_dir ignored')
    s = cl.LcseSettings.from_dict({'in_sdf': LIG, 'json_out': 'y.pkl', 'overwrite_json': True})
    check(s.pickle_out == 'y.pkl' and s.overwrite_pickle is True and not s.warnings,
          'json_out / overwrite_json (the old names of the results keys) are read without a warning')
    s = cl.LcseSettings.from_dict({'in_sdf': LIG, 'model': 'ani', 'Egas': True, 'do_qbc': True})
    check(s.model == 'aimnet' and s.warnings and s.warnings[0] == cl.SOLVENT_MODEL_WARNING
          and 'Auto3D' in s.warnings[0] and 'model: ani' in s.warnings[1] and 'Egas' in s.warnings[1],
          'model: ani and gas keys: solvent-model warning (Auto3D), run continues with AIMNet2 CPCM')
    bad = {'lcse_type: fast': {'lcse_type': 'fast'},
           'conformer_engine: obabel': {'conformer_engine': 'obabel'},
           'nconf_max: 0': {'nconf_max': 0},
           'model_name: xyz': {'model_name': 'xyz'},
           'missing input': {'in_sdf': 'no_such_file.sdf'}}
    for what, change in bad.items():
        try:
            cl.LcseSettings.from_dict(dict({'in_sdf': LIG}, **change))
            check(False, f'{what}: accepted')
        except cl.LcseSettingsError as err:
            check(True, f'{what}: {err}')


def structure_check():
    print('2. structure and stereo checks')
    mols = ligands()
    for name, m in mols.items():
        ok, why = cg.structure_check(m)(m.GetConformer().GetPositions())
        check(ok, f'{name}: input passes the bond / clash check')
    m = mols['5RP_6MC0_B_301']
    pos = np.array(m.GetConformer().GetPositions())
    b = m.GetBondWithIdx(0)
    i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
    st = pos.copy()
    st[j] = st[i] + 2.0 * (st[j] - st[i])
    check(not cg.structure_check(m)(st)[0], f'bond {i}-{j} stretched to twice its length: caught')
    cl_ = pos.copy()
    far = int(np.argmax(np.linalg.norm(pos - pos[0], axis=1)))
    cl_[far] = pos[0] + np.array([0.5, 0.0, 0.0])
    check(not cg.structure_check(m)(cl_)[0], f'atom {far} put 0.5 A from atom 0: caught')
    key = cg.stereo_key(m)
    mirror = pos * np.array([-1.0, 1.0, 1.0])
    check('@' in key and cg.stereo_key(m, mirror) != key,
          f'5RP: mirror image gets another stereo key ({key})')
    k_ntm = cg.stereo_key(mols['NTM_2B7N_B_1002'])
    check(k_ntm == cg.stereo_key(mols['NTM_3C2O_A_300']),
          'the two NTM poses get the same key (one conformer search for both)')
    from rdkit import Chem
    neutral = Chem.MolFromSmiles('OC(=O)c1cccnc1C(=O)O')
    check(Chem.MolToSmiles(neutral) != k_ntm, 'protonated NTM has another key than the dianion')


def conformer_check():
    print('3. RDKit conformers')
    m = ligands()['5RP_6MC0_B_301']
    confs, report = cg.rdkit_conformers(m, nconf_max=20, rms=0.3, seed=7)
    chk = cg.structure_check(m)
    key = cg.stereo_key(m)
    check(0 < len(confs) <= 20, f'{report}')
    bad = [k for k, c in enumerate(confs) if not chk(c)[0] or cg.stereo_key(m, c) != key]
    check(not bad, f'all {len(confs)} conformers keep bonds and stereochemistry (bad: {bad})')
    again, _ = cg.rdkit_conformers(m, nconf_max=20, rms=0.3, seed=7)
    same = len(again) == len(confs) and all(np.allclose(a, b, atol=1e-6) for a, b in zip(again, confs))
    check(same, 'same seed -> same conformers')


class DoubleWell(torch.nn.Module):
    """E = sum over atoms of (x^2 - 1)^2 + 0.3 x + y^2 + z^2 (eV): wells at x = -1 (low)
    and x = +1 (0.6 eV = 13.8 kcal/mol higher) for every atom."""

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, coord, numbers, charge):
        x = coord.to(torch.float64).detach().requires_grad_(True)
        with torch.enable_grad():
            m = (numbers > 0).to(x.dtype)
            e = (((x[..., 0] ** 2 - 1.0) ** 2 + 0.3 * x[..., 0] + x[..., 1] ** 2 + x[..., 2] ** 2) * m).sum(-1)
            g = torch.autograd.grad(e.sum(), x)[0]
        return e, -g.to(coord.dtype), torch.zeros_like(coord[..., 0])


def purge_check():
    print('4. early removal (per molecule)')
    from pergamonn_opt_tools.batched_optimizer import BatchOptimizer
    # 1 atom per "conformer"; molecule A: one start in each well, molecule B: both in the high well
    starts = np.array([[[-0.9, 0.05, 0.0]], [[0.9, 0.05, 0.0]], [[0.95, 0.0, 0.05]], [[1.05, 0.02, 0.0]]])
    groups = [0, 0, 1, 1]
    out = BatchOptimizer(DoubleWell(), starts, np.ones((4, 1), dtype=np.int64), np.zeros(4), [1] * 4,
                         fmax=1e-4, frms=1e-4, max_steps=3000, groups=groups,
                         purge=dict(fmax=0.05, frms=0.05, de=10.0 * cl.KCAL2EV),
                         out=open(os.devnull, 'w')).run()
    check(out['purged'].tolist() == [False, True, False, False],
          f"only the high-well conformer of molecule A is removed early: {out['purged'].tolist()}")
    check(bool(out['converged'][0]) and bool(out['converged'][2]) and bool(out['converged'][3]),
          'the other conformers converge (molecule B is never compared with molecule A)')
    out = BatchOptimizer(DoubleWell(), starts, np.ones((4, 1), dtype=np.int64), np.zeros(4), [1] * 4,
                         fmax=1e-4, frms=1e-4, max_steps=3000, out=open(os.devnull, 'w')).run()
    check(not out['purged'].any() and bool(out['converged'].all()),
          'without purge settings nothing is removed and all converge')


def properties_check():
    print('5. properties')
    m = ligands()['NTM_2B7N_B_1002']
    p = cl.mol_properties(m, cg.stereo_key(m))
    check(p.get('smiles') == cg.stereo_key(m) and 'NPR1' not in p and 'NPR2' not in p
          and 'error' not in p, f"smiles in properties ({p.get('smiles')}), no NPR1/NPR2")


def main():
    try:
        settings_check()
        structure_check()
        conformer_check()
        purge_check()
        properties_check()
    except Exception:
        import traceback
        traceback.print_exc()
        FAILS.append('exception')
    print(f'\n{"ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED"}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()

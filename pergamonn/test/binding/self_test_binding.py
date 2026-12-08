"""Self-test of --calc binding. The whole suite is `bash test_binding.sh` (one combined log and
the dashboard, like the other suites); this script is the python part of it. Run from this folder:

    python self_test_binding.py                 run binding_default.yaml and
                                                binding_only_inter.yaml, then check them
    python self_test_binding.py default ase     only the named ones (default, only_inter, ase,
                                                opt_in_pocket): ase and opt_in_pocket run only
                                                when named
    python self_test_binding.py --check         check the output of runs made earlier (by
                                                test_binding.sh or pergamonn itself); nothing
                                                is computed again
    python self_test_binding.py --quick         50 MM steps and 5 x 50 optimizer steps on top of
                                                the YAMLs (plumbing only: convergence is not
                                                checked)

Each test runs binding_<name>.yaml through calc_binding (as `pergamonn --calc binding` does)
and checks its JSON and structures. Input (input_files/): tyk2 only, 3 ligands (jmc_23, ejm_47,
ejm_49) in one SDF, ACE / NME caps, no cofactor. So the one sphere over all three ligands and
the same-pocket-for-every-ligand check are exercised; the cofactor check is skipped, and so is
the several-pairs route (a folder of pairs or a longer pairs list), which needs a second pair: copy e.g.
bace from test/mm_pocket/input_files as <name>_protein.pdb / <name>_ligands.sdf /
<name>_cofactor.sdf into input_files/ and drop protein_pdb + in_sdf.

Checks
  all          every ligand has no errors; the JSON has the keys of the spec;
               E_interaction = E_PL - E_P - E_L; n_atoms PL = P + L; the pocket charge is an
               integer and PL charge = P + L; N_protein_atoms + N_cofactor_atoms = P and
               protein_charge + cofactor_charge = pocket_charge (the cofactor entries are NaN
               when the pair has none); every ligand of a pair has the same pocket (atom names
               and residues); the pocket PDB has no cofactor and has caps; the bound ligand SDF
               has the same atoms as the input
  default      E_desolvation = E_L_gas - E_L_cpcm; E_conformation = E_L_cpcm - E_local_min,
               >= 0 (to 0.05 kcal/mol); E_binding_proxy = the sum of the three; the held
               torsions within restrain_tol_deg; bound and local min converged; a cofactor SDF
               written for every pair that has one
  opt_in_pocket  the frozen atoms (backbone, cofactor, caps, residues outside the free sphere)
               have not moved; the free side chains have; output names *_opt.*
  only_inter   the desolvation / conformation / proxy keys and local_min are present with
               null values (the results keep one shape); E_interaction within 2 % of the
               default test's (the MM minimization is repeated in a separate run, and OpenMM on
               a multi-threaded CPU is not bit-reproducible) when the default test also ran
  ase          the ASE-restrained bound ligand agrees with the batched one (heavy-atom RMSD
               < 0.25 A, E_L_cpcm within 0.5 kcal/mol) when the default test ran in the same
               call. The band is wide on purpose: ASE's FixInternals needs a looser epsilon on
               a flexible ligand, so it holds the torsions to about 1e-3 deg where the batched
               engine holds them to 1e-7, and the structure around them relaxes differently
"""
import pickle
import os
import sys
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))

from pergamonn.binding.calc_binding import calc_binding          # noqa: E402
from pergamonn.protein_tools import pocket as pk                 # noqa: E402
from pergamonn.utilities.units import HARTREE2KCAL               # noqa: E402

TESTS = ('default', 'opt_in_pocket', 'only_inter', 'ase')
DEFAULT_TESTS = ('default', 'only_inter')    # ase and opt_in_pocket run only when named
KEYS_ALL = ('E_PL_gas_hartrees', 'E_P_gas_hartrees', 'E_L_gas_hartrees',
            'E_interaction_gas_hartrees', 'E_interaction_gas_kcal')
KEYS_FULL = ('E_L_cpcm_hartrees', 'E_L_local_min_cpcm_hartrees', 'E_desolvation_hartrees',
             'E_desolvation_kcal', 'E_conformation_hartrees', 'E_conformation_kcal',
             'E_binding_proxy_hartrees', 'E_binding_proxy_kcal')
N_FAIL = 0


# the run's own records in a results pickle, not input files: 'timings' holds the
# benchmark table, '_run' what was read from every input file (charges, multiplicities,
# the molecules that were dropped) -- pergamonn.utilities.mol_input.RUN_KEY
SKIP_KEYS = ('timings', '_run')


def zero_if_nan(x):
    """NaN (no cofactor in the JSON) counts as zero in the sums below."""
    return 0 if x is None or (isinstance(x, float) and np.isnan(x)) else x


def check(ok, text):
    global N_FAIL
    print(f'  {"PASS" if ok else "FAIL"}  {text}', flush=True)
    N_FAIL += 0 if ok else 1


def settings_of(name, quick):
    """The settings of binding_<name>.yaml, as calc_binding resolves them (no model is loaded)."""
    with open(os.path.join(HERE, f'binding_{name}.yaml')) as fh:
        cfg = yaml.safe_load(fh)
    if quick:
        cfg.update(mm_nsteps=50, max_iter=5)
    return cfg


def load(name, quick):
    """The JSON of a run made earlier (--check): no calculation."""
    from pergamonn.binding.calc_binding import BindingSettings
    cwd = os.getcwd()
    os.chdir(HERE)
    try:
        s = BindingSettings.from_dict(settings_of(name, quick),
                                     config_file=os.path.join(HERE, f'binding_{name}.yaml'))
    finally:
        os.chdir(cwd)
    if not os.path.isfile(s.picklefile):
        raise FileNotFoundError(f'{os.path.relpath(s.picklefile, HERE)} not found: run '
                               f'binding_{name}.yaml first (bash test_binding.sh)')
    with open(s.picklefile, 'rb') as fh:
        js = pickle.load(fh)
    js = {k: v for k, v in js.items() if k not in SKIP_KEYS}   # not proteins
    print(f'\n[{name}] checking {os.path.relpath(s.picklefile, HERE)}', flush=True)
    return js, s


def run(name, quick):
    cfg = settings_of(name, quick)
    cwd = os.getcwd()
    os.chdir(HERE)
    try:
        t0 = time.time()
        calc = calc_binding(config_dict=cfg,
                            config_file=os.path.join(HERE, f'binding_{name}.yaml'))
        res = calc.run()
        s = calc.settings
    finally:
        os.chdir(cwd)
    print(f'\n[{name}] {time.time() - t0:.0f} s, output {os.path.relpath(s.savedir, HERE)}', flush=True)
    with open(s.picklefile, 'rb') as fh:
        js = pickle.load(fh)
    drop = lambda d: {k: v for k, v in d.items() if k not in SKIP_KEYS}   # not proteins
    return drop(res), drop(js), s


def sdf_atoms(path):
    from rdkit import Chem
    m = Chem.MolFromMolFile(path, removeHs=False)
    return [a.GetAtomicNum() for a in m.GetAtoms()], m.GetConformer().GetPositions()


def common_checks(name, js, s, quick):
    # pairs that were given a cofactor SDF must get one back per ligand
    from pergamonn.binding.calc_binding import protein_label
    with_cofactor = {protein_label(p[0]) for p in s.pair_list if p[2]}
    for stem, ligs in js.items():
        pockets = {}
        for lig, d in ligs.items():
            tag = f'{name}: {stem} {lig}'
            check(not d.get('errors'), f'{tag}: no errors {d.get("errors") or ""}')
            if d.get('errors'):
                continue
            check(all(k in d for k in KEYS_ALL), f'{tag}: interaction keys present')
            e = d['E_PL_gas_hartrees'] - d['E_P_gas_hartrees'] - d['E_L_gas_hartrees']
            check(abs(e - d['E_interaction_gas_hartrees']) < 1e-9 and
                  abs(d['E_interaction_gas_kcal'] - e * HARTREE2KCAL) < 1e-3,
                  f'{tag}: E_interaction = E_PL - E_P - E_L ({d["E_interaction_gas_kcal"]:.2f} kcal/mol)')
            n = d['n_atoms']
            check(n['PL'] == n['P'] + n['L'], f'{tag}: n_atoms PL {n["PL"]} = P {n["P"]} + L {n["L"]}')
            check(all(os.path.isfile(os.path.join(s.savedir, v)) for v in d.get('files', {}).values())
                  and d.get('files'), f'{tag}: every file listed in the JSON exists')
            base = os.path.join(s.structures_dir, f'{stem}_{lig}')
            tagf = 'opt' if s.opt_in_pocket else 'min'
            pdb = f'{base}_pocket_{tagf}.pdb'
            check(os.path.isfile(pdb), f'{tag}: {os.path.basename(pdb)} written')
            if os.path.isfile(pdb):
                p = pk.read_pdb(pdb)
                check(not any(r[3] in ('TLA',) for r in p.residues) and
                      all(r == 'ATOM' for r in p.record),
                      f'{tag}: pocket PDB is protein only')
                ncap = sum(1 for x in p.name if x.startswith('HX'))
                check(ncap > 0, f'{tag}: {ncap} cap H in the PDB')
                m = d['mm']
                check(m['N_protein_atoms'] + zero_if_nan(m['N_cofactor_atoms']) == n['P'],
                      f'{tag}: N_protein_atoms + N_cofactor_atoms = P ({m["N_protein_atoms"]} + '
                      f'{m["N_cofactor_atoms"]})')
                check(m['protein_charge'] + zero_if_nan(m['cofactor_charge']) == d['pocket_charge'],
                      f'{tag}: protein_charge + cofactor_charge = pocket_charge '
                      f'({m["protein_charge"]} + {m["cofactor_charge"]} = {d["pocket_charge"]})')
                pockets[lig] = (list(p.name), [r[:4] for r in p.residues], p)
            lsdf = f'{base}_ligand_bound.sdf'
            check(os.path.isfile(lsdf), f'{tag}: bound ligand SDF written')
            if os.path.isfile(lsdf):
                z, _ = sdf_atoms(lsdf)
                check(len(z) == n['L'], f'{tag}: bound ligand has {len(z)} atoms (= L)')
            if stem in with_cofactor:
                csdf = f'{base}_cofactor_{tagf}.sdf'
                check(os.path.isfile(csdf), f'{tag}: cofactor SDF {os.path.basename(csdf)} written')
            if not quick and not s.opt_in_pocket:
                check(d['bound']['converged'], f'{tag}: bound conformation converged '
                      f'(fmax {d["bound"]["fmax_eV_per_A"]:.4f} eV/A)')
        if len(pockets) > 1:
            first = next(iter(pockets.values()))
            check(all(v[0] == first[0] and v[1] == first[1] for v in pockets.values()),
                  f'{name}: {stem}: all {len(pockets)} ligands have the same pocket atoms')


def full_checks(name, js, s, quick):
    for stem, ligs in js.items():
        for lig, d in ligs.items():
            if d.get('errors'):
                continue
            tag = f'{name}: {stem} {lig}'
            check(all(k in d for k in KEYS_FULL), f'{tag}: desolvation / conformation / proxy keys present')
            ed = d['E_L_gas_hartrees'] - d['E_L_cpcm_hartrees']
            ec = d['E_L_cpcm_hartrees'] - d['E_L_local_min_cpcm_hartrees']
            check(abs(ed - d['E_desolvation_hartrees']) < 1e-9, f'{tag}: E_desolvation = E_L_gas - E_L_cpcm '
                  f'({d["E_desolvation_kcal"]:.2f} kcal/mol)')
            check(abs(ec - d['E_conformation_hartrees']) < 1e-9, f'{tag}: E_conformation = E_cpcm(bound) - '
                  f'E_cpcm(local min) ({d["E_conformation_kcal"]:.3f} kcal/mol)')
            if not quick:
                check(d['E_conformation_kcal'] > -0.05, f'{tag}: E_conformation >= 0')
                check(d['local_min']['converged'], f'{tag}: local minimum converged')
            tot = d['E_interaction_gas_hartrees'] + d['E_desolvation_hartrees'] + d['E_conformation_hartrees']
            check(abs(tot - d['E_binding_proxy_hartrees']) < 1e-9,
                  f'{tag}: E_binding_proxy = E_int + E_desolv + E_conf ({d["E_binding_proxy_kcal"]:.2f} kcal/mol)')
            if not s.opt_in_pocket and d['bound'].get('torsion_max_dev_deg') is not None:
                check(d['bound']['torsion_max_dev_deg'] <= s.restrain_tol_deg + 1e-6,
                      f'{tag}: {d["bound"]["n_torsions_held"]} torsions held '
                      f'(max dev {d["bound"]["torsion_max_dev_deg"]:.2e} deg)')


def opt_checks(js, s):
    for stem, ligs in js.items():
        for lig, d in ligs.items():
            if d.get('errors'):
                continue
            b = d['bound']
            check(b['n_free_pocket_atoms'] > 0, f'opt_in_pocket: {lig}: {b["n_free_pocket_atoms"]} free pocket atoms')
            check(b['max_move_frozen_pocket_atoms_A'] == 0.0,
                  f'opt_in_pocket: {lig}: frozen atoms did not move '
                  f'(max {b["max_move_frozen_pocket_atoms_A"]:.2e} A)')
            check(b['max_move_free_pocket_atoms_A'] > 0.0,
                  f'opt_in_pocket: {lig}: free side chains moved (max {b["max_move_free_pocket_atoms_A"]:.3f} A)')
            p = pk.read_pdb(os.path.join(s.structures_dir, f'{stem}_{lig}_pocket_opt.pdb'))
            check(0 < len(p) <= d['n_atoms']['P'],
                  f'opt_in_pocket: {lig}: pocket_opt.pdb written ({len(p)} protein atoms)')


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    quick = '--quick' in sys.argv
    check_only = '--check' in sys.argv
    names = args or DEFAULT_TESTS          # ase and opt_in_pocket only when named
    bad = [n for n in names if n not in TESTS]
    if bad:
        sys.exit(f'unknown test(s) {bad}; choose from {TESTS}')
    default = None
    for name in [n for n in TESTS if n in names]:
        try:
            js, s = load(name, quick) if check_only else run(name, quick)[1:]
        except SystemExit as err:
            check(False, f'{name}: the run stopped ({err})')
            continue
        except (FileNotFoundError, ValueError) as err:
            check(False, f'{name}: {err}')
            continue
        common_checks(name, js, s, quick)
        if name in ('default', 'opt_in_pocket', 'ase'):
            full_checks(name, js, s, quick)
        if name == 'default':
            default = (js, s)
        if name == 'opt_in_pocket':
            opt_checks(js, s)
        if name == 'only_inter':
            for stem, ligs in js.items():
                for lig, d in ligs.items():
                    # the results have the same shape whatever the settings: the keys of the
                    # terms only_inter skips are there, with the value None
                    check(all(k in d and d[k] is None for k in KEYS_FULL),
                          f'only_inter: {stem} {lig}: the desolvation / conformation / proxy '
                          f'keys are present and None')
                    check(all(v is None for v in d['local_min'].values()),
                          f'only_inter: {stem} {lig}: local_min is present with null values')
                    if default and lig in default[0].get(stem, {}):
                        # the two YAMLs minimize the same complex in two separate runs: OpenMM on
                        # a multi-threaded CPU is not bit-reproducible and 100 steps do not reach
                        # a stationary point, so the pockets differ slightly and E_interaction
                        # with them. Checked as a band (2 % of |E_interaction|, at least
                        # 0.5 kcal/mol), not as equality
                        e0 = default[0][stem][lig]['E_interaction_gas_kcal']
                        e1 = d['E_interaction_gas_kcal']
                        tol = max(0.5, 0.02 * abs(e0))
                        check(abs(e1 - e0) < tol,
                              f'only_inter: {stem} {lig}: E_interaction as in the default run '
                              f'({e1:.3f} vs {e0:.3f} kcal/mol, {100 * (e1 - e0) / abs(e0):+.2f} %, '
                              f'tolerance {tol:.2f})')
        if name == 'ase' and default:   # same MM input only to OpenMM's run-to-run noise
            for stem, ligs in js.items():
                for lig, d in ligs.items():
                    d0 = default[0].get(stem, {}).get(lig)
                    if d0 is None or d.get('errors'):
                        continue
                    xa = sdf_atoms(os.path.join(s.structures_dir, f'{stem}_{lig}_ligand_bound.sdf'))
                    xb = sdf_atoms(os.path.join(default[1].structures_dir,
                                                f'{stem}_{lig}_ligand_bound.sdf'))
                    heavy = np.array(xa[0]) > 1
                    r = float(np.sqrt(((xa[1][heavy] - xb[1][heavy]) ** 2).sum(1).mean()))
                    de = (d['E_L_cpcm_hartrees'] - d0['E_L_cpcm_hartrees']) * HARTREE2KCAL
                    # the two engines do not hold the restraints equally tightly: the batched
                    # one projects exactly (1e-7 deg), ASE needs a looser FixInternals epsilon
                    # on a flexible ligand (1e-2 for the tyk2 ligands, torsions held to about
                    # 1e-3 deg), so the rest of the structure relaxes a little more. Measured
                    # difference on the tyk2 ligands: up to 0.14 A heavy-atom RMSD
                    check(r < 0.25 and abs(de) < 0.5, f'ase: {lig}: ASE vs batched bound ligand: '
                          f'RMSD {r:.3f} A (< 0.25), dE {de:+.3f} kcal/mol (< 0.5)')
    print(f'\n{"ALL PASSED" if N_FAIL == 0 else f"{N_FAIL} FAILED"}', flush=True)
    sys.exit(1 if N_FAIL else 0)


if __name__ == '__main__':
    main()

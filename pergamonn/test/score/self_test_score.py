"""Self-test of --calc binding on prepared pockets (extract_pocket: False). The whole suite is
`bash test_score.sh` (one combined log and the dashboard, like the other suites); this script is
the python part of it. Run from this folder:

    python self_test_score.py           run score_default.yaml, then check it
    python self_test_score.py --check   check the output of a run made earlier (by test_score.sh
                                        or by pergamonn itself); nothing is computed again
    python self_test_score.py --quick   5 x 50 optimizer steps instead of the YAML's defaults
                                        (plumbing only: convergence is not checked)

Input (input_files/): two conformations of the tyk2 pocket, each with its own pose, named
tyk2_protein_<n>.pdb + tyk2_ligand_<n>.sdf. Both pockets are already minimized, already
extracted and already capped with hydrogens, so the run skips STEP 0-2 and starts at the bound
conformation. Every setting except inpdir, the output names, extract_pocket and protein_charge is
left at its default.

What is checked
  route        STEP 0-2 were skipped: mm.performed is False and mm.charge_method / mm.platform
               are None; the pocket was not cut out (pocket.selection names extract_pocket, the
               sphere values rcut_A / d_A / R_sphere_A are None, and all 142 residues are in the
               pocket); the input was already capped, so pocket.caps_added is 0
  naming       both numbered pairs end up under one results key ('tyk2'), with the ligand titles
               of the SDFs (ejm_31, ejm_42) and conformation 1 and 2
  protonation  the side chains, not the residue names, give the charge: the seven HIS residues of
               these pockets are all named HIS and are really four HIE, two HID and (residue 18)
               one HIP, and the total is the +5 the YAML gives
  charges      pocket_charge = protein_charge = 5, the cofactor keys are present and None,
               ligand_charge = 0, and PL = P + L atom counts
  energies     no errors; E_interaction = E_PL - E_P - E_L; E_desolvation = E_L_gas - E_L_cpcm;
               E_conformation = E_cpcm(bound) - E_cpcm(local min) >= 0; the proxy is the sum of
               the three; the held torsions stayed within restrain_tol_deg; bound and local
               minimum converged
  shape        every key of the spec is present for both ligands and nothing this route computes
               is None
  long_range   the defaults reached the gas model: gas_d3_range full, cutoff 1e6 A, smoothing 0,
               Coulomb simple
  structures   the pocket PDB and the bound ligand SDF of each ligand exist (named after the
               input stem, so with the conformation number), the PDB is protein only and has the
               input atoms, the SDF has the atoms of the input pose, and the two conformations
               are the same pocket atoms in different positions
"""
import os
import pickle
import sys
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))

from pergamonn.binding.calc_binding import BindingSettings, calc_binding   # noqa: E402
from pergamonn.protein_tools import pocket as pk                           # noqa: E402
from pergamonn.utilities.units import HARTREE2KCAL                         # noqa: E402

YAML_FILE = 'score_default.yaml'
N_RESIDUES = 142            # the prepared pocket, as it comes in
N_POCKET_ATOMS = 2368
POCKET_CHARGE = 5
HIS_STATES = ['HID', 'HID', 'HIE', 'HIE', 'HIE', 'HIE', 'HIP']   # all seven are named HIS
LIGANDS = {'ejm_31': (1, 32), 'ejm_42': (2, 35)}                 # title: (conformation, atoms)
KEYS_ENERGY = ('E_PL_gas_hartrees', 'E_P_gas_hartrees', 'E_L_gas_hartrees',
               'E_interaction_gas_hartrees', 'E_interaction_gas_kcal',
               'E_L_cpcm_hartrees', 'E_L_local_min_cpcm_hartrees',
               'E_desolvation_hartrees', 'E_desolvation_kcal',
               'E_conformation_hartrees', 'E_conformation_kcal',
               'E_binding_proxy_hartrees', 'E_binding_proxy_kcal')
KEYS_BLOCK = ('ligand_charge', 'pocket_charge', 'n_atoms', 'models', 'long_range', 'bound',
              'local_min', 'mm', 'pocket', 'conformation', 'files', 'notes', 'errors')
N_FAIL = 0


# the run's own records in a results pickle, not input files: 'timings' holds the
# benchmark table, '_run' what was read from every input file (charges, multiplicities,
# the molecules that were dropped) -- pergamonn.utilities.mol_input.RUN_KEY
SKIP_KEYS = ('timings', '_run')


def check(ok, text):
    global N_FAIL
    print(f'  {"PASS" if ok else "FAIL"}  {text}', flush=True)
    N_FAIL += 0 if ok else 1


def config(quick):
    with open(os.path.join(HERE, YAML_FILE)) as fh:
        cfg = yaml.safe_load(fh)
    if quick:
        cfg.update(max_iter=5)
    return cfg


def drop(res):
    return {k: v for k, v in res.items() if k not in SKIP_KEYS}  # not proteins


def load(quick):
    """The pickle of a run made earlier (--check): nothing is computed."""
    cwd = os.getcwd()
    os.chdir(HERE)
    try:
        s = BindingSettings.from_dict(config(quick),
                                     config_file=os.path.join(HERE, YAML_FILE))
    finally:
        os.chdir(cwd)
    if not os.path.isfile(s.picklefile):
        raise FileNotFoundError(f'{os.path.relpath(s.picklefile, HERE)} not found: run '
                                f'{YAML_FILE} first (bash test_score.sh)')
    with open(s.picklefile, 'rb') as fh:
        res = pickle.load(fh)
    print(f'\n[score] checking {os.path.relpath(s.picklefile, HERE)}', flush=True)
    return drop(res), s


def run(quick):
    cwd = os.getcwd()
    os.chdir(HERE)
    try:
        t0 = time.time()
        calc = calc_binding(config_dict=config(quick),
                            config_file=os.path.join(HERE, YAML_FILE))
        res = calc.run()
        s = calc.settings
    finally:
        os.chdir(cwd)
    print(f'\n[score] {time.time() - t0:.0f} s, output {os.path.relpath(s.savedir, HERE)}',
          flush=True)
    return drop(res), s


def sdf_atoms(path):
    from rdkit import Chem
    m = Chem.MolFromMolFile(path, removeHs=False)
    return [a.GetAtomicNum() for a in m.GetAtoms()], m.GetConformer().GetPositions()


def protonation_checks():
    """The input pockets themselves: the charge has to come from the side chains, since every
    HIS is named HIS whatever state it is in."""
    for n in sorted(c for c, _a in LIGANDS.values()):
        path = os.path.join(HERE, 'input_files', f'tyk2_protein_{n}.pdb')
        ref = pk.read_pdb(path)
        q, odd = pk.derived_charge(ref)
        states = sorted(st for _l, _nm, st in odd)
        check(q == POCKET_CHARGE, f'score: protein_{n}: the side chains add up to {q:+d} '
                                  f'(= protein_charge of the YAML)')
        check(states == HIS_STATES,
              f'score: protein_{n}: the HIS residues are typed from their ring hydrogens '
              f'({", ".join(states)}), and all of them are named HIS in the file')
        check(len(ref) == N_POCKET_ATOMS and len(ref.residues) == N_RESIDUES,
              f'score: protein_{n}: {len(ref)} atoms, {len(ref.residues)} residues')
        check(not pk.open_backbone(ref),
              f'score: protein_{n}: the backbone is capped already (nothing to add)')


def checks(res, s, quick):
    check(list(res) == ['tyk2'], f'score: one results key for both conformations: {list(res)}')
    ligs = res.get('tyk2', {})
    check(set(ligs) == set(LIGANDS), f'score: ligand titles from the SDFs: {sorted(ligs)}')

    pockets = {}
    for lig, d in sorted(ligs.items()):
        tag = f'score: {lig}'
        check(not d.get('errors'), f'{tag}: no errors {d.get("errors") or ""}')
        if d.get('errors'):
            continue
        conf, n_lig = LIGANDS[lig]
        check(d['conformation'] == conf,
              f'{tag}: conformation {d["conformation"]} (expected {conf})')

        # ---- the shape of the block: every key present, nothing missing on this route
        check(all(k in d for k in KEYS_ENERGY), f'{tag}: all energy keys present')
        check(all(k in d for k in KEYS_BLOCK), f'{tag}: all result blocks present')
        check(all(d[k] is not None for k in KEYS_ENERGY),
              f'{tag}: no energy is None (only_inter is off)')

        # ---- STEP 0-2 were skipped
        m, p = d['mm'], d['pocket']
        check(m['performed'] is False, f'{tag}: mm.performed is False (no OpenMM ran)')
        check(m['charge_method'] is None and m['platform'] is None,
              f'{tag}: mm.charge_method and mm.platform are None')
        check(p['selection'] == 'the input PDB is the pocket (extract_pocket: False)',
              f'{tag}: pocket.selection = {p["selection"]!r}')
        check(p['rcut_A'] is None and p['d_A'] is None and p['R_sphere_A'] is None,
              f'{tag}: no sphere was used (rcut_A, d_A, R_sphere_A are None)')
        check(p['n_residues'] == N_RESIDUES and len(p['residues']) == N_RESIDUES,
              f'{tag}: the whole input PDB is the pocket ({p["n_residues"]} residues)')
        check(p['caps_added'] == 0,
              f'{tag}: the input was capped already (caps_added {p["caps_added"]})')

        # ---- charges and atom counts
        check(d['pocket_charge'] == POCKET_CHARGE and m['protein_charge'] == POCKET_CHARGE,
              f'{tag}: pocket charge {d["pocket_charge"]:+d} = protein_charge of the YAML')
        check(m['cofactor'] is None and m['cofactor_charge'] is None
              and m['N_cofactor_atoms'] is None,
              f'{tag}: the cofactor keys are present and None (no cofactor)')
        check(d['ligand_charge'] == 0, f'{tag}: ligand charge 0')
        n = d['n_atoms']
        check(n['P'] == N_POCKET_ATOMS and m['N_protein_atoms'] == N_POCKET_ATOMS,
              f'{tag}: pocket has {n["P"]} atoms (the input, nothing cut out)')
        check(n['L'] == n_lig and n['PL'] == n['P'] + n['L'],
              f'{tag}: n_atoms PL {n["PL"]} = P {n["P"]} + L {n["L"]}')

        # ---- the long-range defaults reached the gas model
        lr = d['long_range']
        check(lr == {'gas_d3_range': 'full', 'gas_d3_cutoff_A': 1.0e6,
                     'gas_smoothing_fraction': 0.0, 'gas_lr_coulomb': 'simple'},
              f'{tag}: long_range = {lr}')

        # ---- the energies
        e = d['E_PL_gas_hartrees'] - d['E_P_gas_hartrees'] - d['E_L_gas_hartrees']
        check(abs(e - d['E_interaction_gas_hartrees']) < 1e-9
              and abs(d['E_interaction_gas_kcal'] - e * HARTREE2KCAL) < 1e-3,
              f'{tag}: E_interaction = E_PL - E_P - E_L '
              f'({d["E_interaction_gas_kcal"]:.2f} kcal/mol)')
        ed = d['E_L_gas_hartrees'] - d['E_L_cpcm_hartrees']
        check(abs(ed - d['E_desolvation_hartrees']) < 1e-9,
              f'{tag}: E_desolvation = E_L_gas - E_L_cpcm '
              f'({d["E_desolvation_kcal"]:.2f} kcal/mol)')
        ec = d['E_L_cpcm_hartrees'] - d['E_L_local_min_cpcm_hartrees']
        check(abs(ec - d['E_conformation_hartrees']) < 1e-9,
              f'{tag}: E_conformation = E_cpcm(bound) - E_cpcm(local min) '
              f'({d["E_conformation_kcal"]:.3f} kcal/mol)')
        tot = (d['E_interaction_gas_hartrees'] + d['E_desolvation_hartrees']
               + d['E_conformation_hartrees'])
        check(abs(tot - d['E_binding_proxy_hartrees']) < 1e-9,
              f'{tag}: E_binding_proxy = E_int + E_desolv + E_conf '
              f'({d["E_binding_proxy_kcal"]:.2f} kcal/mol)')

        # ---- the bound conformation
        b = d['bound']
        check(b['method'] == 'restrained minimization' and b['engine'] == 'batched',
              f'{tag}: bound by {b["method"]} ({b["engine"]})')
        check(b['rmsd_reference'] == 'input pose',
              f'{tag}: the RMSD is measured against the {b["rmsd_reference"]}')
        if b.get('torsion_max_dev_deg') is not None:
            check(b['torsion_max_dev_deg'] <= s.restrain_tol_deg + 1e-6,
                  f'{tag}: {b["n_torsions_held"]} torsions held (max dev '
                  f'{b["torsion_max_dev_deg"]:.2e} deg)')
        if not quick:
            check(b['converged'], f'{tag}: bound conformation converged '
                                  f'(fmax {b["fmax_eV_per_A"]:.4f} eV/A)')
            check(d['local_min']['converged'], f'{tag}: local minimum converged')
            check(d['E_conformation_kcal'] > -0.05, f'{tag}: E_conformation >= 0')

        # ---- the structures
        check(bool(d.get('files')) and all(os.path.isfile(os.path.join(s.savedir, v))
                                           for v in d['files'].values()),
              f'{tag}: every file listed in the results exists')
        # the structures are named after the input stem, which carries the conformation number
        base = os.path.join(s.structures_dir, f'tyk2_{conf}_{lig}')
        pdb = f'{base}_pocket_min.pdb'
        check(os.path.isfile(pdb), f'{tag}: {os.path.basename(pdb)} written')
        if os.path.isfile(pdb):
            q = pk.read_pdb(pdb)
            check(all(r == 'ATOM' for r in q.record), f'{tag}: pocket PDB is protein only')
            check(len(q) == N_POCKET_ATOMS,
                  f'{tag}: pocket PDB has the {len(q)} input atoms')
            pockets[lig] = q
        lsdf = f'{base}_ligand_bound.sdf'
        check(os.path.isfile(lsdf), f'{tag}: bound ligand SDF written')
        if os.path.isfile(lsdf):
            z, _ = sdf_atoms(lsdf)
            check(len(z) == n_lig, f'{tag}: bound ligand has {len(z)} atoms (= the input pose)')

    # ---- the two conformations are the same pocket in different positions
    if len(pockets) == 2:
        a, b = (pockets[k] for k in sorted(pockets))
        same = (list(a.name) == list(b.name)
                and [r[:4] for r in a.residues] == [r[:4] for r in b.residues])
        dx = float(np.abs(a.xyz - b.xyz).max()) if same else -1.0
        check(same and dx > 0.0, f'score: the two conformations are the same pocket atoms in '
                                 f'different positions (largest shift {dx:.2f} A)')


def main():
    quick = '--quick' in sys.argv
    check_only = '--check' in sys.argv
    protonation_checks()
    try:
        res, s = load(quick) if check_only else run(quick)
    except SystemExit as err:
        check(False, f'score: the run stopped ({err})')
    except (FileNotFoundError, ValueError) as err:
        check(False, f'score: {err}')
    else:
        checks(res, s, quick)
    print(f'\n{"ALL PASSED" if N_FAIL == 0 else f"{N_FAIL} FAILED"}', flush=True)
    sys.exit(1 if N_FAIL else 0)


if __name__ == '__main__':
    main()

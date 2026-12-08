"""Self-test of the first steps of --calc binding: MM minimization in OpenMM, then the
spherical pocket selection with H caps. Run from this folder:

    bash test_mm_pocket.sh                     the whole suite (one log, the dashboard)
    python self_test_mm_pocket.py              (all checks, defaults: GAFF 2.11, NAGL charges)
    python self_test_mm_pocket.py --quick      (100 minimization steps instead of 1000)

The MM steps run on the CPU (device: cpu) so the results do not depend on the machine; the
last check runs tyk2 on the GPU as well, if OpenMM has a GPU platform (CUDA, HIP, Metal or
OpenCL; OpenCL on Apple silicon), and compares it with the CPU.

Inputs (input_files/)
  tyk2     one ligand; ACE / NME caps written as UNK hetero residues
  bace     3 ligands, 3 disulfides, NH3+ / COO- termini, a tartrate (TLA, given as the
           cofactor bace_tla.sdf) and waters in the PDB
  bace_protein_Hcapped.pdb   the original bace input: its truncated chain ends are an NH2 and
           an aldehyde, so it must stop the run (the protein is used as it is);
           bace_protein.pdb is the same file with the termini made NH3+ / COO-
  A CYM variant of tyk2 is made on the fly (HG of Cys1008 removed).
Outputs go to self_test_output/.

Checks
  MM     protonation states found from the hydrogens (HIP 907, CYX x 6 in bace, CYM 1008 in the
         variant); ACE / NME caps recognized; H-capped chain ends stop the run; a hetero group
         without cofactor_sdf stops the run, with it the SDF replaces the residue; waters
         removed; NAGL charges used (and the antechamber fallback when NAGL is disabled);
         minimization lowers the MM energy; ligand and CA RMSD small (restrained backbone).
  pocket cap hydrogens on every cut bond at the right length and direction; atom names unique
         per residue; PDB round trip; pocket charge (name rules) == sum of the MM residue
         charges; one sphere per ligand file (R_sphere = rcut + half the diagonal of the box
         over all its ligands) and one residue selection on the input protein, cut from every
         ligand's minimized protein: every ligand of a file gets the same pocket.
  gpu    see above.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))

from pergamonn.mm.complex_min import ComplexMinimizer, MMError, MMSettings, read_sdf  # noqa: E402
from pergamonn.protein_tools import pocket as pk                           # noqa: E402

INP = os.path.join(HERE, 'input_files')
OUT = os.path.join(HERE, 'self_test_output')
N_FAIL = 0
N_CHECK = 0


def check(ok, text):
    global N_FAIL, N_CHECK
    print(f'  {"PASS" if ok else "FAIL"}  {text}', flush=True)
    N_CHECK += 1
    N_FAIL += 0 if ok else 1


def pocket_checks(r, tag, cm, sel):
    s = pk.read_pdb(r['protein_pdb'])
    rc = {(k[0], int(k[1])): v for k, v in r['residue_charges'].items()}
    cof = {(c['chain'], int(c['resid']), ''): rc[(c['chain'], int(c['resid']))] for c in cm.cofactors}
    p = pk.extract_pocket(s, selection=sel, residue_charges=cof)   # the residues fixed for the file
    st = p.structure
    ok = True
    for ci, keep, gone in p.caps:
        v = s.xyz[gone] - s.xyz[keep]
        u = (st.xyz[ci] - s.xyz[keep])
        ok &= abs(np.linalg.norm(u) - pk.CAP_BOND[s.element[keep]]) < 1e-9
        ok &= abs(u @ v / np.linalg.norm(u) / np.linalg.norm(v) - 1) < 1e-12
    check(ok and len(p.caps) > 0, f'{tag}: {len(p.caps)} caps on cut bonds, right length and direction')
    check(all(len({st.name[i] for i in res[4]}) == len(res[4]) for res in st.residues),
          f'{tag}: atom names unique in every residue')
    path = os.path.join(OUT, f'{tag}_pocket.pdb')
    pk.write_pdb(st, path)
    rt = pk.read_pdb(path)
    check(rt.name == st.name and np.abs(rt.xyz - st.xyz).max() < 6e-4, f'{tag}: pocket PDB round trip')
    mm_q = sum(rc[(c, int(n))] for c, n, _, _ in p.residues)
    check(p.charge == mm_q, f'{tag}: pocket charge {p.charge} == sum of MM residue charges {mm_q}')
    print(f'        pocket: {p.summary()}')
    return p


def run(tag, protein, ligands, settings, expect):
    print(f'\n{tag}', flush=True)
    t = time.time()
    cm = ComplexMinimizer(protein, settings)
    print(f'  states {{{", ".join(f"{k}: {len(v)}" for k, v in sorted(cm.states.items()))}}}')
    print(f'  caps renamed {cm.renamed_caps}; removed {cm.removed}')
    for state, res in expect.get('states', {}).items():
        check(set(res) <= set(cm.states.get(state, [])), f'{tag}: {state} {res}')
    if 'caps' in expect:
        check(len(cm.renamed_caps) == expect['caps'], f'{tag}: {expect["caps"]} ACE / NME caps recognized')
    if 'cofactor' in expect:
        got = [c['residue'] for c in cm.cofactors]
        check(got == [expect['cofactor']], f'{tag}: cofactor SDF matched to {got}')
    # one box over ALL ligands of the file (input poses) and one residue selection on the input
    # protein, used for every ligand's minimized protein
    lig_xyz = [m.GetConformer().GetPositions() for m in read_sdf(ligands)[0] if m is not None]
    sel = pk.select_pocket(protein, lig_xyz, 8.0)
    allx = np.vstack(lig_xyz)
    p1, p2 = allx.min(0), allx.max(0)
    check(abs(sel.radius - (8.0 + np.linalg.norm(p2 - p1) / 2)) < 1e-9,
          f'{tag}: one sphere for all {len(lig_xyz)} ligand(s): R = rcut + d = {sel.radius:.2f} A, '
          f'{len(sel.keys)} residues')
    pockets = {}
    res = cm.run(ligands, os.path.join(OUT, tag))
    for name, r in res.items():
        if 'error' in r:
            check(False, f'{tag} {name}: {r["error"]}')
            continue
        check(expect.get('charge', 'nagl') in r['charge_method'], f'{tag} {name}: charges {r["charge_method"]}')
        check(r['E_mm_final_kJmol'] < r['E_mm_initial_kJmol'], f'{tag} {name}: MM energy lowered')
        check(r['protein_CA_rmsd_A'] < 1.0 and r['ligand_heavy_rmsd_A'] < 2.0,
              f'{tag} {name}: CA RMSD {r["protein_CA_rmsd_A"]:.2f} A, ligand RMSD {r["ligand_heavy_rmsd_A"]:.2f} A')
        pockets[name] = pocket_checks(r, f'{tag}_{name}', cm, sel)
    if len(pockets) > 1:
        ps = list(pockets.values())
        check(all(q.residues == ps[0].residues and len(q.structure) == len(ps[0].structure)
                  and q.charge == ps[0].charge for q in ps),
              f'{tag}: every ligand gets the same pocket ({len(ps[0].residues)} residues, '
              f'{len(ps[0].structure)} atoms, charge {ps[0].charge})')
    print(f'  {tag}: {time.time() - t:.0f} s')


def gpu_check(protein, ligands):
    """If OpenMM has a GPU platform (CUDA, HIP, Metal, OpenCL): the same complex on the GPU
    and on the CPU. The starting energies (same structure) must agree to 1e-4 relative (single
    precision on GPUs without double support, e.g. Apple), and both minimizations must lower the
    energy to within 0.1 % of each other (the paths differ a little with the precision)."""
    from pergamonn.mm.complex_min import DEVICES, available_platforms
    gpus = [p for p in DEVICES['gpu'] if p in available_platforms()]
    print('\ngpu', flush=True)
    if not gpus:
        print(f'  SKIP  no OpenMM GPU platform installed ({", ".join(available_platforms())})')
        return
    res = {}
    for dev in ('gpu', 'cpu'):
        t = time.time()
        r = ComplexMinimizer(protein, MMSettings(device=dev, nsteps=1000)).run(
            ligands, os.path.join(OUT, f'tyk2_{dev}'))
        r = next(iter(r.values()))
        if 'error' in r:
            check(False, f'{dev}: {r["error"]}')
            return
        res[dev] = r
        print(f'        {dev}: {r["platform"]}, {time.time() - t:.0f} s')
    g, c = res['gpu'], res['cpu']
    check(g['platform'].split()[0] in gpus, f'gpu: ran on {g["platform"]}')
    de = g['E_mm_initial_kJmol'] - c['E_mm_initial_kJmol']
    check(abs(de) < 1e-4 * abs(c['E_mm_initial_kJmol']),
          f'gpu: initial energy {g["E_mm_initial_kJmol"]:.2f} ~ CPU {c["E_mm_initial_kJmol"]:.2f} kJ/mol '
          f'(difference {de:+.3f}, limit 1e-4 relative)')
    check(abs(g['E_mm_final_kJmol'] - c['E_mm_final_kJmol']) < 1e-3 * abs(c['E_mm_final_kJmol']),
          f'gpu: final energy {g["E_mm_final_kJmol"]:.1f} ~ CPU {c["E_mm_final_kJmol"]:.1f} kJ/mol')


def main():
    quick = '--quick' in sys.argv
    os.makedirs(OUT, exist_ok=True)
    kw = dict(nsteps=100 if quick else 1000, device='cpu')
    tyk2 = os.path.join(INP, 'tyk2_protein.pdb')
    with open(tyk2) as fh:
        lines = [l for l in fh if 'HG  CYS A1008' not in l]
    cym = os.path.join(OUT, 'tyk2_cym_protein.pdb')
    with open(cym, 'w') as fh:
        fh.writelines(lines)
    run('tyk2', tyk2, os.path.join(INP, 'tyk2_ligands.sdf'), MMSettings(**kw),
        {'states': {'HIP': ['HIS907A']}, 'caps': 2})
    run('tyk2_cym', cym, os.path.join(INP, 'tyk2_ligands.sdf'), MMSettings(**kw),
        {'states': {'CYM': ['CYS1008A']}})
    run('tyk2_am1bcc', tyk2, os.path.join(INP, 'tyk2_ligands.sdf'),
        MMSettings(charge_methods=('am1bcc',), **kw), {'charge': 'am1bcc'})
    bace = os.path.join(INP, 'bace_protein.pdb')
    tla = os.path.join(INP, 'bace_tla.sdf')
    print('\nbace with H-capped chain ends (NH2, aldehyde)', flush=True)
    try:
        ComplexMinimizer(os.path.join(INP, 'bace_protein_Hcapped.pdb'), MMSettings(cofactor_sdf=tla, **kw))
        check(False, 'bace_Hcapped: chain ends that are not NH3+ / COO- must stop the run')
    except MMError as err:
        check('GLY58A' in str(err) and 'ILE447A' in str(err), f'bace_Hcapped: stops ({str(err)[-110:]})')
    print('\nbace without cofactor_sdf', flush=True)
    try:
        ComplexMinimizer(bace, MMSettings(**kw))
        check(False, 'bace: the tartrate (TLA) without cofactor_sdf must stop the run')
    except MMError as err:
        check('TLA502A' in str(err), f'bace: stops without cofactor_sdf ({str(err)[:90]}...)')
    run('bace', bace, os.path.join(INP, 'bace_ligands.sdf'),
        MMSettings(cofactor_sdf=tla, **kw), {'cofactor': 'TLA502A', 'states': {'CYX': ['CYS216A', 'CYS420A', 'CYS278A', 'CYS443A',
                                              'CYS330A', 'CYS380A']}})
    gpu_check(tyk2, os.path.join(INP, 'tyk2_ligands.sdf'))
    print(f'\nSUMMARY: {N_CHECK} check(s), {N_FAIL} failed')
    print(f'{"ALL PASSED" if N_FAIL == 0 else f"{N_FAIL} CHECK(S) FAILED"}')
    sys.exit(1 if N_FAIL else 0)


if __name__ == '__main__':
    main()

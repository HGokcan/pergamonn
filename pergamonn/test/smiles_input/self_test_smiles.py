"""SMILES input (.smi), for --calc opt only.

A SMILES is a graph: it states the atoms, the bonds, the formal charges and the radicals, and
it states no coordinates. That one gap decides everything here. A geometry has to be made for
it (RDKit ETKDG with a fixed seed, plus an MMFF cleanup), which is a reasonable starting point
for an optimization and is not the structure anybody meant -- so --calc opt accepts .smi and
instant, pes, lcse and binding refuse it, each with its own reason.

What the reader does (pergamonn/utilities/mol_input.py):

  the rows          comma separated, read by where the numbers are, so all four shapes are
                    unambiguous: name,smiles / smiles / name,smiles,charge,mult /
                    smiles,charge,mult. '#' comments and blank lines are skipped. A single
                    trailing number is an error, as a charge and a multiplicity always travel
                    together.
  hydrogens         RDKit normalises them away when it parses a SMILES, so [H]OC([H])([H])[H]
                    and CO are the same molecule and writing them changes nothing: AddHs is
                    what puts them there, and [CH3] keeps its radical because a bracket atom
                    states its hydrogen count exactly.
  the charge        read off the SMILES, which states it exactly. A charge column has to
                    agree with it; a disagreement is an @ ERROR, because one of the two is a
                    typo and guessing which would be worse.
  the multiplicity  the radical electrons plus one. One unpaired electron can only be a
                    doublet; two or more could be the maximum spin or a lower one, so that
                    case says it was assumed unless a column states it.
  the geometry      ETKDG with a fixed seed, then MMFF where it has parameters. A molecule
                    ETKDG cannot embed twice is dropped with a warning, like the molecules
                    the electron-parity check rejects.

Model-free: the reader and an optimization with a stand-in potential, so no model file is
needed. opt_smiles.yaml is the run that uses a real one (aimnet2-nse, because the examples
include a doublet and a triplet).

Run from this folder:   python self_test_smiles.py
"""
import contextlib
import io
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))

from rdkit import Chem                                                   # noqa: E402

from pergamonn.utilities import mol_input as mi                          # noqa: E402

N_FAIL = 0
IN = os.path.join(HERE, 'input_files')
BAD = os.path.join(HERE, 'bad_inputs')


def check(ok, text):
    global N_FAIL
    print(f'  {"PASS" if ok else "FAIL"} {text}', flush=True)
    N_FAIL += not ok
    return ok


def raises(fn, *a, **kw):
    try:
        fn(*a, **kw)
    except mi.MolInputError as err:
        return True, str(err)
    except Exception as err:                                             # noqa: BLE001
        return False, f'{type(err).__name__}: {err}'
    return False, ''


def read(text, name='x.smi'):
    """read_inputs over a .smi written on the fly."""
    folder = tempfile.mkdtemp(prefix='pergamonn_smi_')
    path = os.path.join(folder, name)
    with open(path, 'w') as fh:
        fh.write(text)
    return mi.read_inputs([path], 'smi')


# ---------------------------------------------------------------------------
def rows():
    print('1. the rows, and which column is which')
    got = mi.read_smi_rows(os.path.join(IN, 'ligands.smi'))
    check(len(got) == 7, f'{len(got)} rows read from ligands.smi (comments and blanks skipped)')
    by = {r['name']: r for r in got}
    check(by['ethanol']['smiles'] == 'CCO' and by['ethanol']['charge'] is None,
          'name,smiles: no charge and no multiplicity stated')
    check(by['dioxygen_triplet']['charge'] == 0 and by['dioxygen_triplet']['mult'] == 3,
          'name,smiles,charge,mult: both stated')
    check(any(r['name'] == 'smi6' and r['smiles'] == 'CCCO' for r in got),
          'a row of one column: the name becomes smi<row>')
    got = mi.read_smi_rows
    for text, want, label in (
            ('CCO,0,1\n', ('smi0', 'CCO', 0, 1), 'smiles,charge,mult'),
            ('name,CCO\n', ('name', 'CCO', None, None), 'name,smiles')):
        folder = tempfile.mkdtemp(prefix='pergamonn_smi_')
        p = os.path.join(folder, 'x.smi')
        open(p, 'w').write(text)
        r = got(p)[0]
        check((r['name'], r['smiles'], r['charge'], r['mult']) == want,
              f'{label}: {r["name"]}, {r["smiles"]}, {r["charge"]}, {r["mult"]}')


def row_errors():
    print('2. the rows that stop the run')
    for name, needle, label in (
            ('half_pair.smi', 'one number at the end', 'a charge without a multiplicity'),
            ('with_space.smi', 'no column may hold a space', 'a name with a space'),
            ('charge_mismatch.smi', 'says -1', 'a charge column that disagrees with the SMILES')):
        ok, msg = raises(mi.read_inputs, [os.path.join(BAD, name)], 'smi')
        check(ok and needle in msg, f'{label}: {msg[:72]}...')
    ok, msg = raises(read, 'ethanol,CCO,0,0\n')
    check(ok and 'must be >= 1' in msg, 'a multiplicity below 1')
    ok, msg = raises(read, 'a,b,CCO,0,1\n')
    check(ok, 'too many columns')


def dropped():
    print('3. the molecules that are dropped, not stopped for')
    mols, drop, _, warn = mi.read_inputs([os.path.join(BAD, 'unreadable.smi')], 'smi')
    check([m.key for m in mols] == ['ethanol'],
          'the readable rows of the file are kept')
    check(any('cannot read the SMILES' in w for w in warn),
          'and the unreadable one is reported')
    check([m.key for m in drop] == ['broken'] and drop[0].error,
          f'and it is recorded as a dropped molecule with its reason, so a count of the file '
          f'adds up later: {[(m.key, m.error) for m in drop]}')


def charge_and_spin():
    print('4. the charge from the SMILES, the multiplicity from its radicals')
    mols, _, info, _ = mi.read_inputs([os.path.join(IN, 'ligands.smi')], 'smi')
    by = {m.key: m for m in mols}
    want = {'ethanol': (0, 1), 'acetate': (-1, 1), 'methylammonium': (1, 1),
            'methyl_radical': (0, 2), 'dioxygen_triplet': (0, 3), 'dioxygen_singlet': (0, 1)}
    got = {k: (m.charge, m.mult) for k, m in by.items() if k in want}
    check(got == want, f'the seven molecules of ligands.smi: {got}')
    check(all(m.charge_src == 'smiles' for m in mols),
          'the charge always comes from the SMILES, and the INPUTS section says so: '
          f'{info["charge"]!r}')
    _, _, _, warn = read('biradical,[CH2]\n')
    check(any('is assumed' in w for w in warn),
          'two radical electrons and no column: the multiplicity is reported as assumed')
    _, _, _, warn = read('radical,[CH3]\n')
    check(not any('assumed' in w for w in warn),
          'one radical electron: a doublet is certain, so nothing is announced')
    _, _, _, warn = read('singlet,[CH2],0,1\n')
    check(any('would give 3' in w for w in warn),
          'a column that asks for a lower spin than the radicals allow is honoured, and said')
    _, _, _, warn = read('alanine,CC(N)C(=O)O\n')
    check(any('stereochemistry is not given' in w for w in warn),
          'an undefined stereocentre is reported: the generated geometry picks one')


def hydrogens_and_geometry():
    print('5. hydrogens and the generated geometry')
    mols, _, info, _ = read('methane,C\nradical,[CH3]\nexplicit,[H]OC([H])([H])[H]\n')
    by = {m.key: m.mol for m in mols}
    check(by['methane'].GetNumAtoms() == 5 and by['radical'].GetNumAtoms() == 4,
          'C is methane (5 atoms) and [CH3] keeps its radical (4 atoms): a bracket atom '
          'states its hydrogen count, a bare atom has it filled in')
    check(by['explicit'].GetNumAtoms() == 6,
          'hydrogens written in the SMILES change nothing: RDKit normalises them away and '
          'AddHs puts them back (methanol, 6 atoms)')
    check(all(m.mol.GetConformer().Is3D() for m in mols),
          'every molecule comes out with a 3D geometry')
    check('ETKDG' in info['geometry'] and 'seed' in info['geometry'],
          f'and the INPUTS section says where it came from: {info["geometry"]!r}')
    a, _, _, _ = read('ethanol,CCO\n')
    b, _, _, _ = read('ethanol,CCO\n')
    xa = a[0].mol.GetConformer().GetPositions()
    xb = b[0].mol.GetConformer().GetPositions()
    check((xa == xb).all(), 'the seed is fixed, so the same row gives the same geometry')


def formats():
    print('6. which calculation reads SMILES')
    check(mi.fmt_of('x.smi') == 'smi', "'.smi' is recognised")
    try:
        mi.refuse_format('opt', 'smi')
        check(True, '--calc opt reads it')
    except mi.MolInputError:
        check(False, '--calc opt should read it')
    for calc, needle in (('instant', 'single point needs the geometry'),
                         ('pes', 'scan starts from the geometry'),
                         ('lcse', 'strain of a given pose'),
                         ('binding', 'placed in the pocket')):
        ok, msg = raises(mi.refuse_format, calc, 'smi')
        check(ok and needle in msg, f'--calc {calc} refuses it: {msg[:78]}...')
    # and the folder glob prefers SDF, then XYZ, then SMILES
    folder = tempfile.mkdtemp(prefix='pergamonn_smi_')
    open(os.path.join(folder, 'a.smi'), 'w').write('ethanol,CCO\n')
    (files, fmt), warn = mi.select_input_files(folder)
    check(fmt == 'smi' and not warn, 'a folder of .smi files alone is read as SMILES')
    open(os.path.join(folder, 'b.xyz'), 'w').write('1\nx\nO 0 0 0\n')
    (files, fmt), warn = mi.select_input_files(folder)
    check(fmt == 'xyz' and warn and 'a.smi' in warn[0],
          'with an XYZ beside it the XYZ wins, and the warning names what was left out')


def optimization():
    print('7. an optimization from a .smi file, with a stand-in potential')
    import torch
    from pergamonn.opt_tools import calc_optimization as co

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, coord, numbers, charge, *rest):
            c = coord.float()
            mask = (numbers > 0).float()
            e = ((c ** 2).sum(-1) * mask).sum(-1) * 0.001 + (numbers.float() * mask).sum(-1) * 0.5
            return e + charge, -2.0e-3 * c * mask.unsqueeze(-1), torch.zeros_like(c[..., 0])

    co.load_engrad_fn = lambda key, dev='cpu', engine='AIMNET', lr=None: Toy()
    co.element_errors = lambda fn, numbers, key, charges=None, mults=None: [None] * len(numbers)
    co.mlip_registry.license_warning = lambda keys: None
    out = tempfile.mkdtemp(prefix='pergamonn_smi_out_')
    cfg = {'in_path': HERE, 'in_dir': 'input_files', 'out_path': out, 'out_dir': 'run',
           'model_name': 'wb97m', 'overwrite_pickle': True, 'restrain': False,
           'max_iter': 1, 'opt_steps': 5, 'check_structures': False}
    with contextlib.redirect_stdout(io.StringIO()):
        res = co.calc_optimization(config_dict=cfg,
                                   config_file=os.path.join(HERE, 'x.yaml')).run()
    folder = os.path.join(out, 'run')
    files = sorted(f for f in os.listdir(folder) if f.endswith('.sdf'))
    check(files == ['ligands_local_min.sdf'],
          f'the optimized structures come back as an SDF, not a .smi: {files}')
    got = [m for m in Chem.SDMolSupplier(os.path.join(folder, files[0]), removeHs=False)]
    check(len(got) == 7 and all(m is not None for m in got),
          f'{len(got)} molecules in it, all readable')
    charges = {m.GetProp('_Name'): Chem.GetFormalCharge(m) for m in got}
    check(charges.get('acetate') == -1 and charges.get('methylammonium') == 1,
          f'and they carry their charges: {charges}')
    check(sorted(res['ligands']) == sorted(m.GetProp('_Name') for m in got),
          'the results hold the same molecules, keyed by the names of the file')


def main():
    for fn in (rows, row_errors, dropped, charge_and_spin, hydrogens_and_geometry, formats,
               optimization):
        fn()
    print(f'\nSUMMARY: {N_FAIL} failed check(s)')
    print('ALL PASSED' if not N_FAIL else 'FAILED')
    sys.exit(1 if N_FAIL else 0)


if __name__ == '__main__':
    main()

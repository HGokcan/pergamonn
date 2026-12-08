"""XYZ input: what is read, where the charge and the multiplicity come from, what is refused.

Model-free: everything here is the input layer (pergamonn/utilities/mol_input.py) and the
settings of the calculations, so this needs no model file and runs in a second. The YAMLs of
this suite are the runs that use a real model.

The rules being checked (mol_input's own docstring is the reference):

  one molecule per XYZ file     RDKit refuses a multi-frame XYZ, and in_charges is keyed by
                                file name, so a file with several frames stops the run
  format selection              every *.sdf of the input folder, else every *.xyz; a folder
                                with both is read as SDF with a warning; an in_mol list that
                                mixes the two is an error
  charge and multiplicity       in_charges, then the comment line, then the config keys, then
                                charge 0 and multiplicity 1 -- and in every one of those
                                sources the two are given together or not at all
  electron parity               mult - 1 unpaired electrons have to leave an even number to
                                pair up, so a molecule whose charge and multiplicity disagree
                                about that is dropped, with no results entry
  bonds                         perceived from the coordinates: orders for a closed-shell
                                molecule (and the charge that was given is validated by the
                                perception), connectivity only for an open-shell one
  lcse and binding              refuse XYZ outright: they need the bonds the file states

Run from this folder:   python self_test_xyz.py
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))

from pergamonn.utilities import mol_input as mi                           # noqa: E402

N_FAIL = 0
INPUTS = os.path.join(HERE, 'input_files')
BAD = os.path.join(HERE, 'bad_inputs')


def check(ok, text):
    global N_FAIL
    print(f'  {"PASS" if ok else "FAIL"} {text}', flush=True)
    N_FAIL += not ok
    return ok


def raises(fn, *a, **kw):
    """(True, message) when fn raises MolInputError, else (False, '')."""
    try:
        fn(*a, **kw)
    except mi.MolInputError as err:
        return True, str(err)
    except Exception as err:                                             # noqa: BLE001
        return False, f'{type(err).__name__}: {err}'
    return False, ''


# ---------------------------------------------------------------------------
def selection():
    print('1. which files are read')
    (files, fmt), warn = mi.select_input_files(INPUTS)
    check(fmt == 'xyz' and len(files) == 3 and not warn,
          f'a folder of XYZ files: {fmt}, {len(files)} file(s), no warning')
    tmp = tempfile.mkdtemp(prefix='pergamonn_xyz_')
    try:
        shutil.copy(os.path.join(INPUTS, 'water.xyz'), tmp)
        shutil.copy(os.path.join(HERE, '..', 'lcse', 'input_files', 'jmc_23.sdf'), tmp)
        (files, fmt), warn = mi.select_input_files(tmp)
        check(fmt == 'sdf' and len(files) == 1 and len(warn) == 1 and 'water.xyz' in warn[0],
              'a folder with both formats is read as SDF, and the warning names the XYZ files')
        ok, msg = raises(mi.select_input_files, tmp, ['water.xyz', 'jmc_23.sdf'])
        check(ok and 'one format' in msg, f'an in_mol list that mixes the two: {msg[:60]}...')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def reading():
    print('2. reading one file')
    mol, title, values = mi.read_xyz_molecule(os.path.join(INPUTS, 'acetate.xyz'))
    check(mol.GetNumAtoms() == 7 and mol.GetNumBonds() == 0 and title == 'acetate anion',
          f'acetate.xyz: {mol.GetNumAtoms()} atoms, {mol.GetNumBonds()} bonds, '
          f'title from the comment line ({title!r})')
    check(values == {}, 'a comment line of plain words gives no charge and no multiplicity')
    _, _, values = mi.read_xyz_molecule(os.path.join(INPUTS, 'ethanol.xyz'))
    check(values == {'charge': 0, 'mult': 1},
          f'key=value tokens of the comment line are read: {values}')
    ok, msg = raises(mi.read_xyz_molecule, os.path.join(BAD, 'two_frames.xyz'))
    check(ok and 'frames' in msg, f'a multi-frame file stops the run: {msg[:70]}...')
    tmp = tempfile.mkdtemp(prefix='pergamonn_xyz_')
    try:
        p = os.path.join(tmp, 'numbers.xyz')
        with open(p, 'w') as fh:
            fh.write('1\nchlorine\n17 0.0 0.0 0.0\n')
        ok, msg = raises(mi.read_xyz_molecule, p)
        check(ok and 'element symbols' in msg,
              'an atomic number instead of an element symbol gets a message of its own '
              '(RDKit prints a C++ stack trace and returns nothing)')
        p = os.path.join(tmp, 'count.xyz')
        with open(p, 'w') as fh:
            fh.write('5\nwater\nO 0 0 0\nH 1 0 0\nH 0 1 0\n')
        ok, msg = raises(mi.read_xyz_molecule, p)
        check(ok and 'count line' in msg, f'a count line that disagrees: {msg[:60]}...')
        p = os.path.join(tmp, 'half.xyz')
        with open(p, 'w') as fh:
            fh.write('3\nwater charge=-1\nO 0 0 0\nH 1 0 0\nH 0 1 0\n')
        ok, msg = raises(mi.read_xyz_molecule, p)
        check(ok and 'not at all' in msg,
              'a comment line with a charge and no multiplicity is an error')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def comments():
    print('3. the comment line')
    title, values = mi.parse_comment('name="acetate anion" charge=-1 mult=1 '
                                     'E_hartree=-227.1 Properties=species:S:1:pos:R:3')
    check(title == 'acetate anion' and values == {'charge': -1, 'mult': 1},
          f'the extended XYZ this package writes reads back: {title!r}, {values}')
    check(mi.parse_comment('just a name') == ('just a name', {}),
          'a plain comment line is the title')
    check(mi.parse_comment('')[0] == '', 'an empty comment line gives an empty title')


def table():
    print('4. in_charges')
    got = mi.load_charge_table(os.path.join(INPUTS, 'charges.yaml'))
    check(got == {'acetate.xyz': {'charge': -1, 'mult': 1},
                  'water.xyz': {'charge': 0, 'mult': 1}}, f'charges.yaml: {got}')
    ok, msg = raises(mi.load_charge_table, os.path.join(BAD, 'half_entry.yaml'))
    check(ok and 'no mult' in msg, f'an entry with a charge and no multiplicity: {msg[:60]}...')
    ok, msg = raises(mi.load_charge_table, os.path.join(INPUTS, 'no_such_file.yaml'))
    check(ok and 'not found' in msg, 'a missing in_charges file stops the run')


def sources():
    print('5. where the charge and the multiplicity come from')
    (files, fmt), _ = mi.select_input_files(INPUTS)
    mols, dropped, info, warn = mi.read_inputs(
        files, fmt, charges_path=os.path.join(INPUTS, 'charges.yaml'))
    by = {m.stem: m for m in mols}
    check(by['acetate'].charge == -1 and by['acetate'].charge_src == 'in_charges',
          'acetate: charge -1 from in_charges')
    check(by['ethanol'].charge == 0 and by['ethanol'].charge_src == 'comment line',
          'ethanol: in_charges does not name it, so its comment line decides')
    check(len(mols) == 3 and not dropped, f'{len(mols)} molecules, none dropped')
    check(any('covers 2 of the 3' in w for w in warn),
          'the partial coverage of in_charges is warned about before anything runs')
    # the config keys are ignored entirely when in_charges is given
    mols, _, _, warn = mi.read_inputs(files, fmt, cfg_charge=7, cfg_mult=1,
                                      charges_path=os.path.join(INPUTS, 'charges.yaml'))
    check(all(m.charge_src != 'config' for m in mols)
          and any('are not used' in w for w in warn),
          'in_charges wins over the config keys, and the log says so')
    # without it, the config keys apply to every file the comment lines do not cover. The
    # mapping form is used here because a scalar charge cannot be right for both water and
    # acetate: the parity check below would drop one of them, which is the point of it.
    mols, _, _, _ = mi.read_inputs(files, fmt,
                                   cfg_charge={'water.xyz': 0, 'acetate.xyz': -1},
                                   cfg_mult={'water.xyz': 1, 'acetate.xyz': 1})
    src = {m.stem: (m.charge, m.charge_src) for m in mols}
    check(src.get('acetate') == (-1, 'config') and src.get('water') == (0, 'config')
          and src.get('ethanol') == (0, 'comment line'),
          f'no in_charges: the comment line first, then the config keys ({src})')
    ok, msg = raises(mi.read_inputs, files, fmt, cfg_charge=-1)
    check(ok and 'not at all' in msg, 'a config charge without mult stops the run')
    # A file no source names falls back to charge 0 / multiplicity 1, and the log names it.
    # Here that is the whole safety net doing its job at once: acetate is an anion, so with
    # the default charge 0 it has 31 electrons, which cannot be a singlet - the parity check
    # catches the missing charge and drops the molecule instead of returning a wrong energy.
    mols, dropped, _, warn = mi.read_inputs(files, fmt)
    kept = {m.stem: m.charge_src for m in mols}
    check(kept.get('water') == 'default' and any(
        'charge 0 and multiplicity 1 are used' in w for w in warn),
        f'no source at all: charge 0 and multiplicity 1, and the files are named ({kept})')
    check([m.stem for m in dropped] == ['acetate'],
          'and the parity check catches the anion that was left to the default charge, '
          'rather than computing it as neutral')


def parity():
    print('6. the electron-parity check')
    check(mi.parity_error([8, 1, 1], 0, 1) is None, 'water, charge 0, singlet: fine')
    msg = mi.parity_error([8, 1, 1], 0, 2)
    check(msg and '10 electrons' in msg and 'odd' in msg,
          f'water, charge 0, doublet: {msg}')
    check(mi.parity_error([6, 1, 1, 1], 0, 2) is None, 'methyl radical, charge 0, doublet: fine')
    check(mi.parity_error([8, 1, 1], -1, 2) is None, 'hydroxide + H, charge -1, doublet: fine')
    (files, _), _ = mi.select_input_files(BAD, ['bad_parity.xyz', 'water.xyz'])
    mols, dropped, _, warn = mi.read_inputs(files, 'xyz')
    check(len(mols) == 1 and len(dropped) == 1 and dropped[0].stem == 'bad_parity',
          'the molecule that fails it is dropped and the other is kept')
    check(any('is dropped' in w for w in warn), 'the drop is reported')
    meta = mi.run_metadata(files, 'xyz', mols, dropped)['inputs']
    check(meta['bad_parity.xyz']['dropped'] and not meta['bad_parity.xyz']['molecules'],
          'the metadata records it with its reason, so it is not just missing')


def bonds():
    print('7. bonds perceived from the coordinates')
    (files, fmt), _ = mi.select_input_files(INPUTS)
    mols, _, info, _ = mi.read_inputs(files, fmt,
                                      charges_path=os.path.join(INPUTS, 'charges.yaml'),
                                      perceive=True)
    by = {m.stem: m for m in mols}
    check(all(m.bonds == 'orders' for m in mols),
          'every molecule here is closed shell, so DetermineBonds gives bond orders')
    from rdkit import Chem
    check(Chem.GetFormalCharge(by['acetate'].mol) == -1,
          'the perception puts the -1 of acetate on an atom, so the molecule carries it')
    check(by['ethanol'].mol.GetNumBonds() == 8, 'ethanol: 8 bonds')
    mols, _, info, _ = mi.read_inputs(files, fmt,
                                      charges_path=os.path.join(INPUTS, 'charges.yaml'))
    check(all(m.mol.GetNumBonds() == 0 for m in mols) and 'not perceived' in info['bonds'],
          'without perceive (--calc instant) nothing is perceived at all')
    # open shell: connectivity only, and ring info initialised so rotations work
    tmp = tempfile.mkdtemp(prefix='pergamonn_xyz_')
    try:
        p = os.path.join(tmp, 'methyl.xyz')
        with open(p, 'w') as fh:
            fh.write('4\nmethyl charge=0 mult=2\nC 0 0 0\nH 1.079 0 0\n'
                     'H -0.54 0.934 0\nH -0.54 -0.934 0\n')
        mols, _, info, _ = mi.read_inputs([p], 'xyz', perceive=True)
        rec = mols[0]
        check(rec.bonds == 'connectivity' and rec.mol.GetNumBonds() == 3,
              'an open-shell molecule gets connectivity only (3 bonds, no orders)')
        from rdkit.Chem import rdMolTransforms
        rdMolTransforms.GetDihedralDeg(rec.mol.GetConformer(), 1, 0, 2, 3)
        check(True, 'ring info is initialised, so the dihedral machinery works on it')
        # a charge the geometry cannot support is caught by the perception
        ok, msg = raises(mi.perceive_bonds, mi.read_xyz_molecule(
            os.path.join(INPUTS, 'acetate.xyz'))[0], 0, 1)
        check(ok and 'bond ordering' in msg,
              f'acetate declared neutral: the perception refuses it ({msg[:52]}...)')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def refusals():
    print('8. the calculations that refuse XYZ')
    for calc in ('lcse', 'binding'):
        ok, msg = raises(mi.refuse_xyz, calc, 'xyz')
        check(ok and 'bonds of the file' in msg, f'--calc {calc}: {msg[:66]}...')
    for calc in ('instant', 'opt', 'pes'):
        ok, _ = raises(mi.refuse_xyz, calc, 'xyz')
        check(not ok, f'--calc {calc}: XYZ is accepted')
    from pergamonn.lcse.calc_lcse import LcseSettings, LcseSettingsError
    try:
        LcseSettings.from_dict({'in_path': HERE, 'in_dir': 'input_files'})
        check(False, 'lcse settings with an XYZ folder should stop')
    except LcseSettingsError as err:
        check('XYZ' in str(err), f'--calc lcse settings: {str(err)[:60]}...')


def guards():
    print('9. the limits of an open-shell XYZ in --calc opt')
    from pergamonn.opt_tools.calc_optimization import OptSettings, OptSettingsError
    from pergamonn.opt_tools import calc_optimization as co
    tmp = tempfile.mkdtemp(prefix='pergamonn_xyz_')
    folder = os.path.join(tmp, 'input_files')
    os.makedirs(folder)
    with open(os.path.join(folder, 'methyl.xyz'), 'w') as fh:
        fh.write('4\nmethyl charge=0 mult=2\nC 0 0 0\nH 1.079 0 0\n'
                 'H -0.54 0.934 0\nH -0.54 -0.934 0\n')
    try:
        s = OptSettings.from_dict({'in_path': tmp, 'in_dir': 'input_files',
                                   'out_path': tmp, 'out_dir': 'o', 'restrain': True,
                                   'engine': 'ase'})
        check(s.input_fmt == 'xyz', 'the settings read the folder as XYZ')
        calc = co.calc_optimization.__new__(co.calc_optimization)
        calc.settings = s
        mols, _, _, _ = mi.read_inputs(s.inpfiles, s.input_fmt, perceive=True)
        ok, msg = False, ''
        try:
            calc._refuse_perceived_torsions(mols)
        except OptSettingsError as err:
            ok, msg = True, str(err)
        check(ok and 'bond orders' in msg,
              f'all rotatable torsions of an open-shell XYZ molecule: {msg[:60]}...')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def round_trip():
    print('10. the extended XYZ this package writes')
    tmp = tempfile.mkdtemp(prefix='pergamonn_xyz_')
    water = ([8, 1, 1], [(0, 0, 0.1173), (0, 0.7572, -0.4692), (0, -0.7572, -0.4692)])
    try:
        # scalars only: what --calc opt and --calc pes write, and it reads back as an input
        plain = os.path.join(tmp, 'plain.xyz')
        mi.write_xyz_frames(plain, [(water[0], water[1],
                                     {'name': 'water pose 1', 'charge': 0, 'mult': 1,
                                      'E_hartree': -76.4, 'Converged': 1}, ())])
        mol, title, values = mi.read_xyz_molecule(plain)
        check(title == 'water pose 1' and values == {'charge': 0, 'mult': 1}
              and mol.GetNumAtoms() == 3,
              f'scalars on the comment line read back as an input ({title!r}, {values}, '
              f'{mol.GetNumAtoms()} atoms)')
        # per-atom columns: what --calc instant writes. RDKit's XYZ parser takes no column
        # but the three it knows, so such a file is an output, not an input; the pickle is
        # the machine-readable record of a run.
        cols = os.path.join(tmp, 'columns.xyz')
        mi.write_xyz_frames(cols, [(water[0], water[1],
                                    {'name': 'water', 'charge': 0, 'mult': 1},
                                    [('charges', 1, [-0.68, 0.34, 0.34])])])
        head = open(cols).read().splitlines()[1]
        check('Properties=species:S:1:pos:R:3:charges:R:1' in head,
              f'the extra column is declared in Properties=: {head}')
        ok, msg = raises(mi.read_xyz_molecule, cols)
        check(ok and 'cannot read' in msg,
              'and a file with extra columns is not an input file again (RDKit reads no '
              'column but the three it knows), which is why the pickle is the record')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    for fn in (selection, reading, comments, table, sources, parity, bonds, refusals,
               guards, round_trip):
        fn()
    print(f'\nSUMMARY: {N_FAIL} failed check(s)')
    print('ALL PASSED' if not N_FAIL else 'FAILED')
    sys.exit(1 if N_FAIL else 0)


if __name__ == '__main__':
    main()

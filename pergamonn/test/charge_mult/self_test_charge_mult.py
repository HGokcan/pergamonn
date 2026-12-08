"""How PergamoNN decides the charge and the spin multiplicity of every molecule.

This suite is the worked example of two decision tables. Nothing is guessed: a charge the
run does not know is an error or a reported default, never a silent 0, because a wrong charge
gives a wrong energy with nothing to show for it.

SDF -- the file carries both, so the file decides:

  charge        the sum of the formal charges RDKit reads ('M  CHG' lines, or the charge
                column of the atom block). The config cannot change it: a charge in the YAML
                is reported and ignored.
  multiplicity  the 'multiplicity' SD property, else an 'M  RAD' line, else the config mult,
                else 1. So the config value only ever applies to molecules whose file states
                neither form, and the molecules it was applied to are named in the log.

XYZ -- the file carries neither, so the run has to say:

  both          the in_charges table, else the key=value tokens of the comment line, else the
                config keys, else charge 0 and multiplicity 1. Every source gives the two
                together or not at all.

Both -- the electron-parity check. With N = sum(Z) - charge electrons, mult - 1 unpaired
electrons have to leave an even number to pair up, so N and mult - 1 have the same parity: an
even electron count allows only multiplicity 1, 3, 5 ... and an odd one only 2, 4 ... A
molecule that fails is reported and dropped, with no results entry and a record in the '_run'
metadata of the pickle.

The trap this check exists for is in bad_inputs/no_marker.sdf: a methyl radical written with
three hydrogens and no marker. RDKit does NOT infer a radical from an unfilled valence -- it
adds an implicit hydrogen - so the file reads as a closed-shell molecule and would be
computed as one. 9 electrons cannot be a singlet, so parity catches it.

Model-free: everything here is the input layer, so no model file is needed. The YAMLs of this
suite are the runs that use one, including aimnet2-nse, one of the two models that use a
spin multiplicity (the other is mace-omol-0, 422 MB, so the tests use aimnet2-nse).

Run from this folder:   python self_test_charge_mult.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))

from rdkit import Chem                                                   # noqa: E402

from pergamonn.mlip.spin import rdkit_multiplicity, sdf_multiplicity     # noqa: E402
from pergamonn.utilities import mol_input as mi                          # noqa: E402

N_FAIL = 0
SDF = os.path.join(HERE, 'input_files', 'markers.sdf')
XYZ = os.path.join(HERE, 'input_xyz')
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


def by_name(path):
    """{title: molecule} of an SDF."""
    return {m.GetProp('_Name'): m for m in mi.read_sdf_molecules(path) if m is not None}


# ---------------------------------------------------------------------------
def sdf_charges():
    print('1. SDF: the charge comes from the file')
    mols = by_name(SDF)
    want = {'acetate': -1, 'methylammonium': 1, 'methyl_radical': 0,
            'dioxygen_singlet': 0, 'dioxygen_triplet': 0, 'dioxygen_sd_property': 0}
    got = {k: Chem.GetFormalCharge(m) for k, m in mols.items()}
    check(got == want, f'the six molecules of markers.sdf: {got}')
    # and the config cannot override it
    (files, fmt), _ = mi.select_input_files(os.path.join(HERE, 'input_files'))
    mols, _, info, warn = mi.read_inputs(files, fmt, cfg_charge=5, cfg_mult=1)
    check(all(m.charge_src == 'file' for m in mols)
          and any('charge in the config file is not used' in w for w in warn),
          'a charge in the config file is reported and ignored')
    check(info['charge'].startswith('from the files'),
          f'and the INPUTS section says so: {info["charge"]!r}')
    ok, msg = raises(mi.read_inputs, files, fmt,
                     charges_path=os.path.join(XYZ, 'charges.yaml'))
    check(not ok, 'an in_charges table is not an error with SDF input, just unused')
    _, _, _, warn = mi.read_inputs(files, fmt,
                                   charges_path=os.path.join(XYZ, 'charges.yaml'))
    check(any('in_charges is not used with SDF' in w for w in warn),
          'and the log says it was not used')


def sdf_mults():
    print('2. SDF: the multiplicity, in the order the file decides')
    mols = by_name(SDF)
    table = {name: sdf_multiplicity(m) for name, m in mols.items()}
    check(table['methyl_radical'][:2] == (2, 'M  RAD'),
          'a methyl radical with an M  RAD line: doublet, from the file')
    check(table['dioxygen_triplet'][:2] == (3, 'M  RAD'),
          'O-O written with a radical on each oxygen: triplet, from the file')
    check(table['dioxygen_singlet'][:2] == (1, 'default'),
          'O=O written as a double bond: nothing to read, so 1')
    check(table['acetate'][:2] == (1, 'default') and table['methylammonium'][:2] == (1, 'default'),
          'closed-shell molecules with no marker: 1')
    check(table['dioxygen_sd_property'][:2] == (1, 'sdf'),
          "the 'multiplicity' SD property is read before the M  RAD lines")
    note = table['dioxygen_sd_property'][2]
    check(note and 'SD property is used' in note,
          f'and a file that disagrees with itself is warned about: {note}')
    # the config value, and the fact that it only reaches the molecules the file is silent on
    (files, fmt), _ = mi.select_input_files(os.path.join(HERE, 'input_files'))
    mols, _, _, warn = mi.read_inputs(files, fmt, cfg_mult=3)
    src = {m.key: (m.mult, m.mult_src) for m in mols}
    check(src['acetate'] == (3, 'config') and src['methyl_radical'] == (2, 'M  RAD')
          and src['dioxygen_sd_property'] == (1, 'sdf'),
          f'mult: 3 reaches only the molecules whose file states nothing ({src})')
    check(any('is used for 3 molecule(s)' in w for w in warn)
          and any('is not used for 3 molecule(s)' in w for w in warn),
          'the log names both groups: where the config value was used and where it was not')
    check(rdkit_multiplicity(mols[0].mol, 3)[0] == src['acetate'][0],
          'rdkit_multiplicity (used by opt, pes and lcse) follows the same order')


def the_trap():
    print('3. SDF: a radical whose file says nothing is NOT read as a radical')
    m = mi.read_sdf_molecules(os.path.join(BAD, 'no_marker.sdf'))[0]
    from rdkit.Chem import Descriptors
    check(Descriptors.NumRadicalElectrons(m) == 0
          and m.GetAtomWithIdx(0).GetNumImplicitHs() == 1,
          'RDKit gives the carbon an implicit hydrogen instead of a radical electron, '
          'so a methyl radical with no marker reads as methane')
    check(sdf_multiplicity(m)[:2] == (1, 'default'),
          'which means the multiplicity comes out as 1, not 2')
    numbers = [a.GetAtomicNum() for a in m.GetAtoms()]
    msg = mi.parity_error(numbers, 0, 1)
    check(msg and '9 electrons' in msg,
          f'and the parity check is what catches it: {msg}')
    (files, _), _ = mi.select_input_files(BAD, ['no_marker.sdf'])
    mols, dropped, _, warn = mi.read_inputs(files, 'sdf')
    check(not mols and len(dropped) == 1,
          'so the molecule is dropped rather than computed as a closed-shell methane')
    check(any('is dropped' in w for w in warn)
          and mi.run_metadata(files, 'sdf', mols, dropped)['inputs']
              ['no_marker.sdf']['dropped'],
          'the drop is reported and recorded in the metadata')


def xyz_sources():
    print('4. XYZ: the run says, in a fixed order')
    (files, fmt), _ = mi.select_input_files(XYZ)
    mols, _, info, warn = mi.read_inputs(files, fmt,
                                         charges_path=os.path.join(XYZ, 'charges.yaml'))
    src = {m.key: (m.charge, m.charge_src, m.mult, m.mult_src) for m in mols}
    check(src['acetate'][:2] == (-1, 'in_charges') and src['acetate'][2:] == (1, 'in_charges'),
          'acetate: both values from in_charges')
    check(src['methyl_radical'][2:] == (2, 'in_charges'),
          'the methyl radical: a doublet, because the table says so')
    check(src['dioxygen'][:2] == (0, 'comment line') and src['dioxygen'][2:] == (3, 'comment line'),
          'dioxygen: in_charges does not name it, so its own comment line decides (mult 3)')
    check(any('covers 2 of the 3' in w for w in warn),
          'the partial coverage of the table is reported before anything runs')
    # the config keys only when there is no table, and never half of them
    mols, _, _, _ = mi.read_inputs(files, fmt, cfg_charge={'acetate.xyz': -1},
                                   cfg_mult={'acetate.xyz': 1})
    src = {m.key: m.charge_src for m in mols}
    check(src.get('acetate') == 'config' and src.get('dioxygen') == 'comment line',
          f'no table: the comment line first, then the config keys ({src})')
    ok, msg = raises(mi.read_inputs, files, fmt, cfg_mult=3)
    check(ok and 'not at all' in msg, f'mult without charge: {msg[:62]}...')
    ok, msg = raises(mi.load_charge_table, os.path.join(HERE, 'input_xyz', 'charges.yaml'))
    check(not ok, 'a complete in_charges table loads')


def parity_both():
    print('5. the parity check, on both formats')
    cases = [([8, 1, 1], 0, 1, True), ([8, 1, 1], 0, 2, False),
             ([6, 1, 1, 1], 0, 2, True), ([6, 1, 1, 1], 0, 1, False),
             ([8, 8], 0, 3, True), ([8, 8], 0, 2, False),
             ([6, 6, 8, 8, 1, 1, 1], -1, 1, True), ([6, 6, 8, 8, 1, 1, 1], 0, 1, False)]
    for numbers, charge, mult, want in cases:
        ok = mi.parity_error(numbers, charge, mult) is None
        check(ok == want, f'{len(numbers)} atoms, charge {charge}, mult {mult}: '
                          f'{"allowed" if ok else "impossible"}')
    # the same anion, declared neutral in its comment line
    (files, _), _ = mi.select_input_files(BAD, ['wrong_charge.xyz'])
    mols, dropped, _, _ = mi.read_inputs(files, 'xyz')
    check(not mols and dropped and '31 electrons' in dropped[0].error,
          f'an acetate declared neutral is dropped: {dropped[0].error if dropped else "kept"}')


def main():
    for fn in (sdf_charges, sdf_mults, the_trap, xyz_sources, parity_both):
        fn()
    print(f'\nSUMMARY: {N_FAIL} failed check(s)')
    print('ALL PASSED' if not N_FAIL else 'FAILED')
    sys.exit(1 if N_FAIL else 0)


if __name__ == '__main__':
    main()

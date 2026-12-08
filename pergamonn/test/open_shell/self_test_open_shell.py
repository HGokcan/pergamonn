"""Open-shell molecules: which model can compute them, and where their multiplicity comes from.

Two models in the registry use the spin multiplicity of a molecule: AIMNet2-NSE
(aimnet2-nse) and MACE-OMOL (mace-omol-0), both marked open_shell: true. Every other model is
closed-shell and refuses a molecule whose multiplicity is above 1 -- it is left out of the
results with an error_* entry rather than computed as if it were a singlet. These tests use
aimnet2-nse, which is 4 x 9 MB on first use rather than mace-omol-0's 422 MB.

The three ways a run learns that a molecule is open shell, all checked here with no model:

  SDF           an 'M  RAD' line, or a 'multiplicity' SD property. One unpaired electron can
                only be a doublet; two or more could be the maximum spin or a lower state, so
                that case is reported as an assumption (pergamonn.mlip.spin.sdf_multiplicity).
  XYZ           in_charges, or the comment line: an XYZ carries neither a charge nor a spin.
  the config    mult, for the molecules whose file states nothing at all.

The YAMLs of this suite are the runs that use aimnet2-nse for real (4 x 9 MB on first use);
--calc instant is enough to exercise the model, so that is what they do.

Run from this folder:   python self_test_open_shell.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))

import yaml                                                              # noqa: E402

from pergamonn.utilities import mol_input as mi                          # noqa: E402

N_FAIL = 0
SDF = os.path.join(HERE, 'input_files', 'radicals.sdf')
XYZ = os.path.join(HERE, 'input_xyz')
BAD = os.path.join(HERE, 'bad_inputs')
REGISTRY = os.path.join(HERE, '..', '..', 'mlip_models', 'registry.yaml')


def check(ok, text):
    global N_FAIL
    print(f'  {"PASS" if ok else "FAIL"} {text}', flush=True)
    N_FAIL += not ok
    return ok


# ---------------------------------------------------------------------------
def models():
    print('1. which models use the spin multiplicity')
    with open(REGISTRY) as fh:
        reg = yaml.safe_load(fh) or {}
    entries = reg.get('models') or {}
    open_shell = sorted(k for k, v in entries.items() if (v or {}).get('open_shell'))
    check(open_shell == ['aimnet2-nse', 'mace-omol-0'],
          f'open_shell: true in the registry: {open_shell} (every other model is closed-shell '
          f'and refuses multiplicity > 1)')
    check(len(entries) > 1, f'{len(entries)} models in the registry, so the check above means '
                            f'something')
    phases = {k: (entries.get(k) or {}).get('phase') for k in open_shell}
    check(set(phases.values()) == {'gas'},
          f'both are gas-phase models ({phases}), so an open-shell run is a gas-phase run: '
          f'there is no open-shell CPCM model, which is also why --calc lcse drops radicals')


def from_sdf():
    print('2. SDF: the file states it')
    mols, dropped, info, warn = mi.read_inputs([SDF], 'sdf')
    got = {m.key: (m.mult, m.mult_src) for m in mols}
    check(got.get('ethanol') == (1, 'default'), 'ethanol: nothing to read, so a singlet')
    check(got.get('methyl_radical') == (2, 'M  RAD'),
          'the methyl radical: a doublet from its M  RAD line')
    check(got.get('dioxygen_triplet') == (3, 'M  RAD'),
          'O-O with a radical on each oxygen: a triplet from its M  RAD lines')
    check(any('is assumed' in w for w in warn),
          'and the triplet is reported as an assumption: two radical electrons could also be '
          'an open-shell singlet, which is written identically')
    check(not dropped, 'nothing is dropped: every multiplicity here is parity-consistent')
    check('M  RAD' in info['multiplicity'],
          f'the INPUTS section names the sources: {info["multiplicity"]!r}')


def from_config():
    print('3. the config: for a file that states nothing')
    path = os.path.join(BAD, 'no_marker.sdf')
    mols, dropped, _, _ = mi.read_inputs([path], 'sdf')
    check(not mols and len(dropped) == 1,
          'a radical with no marker reads as a closed-shell molecule, and the parity check '
          'drops it (9 electrons cannot be a singlet)')
    mols, dropped, _, warn = mi.read_inputs([path], 'sdf', cfg_mult=2)
    check(len(mols) == 1 and mols[0].mult == 2 and mols[0].mult_src == 'config',
          'mult: 2 in the config is the only way to say what the file does not')
    check(any('is used for 1 molecule(s)' in w for w in warn),
          'and the log names the molecules the config value was applied to')


def from_xyz():
    print('4. XYZ: the run states it')
    (files, fmt), _ = mi.select_input_files(XYZ)
    mols, dropped, _, _ = mi.read_inputs(files, fmt,
                                         charges_path=os.path.join(XYZ, 'charges.yaml'))
    got = {m.key: (m.charge, m.mult, m.mult_src) for m in mols}
    check(got.get('methyl_radical') == (0, 2, 'in_charges'),
          f'the methyl radical: a doublet from in_charges ({got.get("methyl_radical")})')
    check(got.get('dioxygen_triplet') == (0, 3, 'in_charges'),
          'dioxygen: a triplet from in_charges')
    check(got.get('ethanol') == (0, 1, 'in_charges'),
          'and the closed-shell molecule of the same folder is stated too')
    check(not dropped, 'nothing is dropped')


def parity():
    print('5. the parity check still guards the pairs')
    check(mi.parity_error([6, 1, 1, 1], 0, 2) is None,
          'a methyl radical as a doublet: 9 electrons, allowed')
    check(mi.parity_error([6, 1, 1, 1], 0, 3) is not None,
          'the same molecule as a triplet: impossible, so it would be dropped')
    check(mi.parity_error([8, 8], 0, 3) is None and mi.parity_error([8, 8], 0, 1) is None,
          'O2 as a triplet and as an open-shell singlet are both arithmetically possible, '
          'which is exactly why the file has to say which one it means')


def main():
    for fn in (models, from_sdf, from_config, from_xyz, parity):
        fn()
    print(f'\nSUMMARY: {N_FAIL} failed check(s)')
    print('ALL PASSED' if not N_FAIL else 'FAILED')
    sys.exit(1 if N_FAIL else 0)


if __name__ == '__main__':
    main()

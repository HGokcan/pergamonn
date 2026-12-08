"""Tests of pergamonn/utilities/units.py, the one place a conversion factor is defined.

  1. consistency: every pair is each other's inverse, and the derived factors
     (EV2KCAL, KJ2HARTREE, hartree/bohr -> eV/angstrom) follow from the base ones
  2. reference values: the constants against ase.units and scipy.constants (CODATA), to
     1e-7 relative -- enough to catch a typo, loose enough for the CODATA edition those
     libraries happen to use (PERGAMONN pins CODATA 2018 on purpose, so a dependency
     upgrade cannot move a published energy). Skipped if ase / scipy are not installed.
  3. no hard-coded factors: no .py file of the package writes a conversion number itself
     (the whole point of the module); the dashboard's JavaScript copy is filled in from
     units.py, which is checked too.
  4. the model units of the registry (`units:` length / energy) and the wrapper that
     converts a bohr / hartree model to angstrom and eV (pergamonn.mlip.engrad.EnGrad_Units)

Run from this folder:  python self_test_units.py      (or bash test_units.sh)
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(PKG))

from pergamonn.utilities import units as u                      # noqa: E402

N_FAIL = 0
N_CHECK = 0
# the numbers that must not appear anywhere but in units.py (a few digits of each factor)
LITERALS = (r'27\.21138', r'627\.5094', r'23\.0605', r'0\.5291772', r'51\.42206', r'4\.184')
# files allowed to contain them: units.py itself, and this test. By name, not by path: the
# walk below goes through the INSTALLED package, while the copy of this file that is running
# may be anywhere (`pergamonn --test` runs the suites in the user's working folder), so a
# path would exempt the wrong one and this test would fail on itself.
ALLOWED_NAMES = ('self_test_units.py',)
ALLOWED = {os.path.join(PKG, 'utilities', 'units.py'), os.path.abspath(__file__)}


def check(ok, msg):
    global N_FAIL, N_CHECK
    print(f'  {"PASS" if ok else "FAIL"} {msg}', flush=True)
    N_CHECK += 1
    N_FAIL += 0 if ok else 1
    return ok


def close(a, b, tol=1e-7):
    return abs(a - b) <= tol * max(abs(a), abs(b))


def consistency():
    print('1. consistency')
    for a, b, name in ((u.HARTREE2EV, u.EV2HARTREE, 'HARTREE2EV / EV2HARTREE'),
                       (u.HARTREE2KCAL, u.KCAL2HARTREE, 'HARTREE2KCAL / KCAL2HARTREE'),
                       (u.EV2KCAL, u.KCAL2EV, 'EV2KCAL / KCAL2EV'),
                       (u.KJ2KCAL, u.KCAL2KJ, 'KJ2KCAL / KCAL2KJ'),
                       (u.KJ2HARTREE, u.HARTREE2KJ, 'KJ2HARTREE / HARTREE2KJ'),
                       (u.NM2ANGSTROM, u.ANGSTROM2NM, 'NM2ANGSTROM / ANGSTROM2NM'),
                       (u.BOHR2ANGSTROM, u.ANGSTROM2BOHR, 'BOHR2ANGSTROM / ANGSTROM2BOHR'),
                       (u.HARTREE_PER_BOHR2EV_PER_ANGSTROM, u.EV_PER_ANGSTROM2HARTREE_PER_BOHR,
                        'hartree/bohr <-> eV/angstrom')):
        check(close(a * b, 1.0, 1e-14), f'{name}: inverses ({a:.8g} x {b:.8g} = {a * b:.15f})')
    check(close(u.EV2KCAL, u.HARTREE2KCAL / u.HARTREE2EV, 1e-14),
          f'EV2KCAL = HARTREE2KCAL / HARTREE2EV ({u.EV2KCAL:.8f})')
    check(close(u.KJ2HARTREE, 1.0 / (4.184 * u.HARTREE2KCAL), 1e-14),
          f'KJ2HARTREE = 1 / (4.184 x HARTREE2KCAL) ({u.KJ2HARTREE:.10f})')
    check(close(u.HARTREE_PER_BOHR2EV_PER_ANGSTROM, u.HARTREE2EV / u.BOHR2ANGSTROM, 1e-14),
          f'hartree/bohr -> eV/angstrom = HARTREE2EV / BOHR2ANGSTROM '
          f'({u.HARTREE_PER_BOHR2EV_PER_ANGSTROM:.6f})')
    check(u.LENGTH_UNITS['angstrom'] == 1.0 and u.ENERGY_UNITS['ev'] == 1.0
          and close(u.LENGTH_UNITS['bohr'], u.BOHR2ANGSTROM, 1e-14)
          and close(u.ENERGY_UNITS['hartree'], u.HARTREE2EV, 1e-14),
          'LENGTH_UNITS / ENERGY_UNITS (model units -> angstrom / eV)')


def reference_values():
    print('2. reference values (ase.units, scipy.constants)')
    try:
        from ase import units as au
        check(close(u.HARTREE2EV, au.Hartree), f'HARTREE2EV vs ase.units.Hartree '
              f'({u.HARTREE2EV:.9f} vs {au.Hartree:.9f})')
        check(close(u.BOHR2ANGSTROM, au.Bohr), f'BOHR2ANGSTROM vs ase.units.Bohr '
              f'({u.BOHR2ANGSTROM:.9f} vs {au.Bohr:.9f})')
        check(close(u.EV2KCAL, 1.0 / (au.kcal / au.mol)), f'EV2KCAL vs ase.units.kcal/mol '
              f'({u.EV2KCAL:.7f} vs {1.0 / (au.kcal / au.mol):.7f})')
    except ImportError:
        print('  SKIP ase is not installed', flush=True)
    try:
        from scipy import constants as sc
        check(close(u.HARTREE2EV, sc.physical_constants['Hartree energy in eV'][0]),
              f'HARTREE2EV vs scipy ({sc.physical_constants["Hartree energy in eV"][0]:.9f})')
        check(close(u.BOHR2ANGSTROM, sc.physical_constants['Bohr radius'][0] * 1e10),
              f'BOHR2ANGSTROM vs scipy ({sc.physical_constants["Bohr radius"][0] * 1e10:.9f})')
        kcal = sc.physical_constants['Hartree energy'][0] * sc.N_A / 4184.0
        check(close(u.HARTREE2KCAL, kcal), f'HARTREE2KCAL vs scipy ({u.HARTREE2KCAL:.7f} vs '
              f'{kcal:.7f})')
    except ImportError:
        print('  SKIP scipy is not installed', flush=True)


def no_hard_coded():
    print('3. no conversion number outside units.py')
    bad = []
    for root, dirs, files in os.walk(PKG):
        dirs[:] = [d for d in dirs if d not in ('__pycache__', 'docs_html', '.git',
                                               'mlip_models', 'build', 'dist',
                                               '_to_delete', 'pergamonn.egg-info')]
        for f in files:
            if not f.endswith('.py'):
                continue
            path = os.path.join(root, f)
            if path in ALLOWED or f in ALLOWED_NAMES:
                continue
            text = open(path, encoding='utf8', errors='replace').read()
            for pat in LITERALS:
                for m in re.finditer(pat, text):
                    line = text[:m.start()].count('\n') + 1
                    src = text.splitlines()[line - 1]
                    if src.lstrip().startswith('#'):          # a comment may quote a value
                        continue
                    bad.append(f'{os.path.relpath(path, PKG)}:{line}: {src.strip()[:70]}')
    check(not bad, 'every conversion comes from pergamonn.utilities.units'
          if not bad else f'hard-coded factors found:\n      ' + '\n      '.join(bad))
    dash = os.path.join(PKG, 'test', 'dashboard.py')
    text = open(dash).read()
    check('@@H2K@@' in text and 'HARTREE2KCAL' in text,
          "test/dashboard.py: the JavaScript constant of the page is filled in from units.py")


def model_units():
    print('4. model units (registry `units:`, EnGrad_Units)')
    from pergamonn.mlip import registry as reg
    names = reg.registry().names()
    other = [f'{n}: {reg.resolve(n).length_unit} / {reg.resolve(n).energy_unit}' for n in names
             if not (reg.resolve(n).length_unit == 'angstrom' and reg.resolve(n).energy_unit == 'ev')]
    check(not other, 'every model of the registry is angstrom / eV, so nothing is converted today'
          if not other else f'models in other units: {other} (converted by EnGrad_Units)')

    # an unknown unit in a registry entry must be refused, not silently ignored
    models = reg.registry().models
    models['__units_test__'] = dict(models[names[0]], units={'length': 'furlong'})
    try:
        reg.resolve('__units_test__')
        check(False, 'an unknown length unit in the registry is refused')
    except reg.ModelError as err:
        check('furlong' in str(err), f'an unknown length unit is refused ({str(err)[-60:]})')
    finally:
        del models['__units_test__']

    # the conversion itself, on a toy model: no model file needed
    try:
        import torch
    except ImportError:
        print('  SKIP EnGrad_Units: torch is not installed', flush=True)
        return
    from pergamonn.mlip.engrad import EnGrad_Units

    class Toy(torch.nn.Module):
        """E = sum |r| in the model's own units, forces -r/|r|, charges 0."""

        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))      # so .parameters() has a device
            self.elements = {1, 6}
            self.charged = True
            self.open_shell = False

        def forward(self, coord, numbers, charge, mult=None):
            e = coord.norm(dim=-1).sum(-1)
            f = -coord / coord.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            return e, f, torch.zeros_like(coord[..., 0])

    spec = reg.resolve(names[0])
    au_spec = spec.__class__(**{**spec.__dict__, 'length_unit': 'bohr', 'energy_unit': 'hartree'})
    toy = Toy()
    wrapped = EnGrad_Units(toy, au_spec)
    coord = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]])       # angstrom
    z, q = torch.tensor([[1, 1]]), torch.tensor([0.0])
    e_model, f_model, _ = toy(coord / u.BOHR2ANGSTROM, z, q)         # what the model itself sees
    e, f, _ = wrapped(coord, z, q)
    # the models work in float32 (as every wrapper of pergamonn.mlip.engrad does), so the
    # scaling is exact only to float32 precision (~1e-7 relative), not to 1e-12
    tol = 1e-6
    check(close(float(e), float(e_model) * u.HARTREE2EV, tol),
          f'EnGrad_Units: energy hartree -> eV ({float(e_model):.6f} Eh = {float(e):.4f} eV, '
          f'float32, tolerance {tol:g})')
    check(close(float(f.abs().max()),
                float(f_model.abs().max()) * u.HARTREE_PER_BOHR2EV_PER_ANGSTROM, tol),
          f'EnGrad_Units: forces hartree/bohr -> eV/angstrom '
          f'(x {u.HARTREE_PER_BOHR2EV_PER_ANGSTROM:.4f}, float32, tolerance {tol:g})')
    check(float(e) == float(wrapped(coord, z, q)[0]), 'EnGrad_Units: repeated call is identical')
    check(wrapped.elements == toy.elements and wrapped.charged is True
          and wrapped.open_shell is False,
          'EnGrad_Units: elements, charged and open_shell pass through')
    check(next(wrapped.parameters()).device == next(toy.parameters()).device,
          'EnGrad_Units: .parameters() reaches the inner model (device detection)')


if __name__ == '__main__':
    consistency()
    reference_values()
    no_hard_coded()
    model_units()
    print(f'\nSUMMARY: {N_CHECK} check(s), {N_FAIL} failed')
    print('ALL PASSED' if N_FAIL == 0 else f'{N_FAIL} CHECK(S) FAILED')
    sys.exit(1 if N_FAIL else 0)

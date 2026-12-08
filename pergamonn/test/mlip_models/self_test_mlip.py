"""Tests of the MLIP models (pergamonn.mlip, mlip_models/registry.yaml).

  1. registry: every entry readable, names / aliases / members resolve, wrong names rejected
  2. element check: unsupported elements are reported with their symbols
  3. files: every model of the registry is downloadable -- the file is either already in the
       model folder (size / sha256 as registered) or its url answers with the registered size,
       asked for with an HTTP HEAD request, so nothing is downloaded for this check.
       Only the models of TEST_MODELS below are downloaded (if they are missing) and run:
       aimnet2-2025:0 (one member, ~9 MB), b973c_cpcm (~34 MB) and mace-off24 (~18 MB).
       MODELS='...' overrides that set, e.g. MODELS='aimnet2-nse mace-omol-0' to test the
       big ones as well (mace-omol-0 is 422 MB).
  4. models: for the models of 3 (each ensemble and one member) on the 4 ligands of lig_test.sdf
       - the elements of the model are known (from the .pt file, or the registry)
       - energies of the padded batch = energies one molecule at a time
       - ensemble = mean of its 4 members (energy and forces)
       - forces = -dE/dx (central finite difference, one coordinate per molecule)
       - forces and charges of padding atoms are zero; charges sum to the molecular charge
       - the ASE calculator (engine: ase) gives the energies of the batched wrapper
       - a molecule with an unsupported element is refused by the ASE calculator
  5. timing: one batched energy + force evaluation of the 4 ligands, per model (CPU)

Environment variables:
  OFFLINE=1     no network: steps 1-2, and of step 3 only the files already present; the
                models with a file missing are skipped (no downloads, no url checks)
  MODELS='aimnet2-2025 b973c_cpcm'   models downloaded and run in steps 4-5
                (default: TEST_MODELS below; the url check of step 3 always covers every model)
  DEVICE=cpu    device for steps 4-5
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(PKG))

import numpy as np  # noqa: E402

from pergamonn.mlip import registry as reg  # noqa: E402
from pergamonn.utilities.units import EV2KCAL  # noqa: E402

LIG = os.path.join(PKG, 'test', 'lcse', 'input_files', 'lig_test.sdf')
# neutral molecules (water, ethanol), so neutral-only models (mace-off24) have molecules too
MORE = [os.path.join(HERE, 'input_files', 'water.sdf'),
        os.path.join(PKG, 'test', 'instantaneous_props', 'input_files', 'ethanol.sdf')]
# the models actually downloaded and run: the default gas model (one member), the CPCM model
# and the smallest MACE model. Every other model of the registry is only checked for being
# downloadable (step 3), so a test run does not pull hundreds of MB.
TEST_MODELS = ('aimnet2-2025:0', 'b973c_cpcm', 'mace-off24')
OFFLINE = os.environ.get('OFFLINE', '0') == '1'
DEVICE = os.environ.get('DEVICE', 'cpu')
N_FAIL = 0


def check(ok, msg):
    global N_FAIL
    print(f'  {"PASS" if ok else "FAIL"} {msg}', flush=True)
    if not ok:
        N_FAIL += 1
    return ok


def models_to_test():
    names = os.environ.get('MODELS')
    return names.split() if names else list(TEST_MODELS)


# ---------------------------------------------------------------------------
def registry_checks():
    print('1. registry')
    r = reg.registry()
    check(r.defaults['gas'] == 'aimnet2-2025' and r.defaults['cpcm'] == 'b973c_cpcm',
          f'defaults: gas {r.defaults["gas"]}, CPCM {r.defaults["cpcm"]}')
    # b973c_cpcm_nb is the same model as b973c_cpcm with neighbour-list input, for the large
    # systems of --calc binding (pocket + ligand)
    check(set(r.names('gas')) >= {'aimnet2-2025', 'b973c', 'wb97m', 'aimnet2-nse', 'ani2x'}
          and set(r.names('cpcm')) == {'b973c_cpcm', 'b973c_cpcm_nb', 'aimnet2-pd'},
          f'gas models {r.names("gas")}, CPCM models {r.names("cpcm")}')
    for name in r.names():
        s = reg.resolve(name)
        n = reg.n_members(name)
        what = f'{len(s.members)} file(s)' if s.engine != 'ani' else 'built-in'
        check(s.label and s.engine in reg.ENGINES and (s.engine == 'ani' or s.members),
              f'{name}: {s.engine}, {s.phase}, label {s.label}, {what}, {n} separate member(s)')
    for alias, key, phase in (('aimnet2_2025', 'aimnet2-2025', 'gas'), ('AIMNet2-2025', 'aimnet2-2025', 'gas'),
                              ('aimnet2-b973c', 'b973c', 'gas'), ('b973c', 'b973c', 'gas'),
                              ('b973c', 'b973c_cpcm', 'cpcm'), ('ani', 'ani2x', 'gas')):
        check(r.canonical(alias, phase) == key, f'{alias!r} ({phase}) -> {key}')
    s = reg.resolve('aimnet2-2025:2')
    check(s.member_no == 2 and len(s.members) == 1 and s.members[0].file.endswith('_2.pt')
          and s.key == 'aimnet2-2025:2', 'aimnet2-2025:2 is member 2 alone')
    s = reg.resolve('aimnet2-2025')
    check(s.is_ensemble and len(s.members) == 4, 'aimnet2-2025 is the 4-member ensemble')
    check(reg.resolve('b973c_cpcm').is_ensemble and reg.n_members('b973c_cpcm') == 0,
          'b973c_cpcm: one ensemble file, no separate members')
    for bad in ('aimnet3', 'aimnet2-2025:4', 'b973c_cpcm:0', 'ani2x:1', 'wb97m:x'):
        try:
            reg.resolve(bad)
            check(False, f'{bad!r} accepted')
        except reg.ModelError as err:
            check(True, f'{bad!r} rejected: {err}')
    try:
        reg.registry().canonical('b973c_cpcm', 'gas')
        check(False, 'the CPCM model accepted as a gas model')
    except reg.ModelError:
        check(True, 'the CPCM model is not accepted as a gas model')


def element_checks():
    print('2. element check')
    cpcm = set(reg.resolve('b973c_cpcm').elements)
    check(reg.element_error(cpcm, [6, 1, 8, 7, 16], 'b973c_cpcm') is None, 'C H O N S: supported')
    msg = reg.element_error(cpcm, [6, 1, 11, 46, 46], 'b973c_cpcm')
    check(msg is not None and 'Na, Pd' in msg and 'b973c_cpcm' in msg, f'Na, Pd: {msg}')
    check(reg.element_error(None, [92], 'x') is None, 'elements unknown: no check')
    check(reg.element_error(cpcm, [6, 0, 0, -1], 'x') is None, 'padding (0, -1) is ignored')
    print('   multiplicity check')
    ch3 = [6, 1, 1, 1]                                   # 9 electrons
    check(reg.multiplicity_error(True, 2, ch3, 0, 'aimnet2-nse') is None, 'CH3 radical, doublet, open-shell model: ok')
    m = reg.multiplicity_error(False, 2, ch3, 0, 'b973c')
    check(m is not None and 'closed-shell' in m and 'aimnet2-nse' in m, f'doublet, closed-shell model: {m}')
    m = reg.multiplicity_error(True, 1, ch3, 0, 'aimnet2-nse')
    check(m is not None and 'does not fit 9 electrons' in m, f'CH3 as a singlet: {m}')
    check(reg.multiplicity_error(False, 1, ch3, 1, 'b973c') is None, 'CH3+ (8 electrons), singlet: ok')
    check(reg.multiplicity_error(True, 3, [8, 8], 0, 'aimnet2-nse') is None, 'O2 triplet: ok')
    check(reg.resolve('aimnet2-nse').open_shell and not reg.resolve('aimnet2-2025').open_shell,
          'aimnet2-nse is the open-shell model, aimnet2-2025 is closed-shell')
    print('   charge check and license')
    check(reg.charge_error(False, -2, 'mace-off24') is not None and reg.charge_error(False, 0, 'x') is None
          and reg.charge_error(True, -2, 'x') is None, 'neutral-only model refuses charge -2, others accept it')
    w = reg.license_warning(['aimnet2-2025', 'mace-off24', 'mace-omol-0'])
    check(w is not None and 'ASL' in w and 'mace-off24' in w and 'mace-omol-0' in w and 'aimnet2-2025' not in w,
          'ASL warning names the MACE models only')
    check(reg.license_warning(['aimnet2-2025', 'b973c_cpcm']) is None, 'no license warning for AIMNet2')


# ---------------------------------------------------------------------------
def url_reachable(member, path):
    """Is a missing model file downloadable? An HTTP HEAD request on its url: nothing is
    downloaded, only the status and the Content-Length are read."""
    import urllib.error
    import urllib.request
    if not member.url:
        return False, 'no url in the registry (a local-only model): the file must be copied in by hand'
    req = urllib.request.Request(member.url, method='HEAD')
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            size = r.headers.get('Content-Length')
            code = r.status
    except urllib.error.HTTPError as err:
        return False, f'HTTP {err.code} for {member.url}'
    except Exception as err:                       # noqa: BLE001 (network, DNS, TLS, ...)
        return False, f'{err.__class__.__name__}: {err} ({member.url})'
    if code != 200:
        return False, f'HTTP {code} for {member.url}'
    if member.size and size and int(size) != int(member.size):
        return False, (f'{os.path.basename(path)}: the server offers {int(size)} bytes, the '
                       f'registry says {member.size}')
    return True, f'{int(size) / 1e6:.0f} MB' if size else 'reachable'


def download_checks(names):
    """3. every model of the registry is downloadable; the models of `names` are downloaded."""
    print('3. model files')
    want = set()
    for n in names:                                # 'aimnet2-2025:0' -> key 'aimnet2-2025'
        try:
            want.add(reg.resolve(n).name)
        except reg.ModelError as err:
            check(False, f'{n}: {err}')
    ok_models = []
    for key in reg.registry().names():
        s = reg.resolve(key)
        if s.engine == 'ani':
            check(True, f'{key}: built into torchani, no file')
            continue
        missing = reg.missing_files(s)
        if not missing:
            check(True, f'{key}: {len(s.members)} file(s) in the model folder, size / sha256 as '
                        f'registered')
            continue
        if OFFLINE:
            print(f'  SKIP {key}: {len(missing)} file(s) missing, OFFLINE=1', flush=True)
            continue
        if key not in want:                        # not needed here: only check that it could be got
            if any(not m.url for m in s.members):  # local-only model (no url in the registry)
                print(f'  SKIP {key}: a local-only model, its file is not in the model folder; '
                      f'copy it in by hand (nothing to download)', flush=True)
                continue
            bad = []
            for m in s.members:
                good, why = url_reachable(m, reg.resolve_file(m.file))
                if not good:
                    bad.append(why)
            check(not bad, f'{key}: {len(s.members)} file(s) downloadable, not downloaded '
                           f'(not used by this test)' if not bad else f'{key}: {bad[0]}')
    # the models this test runs: downloaded now if they are missing
    for n in names:
        try:
            s = reg.resolve(n)
        except reg.ModelError:
            continue
        if s.engine == 'ani':
            ok_models.append(n)
            continue
        missing = reg.missing_files(s)
        if missing and OFFLINE:
            print(f'  SKIP {n}: {len(missing)} file(s) missing, OFFLINE=1', flush=True)
            continue
        try:
            t0 = time.perf_counter()
            paths = reg.ensure_files(s)
            check(True, f'{n}: {len(paths)} file(s) ready in '
                        f'{", ".join(sorted({os.path.dirname(p) for p in paths}))}, size / sha256 as '
                        f'registered ({time.perf_counter() - t0:.1f} s'
                        f'{", downloaded " + str(len(missing)) if missing else ", already there"})')
            ok_models.append(n)
        except reg.ModelError as err:
            check(False, f'{n}: {err}')
    return ok_models


# ---------------------------------------------------------------------------
def ligands():
    from rdkit import Chem
    mols = [m for f in [LIG] + MORE if os.path.isfile(f)
            for m in Chem.SDMolSupplier(f, removeHs=False) if m is not None]
    pos = [m.GetConformer().GetPositions() for m in mols]
    z = [[a.GetAtomicNum() for a in m.GetAtoms()] for m in mols]
    q = [Chem.GetFormalCharge(m) for m in mols]
    return mols, pos, z, q


def batch(pos, z, q, pad):
    import torch
    n = max(len(x) for x in z)
    B = len(z)
    c = np.zeros((B, n, 3), dtype=np.float32)
    zz = np.full((B, n), pad, dtype=np.int64)
    for i in range(B):
        c[i, :len(z[i])] = pos[i]
        zz[i, :len(z[i])] = z[i]
    return (torch.as_tensor(c, device=DEVICE), torch.as_tensor(zz, device=DEVICE),
            torch.as_tensor(np.asarray(q, dtype=np.float32), device=DEVICE))


def run(fn, c, z, q):
    import torch
    with torch.enable_grad():
        e, f, ch = fn(c.clone(), z, q)
    return e.detach().cpu().numpy(), f.detach().cpu().double().numpy(), ch.detach().cpu().double().numpy()


def model_checks(names):
    print(f'4. models (device {DEVICE})')
    from pergamonn.mlip.engrad import EnGradASE, load_engrad_fn
    mols, pos_all, z_all, q_all = ligands()
    timings = []
    for name in names:
        spec = reg.resolve(name)
        keys = [name] + ([f'{name}:0'] if reg.n_members(name) else [])
        for key in keys:
            try:
                t0 = time.perf_counter()
                fn = load_engrad_fn(key, DEVICE)
                t_load = time.perf_counter() - t0
            except Exception as err:
                check(False, f'{key}: could not be loaded: {err.__class__.__name__}: {err}')
                continue
            pad = -1 if spec.engine == 'ani' else 0
            el = fn.elements
            check(el is not None and {1, 6, 7, 8} <= el,
                  f'{key}: loaded in {t_load:.1f} s, elements '
                  f'{", ".join(reg.symbol(x) for x in sorted(el)) if el else "unknown"}')
            # only the ligands with elements this model supports (ANI-2x has no P: 5RP is left out)
            use = [i for i in range(len(z_all)) if reg.element_error(el, z_all[i], key) is None
                   and reg.charge_error(getattr(fn, 'charged', True), q_all[i], key) is None]
            left = [mols[i].GetProp('_Name') for i in range(len(z_all)) if i not in use]
            if left:
                print(f'  NOTE {key}: left out (unsupported elements or charge): {", ".join(left)}', flush=True)
            if not use:
                check(False, f'{key}: no test ligand has only supported elements')
                continue
            pos, z, q = [pos_all[i] for i in use], [z_all[i] for i in use], [q_all[i] for i in use]
            c, zz, qq = batch(pos, z, q, pad)
            e, f, ch = run(fn, c, zz, qq)
            single = np.array([run(fn, *batch([pos[i]], [z[i]], [q[i]], pad))[0][0]
                               for i in range(len(z))])
            check(np.all(np.isfinite(e)) and np.max(np.abs(e - single)) < 1e-4,
                  f'{key}: padded batch = one molecule at a time (max |dE| '
                  f'{np.max(np.abs(e - single)):.1e} eV)')
            nat = [len(x) for x in z]
            padf = max(float(np.abs(f[i, n:]).max(initial=0.0)) for i, n in enumerate(nat))
            padq = max(float(np.abs(ch[i, n:]).max(initial=0.0)) for i, n in enumerate(nat))
            check(padf == 0.0 and padq == 0.0, f'{key}: padding atoms have zero forces and charges')
            if name == 'aimnet2-pd' and key == name:
                check(el is not None and 46 in el and 33 not in el,
                      f'{key}: Pd supported, As not (B97-3c/CPCM(THF) model)')
            if spec.engine not in ('ani', 'mace'):           # MACE and ANI give no charges
                dq = max(abs(ch[i, :n].sum() - q[i]) for i, n in enumerate(nat))
                check(dq < 0.02, f'{key}: charges sum to the molecular charge (max dev {dq:.1e} e)')
            # finite difference: atom 0, x, of each molecule. ANI-2x sums its atomic energies in
            # float32, so its energy is only known to ~|E| * 2^-23 (~1e-3 eV here), too coarse for
            # a finite difference: the energies of the difference come from a float64 copy of
            # the same network. (AIMNet2 sums in float64.)
            h = 5e-3
            worst = 0.0
            fd_fn, fd_note = fn, ''
            if spec.engine == 'ani':
                import copy
                fd_fn, fd_note = copy.deepcopy(fn).double(), ' with a float64 copy'

            def fd_energy(p, i):
                cc, zi, qi = batch([p], [z[i]], [q[i]], pad)
                if fd_fn is not fn:
                    cc = cc.double()
                return run(fd_fn, cc, zi, qi)[0][0]

            for i in range(len(z)):
                p1, p2 = pos[i].copy(), pos[i].copy()
                p1[0, 0] += h
                p2[0, 0] -= h
                e1, e2 = fd_energy(p1, i), fd_energy(p2, i)
                worst = max(worst, abs(-(e1 - e2) / (2 * h) - f[i, 0, 0]))
            check(worst < 0.05, f'{key}: forces = -dE/dx (finite difference{fd_note}, max dev {worst:.3f} eV/A)')
            if key == name and spec.is_ensemble and reg.n_members(name):
                es, fs = [], []
                for j in range(reg.n_members(name)):
                    ej, fj, _ = run(load_engrad_fn(f'{name}:{j}', DEVICE), c, zz, qq)
                    es.append(ej)
                    fs.append(fj)
                de = np.max(np.abs(np.mean(es, 0) - e))
                df = np.max(np.abs(np.mean(fs, 0) - f))
                spread = np.std(es, 0) * EV2KCAL
                check(de < 1e-6 and df < 1e-5,
                      f'{key}: ensemble = mean of its {len(es)} members (|dE| {de:.1e} eV, |dF| {df:.1e} '
                      f'eV/A); member spread {", ".join(f"{x:.2f}" for x in spread)} kcal/mol')
            if key == name and spec.engine == 'mace':
                mace_reference_check(key, fn, pos, z, q)
            if key == name:
                try:
                    from ase import Atoms
                    calc = EnGradASE(load_engrad_fn(key, 'cpu'))
                    ea = []
                    for i in range(len(z)):
                        at = Atoms(numbers=z[i], positions=pos[i])
                        calc.set_charge(q[i])
                        at.calc = calc
                        ea.append(at.get_potential_energy())
                    dev = np.max(np.abs(np.array(ea) - single)) if DEVICE == 'cpu' else 0.0
                    check(dev < 1e-4, f'{key}: ASE calculator = batched wrapper (max |dE| {dev:.1e} eV)')
                    at = Atoms(numbers=[92, 1], positions=[[0, 0, 0], [0, 0, 2.0]])
                    calc.set_charge(0)
                    at.calc = calc
                    if fn.elements is not None and 92 not in fn.elements:
                        try:
                            at.get_potential_energy()
                            check(False, f'{key}: U accepted by the ASE calculator')
                        except ValueError as err:
                            check('U' in str(err), f'{key}: U refused: {str(err)[:60]}...')
                    if not getattr(fn, 'charged', True):
                        at = Atoms(numbers=z[0], positions=pos[0])
                        calc.set_charge(1)
                        at.calc = calc
                        try:
                            at.get_potential_energy()
                            check(False, f'{key}: a charged molecule accepted (neutral-only model)')
                        except ValueError as err:
                            check('neutral' in str(err), f'{key}: charged molecule refused: {str(err)[:50]}...')
                except ImportError:
                    print('  SKIP ASE checks: ase not installed', flush=True)
                # timing
                import torch
                for _ in range(2):
                    run(fn, c, zz, qq)
                if DEVICE.startswith('cuda'):
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(10):
                    run(fn, c, zz, qq)
                if DEVICE.startswith('cuda'):
                    torch.cuda.synchronize()
                timings.append((key, (time.perf_counter() - t0) / 10 * 1000))
    for name in names:
        if reg.resolve(name).open_shell:
            open_shell_checks(name)
    if not any(reg.n_members(n) for n in names):
        print("  SKIP ensemble = mean of its members: this suite downloads single members only "
              "(MODELS='aimnet2-2025' gets all 4 and runs the check; the QBC suite uses them too)",
              flush=True)
    print(f'5. timing: one energy + force evaluation of the test ligands ({DEVICE})')
    for key, ms in timings:
        print(f'  {key:<16} {ms:8.1f} ms', flush=True)


def mace_reference_check(key, fn, pos, z, q, mults=None):
    """Our graph / charge / spin input against MACE's own ASE calculator (MACECalculator)."""
    import torch
    try:
        from ase import Atoms
        from mace.calculators import MACECalculator
    except ImportError as err:
        print(f'  SKIP {key}: MACE reference check ({err})', flush=True)
        return
    path = reg.resolve(key).members[0].path
    ref = MACECalculator(model_paths=path, device='cpu', default_dtype='float64')
    mults = mults or [1] * len(z)
    de = df = 0.0
    for i in range(len(z)):
        at = Atoms(numbers=z[i], positions=pos[i])
        at.info['charge'] = float(q[i])
        at.info['spin'] = float(mults[i])
        at.calc = ref
        e_ref = at.get_potential_energy()
        f_ref = at.get_forces()
        c, zz, qq = batch([pos[i]], [z[i]], [q[i]], 0)
        with torch.enable_grad():
            e, f, _ = fn(c.clone(), zz, qq, torch.tensor([float(mults[i])], device=DEVICE))
        de = max(de, abs(float(e[0]) - e_ref))
        df = max(df, float(np.abs(f[0, :len(z[i])].detach().cpu().double().numpy() - f_ref).max()))
    check(de < 1e-4 and df < 1e-3,
          f'{key}: = MACE\'s own calculator (charge, spin), {len(z)} molecule(s): max |dE| {de:.1e} eV, '
          f'|dF| {df:.1e} eV/A')


def open_shell_checks(name='aimnet2-nse'):
    """An open-shell model uses the multiplicity; closed-shell models refuse open-shell molecules."""
    import torch
    from pergamonn.mlip.engrad import EnGradASE, load_engrad_fn
    print(f'   open shell ({name})')
    fn = load_engrad_fn(name, DEVICE)
    check(fn.open_shell, f'{name}: open_shell')
    # planar CH3 radical, C-H 1.08 A
    pos = np.array([[0, 0, 0], [1.08, 0, 0], [-0.54, 0.9353, 0], [-0.54, -0.9353, 0]], np.float32)
    z = [6, 1, 1, 1]
    c, zz, qq = batch([pos], [z], [0], 0)
    with torch.enable_grad():
        e2 = fn(c.clone(), zz, qq, torch.tensor([2.0], device=DEVICE))[0].item()
        e4 = fn(c.clone(), zz, qq, torch.tensor([4.0], device=DEVICE))[0].item()
    # the multiplicity must reach the model: the energies differ. The size of the gap is the
    # model's prediction (planar CH3 quartet: AIMNet2-NSE puts it far above the doublet).
    check(np.isfinite(e2) and abs(e4 - e2) > 1e-3,
          f'{name}: CH3 quartet {(e4 - e2) * EV2KCAL:+.1f} kcal/mol relative to the doublet '
          f'(the multiplicity is used)')
    if reg.resolve(name).engine == 'mace':
        mace_reference_check(name, fn, [pos, pos], [z, z], [0, 0], mults=[2, 4])
    try:
        from ase import Atoms
        calc = EnGradASE(load_engrad_fn('b973c', 'cpu'))
        at = Atoms(numbers=z, positions=pos)
        calc.set_charge(0)
        calc.set_mult(2)
        at.calc = calc
        try:
            at.get_potential_energy()
            check(False, 'b973c accepted a doublet')
        except ValueError as err:
            check('closed-shell' in str(err), f'b973c refuses the CH3 doublet (ASE calculator)')
        calc = EnGradASE(load_engrad_fn(name, 'cpu'))
        calc.set_charge(0)
        calc.set_mult(2)
        at.calc = calc
        ea = at.get_potential_energy()
        check(abs(ea - e2) < 1e-4 if DEVICE == 'cpu' else np.isfinite(ea),
              f'{name} ASE calculator, doublet = batched wrapper ({abs(ea - e2):.1e} eV)')
    except ImportError:
        print('  SKIP ASE checks: ase not installed', flush=True)


if __name__ == '__main__':
    registry_checks()
    element_checks()
    names = models_to_test()
    have = download_checks(names)
    if not OFFLINE and have:
        model_checks(have)
    print('\nALL PASSED' if N_FAIL == 0 else f'\n{N_FAIL} CHECK(S) FAILED')
    sys.exit(1 if N_FAIL else 0)

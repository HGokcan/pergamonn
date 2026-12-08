"""The MLIP model registry (mlip_models/registry.yaml): model names, files, downloads.

A model is named by its registry key (or an alias), optionally with a member number:

    aimnet2-2025        the ensemble (mean of the 4 members)
    aimnet2-2025:2      member 2 alone (ensemble: False, model_no: 2; the QBC models)
    b973c_cpcm          the AIMNet2-CPCM ensemble (one .jpt file)
    ani2x               ANI-2x (torchani built-in)

Missing files are downloaded from the registry url into the model folder and checked against
their sha256; a file whose checksum does not match is never used.
"""
import hashlib
import os
import shutil
import sys
import time
import urllib.request

from pergamonn.utilities.units import ENERGY_UNITS, LENGTH_UNITS
from dataclasses import dataclass, field
from functools import lru_cache

import yaml

PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGISTRY_FILE = os.path.join(PACKAGE_DIR, 'mlip_models', 'registry.yaml')
ENGINES = ('aimnet2_pt', 'aimnet2_jpt', 'aimnet2_jpt_nb', 'ani', 'mace')
PHASES = ('gas', 'cpcm')


class ModelError(ValueError):
    """Unknown model, missing file, failed download or checksum mismatch."""


def model_dirs():
    """The folders a model file is looked for in, in order.

    $PERGAMONN_MLIP_DIR first when it is set, then mlip_models/ of the package. Both are
    searched, so a model an administrator put in the installation is found by every user,
    while a user who sets the variable gets their own downloads without needing to write
    to the installation.
    """
    out = []
    d = os.environ.get('PERGAMONN_MLIP_DIR')
    if d:
        out.append(os.path.abspath(os.path.expanduser(d)))
    out.append(os.path.dirname(REGISTRY_FILE))
    return out


def download_dir():
    """The folder a missing model file is downloaded to: the first of model_dirs()."""
    return model_dirs()[0]


def find_file(rel):
    """The first folder of model_dirs() that holds rel, as a full path, or None."""
    for d in model_dirs():
        path = os.path.join(d, rel)
        if os.path.isfile(path):
            return path
    return None


def resolve_file(rel):
    """Where rel is, or -- when no folder has it -- where it would be downloaded to."""
    return find_file(rel) or os.path.join(download_dir(), rel)


@dataclass(frozen=True)
class Member:
    file: str
    url: str = None
    sha256: str = None
    size: int = None

    @property
    def path(self):
        """The file where it is, or where it would be downloaded to (see resolve_file)."""
        return resolve_file(self.file)


@dataclass(frozen=True)
class ModelSpec:
    """One model as used by a calculation: the whole ensemble or one member."""
    name: str                     # registry key
    engine: str
    phase: str
    label: str                    # used in the result keys
    level: str
    description: str
    members: tuple                # Member, the files evaluated (one, or all for an ensemble)
    member_no: int = None         # None: ensemble (or the only file)
    elements: tuple = None        # from the registry; aimnet2_pt files carry their own
    ensemble_file: bool = False
    open_shell: bool = False      # uses the spin multiplicity (AIMNet2-NSE)
    solvent: str = None           # implicit solvent of a CPCM model (water, THF); None: gas phase
    charged: bool = True          # False: neutral molecules only (MACE-OFF24)
    license: str = None           # e.g. 'ASL' (Academic Software License); None: no restriction noted
    # units the model file itself works in (registry `units:`); PERGAMONN is angstrom / eV
    # everywhere above the wrapper, which converts (pergamonn/mlip/engrad.py)
    length_unit: str = 'angstrom'     # 'angstrom' or 'bohr'
    energy_unit: str = 'ev'           # 'ev' or 'hartree'

    @property
    def key(self):
        """Name as accepted by resolve(): 'name' or 'name:n'."""
        return self.name if self.member_no is None else f'{self.name}:{self.member_no}'

    @property
    def is_ensemble(self):
        return self.member_no is None and (len(self.members) > 1 or self.ensemble_file)

    @property
    def files(self):
        return [m.file for m in self.members]

    def summary(self):
        if self.engine == 'ani':
            what = 'torchani built-in'
        elif self.member_no is not None:
            what = f'member {self.member_no}: {os.path.basename(self.members[0].file)}'
        elif len(self.members) > 1:
            what = f'mean of {len(self.members)} members: ' + ', '.join(
                os.path.basename(m.file) for m in self.members)
        else:
            what = os.path.basename(self.members[0].file)
        return f'{self.key} ({self.description}; {what})'


@dataclass
class Registry:
    models: dict = field(default_factory=dict)        # key -> raw entry
    defaults: dict = field(default_factory=dict)      # phase -> key

    def names(self, phase=None):
        return [k for k, v in self.models.items() if phase is None or v['phase'] == phase]

    def canonical(self, name, phase=None):
        """Registry key for a name or alias (aliases are looked up within the phase)."""
        name = str(name).strip()
        cands = self.names(phase)
        if name in cands:
            return name
        low = name.lower()
        for k in cands:
            if low == k.lower() or low in [str(a).lower() for a in self.models[k].get('aliases') or []]:
                return k
        what = f'{phase} model' if phase else 'model'
        raise ModelError(f'unknown {what} {name!r}; available: {", ".join(cands)}')


@lru_cache(maxsize=None)
def _load(path):
    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}
    reg = Registry(defaults={'gas': raw.get('default_gas_model'), 'cpcm': raw.get('default_cpcm_model')})
    for key, entry in (raw.get('models') or {}).items():
        entry = dict(entry or {})
        if entry.get('engine') not in ENGINES:
            raise ModelError(f'{path}: model {key!r} has engine {entry.get("engine")!r}; '
                             f'expected one of {ENGINES}')
        if entry.get('phase') not in PHASES:
            raise ModelError(f'{path}: model {key!r} has phase {entry.get("phase")!r}')
        entry['members'] = tuple(Member(file=m['file'], url=m.get('url'), sha256=m.get('sha256'),
                                        size=m.get('size')) for m in entry.get('members') or [])
        if entry['engine'] != 'ani' and not entry['members']:
            raise ModelError(f'{path}: model {key!r} has no files (members)')
        reg.models[str(key)] = entry
    return reg


def registry():
    return _load(REGISTRY_FILE)


def resolve(name, phase=None):
    """ModelSpec for 'name' or 'name:n' (n = ensemble member)."""
    reg = registry()
    name = str(name)
    member_no = None
    if ':' in name:
        name, n = name.rsplit(':', 1)
        try:
            member_no = int(n)
        except ValueError:
            raise ModelError(f'invalid member number in {name}:{n}') from None
    key = reg.canonical(name, phase)
    e = reg.models[key]
    members = e['members']
    if member_no is not None:
        if e['engine'] == 'ani' or e.get('ensemble_file') or len(members) < 2:
            raise ModelError(f'model {key!r} has no separate members (model_no / do_qbc not available)')
        if not 0 <= member_no < len(members):
            raise ModelError(f'model {key!r} has members 0-{len(members) - 1}, got {member_no}')
        members = (members[member_no],)
    elements = tuple(int(z) for z in e['elements']) if e.get('elements') else None
    u = e.get('units') or {}
    length = str(u.get('length', 'angstrom')).lower()
    energy = str(u.get('energy', 'ev')).lower()
    if length not in LENGTH_UNITS or energy not in ENERGY_UNITS:
        raise ModelError(f'model {key!r}: units must be length {sorted(LENGTH_UNITS)} and energy '
                         f'{sorted(ENERGY_UNITS)}, got length {length!r}, energy {energy!r}')
    return ModelSpec(name=key, engine=e['engine'], phase=e['phase'], label=e.get('label', key),
                     level=e.get('level', ''), description=e.get('description', key),
                     members=tuple(members), member_no=member_no, elements=elements,
                     ensemble_file=bool(e.get('ensemble_file')), open_shell=bool(e.get('open_shell')),
                     solvent=e.get('solvent'), charged=e.get('charged', True) is not False,
                     license=e.get('license'), length_unit=length, energy_unit=energy)


def describe(key):
    """One line about a model for the logs ('name', 'name:n' or a file path)."""
    try:
        return resolve(key).summary()
    except (ModelError, ValueError):
        return str(key)


def n_members(name, phase=None):
    """Number of separately usable members (0 for ANI and single-file ensembles)."""
    spec = resolve(name, phase)
    if spec.engine == 'ani' or spec.ensemble_file or len(spec.members) < 2:
        return 0
    return len(spec.members)


# ---------------------------------------------------------------------------
# files: check, download
# ---------------------------------------------------------------------------
def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


_VERIFIED = set()


def _check(member, path):
    """None if the file is the registered one, else the reason."""
    if member.size is not None and os.path.getsize(path) != member.size:
        return f'size {os.path.getsize(path)} bytes, expected {member.size}'
    if member.sha256 and sha256(path) != member.sha256.lower():
        return 'sha256 does not match the registry'
    return None


def _download(member, path, out):
    if not member.url:
        raise ModelError(f'model file not found: {path}. This model has no public download; '
                         f'copy the file there (the registry checks its sha256)')
    folder = os.path.dirname(path)
    no_write = (f'cannot write {member.file} to {folder}: no write permission (an '
                f'installation an administrator owns, say).\n'
                f'         Set PERGAMONN_MLIP_DIR to a folder you can write to and run '
                f'again, for example\n'
                f'           export PERGAMONN_MLIP_DIR=$HOME/pergamonn-models')
    try:
        os.makedirs(folder, exist_ok=True)
    except PermissionError:
        raise ModelError(no_write) from None
    except OSError as err:
        raise ModelError(f'cannot create {folder} ({err}).\n'
                         f'         Set PERGAMONN_MLIP_DIR to a folder you can write to and '
                         f'run again, for example\n'
                         f'           export PERGAMONN_MLIP_DIR=$HOME/pergamonn-models') from None
    if not os.access(folder, os.W_OK):
        raise ModelError(no_write)
    tmp = path + '.part'
    print(f'downloading {os.path.basename(path)}\n  from {member.url}\n  to   {path}',
          file=out, flush=True)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(member.url, timeout=120) as r, open(tmp, 'wb') as fh:
            shutil.copyfileobj(r, fh, 1 << 20)
    except Exception as err:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise ModelError(f'download failed: {member.url}\n         {err}\n         '
                         f'download it by hand to {path}') from err
    why = _check(member, tmp)
    if why:
        os.remove(tmp)
        raise ModelError(f'downloaded file {os.path.basename(path)} is not the registered one '
                         f'({why}); nothing was saved')
    os.replace(tmp, path)
    print(f'  {os.path.getsize(path) / 1e6:.1f} MB in {time.perf_counter() - t0:.1f} s, '
          f'sha256 checked', file=out, flush=True)


def ensure_files(spec, out=None):
    """Paths of the files of spec; downloads missing files and checks every file once."""
    out = out if out is not None else sys.stdout
    paths = []
    for m in spec.members:
        path = m.path
        if path not in _VERIFIED:
            if not os.path.isfile(path):
                _download(m, path, out)
            else:
                why = _check(m, path)
                if why:
                    raise ModelError(f'{path} is not the registered model file ({why}). '
                                     f'Remove or rename it and it is downloaded again.')
            _VERIFIED.add(path)
        paths.append(path)
    # which folder the files came from: with more than one folder searched, a run has to
    # record the weights it used, not just their names
    where = sorted({os.path.dirname(x) for x in paths})
    if where:
        print(f'model files of {spec.name}: {", ".join(where)}', file=out, flush=True)
    return paths


def missing_files(spec):
    return [m.path for m in spec.members if not os.path.isfile(m.path)]


# ---------------------------------------------------------------------------
# elements
# ---------------------------------------------------------------------------
SYMBOLS = ('X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn '
           'Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr '
           'Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra '
           'Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts '
           'Og').split()


def symbol(z):
    z = int(z)
    return SYMBOLS[z] if 0 < z < len(SYMBOLS) else f'Z={z}'


def element_error(elements, numbers, model_key):
    """Error text if numbers (atomic numbers of one molecule) has elements outside
    `elements` (a set of atomic numbers; None = not known, no check), else None."""
    if elements is None:
        return None
    bad = sorted({int(z) for z in numbers if int(z) > 0} - set(elements))
    if not bad:
        return None
    return (f'element(s) {", ".join(symbol(z) for z in bad)} not supported by model {model_key} '
            f'(supported: {", ".join(symbol(z) for z in sorted(elements))})')


# ---------------------------------------------------------------------------
# spin multiplicity
# ---------------------------------------------------------------------------
def multiplicity_error(open_shell, mult, numbers, charge, model_key):
    """Error text if the multiplicity cannot be used with the model, else None.

    mult must be >= 1 and fit the number of electrons (odd electron count <-> even
    multiplicity); multiplicity > 1 needs an open-shell model."""
    mult = int(mult)
    n_el = sum(int(z) for z in numbers if int(z) > 0) - int(round(float(charge)))
    if mult < 1:
        return f'multiplicity {mult} is not valid (must be >= 1)'
    if (n_el % 2) == (mult % 2):
        return (f'multiplicity {mult} does not fit {n_el} electrons (charge {int(round(float(charge)))}): '
                f'an {"even" if n_el % 2 == 0 else "odd"} electron count needs an '
                f'{"odd" if n_el % 2 == 0 else "even"} multiplicity')
    if mult > 1 and not open_shell:
        try:
            opens = [k for k, v in registry().models.items() if v.get('open_shell')]
        except Exception:
            opens = ['aimnet2-nse']
        return (f'multiplicity {mult} (open shell) but model {model_key} is closed-shell only; '
                f'use an open-shell model ({", ".join(opens)})')
    return None


# ---------------------------------------------------------------------------
# charge, license
# ---------------------------------------------------------------------------
def charge_error(charged_ok, charge, model_key):
    """Error text if the model takes neutral molecules only and the molecule is charged."""
    q = int(round(float(charge)))
    if not charged_ok and q != 0:
        return f'charge {q:+d}, but model {model_key} is for neutral molecules only; not computed'
    return None


LICENSE_TEXT = {
    'ASL': ('Academic Software License, https://github.com/gabor1/ASL',
            ['By using this model you accept the terms of the license. It may be used for academic,',
             'non-commercial research only. PLEASE MAKE SURE YOUR USE IS NON-COMMERCIAL.']),
}


def license_warning(model_keys):
    """Warning block for the models (registry names) under a restrictive license, or None."""
    lines = []
    seen = set()
    for key in model_keys:
        try:
            spec = resolve(key)
        except (ModelError, ValueError):
            continue
        if not spec.license or spec.name in seen:
            continue
        seen.add(spec.name)
        name, text = LICENSE_TEXT.get(spec.license, (spec.license, ['Please make sure your use '
                                                                    'follows the license.']))
        engine = 'MACE ' if spec.engine == 'mace' else ''
        what = 'AN ACADEMIC SOFTWARE LICENSE (ASL)' if spec.license == 'ASL' else f'THE {spec.license} LICENSE'
        lines.append((spec, name, text, engine, what))
    if not lines:
        return None
    bar = '=' * 81
    out = [bar]
    for spec, name, text, engine, what in lines:
        out.append(f'WARNING: YOU ARE USING A {engine}POTENTIAL WITH {what}')
        out.append(f'  model   : {spec.name} ({spec.description})')
        out.append(f'  license : {name}')
        out += [f'  {t}' for t in text]
    out.append(bar)
    return '\n'.join(out)

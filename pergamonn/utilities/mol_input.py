"""Molecule input: which files are read, how they are read, and where the charge and the
spin multiplicity of every molecule come from.

Formats
-------
SMILES (``.smi``, one molecule per comma-separated row) is accepted by ``--calc opt`` alone:
a SMILES has no coordinates, so a geometry is generated for it, which is a starting point
rather than the structure somebody meant. FORMATS below says which calculation takes what.

SDF (``.sdf``, ``.sd``, ``.mol``) holds any number of molecules per file. XYZ (``.xyz``)
holds exactly one: RDKit refuses a multi-frame XYZ, and the charge table below is keyed by
file name, so a file whose count line does not account for every atom line is an error that
asks for one structure per file.

``in_mol`` names the files one by one (a list, or one string with commas); without it every
``*.sdf`` of the input folder is read, and if the folder holds no SDF, every ``*.xyz``. A
folder with both is read as SDF, with a warning naming the XYZ files that were left out. An
``in_mol`` list that mixes the two is an error: silently dropping files somebody named is
worse than stopping.

Charge and multiplicity
-----------------------
SDF carries both, so they are read from the file:

  charge        the sum of the formal charges (the 'M  CHG' lines, or the charge column)
  multiplicity  the 'multiplicity' SD property, else an 'M  RAD' line, else the config
                ``mult``, else 1   (pergamonn.mlip.spin.sdf_multiplicity)

A ``charge`` in the config, or an ``in_charges`` table, is warned about and ignored for SDF.

XYZ carries neither, so they come from the run, per file, first of:

  1. the ``in_charges`` table (a YAML mapping of file name to charge and mult). When it is
     given the config ``charge`` / ``mult`` are ignored entirely, with a warning.
  2. the comment line of the file, as ``key=value`` tokens: ``charge=-1 mult=1``.
  3. the config ``charge`` / ``mult`` (one value for every molecule, or a mapping of file
     name to value).
  4. charge 0, multiplicity 1.

In every one of those sources the two travel together: a source that gives a charge without
a multiplicity, or the other way round, is an error. A source that says nothing about a file
is not an error, it falls through to the next one.

Every molecule then goes through the electron-parity check, which costs nothing and catches
the mistakes that otherwise produce a wrong energy in silence: with N = sum(Z) - charge
electrons, ``mult - 1`` has to have the same parity as N, so an even electron count allows
only multiplicity 1, 3, 5 ... and an odd count only 2, 4 ... A molecule that fails is
dropped, with a warning naming it and the numbers; it gets no entry in the results.

Bonds
-----
An SDF states its bonds. An XYZ does not, so they are perceived from the coordinates, which
is why ``--calc lcse`` and ``--calc binding`` refuse XYZ outright: they need the bonds the
file states (OpenFF parametrization, conformer generation, rotatable-bond detection), and a
perception mistake there would change a result quietly rather than loudly.

For ``instant`` nothing is perceived at all: the NNPs take elements, coordinates, charge and
multiplicity. For ``opt`` and ``pes``:

  closed shell   rdDetermineBonds.DetermineBonds(mol, charge=q): bond orders and formal
                 charges, and the perception validates the charge that was given for it.
  open shell     DetermineConnectivity + FastFindRings: bonds but no bond orders. Rotations
                 and index-based restraints work; MMFF pre-optimization has no parameters
                 and is skipped; automatic rotatable-bond detection is not available.
"""
import glob
import os

import yaml

SD_SUFFIXES = ('.sdf', '.sd', '.mol')
XYZ_SUFFIXES = ('.xyz',)
SMI_SUFFIXES = ('.smi',)
READABLE = SD_SUFFIXES + XYZ_SUFFIXES + SMI_SUFFIXES
# which calculation accepts which format. A SMILES has no coordinates, so a geometry is
# generated for it (see read_smi_file): that makes it a starting point, which is what an
# optimization wants and what a single point or a scan of a given pose does not.
FORMATS = {'opt': ('sdf', 'xyz', 'smi'), 'instant': ('sdf', 'xyz'), 'pes': ('sdf', 'xyz'),
           'lcse': ('sdf',), 'binding': ('sdf',)}
WHY_REFUSED = {
    ('lcse', 'xyz'): 'it needs the bonds of the file (conformer generation, rotatable-bond '
                     'detection and the stereochemistry key), and the bonds of an XYZ file '
                     'would be perceived from the coordinates',
    ('binding', 'xyz'): 'it needs the bonds of the file (parametrization and rotatable-bond '
                        'detection), and the bonds of an XYZ file would be perceived from '
                        'the coordinates',
    ('lcse', 'smi'): 'it measures the strain of a given pose, and a SMILES has no pose: the '
                     'geometry would be one this package generated',
    ('binding', 'smi'): 'it needs the ligand placed in the pocket, and a SMILES has no pose',
    ('instant', 'smi'): 'a single point needs the geometry you mean. The geometry of a SMILES '
                        'is one this package generates, so the energy would be that of an '
                        'arbitrary conformer',
    ('pes', 'smi'): 'a scan starts from the geometry you mean, and the geometry of a SMILES is '
                    'one this package generates',
}

DEFAULT_CHARGE = 0
DEFAULT_MULT = 1

GRAPH_FROM_FILE = ('lcse', 'binding')     # calculations that refuse XYZ

CHARGE_KEYS = ('charge', 'q')
MULT_KEYS = ('mult', 'multiplicity', 'spin')
TITLE_KEYS = ('name', 'title')

NAME_LIMIT = 12                           # how many names a warning lists before 'and N more'
RUN_KEY = '_run'                          # the metadata entry of a results pickle


class MolInputError(ValueError):
    """Anything wrong with the input files, their format, or their charge / multiplicity."""


def names(items, limit=NAME_LIMIT):
    """'a, b, c' or 'a, b, c and 4 more' - a public alias of _names, for the calculations."""
    return _names(items, limit)


def _names(items, limit=NAME_LIMIT):
    """'a, b, c' or 'a, b, c and 4 more' - warnings stay readable with 200 files."""
    items = list(items)
    if len(items) <= limit:
        return ', '.join(items)
    return ', '.join(items[:limit]) + f' and {len(items) - limit} more'


def fmt_of(path):
    """'sdf', 'xyz', 'smi' or None for a path, from its extension."""
    suffix = os.path.splitext(str(path))[1].lower()
    if suffix in SD_SUFFIXES:
        return 'sdf'
    if suffix in XYZ_SUFFIXES:
        return 'xyz'
    if suffix in SMI_SUFFIXES:
        return 'smi'
    return None


# ---------------------------------------------------------------------------
# which files are read
# ---------------------------------------------------------------------------
def select_input_files(input_path, names=None, err=MolInputError):
    """((files, fmt), warnings) for one run.

    names: the in_mol entries (already split into a list), or None to read the folder.
    Returns no file and no format when the folder holds nothing readable; the caller
    reports that, because the message belongs to the calculation.
    """
    warnings = []
    if names:
        files = [input_file(input_path, f) for f in names]
        missing = [os.path.basename(f) for f in files if not os.path.isfile(f)]
        if missing:
            raise err(f'input file(s) not found in {input_path}: {_names(missing)}')
        kinds = {fmt_of(f) for f in files}
        if None in kinds:
            bad = [os.path.basename(f) for f in files if fmt_of(f) is None]
            raise err(f'in_mol: {_names(bad)}: not a format this package reads '
                      f'({", ".join(READABLE)})')
        if len(kinds) > 1:
            raise err('in_mol names both SDF and XYZ files; one run reads one format. '
                      'Give the SDF files and the XYZ files to separate runs')
        return (files, kinds.pop()), warnings

    found = []
    for fmt, suffixes in (('sdf', SD_SUFFIXES), ('xyz', XYZ_SUFFIXES), ('smi', SMI_SUFFIXES)):
        files = sorted(f for suffix in suffixes
                       for f in glob.glob(os.path.join(input_path, f'*{suffix}')))
        if files:
            found.append((fmt, files))
    if not found:
        return ([], None), warnings
    fmt, files = found[0]                      # SDF, else XYZ, else SMILES
    skipped = [os.path.basename(f) for _, rest in found[1:] for f in rest]
    if skipped:
        warnings.append(f'{input_path} holds more than one input format; the {fmt.upper()} '
                        f'files are read. Not read: {_names(skipped)}')
    return (files, fmt), warnings


def input_file(input_path, name):
    """A named input file: absolute as given, otherwise inside the input folder."""
    name = str(name)
    return name if os.path.isabs(name) else os.path.join(input_path, name)


def refuse_format(calc, fmt, err=MolInputError):
    """Stop when a calculation cannot work from the format that was given.

    FORMATS says what each one takes and WHY_REFUSED says why, because 'unsupported format'
    tells nobody what to do instead.
    """
    if fmt is None or calc not in FORMATS or fmt in FORMATS[calc]:
        return
    why = WHY_REFUSED.get((calc, fmt), 'it is not a format this calculation reads')
    takes = ', '.join(f.upper() for f in FORMATS[calc])
    raise err(f'--calc {calc} cannot read {fmt.upper()} input: {why}. '
              f'--calc {calc} reads {takes}')


def refuse_xyz(calc, fmt, err=MolInputError):
    """The old name of refuse_format, kept for the calculations that call it."""
    refuse_format(calc, fmt, err)


# ---------------------------------------------------------------------------
# XYZ
# ---------------------------------------------------------------------------
def xyz_frames(text):
    """The frames of an XYZ text, as (count, comment, atom lines) - [] for an empty file.

    A frame is a count line, a comment line and that many atom lines. A count that does not
    match what follows ends the walk, and the caller sees fewer or more lines than the counts
    promised.
    """
    lines = text.splitlines()
    frames, i = [], 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        try:
            n = int(lines[i].split()[0])
        except (ValueError, IndexError):
            raise MolInputError(f'line {i + 1} should be the number of atoms, '
                                f'got {lines[i].strip()!r}') from None
        atoms = lines[i + 2:i + 2 + n]
        if len(atoms) < n:
            raise MolInputError(f'the count line says {n} atoms but only {len(atoms)} '
                                f'atom line(s) follow it')
        frames.append((n, lines[i + 1] if i + 1 < len(lines) else '', atoms))
        i += 2 + n
    return frames


def parse_comment(line, err=MolInputError):
    """(title, values) of an XYZ comment line.

    charge / q and mult / multiplicity / spin are read as values, name / title as the title.
    Any other key=value token is metadata and is ignored - that is what makes the extended
    XYZ this package writes readable again (Properties=..., the energies, the forces). Bare
    words are the title, so a plain comment line still names its molecule.

    Both or neither: a comment line that gives a charge without a multiplicity, or the other
    way round, is an error, like every other source.
    """
    import shlex
    try:
        tokens = shlex.split(str(line))           # so name="acetate anion" survives
    except ValueError:
        tokens = str(line).split()
    words, named, values = [], None, {}
    for token in tokens:
        key, sep, raw = token.partition('=')
        name = key.strip().lower()
        if sep and name in CHARGE_KEYS + MULT_KEYS:
            what = 'charge' if name in CHARGE_KEYS else 'mult'
            try:
                values[what] = int(float(raw))
            except ValueError:
                raise err(f'comment line: {token!r} is not a number') from None
        elif sep and name in TITLE_KEYS:
            named = raw.strip()
        elif sep:
            continue                              # metadata of somebody else's writer
        else:
            words.append(token)
    if len(values) == 1:
        given, missing = next(iter(values)), ('mult' if 'charge' in values else 'charge')
        raise err(f'comment line gives {given} but not {missing}: a charge and a '
                  f'multiplicity are given together or not at all')
    return (named if named is not None else ' '.join(words)).strip(), values


def read_xyz_molecule(path, err=MolInputError):
    """(molecule, title, values) of a one-frame XYZ file.

    The molecule is an RDKit molecule with coordinates and no bonds; the title is the comment
    line without its key=value tokens, or the file stem; values is what those tokens said.
    """
    from rdkit import Chem, RDLogger

    name = os.path.basename(str(path))
    with open(path, errors='replace') as fh:
        text = fh.read()
    frames = xyz_frames(text)
    if not frames:
        raise err(f'{name}: no molecule in the file')
    if len(frames) > 1:
        raise err(f'{name}: {len(frames)} frames. One XYZ file holds one molecule (RDKit does '
                  f'not read a multi-frame XYZ, and in_charges is keyed by file name): split '
                  f'the frames into one file each')
    count, comment, atoms = frames[0]
    title, values = parse_comment(comment, err)

    block = f'{count}\n{comment}\n' + '\n'.join(atoms) + '\n'
    RDLogger.DisableLog('rdApp.*')            # RDKit prints a C++ stack trace for a bad symbol
    try:
        mol = Chem.MolFromXYZBlock(block)
    finally:
        RDLogger.EnableLog('rdApp.*')
    if mol is None:
        symbols = {ln.split()[0] for ln in atoms if ln.split()}
        numeric = sorted(s for s in symbols if s.lstrip('-').isdigit())
        extra = (f' The first column holds {_names(numeric)}: XYZ needs element symbols '
                 f'(Cl), not atomic numbers (17).' if numeric else '')
        raise err(f'{name}: RDKit cannot read the file.{extra}')
    mol.SetProp('_Name', title or os.path.splitext(name)[0])
    return mol, mol.GetProp('_Name'), values


# ---------------------------------------------------------------------------
# SMILES (.smi)
# ---------------------------------------------------------------------------
EMBED_SEED = 0xf00d          # a fixed seed, so the same file gives the same geometry


def _number(text, what, where, err):
    """A whole number from a column, or an error naming the row."""
    try:
        value = float(text)
    except ValueError:
        raise err(f'{where}: {what} {text!r} is not a number') from None
    if value != int(value):
        raise err(f'{where}: {what} {text!r} is not a whole number')
    return int(value)


def read_smi_rows(path, err=MolInputError):
    """The rows of a .smi file: [{'name', 'smiles', 'charge', 'mult'}], in file order.

    The format is comma-separated, one molecule per line, and the columns are read by where
    the numbers are, so all four shapes are unambiguous:

        name,smiles                 charge and multiplicity from the SMILES
        smiles                      the name becomes smi<row>
        name,smiles,charge,mult     both stated
        smiles,charge,mult          both stated, the name becomes smi<row>

    Blank lines and lines starting with '#' are skipped, so a file can carry comments and a
    commented-out header. A single trailing number is an error: a charge and a multiplicity
    are given together or not at all, as in every other source.
    """
    rows = []
    with open(path, errors='replace') as fh:
        for lineno, line in enumerate(fh, start=1):
            text = line.strip()
            if not text or text.startswith('#'):
                continue
            where = f'{os.path.basename(str(path))} line {lineno}'
            cols = [c.strip() for c in text.split(',')]
            if any(' ' in c for c in cols):
                raise err(f'{where}: no column may hold a space ({text!r}). The columns are '
                          f'name,smiles[,charge,mult] or smiles[,charge,mult]')
            numeric = 0
            for c in reversed(cols):
                try:
                    float(c)
                except ValueError:
                    break
                numeric += 1
            numeric = min(numeric, 2)
            if numeric == 1:
                raise err(f'{where}: one number at the end of the row ({cols[-1]!r}). A charge '
                          f'and a multiplicity are given together or not at all')
            head = cols[:len(cols) - numeric]
            if not head or len(head) > 2:
                raise err(f'{where}: expected name,smiles[,charge,mult] or '
                          f'smiles[,charge,mult], got {len(cols)} column(s) ({text!r})')
            name, smiles = (head if len(head) == 2 else [f'smi{len(rows)}', head[0]])
            if not smiles:
                raise err(f'{where}: no SMILES in the row ({text!r})')
            row = {'name': name, 'smiles': smiles, 'charge': None, 'mult': None, 'where': where}
            if numeric == 2:
                row['charge'] = _number(cols[-2], 'charge', where, err)
                row['mult'] = _number(cols[-1], 'mult', where, err)
                if row['mult'] < 1:
                    raise err(f'{where}: mult {row["mult"]} must be >= 1')
            rows.append(row)
    return rows


def molecule_from_smiles(row, err=MolInputError):
    """(molecule, charge, mult, notes) for one row of a .smi file, or (None, ..., notes).

    The molecule gets its hydrogens and a geometry: a SMILES is a graph, and the models need
    atoms in space. RDKit normalises hydrogens away when it parses a SMILES -- [H]OC([H])([H])[H]
    and CO are the same two-heavy-atom molecule -- so writing them yourself changes nothing and
    AddHs is what puts them there. The geometry comes from ETKDG with a fixed seed, with an
    MMFF cleanup where MMFF has parameters, so the same file gives the same starting structures.

    The charge is read off the SMILES, which states it exactly; a charge column has to agree
    with it. The multiplicity is the radical electrons plus one, which is certain for one
    unpaired electron and the maximum spin for more than one, so that case is reported as an
    assumption unless a column says otherwise (pergamonn.mlip.spin has the same rule for SDF).
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, Descriptors

    notes = []
    RDLogger.DisableLog('rdApp.*')
    try:
        mol = Chem.MolFromSmiles(row['smiles'])
    finally:
        RDLogger.EnableLog('rdApp.*')
    if mol is None:
        return None, 0, 1, [f'{row["where"]}: RDKit cannot read the SMILES '
                            f'{row["smiles"]!r}; the molecule is dropped']

    charge = Chem.GetFormalCharge(mol)
    if row['charge'] is not None and row['charge'] != charge:
        raise err(f'{row["where"]}: the charge column says {row["charge"]:+d} and the SMILES '
                  f'{row["smiles"]!r} says {charge:+d}. A SMILES states its charge exactly, '
                  f'so one of the two is a typo')
    radicals = Descriptors.NumRadicalElectrons(mol)
    if row['mult'] is not None:
        mult = row['mult']
        if mult != radicals + 1:
            notes.append(f'{row["name"]}: multiplicity {mult} from the file, while its '
                         f'{radicals} radical electron(s) would give {radicals + 1}')
    else:
        mult = radicals + 1
        if radicals > 1:
            notes.append(f'{row["name"]}: {radicals} radical electrons and no multiplicity '
                         f'stated: multiplicity {mult} is assumed, the highest the radicals '
                         f'allow. Give a multiplicity column to ask for another spin state')
    undefined = [i for i, what in Chem.FindMolChiralCenters(
        mol, includeUnassigned=True, useLegacyImplementation=False) if what == '?']
    if undefined:
        notes.append(f'{row["name"]}: stereochemistry is not given for atom(s) '
                     f'{undefined} of {row["smiles"]!r}; the geometry generated below picks '
                     f'one, so state it in the SMILES if it matters')

    mol = Chem.AddHs(mol)
    mol.SetProp('_Name', row['name'])
    RDLogger.DisableLog('rdApp.*')
    try:
        ok = AllChem.EmbedMolecule(mol, randomSeed=EMBED_SEED) == 0
        if not ok:          # crowded or strained molecules: a random start sometimes works
            ok = AllChem.EmbedMolecule(mol, randomSeed=EMBED_SEED,
                                       useRandomCoords=True) == 0
        if ok:
            try:
                AllChem.MMFFOptimizeMolecule(mol)      # a cleanup, not a minimization
            except (RuntimeError, ValueError):
                pass                                   # no MMFF parameters: the NNP will do it
    finally:
        RDLogger.EnableLog('rdApp.*')
    if not ok:
        notes.append(f'{row["name"]}: RDKit cannot generate a geometry for '
                     f'{row["smiles"]!r} (ETKDG failed twice); the molecule is dropped')
        return None, charge, mult, notes
    return mol, charge, mult, notes


def read_smi_file(path, err=MolInputError):
    """([(molecule, name, charge, mult)], notes) of a .smi file.

    A row RDKit cannot read, or cannot give a geometry to, is kept with molecule None instead
    of being left out: read_inputs then records it as a dropped molecule under its own name,
    the way an unreadable SDF entry is recorded. A drop that is only warned about and not
    recorded cannot be told apart later from a row that was never there.
    """
    out, notes = [], []
    for row in read_smi_rows(path, err):
        mol, charge, mult, said = molecule_from_smiles(row, err)
        notes += said
        out.append((mol, row['name'], charge, mult))
    return out, notes


# ---------------------------------------------------------------------------
# in_charges
# ---------------------------------------------------------------------------
def load_charge_table(path, err=MolInputError):
    """{file name: {'charge': int, 'mult': int}} from the in_charges YAML file.

    Every entry gives both values. The file exists to state them, so half an entry is a typo
    worth stopping for rather than something to fill in.
    """
    if not os.path.isfile(path):
        raise err(f'in_charges: {path} not found')
    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise err(f'in_charges: {os.path.basename(path)} should map a file name to its charge '
                  f'and multiplicity, e.g.  acetate.xyz: {{charge: -1, mult: 1}}')
    table = {}
    for name, entry in raw.items():
        if not isinstance(entry, dict):
            raise err(f'in_charges: {name}: expected charge and mult, got {entry!r}')
        got = {k.lower(): v for k, v in entry.items()}
        charge = next((got[k] for k in CHARGE_KEYS if k in got), None)
        mult = next((got[k] for k in MULT_KEYS if k in got), None)
        if charge is None or mult is None:
            missing = 'mult' if charge is not None else 'charge'
            raise err(f'in_charges: {name} gives no {missing}. Every entry of '
                      f'{os.path.basename(path)} gives both a charge and a multiplicity')
        try:
            table[str(name)] = {'charge': int(charge), 'mult': int(mult)}
        except (TypeError, ValueError):
            raise err(f'in_charges: {name}: charge {charge!r} and mult {mult!r} '
                      f'must be whole numbers') from None
    return table


def config_values(charge, mult, fmt, err=MolInputError):
    """({file name or None: {'charge', 'mult'}}, warnings) for the config keys.

    A scalar covers every molecule (the None key); a mapping covers the files it names. For
    XYZ the two travel together, as in every other source. For SDF the charge of the config
    is dropped with a warning (the file carries it) and mult keeps the meaning it has always
    had: the value for the molecules whose file states none.
    """
    warnings = []
    if fmt in ('sdf', 'smi'):
        what = ('the file' if fmt == 'sdf' else 'the SMILES')
        if charge is not None:
            warnings.append(f'charge in the config file is not used with {fmt.upper()} input: '
                            f'the charge of every molecule is read from {what}')
        if fmt == 'smi' and mult is not None:
            warnings.append('mult in the config file is not used with SMILES input: the '
                            'multiplicity of every molecule comes from its radicals, or from '
                            'the multiplicity column of the .smi file')
        return {}, warnings
    if (charge is None) != (mult is None):
        given, missing = (('charge', 'mult') if charge is not None else ('mult', 'charge'))
        raise err(f'the config file gives {given} but not {missing}: with XYZ input a charge '
                  f'and a multiplicity are given together or not at all')
    if charge is None:
        return {}, warnings

    def spread(value, what):
        if isinstance(value, dict):
            return {str(k): int(v) for k, v in value.items()}
        return {None: int(value)}

    q, m = spread(charge, 'charge'), spread(mult, 'mult')
    if set(q) != set(m):
        raise err('charge and mult of the config file name different files: '
                  f'charge {_names(sorted(str(k) for k in q))}, '
                  f'mult {_names(sorted(str(k) for k in m))}')
    return {k: {'charge': q[k], 'mult': m[k]} for k in q}, warnings


# ---------------------------------------------------------------------------
# the checks
# ---------------------------------------------------------------------------
def electrons(numbers, charge):
    """Number of electrons: the nuclear charges less the molecular charge."""
    return int(sum(int(z) for z in numbers)) - int(charge)


def parity_error(numbers, charge, mult):
    """None when the charge and the multiplicity can both be right, else what is wrong.

    mult - 1 unpaired electrons have to leave an even number to pair up, so the parity of
    mult - 1 and of the electron count are the same.
    """
    n = electrons(numbers, charge)
    if (n - (int(mult) - 1)) % 2 == 0:
        return None
    allowed = 'odd (1, 3, 5, ...)' if n % 2 == 0 else 'even (2, 4, 6, ...)'
    return (f'charge {charge} with multiplicity {mult} is impossible: {n} electrons, '
            f'so the multiplicity has to be {allowed}')


def perceive_bonds(mol, charge, mult, err=MolInputError):
    """Give an XYZ molecule its bonds; returns how much was perceived.

    'orders' for a closed-shell molecule (bond orders and formal charges, and the charge
    that was given is validated by the perception); 'connectivity' for an open-shell one,
    where no valid closed-shell bond ordering exists.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdDetermineBonds

    RDLogger.DisableLog('rdApp.*')
    try:
        if int(mult) == 1:
            try:
                rdDetermineBonds.DetermineBonds(mol, charge=int(charge))
                return 'orders'
            except ValueError as exc:
                raise err(f'{mol.GetProp("_Name")}: the coordinates and charge {charge} do '
                          f'not give a valid bond ordering ({exc}). Check the charge, or the '
                          f'geometry') from None
        rdDetermineBonds.DetermineConnectivity(mol)
        Chem.FastFindRings(mol)               # ring info, without a full sanitize
        return 'connectivity'
    finally:
        RDLogger.EnableLog('rdApp.*')


# ---------------------------------------------------------------------------
# reading a run's molecules
# ---------------------------------------------------------------------------
TABLE_LIMIT = 50               # rows of the INPUTS table before 'and N more'


class Molecule:
    """One molecule of a run, with where its charge and multiplicity came from.

    error is set for a molecule that cannot be computed (the electron-parity check): it is
    reported and then dropped, and it gets no entry in the results.
    """

    __slots__ = ('path', 'stem', 'index', 'key', 'title', 'mol', 'charge', 'mult',
                 'charge_src', 'mult_src', 'bonds', 'error')

    def __init__(self, path, index, key, mol, charge, mult, charge_src, mult_src,
                 bonds='file', error=None):
        self.path, self.index, self.key, self.mol = path, index, key, mol
        self.stem = os.path.splitext(os.path.basename(str(path)))[0]
        self.title = key
        self.charge, self.mult = int(charge), int(mult)
        self.charge_src, self.mult_src = charge_src, mult_src
        self.bonds, self.error = bonds, error

    @property
    def numbers(self):
        return ([] if self.mol is None
                else [a.GetAtomicNum() for a in self.mol.GetAtoms()])

    def __repr__(self):
        return (f'<Molecule {self.key} of {os.path.basename(self.path)} '
                f'q={self.charge:+d} mult={self.mult}>')


def read_sdf_molecules(path):
    """Every molecule of an SDF, hydrogens kept, one per '$$$$' entry; None where unreadable."""
    # read_rdkit_molecules lives in calc_optimization, which imports this package at its top:
    # the import is here, at call time, so the two do not import each other.
    from pergamonn.opt_tools.calc_optimization import read_rdkit_molecules
    return read_rdkit_molecules(path)


def _keys(titles, start=0):
    """Unique keys within one file: the title, title_<i> when repeated, mol_<i> when empty."""
    from collections import Counter
    counts = Counter(titles)
    keys, renamed = [], []
    for j, t in enumerate(titles):
        i = start + j
        key = f'mol_{i}' if not t else (f'{t}_{i}' if counts[t] > 1 else t)
        if key != t:
            renamed.append((i, t, key))
        keys.append(key)
    return keys, renamed


def _resolve(name, values, table, cfg):
    """((charge, charge source), (mult, mult source)) for one XYZ file.

    in_charges, then the comment line of the file, then the config keys, then the defaults.
    Each source gives both values or neither, so the two always come from the same place -
    the sources are still reported one by one, because that is what the log has to show.
    """
    for src, got in (('in_charges', (table or {}).get(name)),
                     ('comment line', values or None),
                     ('config', cfg.get(name, cfg.get(None)))):
        if got:
            return (got['charge'], src), (got['mult'], src)
    return (DEFAULT_CHARGE, 'default'), (DEFAULT_MULT, 'default')


def read_inputs(files, fmt, cfg_charge=None, cfg_mult=None, charges_path=None,
                perceive=False, err=MolInputError):
    """(molecules, dropped, info, warnings) for a whole run.

    Every file is read, every molecule gets its charge and multiplicity from the rules of
    this module, and every molecule goes through the electron-parity check. molecules are
    the ones that can be computed, in file order; dropped are the ones that cannot, each
    with its error set. info and warnings are what print_inputs shows.

    perceive: give XYZ molecules their bonds (opt and pes need a graph, instant does not).
    """
    from pergamonn.mlip.spin import sdf_multiplicity

    warnings, info = [], {}
    table = load_charge_table(charges_path, err) if charges_path else None
    cfg, cfg_warn = config_values(cfg_charge, cfg_mult, fmt, err)
    warnings += cfg_warn
    if table is not None and fmt != 'xyz':
        warnings.append(f'in_charges is not used with {str(fmt).upper()} input: the charge and '
                        f'the multiplicity of every molecule come from the input itself. '
                        f'Not read: {os.path.basename(charges_path)}')
        table = None
    if table is not None and cfg:
        warnings.append(f'charge and mult of the config file are not used: '
                        f'{os.path.basename(charges_path)} is given')
        cfg = {}

    molecules, dropped, cfg_mult_used, file_mult = [], [], [], []
    drops = []                  # kept apart so the input warnings come first
    for path in files:
        name = os.path.basename(str(path))
        if fmt == 'xyz':
            mol, title, values = read_xyz_molecule(path, err)
            mols, titles, offset = [mol], [title], 0
        elif fmt == 'smi':
            read, said = read_smi_file(path, err)
            warnings += said
            if not any(m is not None for m, _, _, _ in read):
                warnings.append(f'no molecule read from {name}')
                continue
            mols = [m for m, _, _, _ in read]
            titles = [n for _, n, _, _ in read]
            smi_values = [{'charge': q, 'mult': k} for _, _, q, k in read]
            values, offset = None, 0
        else:
            mols = read_sdf_molecules(path)
            if not mols:
                warnings.append(f'no molecule read from {name}')
                continue
            titles = [(m.GetProp('_Name').strip()
                       if m is not None and m.HasProp('_Name') else '') for m in mols]
            values, offset = None, 0
        keys, renamed = _keys(titles, offset)
        for i, title, key in renamed:
            warnings.append(f'molecule {i} of {name} (title {title!r}) is stored as {key!r}')

        for i, mol in enumerate(mols):
            if mol is None:
                bad = ('cannot be read by RDKit (valence, charge, or a broken entry)')
                drops.append(f'molecule {i} of {name} {bad}; it is dropped')
                dropped.append(Molecule(path, i, keys[i], None, DEFAULT_CHARGE, DEFAULT_MULT,
                                        'none', 'none', bonds='none', error=bad))
                continue
            if fmt == 'sdf':
                from rdkit import Chem
                charge, charge_src = Chem.GetFormalCharge(mol), 'file'
                mult, mult_src, note = sdf_multiplicity(mol, cfg_mult)
                if note:
                    warnings.append(f'{keys[i]} of {name}: {note}')
                (cfg_mult_used if mult_src == 'config' else file_mult).append(
                    f'{name}:{keys[i]}')
            elif fmt == 'smi':
                # molecule_from_smiles has already read the charge off the SMILES, checked a
                # charge column against it and settled the multiplicity (with its own note)
                charge, charge_src = smi_values[i]['charge'], 'smiles'
                mult, mult_src = smi_values[i]['mult'], 'smiles'
            else:
                (charge, charge_src), (mult, mult_src) = _resolve(name, values, table, cfg)
            rec = Molecule(path, i, keys[i], mol, charge, mult, charge_src, mult_src,
                           bonds='smiles' if fmt == 'smi' else 'file')
            bad = parity_error(rec.numbers, rec.charge, rec.mult)
            if bad:
                rec.error = bad
                drops.append(f'{rec.key} of {name}: {bad}. The molecule is dropped')
                dropped.append(rec)
                continue
            if fmt == 'xyz' and perceive:
                rec.bonds = perceive_bonds(mol, rec.charge, rec.mult, err)
            molecules.append(rec)

    if fmt == 'xyz':
        uncovered = [m for m in molecules + dropped if m.charge_src == 'default']
        if table is not None:
            covered = sum(1 for f in files if os.path.basename(str(f)) in table)
            if covered < len(files):
                warnings.append(
                    f'{os.path.basename(charges_path)} covers {covered} of the {len(files)} '
                    f'input files; the others take the charge and multiplicity of their '
                    f'comment line, then charge 0 and multiplicity 1')
        if uncovered:
            warnings.append(f'no charge or multiplicity was given for '
                            f'{_names(sorted({m.stem for m in uncovered}))}: '
                            f'charge 0 and multiplicity 1 are used')
    elif cfg_mult_used:
        warnings.append(f'mult: {cfg_mult} of the config file is used for '
                        f'{len(cfg_mult_used)} molecule(s) whose file states no multiplicity: '
                        f'{_names(cfg_mult_used)}')
        if file_mult:
            warnings.append(f'mult of the config file is not used for {len(file_mult)} '
                            f'molecule(s) whose file states one: {_names(file_mult)}')

    from collections import Counter
    warnings += drops
    kinds = Counter(m.bonds for m in molecules)
    info['input format'] = (f'{fmt.upper()} ({len(files)} file(s), '
                            f'{len(molecules) + len(dropped)} molecule(s))')
    if fmt == 'smi':
        info['charge'] = 'from the SMILES (the sum of its formal charges)'
        info['multiplicity'] = ('the radical electrons of the SMILES plus one, or the '
                                'multiplicity column of the .smi file')
        info['bonds'] = 'from the SMILES'
        info['geometry'] = (f'generated: RDKit ETKDG (seed {EMBED_SEED:#x}) with an MMFF '
                            f'cleanup, so a run reproduces')
    elif fmt == 'sdf':
        info['charge'] = 'from the files (sum of the formal charges)'
        info['multiplicity'] = ("SD property 'multiplicity', else an 'M  RAD' line"
                                + (f', else mult: {cfg_mult}' if cfg_mult is not None else '')
                                + ', else 1')
        info['bonds'] = 'from the files'
    else:
        sources = [s for s in ('in_charges', 'comment line', 'config', 'default')
                   if any(m.charge_src == s for m in molecules + dropped)]
        info['charge / multiplicity'] = ', then '.join(sources) if sources else 'default'
        if charges_path:
            info['in_charges'] = os.path.basename(charges_path)
        info['bonds'] = _bonds_text(perceive, kinds)
    return molecules, dropped, info, warnings


OPEN_SHELL_NOTE = ('open-shell molecules get connectivity only, so MMFF pre-optimization is '
                   'skipped and automatic torsion detection is not available for them; '
                   'restrain_dih indices are unaffected')


def _bonds_text(perceive, kinds):
    """The 'bonds' row of the INPUTS section for XYZ input; kinds counts what was perceived."""
    if not perceive:
        return 'not perceived (the models take elements, coordinates, charge, multiplicity)'
    orders, conn = kinds.get('orders', 0), kinds.get('connectivity', 0)
    if orders and not conn:
        return 'perceived from the coordinates (DetermineBonds, validated against the charge)'
    if conn and not orders:
        return 'connectivity only (DetermineConnectivity): every molecule is open shell'
    return (f'perceived from the coordinates: bond orders for {orders}, connectivity only '
            f'for {conn} (open shell)')


def print_inputs(info, warnings, molecules, dropped):
    """The INPUTS section: what was read, who gave the charge and multiplicity, what dropped.

    Printed before any model is loaded, so every input problem is on the screen before the
    first energy.
    """
    from pergamonn.utilities.printing import SEPARATOR

    print('INPUTS', flush=True)
    print(SEPARATOR, flush=True)
    print('', flush=True)
    for key, val in info.items():
        print('%-30s : %-50s' % (key, val), flush=True)
    print('', flush=True)
    for text in warnings:
        print(f'@ WARNING: {text}', flush=True)
    rows = molecules + dropped
    if rows:
        print('', flush=True)
        print('  %-24s %-24s %7s  %-13s %5s  %-13s'
              % ('molecule', 'file', 'charge', 'source', 'mult', 'source'), flush=True)
        for rec in rows[:TABLE_LIMIT]:
            print('  %-24s %-24s %7d  %-13s %5d  %-13s'
                  % (rec.key[:24], os.path.basename(rec.path)[:24], rec.charge,
                     rec.charge_src, rec.mult, rec.mult_src)
                  + ('   dropped' if rec.error else ''), flush=True)
        if len(rows) > TABLE_LIMIT:
            print(f'  ... and {len(rows) - TABLE_LIMIT} more (every molecule is in the '
                  f'results metadata)', flush=True)
    print('', flush=True)
    print('%-30s : %-50s' % ('molecules read', len(rows)), flush=True)
    if dropped:
        print('%-30s : %-50s' % ('molecules dropped',
                                 f'{len(dropped)} '
                                 f'({_names(f"{m.key} of {os.path.basename(m.path)}" for m in dropped)})'),
              flush=True)
    print('%-30s : %-50s' % ('molecules computed', len(molecules)), flush=True)
    print('', flush=True)
    print(SEPARATOR, flush=True)
    print('\n', flush=True)


def symbol(number):
    """Element symbol of an atomic number."""
    from rdkit import Chem
    return Chem.GetPeriodicTable().GetElementSymbol(int(number))


def split_props(props, natoms, skip=()):
    """(scalars, arrays) of a results dictionary, for the extended-XYZ writer.

    scalars go on the comment line as key=value; arrays are the per-atom values (one number
    or three per atom), which become extra columns. Anything else stays in the pickle.
    """
    scalars, arrays = {}, []
    for key, value in (props or {}).items():
        if value is None or key in skip:
            continue
        if isinstance(value, bool):
            scalars[key] = int(value)
        elif isinstance(value, (int, float)):
            scalars[key] = value
        elif isinstance(value, str):
            scalars[key] = value
        elif isinstance(value, (list, tuple)) and len(value) == natoms and natoms:
            width = 3 if isinstance(value[0], (list, tuple)) else 1
            arrays.append((key, width, value))
    return scalars, arrays


def xyz_frame(numbers, coords, scalars=None, arrays=()):
    """One extended-XYZ frame as text.

    Scalars become key=value tokens on the comment line, per-atom values become extra
    columns declared in Properties=. ASE reads such a file back (energy, forces and charges
    land on a SinglePointCalculator, the rest in atoms.info); RDKit reads no extra columns,
    so a result file is not an input file - the pickle is the machine-readable record. The
    name, charge and multiplicity are written in the form parse_comment reads, so a result
    file can at least be turned back into an input by deleting the extra columns.
    """
    n = len(numbers)
    head = ' '.join(f'{k}={_quote(v)}' for k, v in (scalars or {}).items())
    cols = 'species:S:1:pos:R:3' + ''.join(f':{k}:R:{w}' for k, w, _ in arrays)
    lines = [str(n), f'{head} Properties={cols}'.strip()]
    for i in range(n):
        row = [f'{symbol(numbers[i]):<3s}'] + [f'{float(c):14.8f}' for c in coords[i]]
        for _, width, values in arrays:
            row += ([f'{float(c):14.8f}' for c in values[i]] if width == 3
                    else [f'{float(values[i]):14.8f}'])
        lines.append(' '.join(row))
    return '\n'.join(lines) + '\n'


def _quote(value):
    """A comment-line value, quoted when it holds spaces."""
    text = f'{value}'
    return f'"{text}"' if (' ' in text or not text) else text


def write_xyz_frames(out, frames):
    """Write extended-XYZ frames to a file; frames: (numbers, coords, scalars, arrays)."""
    with open(out, 'w') as fh:
        for numbers, coords, scalars, arrays in frames:
            fh.write(xyz_frame(numbers, coords, scalars, arrays))


def run_metadata(files, fmt, molecules, dropped):
    """{'inputs': {input file: what was read from it}}, the RUN_KEY entry of a results pickle.

    The dropped molecules are the record of what was rejected: they have no results entry of
    their own, so without this they would simply be missing from the pickle.
    """
    out = {}
    for path in files:
        name = os.path.basename(str(path))
        out[name] = {
            'format': fmt,
            'molecules': [{'molecule': m.key, 'charge': m.charge, 'multiplicity': m.mult,
                           'charge_source': m.charge_src, 'mult_source': m.mult_src,
                           'bonds': m.bonds} for m in molecules if m.path == path],
            'dropped': dropped_metadata([m for m in dropped if m.path == path]),
        }
    return {'inputs': out}


def merge_metadata(existing, fresh):
    """Metadata of a merged pickle: the files of this run replace their own records only."""
    merged = dict((existing or {}).get('inputs') or {})
    merged.update((fresh or {}).get('inputs') or {})
    return {'inputs': merged}


def dropped_metadata(dropped):
    """What goes in the results metadata for the molecules that were not computed."""
    return [{'file': os.path.basename(m.path), 'molecule': m.key, 'charge': m.charge,
             'multiplicity': m.mult, 'reason': m.error} for m in dropped]

"""Timings of the parts of a run, without a timer inside the code.

Every part that is worth a line in the log is named once, in PARTS below: a name and the
function or method it stands for. ``start(calc)`` replaces each of those functions with a
timed version of itself (the functions themselves are untouched), ``finish()`` puts the
originals back and returns the timings, and ``table()`` formats them for the log. Timing a
new part means one more line in PARTS, nothing else.

    benchmark.start('opt')              # at the top of calc_optimization.run()
    ...                                 # the work
    timings = benchmark.finish()        # before the results are written
    print(table(timings))

Each part reports:
  calls      how often it ran
  total      wall time of its calls, nested parts included
  self       total minus the time spent inside other parts listed here
  % of run   self as a share of the whole run, so the column adds up to at most 100

A part of a calculation type that this run does not use (`ASE`, a cofactor, MM) simply never
runs and is left out of the table.
"""
import functools
import importlib
import re
import sys
import time
from datetime import datetime

from pergamonn_utilities.environment import environment_info
from pergamonn_utilities.printing import SEPARATOR

# the key the timings are written under in the results file; every reader of a results
# file skips it (it is not an input file name)
RESULTS_KEY = 'timings'

# name in the log -> 'module:function' or 'module:Class.method'. 'common' is timed in every
# calculation type, the rest only in theirs: a part is imported only when its own type runs,
# so --calc opt never imports OpenMM just to time it. This is a declaration, not a sequence:
# the table is ordered by when each part first ran.
PARTS = {
    'common': [
        ('model load', 'pergamonn_mlip.engrad:load_engrad_fn'),
        ('read inputs', 'pergamonn_utilities.mol_input:read_inputs'),
        ('read molecules (one file)', 'pergamonn_opt_tools.batched_instantaneous:read_molecules'),
        ('single points (batched)', 'pergamonn_opt_tools.batched_instantaneous:compute_properties'),
        ('optimization (batched)', 'pergamonn_opt_tools.batched_optimizer:BatchOptimizer.run'),
        ('model calls in the optimizer', 'pergamonn_opt_tools.batched_optimizer:BatchOptimizer._nnp'),
    ],
    'instant': [
        ('properties (every molecule)',
         'pergamonn_opt_tools.calc_instantaneous:calc_instantaneous.compute'),
        ('write structures', 'pergamonn_opt_tools.calc_instantaneous:calc_instantaneous.write_structures'),
    ],
    'opt': [
        ('optimizations (every molecule)',
         'pergamonn_opt_tools.calc_optimization:calc_optimization.optimize'),
        ('restrained minimization (ASE)',
         'pergamonn_opt_tools.restrained_min_performer:perform_restrained_minimization.minimize'),
        ('local minimization (ASE)', 'pergamonn_opt_tools.calc_optimization:calc_optimization._run_ase_local'),
        ('write structures', 'pergamonn_opt_tools.calc_optimization:calc_optimization._finish_structures'),
        ('one optimizer call', 'pergamonn_opt_tools.calc_optimization:calc_optimization._optimize_bucket'),
    ],
    'pes': [
        ('per input file', 'pergamonn_opt_tools.calc_pes:calc_pes.process_file'),
        ('MMFF pre-optimization', 'pergamonn_opt_tools.calc_pes:mmff_optimize'),
        ('scan: independent points', 'pergamonn_opt_tools.calc_pes:calc_pes._scan_independent'),
        ('scan: relaxed sweeps', 'pergamonn_opt_tools.calc_pes:calc_pes._sweeps'),
        ('plots', 'pergamonn_utilities.plot_pes:plot_results'),
    ],
    'lcse': [
        ('per input file', 'pergamonn_lcse.calc_lcse:calc_lcse.process_file'),
        ('conformer generation', 'pergamonn_lcse.conformer_generator:generate_conformers'),
        ('unique conformers', 'pergamonn_utilities.get_unique_conformers:get_unique_mols.run'),
        ('valid conformers', 'pergamonn_utilities.get_unique_conformers:get_valid_mols.run'),
        ('write structures', 'pergamonn_lcse.calc_lcse:calc_lcse._write_structures'),
    ],
    'binding': [
        ('one protein + its ligands', 'pergamonn_binding.calc_binding:calc_binding.process_pair'),
        ('protein cleanup (MM)', 'pergamonn_mm.complex_min:ComplexMinimizer._clean_protein'),
        ('force field setup (MM)', 'pergamonn_mm.complex_min:ComplexMinimizer._forcefield'),
        ('ligand charges (MM)', 'pergamonn_mm.charges:assign_charges'),
        ('MM minimization', 'pergamonn_mm.complex_min:ComplexMinimizer.minimize'),
        ('pocket extraction', 'pergamonn_protein_tools.pocket:extract_pocket'),
        ('single points (gas/CPCM)', 'pergamonn_binding.calc_binding:single_points'),
        ('restrained minimization (batched)', 'pergamonn_binding.calc_binding:calc_binding._restrained'),
        ('restrained minimization (ASE)', 'pergamonn_binding.calc_binding:calc_binding._ase_restrained'),
        ('optimization in the pocket', 'pergamonn_binding.calc_binding:calc_binding._pocket_opt'),
        ('write structures', 'pergamonn_binding.calc_binding:calc_binding._write_structures'),
    ],
}

# (part name, stage) -> {'calls', 'total', 'children', 'first', 'parent'}. A part that ran in
# more than one step gets one row per step ('optimization (batched)' is the restrained
# minimization in STEP 3 and the local minimization in STEP 6), so no two rows overlap.
_RECORDS = {}
_STAGES = {}         # stage label -> {'calls': int, 'total': float}
_STAGE_ORDER = []    # stage labels, in the order the run reached them
_CURRENT = None      # (label, start time) of the stage running now
_STACK = []          # time spent in nested parts, one entry per running part
_PATCHED = []        # (owner, attribute, original) of every wrapped function
_MISSING = []        # parts that could not be found (the code moved: worth reporting)
_ORDER = []          # part names wrapped in this run (the table orders itself by time)
_T0 = None
_STARTED = None
_CALC = None


def stage(label=None):
    """Close the stage that is running and, with a label, open the next one.

    Stages are the steps of a calculation as its own log announces them ('STEP 4 interaction
    energy'): one line beside the existing print, no indentation, and they do not overlap, so
    their times are a timeline of the run and add up to it. Parts (PARTS) are functions and
    nest inside each other; stages and parts are two views of the same run."""
    global _CURRENT
    now = time.perf_counter()
    if _CURRENT is not None:
        done, t0 = _CURRENT
        rec = _STAGES.setdefault(done, {'calls': 0, 'total': 0.0})
        rec['calls'] += 1
        rec['total'] += now - t0
        if done not in _STAGE_ORDER:
            _STAGE_ORDER.append(done)
    _CURRENT = (label, now) if label else None


def _wrap(name, fn):
    @functools.wraps(fn)
    def timed(*args, **kwargs):
        key = (name, _CURRENT[0] if _CURRENT is not None else None)
        parent = _STACK[-1][0] if _STACK else None
        _STACK.append([key, 0.0])
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            dt = time.perf_counter() - t0
            nested = _STACK.pop()[1]
            if _STACK:                       # this call was itself inside a timed part
                _STACK[-1][1] += dt
            rec = _RECORDS.setdefault(key, {'calls': 0, 'total': 0.0, 'children': 0.0,
                                            'first': t0, 'parent': parent})
            rec['calls'] += 1
            rec['total'] += dt
            rec['children'] += nested
    timed.__pergamonn_timed__ = name
    return timed


def _resolve(target):
    """(owner, attribute) of 'module:function' or 'module:Class.method'."""
    module_name, _, path = target.partition(':')
    owner = importlib.import_module(module_name)
    *parents, attr = path.split('.')
    for p in parents:
        owner = getattr(owner, p)
    getattr(owner, attr)                     # raises if the name is gone
    return owner, attr


def _rebind(original, timed):
    """Point every PERGAMONN module that holds `original` at the timed version.

    ``from pergamonn_mlip.engrad import load_engrad_fn`` copies the function into the
    importing module, so patching the module it came from is not enough: a calculation that
    imported the name at import time would keep calling the untimed original."""
    for module in list(sys.modules.values()):
        name = getattr(module, '__name__', '')
        if module is None or not name.startswith('pergamonn'):
            continue
        for key, value in list(vars(module).items()):
            if value is original:
                setattr(module, key, timed)
                _PATCHED.append((module, key, original))


def start(calc):
    """Wrap the parts of `calc` (and the common ones) with timers. Resets earlier timings."""
    global _T0, _STARTED, _CALC
    finish_quietly()
    _RECORDS.clear()
    _STACK.clear()
    _ORDER.clear()
    _MISSING.clear()
    _STAGES.clear()
    _STAGE_ORDER.clear()
    _CALC = calc
    _STARTED = datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')
    for name, target in list(PARTS.get('common', ())) + list(PARTS.get(calc, ())):
        try:
            owner, attr = _resolve(target)
        except ImportError:
            continue                         # an optional package (matplotlib, OpenMM): nothing to time
        except Exception as err:             # a renamed or removed function: say so in the table
            _MISSING.append((name, f'{type(err).__name__}: {err}'))
            continue
        original = getattr(owner, attr)
        if getattr(original, '__pergamonn_timed__', None):
            continue                         # already wrapped (nested calls of start)
        timed = _wrap(name, original)
        setattr(owner, attr, timed)
        _PATCHED.append((owner, attr, original))
        _rebind(original, timed)             # modules that already imported it by name
        if name not in _ORDER:
            _ORDER.append(name)
    _T0 = time.perf_counter()


def finish_quietly():
    """Put the original functions back, without building a report."""
    while _PATCHED:
        owner, attr, original = _PATCHED.pop()
        setattr(owner, attr, original)


def finish():
    """Put the original functions back and return the timings of the run."""
    stage(None)                              # close the stage that was still running
    total = None if _T0 is None else time.perf_counter() - _T0
    finish_quietly()
    # one row per (part, step), named after the step only when the part ran in more than one
    stages_of = {}
    for name, st in _RECORDS:
        stages_of.setdefault(name, set()).add(st)

    def short(label):
        """'STEP 6' out of 'STEP 6 local minima of the ligands in CPCM' (the stage table has
        the full name); any other label is kept, shortened if it is long."""
        m = re.match(r'(STEP \d+(?: \+ STEP \d+)*)', label)
        return m.group(1) if m else (label if len(label) <= 24 else label[:23] + '~')

    def row_name(key):
        name, st = key
        return f'{name} [{short(st)}]' if st and len(stages_of[name]) > 1 else name

    def depth(key, seen=()):
        parent = _RECORDS[key].get('parent')
        if not parent or parent not in _RECORDS or parent in seen:
            return 0
        return 1 + depth(parent, seen + (key,))

    parts = {}
    # in the order the run first reached them: a parent before the parts nested in it, and the
    # steps of the pipeline as they happened (PARTS order is a declaration, not a sequence)
    for key in sorted(_RECORDS, key=lambda k: _RECORDS[k]['first']):
        rec = _RECORDS[key]
        self_s = max(rec['total'] - rec['children'], 0.0)
        parts[row_name(key)] = {
            'calls': rec['calls'],
            'total_s': round(rec['total'], 4),
            'self_s': round(self_s, 4),
            'mean_s': round(rec['total'] / rec['calls'], 4),
            'percent': round(100.0 * self_s / total, 2) if total else None,
            'inside': row_name(rec['parent']) if rec.get('parent') in _RECORDS else None,
            'depth': depth(key),
        }
    stages = {}
    for label in _STAGE_ORDER:
        rec = _STAGES[label]
        stages[label] = {
            'calls': rec['calls'],
            'total_s': round(rec['total'], 4),
            'mean_s': round(rec['total'] / rec['calls'], 4),
            'percent': round(100.0 * rec['total'] / total, 2) if total else None,
        }
    return {
        'calc': _CALC,
        'started': _STARTED,
        'total_s': None if total is None else round(total, 4),
        'stages': stages,
        'parts': parts,
        'not_found': [{'part': n, 'reason': r} for n, r in _MISSING],
        'environment': environment_info(),
    }


def _hms(seconds):
    """'1h 02m 03s' / '2m 03s' / '3.42 s' — the run total, readable at a glance."""
    if seconds is None:
        return '-'
    if seconds < 60:
        return f'{seconds:.2f} s'
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    return f'{h}h {m:02d}m {s:02d}s' if h else f'{m}m {s:02d}s'


def table(timings):
    """The TIMINGS section of the log: the stages of the run, then the parts inside them."""
    parts = timings.get('parts') or {}
    stages = timings.get('stages') or {}
    total = timings.get('total_s')
    lines = ['TIMINGS', SEPARATOR, '']
    if not parts and not stages:
        lines += ['no part of the run was timed', '', SEPARATOR, '']
        return '\n'.join(lines)
    width = max([len(n) + 2 * p.get('depth', 0) for n, p in parts.items()]
                + [len(n) for n in stages] + [26])
    rule = f'{"-" * width}  {"-" * 6}  {"-" * 10}  {"-" * 10}  {"-" * 10}  {"-" * 9}'

    def head(what, self_col=True):
        return (f'{what:<{width}}  {"calls":>6}  {"total s":>10}  '
                f'{"self s" if self_col else "":>10}  {"mean s":>10}  {"% of run":>9}')

    if stages:
        lines += ['the steps of the run, in order (they do not overlap)', '',
                  head('stage', self_col=False), rule]
        for name, p in stages.items():
            pct = '-' if p['percent'] is None else f'{p["percent"]:.1f}'
            lines.append(f'{name:<{width}}  {p["calls"]:>6}  {p["total_s"]:>10.3f}  {"":>10}  '
                         f'{p["mean_s"]:>10.3f}  {pct:>9}')
        staged = sum(p['total_s'] for p in stages.values())
        lines.append(rule)
        lines.append(f'{"stages together":<{width}}  {"":>6}  {staged:>10.3f}  {"":>10}  {"":>10}  '
                     f'{(100.0 * staged / total if total else 0):>9.1f}')
        lines.append('')
    if parts:
        lines += ['the functions inside them. An indented row runs inside the row above it, and its',
                  'time is part of that row: only the self column may be added up, never total s.',
                  '', head('part'), rule]
        for name, p in parts.items():
            pct = '-' if p['percent'] is None else f'{p["percent"]:.1f}'
            shown = '  ' * p.get('depth', 0) + name
            lines.append(f'{shown:<{width}}  {p["calls"]:>6}  {p["total_s"]:>10.3f}  {p["self_s"]:>10.3f}  '
                         f'{p["mean_s"]:>10.3f}  {pct:>9}')
        accounted = sum(p['self_s'] for p in parts.values())
        lines.append(rule)
        lines.append(f'{"timed parts (self)":<{width}}  {"":>6}  {"":>10}  {accounted:>10.3f}  {"":>10}  '
                     f'{(100.0 * accounted / total if total else 0):>9.1f}')
    lines.append(f'{"whole run":<{width}}  {"":>6}  {total or 0:>10.3f}  {"":>10}  {"":>10}  {"100.0":>9}')
    lines.append('')
    lines.append(f'total run time: {_hms(total)}   (stage times are a timeline and add up to the run;'
                 ' part self = its total minus the timed parts nested inside it)')
    for item in timings.get('not_found') or []:
        lines.append(f'@ WARNING: the timed part {item["part"]!r} was not found ({item["reason"]})')
    lines += ['', SEPARATOR, '']
    return '\n'.join(lines)


class _Tail:
    """Prints the TIMINGS section once, whether the run ended or raised."""

    def __init__(self):
        self.done = False

    def print(self, timings=None):
        if self.done:
            return None
        self.done = True
        t = finish() if timings is None else timings
        print('\n' + table(t), flush=True)
        return t


def tail():
    """A one-shot printer of the TIMINGS section.

    Registered on the calculation's ExitStack right after start(), so a run that stops with an
    error still ends its log with the timings of what it did; the normal path calls it itself
    with the timings it already has."""
    return _Tail()


def results_only(data):
    """A results dict without the timings block, for the readers that walk the input names."""
    return {k: v for k, v in (data or {}).items() if k != RESULTS_KEY}

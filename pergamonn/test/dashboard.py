"""Create or update the PERGAMONN test dashboard (one self-contained HTML file).

    python dashboard.py SUITE_DIR [--summary FILE] [--runlog FILE] [--name NAME]
                                  [--dashboard PATH] [--keep N]

SUITE_DIR   a test folder, e.g. test/instantaneous_props or test/local_optimization
--summary   tab-separated file written by the test runner, one line per step:
            status <TAB> seconds <TAB> item <TAB> extra   (item = a YAML or a self-test)
            default: SUITE_DIR/.last_run_summary.tsv
--runlog    the runner's combined log (default: SUITE_DIR/test_*.log, newest)
--name      name shown in the dashboard (default: from the folder name)
--dashboard dashboard file (default: test/tests_dashboard.html, next to this script)
--keep      runs kept per test type (default 1: only the last run of a type is kept,
            so a rerun after a fix replaces the failed run instead of adding to it)

Every call records one run, replacing that test type's previous run (--keep).
The dashboard lists the test types in the left column; selecting one shows its
run: date, machine and package versions, PASS/FAIL per step, and for every test
its settings (with the comments of the YAML), its results per molecule, its log
and its output files. With --keep > 1 a run menu appears and the results also
show the change from the previous run of the same type.

All run data is stored inside the HTML (a JSON block), so the file can be
updated again and opened anywhere without other files. Needs pyyaml.
"""
import argparse
import datetime as dt
import glob
import json
import pickle
import os
import re
import socket
import sys

import yaml

# the package itself, for pergamonn.utilities.units (one source for every conversion)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pergamonn.utilities.units import HARTREE2KCAL

import sys as _sys
_sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from pergamonn.utilities import paths as pth          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ID = 'pergamonn-dashboard-data'
MAX_TEXT = 400_000            # characters kept from a log (head + tail)
SUITE_NAMES = {
    'mlip_models': 'MLIP models',
    'qbc': 'QBC (aimnet2-2025 members)',
    'instantaneous_props': 'Instantaneous properties',
    'solvation': 'Electronic solvation energy',
    'local_optimization': 'Local optimization',
    'restrained_optimization': 'Restrained optimization',
    'pes_scan_1d': 'PES scan 1D',
    'pes_scan_2d': 'PES scan 2D',
    'lcse': 'LCSE (ligand strain)',
    'units': 'Unit conversions',
    'batching': 'Batching (one call per model)',
    'xyz_input': 'XYZ input (charge and multiplicity given)',
    'charge_mult': 'Charge and multiplicity',
    'smiles_input': 'SMILES input (.smi, opt only)',
    'open_shell': 'Open shell (radicals and triplets)',
    'mm_pocket': 'MM minimization + pocket',
    'binding': 'Binding energy proxy',
    'score': 'Prepared pockets (no MM, no extraction)',
}


# the run's own records in a results pickle, not input files: 'timings' holds the
# benchmark table, '_run' what was read from every input file (charges, multiplicities,
# the molecules that were dropped) -- pergamonn.utilities.mol_input.RUN_KEY
SKIP_KEYS = ('timings', '_run')


# ---------------------------------------------------------------------------
# collecting data
# ---------------------------------------------------------------------------
def clip(text, limit=MAX_TEXT):
    if text is None or len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + f'\n\n... [{len(text) - limit} characters cut] ...\n\n' + text[-half:]


def read_text(path):
    try:
        with open(path, errors='replace') as fh:
            return fh.read()
    except OSError:
        return None


def yaml_with_comments(path):
    """Settings of a YAML with their comments: [{key, value, about, why}].

    about: the comment lines directly above the key (section lines like
    '# --- model ---' left out); why: the comment on the same line.
    Also returns the header (comment blocks before the first key's block)."""
    values = yaml.safe_load(open(path)) or {}
    rows, header_blocks, block, seen_key = [], [], [], False
    for line in open(path).read().split('\n'):
        s = line.strip()
        if s.startswith('#'):
            block.append(s[2:] if s.startswith('# ') else s[1:])
            continue
        if not s:
            if not seen_key and block:
                header_blocks.append(block)
            block = []
            continue
        m = re.match(r'^([A-Za-z_][\w]*)\s*:', line)
        if not (m and m.group(1) in values):
            continue
        seen_key = True
        why, q = '', None
        for i, ch in enumerate(line):            # comment after the value, '#' in quotes ignored
            if ch in '\'"':
                q = None if q == ch else (ch if q is None else q)
            elif ch == '#' and q is None and i > 0 and line[i - 1].isspace():
                why = line[i + 1:].strip()
                break
        about, why_above = [], []
        for t in (t.strip() for t in block):
            if not t or t.startswith('---'):
                continue
            (why_above if why_above or re.match(r'(?i)this test\b', t) else about).append(t)
        why_parts = [re.sub(r'(?i)^this test\s*:\s*', '', t) for t in why_above]
        if why:
            if not about and not re.match(r'(?i)(this test|the tests|use |no )', why):
                about = [why]                    # inline comment is the description
            else:
                why_parts.append(re.sub(r'(?i)^this test\s*:\s*', '', why))
        if about and not why_parts and re.search(r';\s*the tests?\b', about[-1]):
            a, b = re.split(r';\s*(?=the tests?\b)', about[-1], maxsplit=1)
            about[-1], why_parts = a.strip(), [b.strip()]
        if not about and why_parts and ';' in why_parts[-1]:
            a, b = why_parts[-1].split(';', 1)   # 'what it does; the tests ...'
            about, why_parts[-1] = [a.strip()], b.strip()
        rows.append({'key': m.group(1), 'value': values[m.group(1)],
                     'about': ' '.join(about), 'why': ' '.join(why_parts)})
        block = []
    header = '\n\n'.join('\n'.join(b) for b in header_blocks)
    return rows, header, values


def read_json(path):
    """Contents of a JSON file written in this run (e.g. engine_comparison.json), or None."""
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def runlog_header(text):
    """'key : value' lines at the top of the runner log (date, host, versions)."""
    info = {}
    if not text:
        return info
    for line in text.split('\n')[:40]:
        m = re.match(r'^([A-Za-z][\w .()/-]*?)\s+:\s+(.*)$', line)
        if m:
            info[m.group(1).strip()] = m.group(2).strip()
    return info


def section_of(runlog, item):
    """Part of the runner log for one step: from the ==== line above its title (above its
    'step : <item>' line) to the next ==== line."""
    if not runlog:
        return None
    lines = runlog.split('\n')

    def title_at(k):
        # a ==== line, the title line of a step, then its 'step : ...' line (or the SUMMARY
        # title); other ==== lines (e.g. inside the copied pergamonn logs) are not step titles
        if not lines[k].startswith('====') or k + 1 >= len(lines):
            return False
        if lines[k + 1].startswith('SUMMARY'):
            return True
        return k + 2 < len(lines) and lines[k + 2].startswith('step ')

    pat = re.compile(r'^step\s+:\s+' + re.escape(item) + r'\s*$')
    i = next((k for k, l in enumerate(lines) if pat.match(l)), None)
    if i is None:
        return None
    start = next((k for k in range(i, -1, -1) if title_at(k)), i)
    end = next((k for k in range(i + 1, len(lines)) if title_at(k)), len(lines))
    return '\n'.join(lines[start:end]).strip()


def pes_summary(results):
    """Compact per-molecule view of --calc pes results (the full arrays are in the pickle)."""
    out = {}
    for stem, mols in results.items():
        out[stem] = {}
        for key, b in (mols or {}).items():
            sc = b.get('scan', {})
            unit = sc.get('unit', '')
            d = {'scan': f"{sc.get('kind')} {sc.get('indices')}: {'x'.join(map(str, sc.get('shape', [])))} "
                         f"points{', periodic' if any(sc.get('periodic', [])) else ''}",
                 'pes_start': b.get('pes_start'), 'pes_preopt': b.get('pes_preopt')}
            if b.get('error'):
                d['error'] = b['error']
            for label, r in (b.get('results') or {}).items():
                conv = r.get('Converged', [])
                e = [x for x in r.get('E_hartrees', []) if x is not None]
                dE = [x for x, c in zip(r.get('dE_kcal', []), conv) if x is not None and c]
                dev = [x for x in r.get(f'restraint_max_dev_{unit}', []) if x is not None]
                mn = r.get('minimum') or {}
                d[f'{label}: converged points'] = f'{sum(map(bool, conv))}/{len(conv)}'
                d[f'{label}: failed points'] = len(conv) - len(e)
                d[f'{label}: minimum at'] = mn.get('values')
                d[f'{label}: E_min_hartrees'] = mn.get('E_hartrees')
                d[f'{label}: highest converged dE (kcal/mol)'] = max(dE) if dE else None
                d[f'{label}: max restraint deviation ({unit})'] = max(dev) if dev else None
                d[f'{label}: points from a neighbour start'] = sum(x is not None for x in r.get('start_from', []))
                d[f'{label}: dE_kcal'] = r.get('dE_kcal')
            q = b.get('qbc')
            if q:
                s = [x for x in q.get('E_std_kcal', []) if x is not None]
                d['qbc: max E_std (kcal/mol)'] = max(s) if s else None
            out[stem][key] = d
    return out


def lcse_summary(results):
    """Compact per-ligand view of --calc lcse results (the full blocks are in the pickle)."""
    out = {}
    for stem, ligs in results.items():
        out[stem] = {}
        for key, d in (ligs or {}).items():
            b, lo, g = d.get('bound') or {}, d.get('local_min') or {}, d.get('global_min') or {}
            row = {'smiles': (d.get('properties') or {}).get('smiles'), 'charge': d.get('charge'),
                   'lcse_local_kcal': d.get('lcse_local_kcal')}
            if d.get('lcse_type') == 'global':
                row['lcse_global_kcal'] = d.get('lcse_global_kcal')
            row.update({'bound: converged': b.get('converged'),
                        'bound: torsions held': b.get('n_torsions_held'),
                        'bound: max torsion deviation (deg)': b.get('torsion_max_dev_deg'),
                        'bound: E_hartrees': b.get('E_hartrees'),
                        'local min: converged': lo.get('converged'),
                        'local min: heavy-atom RMSD to bound (A)': lo.get('heavy_atom_rmsd_to_bound_A')})
            if d.get('lcse_type') == 'global':
                row.update({'global min: converged': g.get('converged'),
                            'global min: source': g.get('source'),
                            'global min: E_hartrees': g.get('E_hartrees'),
                            'conformers generated / valid': f"{g.get('n_conformers_generated')} / "
                                                            f"{g.get('n_conformers_valid')}",
                            'stage 1 removed early / stage 2': f"{g.get('n_stage1_removed_early')} / "
                                                               f"{g.get('n_stage2')}",
                            'shared with': ', '.join(g.get('shared_with') or []) or '-'})
            if d.get('errors'):
                row['errors'] = '; '.join(d['errors'])
            out[stem][key] = row
    return out


def is_lcse(results):
    try:
        return any('lcse_type' in b for f in results.values() for b in f.values())
    except AttributeError:
        return False


def is_pes(results):
    try:
        return any('scan' in b for f in results.values() for b in f.values())
    except AttributeError:
        return False


def collect_test(suite_dir, yaml_name, dashboard_dir=HERE):
    path = os.path.join(suite_dir, yaml_name)
    rows, header, cfg = yaml_with_comments(path)
    # the output folder, resolved as every --calc resolves it (pergamonn/utilities/paths.py):
    # out_path/out_dir, with the folder of the YAML and its stem as the defaults
    savedir = pth.resolve_io(cfg.get('in_path', cfg.get('inp_path')), cfg.get('in_dir', cfg.get('inp_dir')), cfg.get('out_path'),
                             cfg.get('out_dir'), config_file=os.path.join(suite_dir, yaml_name))[1]
    out = {'settings': rows, 'about': header, 'results': None, 'log': None, 'files': []}
    jname = cfg.get('pickle_out') or cfg.get('json_out')     # json_out: old key name
    if jname:
        jpath = jname if os.path.isabs(jname) else os.path.join(savedir, jname)
        try:
            with open(jpath, 'rb') as fh:
                data = pickle.load(fh)
            out['timings'] = data.get('timings')                       # the run's own timings
            out['inputs'] = (data.get('_run') or {}).get('inputs')     # charges, drops
            out['results'] = {k: v for k, v in data.items() if k not in SKIP_KEYS}
        except (OSError, ValueError, pickle.UnpicklingError) as err:
            out['results_error'] = f'{type(err).__name__}: {err}'
    lname = cfg.get('logfile')
    if lname:
        out['log'] = clip(read_text(lname if os.path.isabs(lname) else os.path.join(savedir, lname)))
    if out['results'] and is_pes(out['results']):
        out['results'] = pes_summary(out['results'])
    elif out['results'] and is_lcse(out['results']):
        out['results'] = lcse_summary(out['results'])
    out['plots'] = []
    if os.path.isdir(savedir) and savedir != suite_dir:
        for root, _, files in os.walk(savedir):
            for f in sorted(files):
                p = os.path.join(root, f)
                out['files'].append({'path': os.path.relpath(p, savedir), 'bytes': os.path.getsize(p)})
                if f.endswith('.png'):
                    out['plots'].append(os.path.relpath(p, dashboard_dir))
    return out


def collect_run(suite_dir, summary_path, runlog_path, name, dashboard_dir):
    suite_dir = os.path.abspath(suite_dir)
    runlog = read_text(runlog_path) if runlog_path else None
    steps = []
    if summary_path and os.path.isfile(summary_path):
        for line in open(summary_path).read().split('\n'):
            if not line.strip():
                continue
            parts = line.split('\t') + ['', '', '', '']
            status, seconds, item, extra = parts[:4]
            step = {'item': item, 'status': status, 'seconds': seconds, 'extra': extra,
                    'kind': 'test' if item.endswith(('.yaml', '.yml')) else 'check',
                    'output': clip(section_of(runlog, item), 100_000)}
            if step['kind'] == 'test' and os.path.isfile(os.path.join(suite_dir, item)):
                step.update(collect_test(suite_dir, item, dashboard_dir))
            steps.append(step)
    else:   # no summary: every YAML of the folder, status unknown
        for y in sorted(glob.glob(os.path.join(suite_dir, '*.yaml'))):
            step = {'item': os.path.basename(y), 'status': '?', 'seconds': '', 'extra': '', 'kind': 'test'}
            step.update(collect_test(suite_dir, os.path.basename(y), dashboard_dir))
            steps.append(step)
    head = runlog_header(runlog)
    now = dt.datetime.now().astimezone()
    return {
        'id': now.strftime('%Y%m%d-%H%M%S'),
        'date': head.get('date') or now.strftime('%Y-%m-%d %H:%M:%S %Z'),
        'added': now.isoformat(timespec='seconds'),
        'host': head.get('host') or socket.gethostname(),
        'environment': {k: v for k, v in head.items() if k not in ('date', 'host')},
        'suite_dir': suite_dir,
        'n_pass': sum(s['status'] == 'PASS' for s in steps),
        'n_steps': sum(s['status'] != 'SKIP' for s in steps),   # skipped steps do not count
        'n_skip': sum(s['status'] == 'SKIP' for s in steps),
        'seconds': sum(float(s['seconds']) for s in steps if re.match(r'^\d+(\.\d+)?$', str(s['seconds']))),
        'steps': steps,
        'runlog': clip(runlog),
        'docs': sorted(os.path.relpath(p, dashboard_dir) for p in glob.glob(os.path.join(suite_dir, '*.html'))),
        'comparison': read_json(os.path.join(suite_dir, 'engine_comparison.json')),   # batched vs ASE
        # PergamoNN vs the packages that own the models (instantaneous_props)
        'cross_check': read_json(os.path.join(suite_dir, 'cross_check.json')),
        # the same, for the local optimizations (local_optimization)
        'cross_check_opt': read_json(os.path.join(suite_dir, 'cross_check_opt.json')),
    }


# ---------------------------------------------------------------------------
# reading / writing the dashboard
# ---------------------------------------------------------------------------
def load_data(path):
    if not os.path.isfile(path):
        return {'version': 1, 'suites': {}}
    text = open(path, encoding='utf8').read()
    m = re.search(r'<script id="%s" type="application/json">(.*?)</script>' % DATA_ID, text, re.S)
    if not m:
        raise SystemExit(f'{path} exists but has no dashboard data block; '
                         f'move it away or choose another --dashboard path')
    return json.loads(m.group(1).replace('<\\/', '</'))


def write_dashboard(path, data):
    payload = json.dumps(data, ensure_ascii=False, default=str).replace('</', '<\\/')
    page = (TEMPLATE.replace('@@DATA@@', payload).replace('@@ID@@', DATA_ID)
            # the page is standalone: the conversion factor of pergamonn.utilities.units
            # is written into it, so the JavaScript uses the same value as the package
            .replace('@@H2K@@', repr(HARTREE2KCAL)))
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf8') as fh:
        fh.write(page)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('suite_dir')
    ap.add_argument('--summary')
    ap.add_argument('--runlog')
    ap.add_argument('--name')
    ap.add_argument('--dashboard', default=os.path.join(HERE, 'tests_dashboard.html'))
    ap.add_argument('--keep', type=int, default=1)
    a = ap.parse_args()

    suite_dir = os.path.abspath(a.suite_dir)
    key = os.path.basename(suite_dir.rstrip('/'))
    name = a.name or SUITE_NAMES.get(key, key.replace('_', ' ').capitalize())
    summary = a.summary or os.path.join(suite_dir, '.last_run_summary.tsv')
    runlog = a.runlog
    if runlog is None:
        logs = sorted(glob.glob(os.path.join(suite_dir, 'test_*.log')), key=os.path.getmtime)
        runlog = logs[-1] if logs else None

    data = load_data(a.dashboard)
    run = collect_run(suite_dir, summary, runlog, name, os.path.dirname(os.path.abspath(a.dashboard)))
    suite = data['suites'].setdefault(key, {'name': name, 'runs': []})
    suite['name'] = name
    suite['runs'].insert(0, run)
    del suite['runs'][a.keep:]
    data['updated'] = run['added']
    write_dashboard(a.dashboard, data)
    skip = f', {run["n_skip"]} skipped' if run['n_skip'] else ''
    print(f'dashboard updated: {a.dashboard}  ({name}: {run["n_pass"]}/{run["n_steps"]} passed{skip}, '
          f'{len(suite["runs"])} run(s) kept)')


# ---------------------------------------------------------------------------
# page
# ---------------------------------------------------------------------------
TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PERGAMONN test dashboard</title>
<style>
:root{--sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  --bg:#fff;--fg:#1d2330;--muted:#5b6474;--line:#d9dee7;--soft:#f5f7fa;--side:#f7f8fb;
  --accent:#0a8f8a;--ok:#1a7f37;--bad:#cf222e;--warn:#9a6700;--sel:#e3f3f2}
@media (prefers-color-scheme:dark){:root{--bg:#14171c;--fg:#e6e9ef;--muted:#a3abb9;--line:#2f3540;
  --soft:#1c2027;--side:#181b21;--accent:#3cc4bd;--ok:#4ac26b;--bad:#ff7b72;--warn:#d4a72c;--sel:#16302e}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14.5px/1.5 var(--sans)}
.app{display:grid;grid-template-columns:270px minmax(0,1fr);min-height:100vh}
aside{background:var(--side);border-right:1px solid var(--line);padding:18px 12px;position:sticky;top:0;height:100vh;overflow:auto}
aside h1{font-size:16px;margin:4px 8px 2px}
aside .sub{color:var(--muted);font-size:12.5px;margin:0 8px 16px}
.plots{display:flex;flex-wrap:wrap;gap:12px}.plots figure{margin:0;max-width:560px}.plots img{max-width:100%;border:1px solid var(--soft)}
img.thumb{height:70px}
.suite{display:block;width:100%;text-align:left;border:1px solid transparent;background:none;color:inherit;
  font:inherit;padding:9px 10px;border-radius:8px;cursor:pointer;margin-bottom:4px}
.suite:hover{background:var(--soft)}
.suite.sel{background:var(--sel);border-color:var(--accent)}
.suite b{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:14px}
.suite span{font-size:12px;color:var(--muted)}
main{padding:22px 32px 60px;min-width:0}
h2{font-size:21px;margin:0 0 4px} h3{font-size:16px;margin:26px 0 8px}
.muted{color:var(--muted)} .small{font-size:12.5px}
.badge{display:inline-block;font-size:11.5px;font-weight:600;padding:1px 8px;border-radius:10px;border:1px solid}
.PASS{color:var(--ok);border-color:var(--ok)} .FAIL{color:var(--bad);border-color:var(--bad)}
.unk{color:var(--muted);border-color:var(--line)}
.cards{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0}
.card{border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:150px;background:var(--soft)}
.card .v{font-size:19px;font-weight:600} .card .k{font-size:12px;color:var(--muted)}
select{font:inherit;padding:4px 8px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--fg)}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:6px 0 10px}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:right;vertical-align:top}
th:first-child,td:first-child{text-align:left}
table.details th,table.details td{text-align:left}
th{background:var(--soft);font-weight:600;position:sticky;top:0}
td.warn{color:#b45309;font-weight:600} tr.rowwarn td:first-child{border-left:3px solid #d97706}
.badge.OK{color:#15803d;border-color:#86efac} .badge.CHECK{color:#b45309;border-color:#fcd34d}
td.num{font-family:var(--mono);font-size:12.5px;white-space:nowrap;text-align:right}
code,pre{font-family:var(--mono);font-size:12.5px}
a{color:var(--accent)}
table.settings td:nth-child(1){width:16%} table.settings td:nth-child(2){width:22%;word-break:break-word}
table.settings td:nth-child(3){width:37%} table.settings td:nth-child(4){width:25%}
pre{background:var(--soft);border:1px solid var(--line);border-radius:8px;padding:10px 12px;overflow:auto;max-height:480px;margin:6px 0}
details{border:1px solid var(--line);border-radius:10px;margin:8px 0;background:var(--bg)}
details>summary{cursor:pointer;padding:9px 12px;list-style:none;display:flex;gap:10px;align-items:center}
details>summary::-webkit-details-marker{display:none}
details>summary:before{content:"\25B8";color:var(--muted)} details[open]>summary:before{content:"\25BE"}
details .body{padding:2px 14px 12px}
.delta{display:block;font-size:11px}
.up{color:var(--warn)} .same{color:var(--muted)}
.tabs{display:flex;gap:6px;margin:8px 0}
.tabs button{font:inherit;font-size:13px;border:1px solid var(--line);background:var(--soft);color:var(--fg);
  padding:3px 10px;border-radius:6px;cursor:pointer}
.tabs button.on{border-color:var(--accent);color:var(--accent)}
.scroll{overflow:auto}
.true{color:var(--ok);font-weight:600} .false{color:var(--bad);font-weight:600} .null{color:var(--muted)}
.empty{color:var(--muted);padding:40px 0}
@media (max-width:860px){.app{grid-template-columns:1fr} aside{position:static;height:auto}}
</style>
</head>
<body>
<div class="app">
  <aside>
    <h1>PERGAMONN tests</h1>
    <p class="sub" id="updated"></p>
    <nav id="suites"></nav>
  </aside>
  <main id="main"><p class="empty">No test runs yet.</p></main>
</div>
<script id="@@ID@@" type="application/json">@@DATA@@</script>
<script>
(function(){
const DATA = JSON.parse(document.getElementById('@@ID@@').textContent);
const HARTREE2KCAL = @@H2K@@;
const el = (tag, attrs, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === 'class') e.className = v; else if (k === 'text') e.textContent = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v);
  }
  for (const k of kids) if (k !== null && k !== undefined) e.append(k);
  return e;
};
const shortVer = v => !v ? '-' : (/NOT AVAILABLE/.test(v) ? 'not available' : v.split(' ')[0]);
const skipText = r => r.n_skip ? `, ${r.n_skip} skipped` : '';
const badge = s => el('span', {class: 'badge ' + (['PASS', 'FAIL', 'OK', 'CHECK'].includes(s) ? s : 'unk'), text: s || '?'});
const state = {suite: null, run: 0};

function fmtNum(v) {
  if (typeof v !== 'number') return String(v);
  if (Number.isInteger(v)) return String(v);
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-4 || a >= 1e6)) return v.toExponential(4);
  return a >= 100 ? v.toFixed(6) : v.toFixed(6).replace(/0+$/, '').replace(/\.$/, '');
}
function cell(v, prev, key) {
  const td = el('td');
  if (v === null || v === undefined) { td.append(el('span', {class: 'null', text: '-'})); return td; }
  if (typeof v === 'boolean') { td.append(el('span', {class: String(v), text: String(v)})); return td; }
  if (Array.isArray(v)) {
    const flat = v.flat(Infinity);
    const short = JSON.stringify(v.map(x => typeof x === 'number' ? Number(fmtNum(x)) : x));
    if (flat.length <= 8 && short.length <= 60) {          // short lists (indices, a few values) inline
      td.append(el('code', {text: short})); return td;
    }
    const nested = v.some(Array.isArray);
    const d = el('details', {}, el('summary', {text: `${v.length} ${nested ? 'entries' : 'values'}`}),
      el('div', {class: 'body'}, el('pre', {text: JSON.stringify(v)})));
    d.style.border = 'none'; td.append(d); return td;
  }
  if (typeof v === 'number') {
    td.className = 'num'; td.append(fmtNum(v));
    if (typeof prev === 'number') {
      const diff = v - prev;
      let txt, cls;
      if (Math.abs(diff) < 1e-12) { txt = '= previous'; cls = 'same'; }
      else if (/hartree/i.test(key)) { txt = `Δ ${(diff * HARTREE2KCAL).toExponential(2)} kcal/mol`; cls = 'up'; }
      else { txt = `Δ ${diff.toExponential(2)}`; cls = 'up'; }
      td.append(el('span', {class: 'delta ' + cls, text: txt}));
    }
    return td;
  }
  td.append(String(v)); return td;
}

function resultsView(step, prevStep) {
  const box = el('div');
  if (!step.results) {
    box.append(el('p', {class: 'muted', text: step.results_error ? 'No results: ' + step.results_error : 'No results file.'}));
    return box;
  }
  for (const [file, mols] of Object.entries(step.results)) {
    const names = Object.keys(mols || {});
    const keys = [];
    for (const m of names) for (const k of Object.keys(mols[m] || {})) if (!keys.includes(k)) keys.push(k);
    const prev = prevStep && prevStep.results && prevStep.results[file] || {};
    const scalar = keys.filter(k => names.some(m => !Array.isArray(mols[m][k])));
    const arrays = keys.filter(k => !scalar.includes(k));
    box.append(el('h4', {text: `${file}  (${names.length} molecule${names.length === 1 ? '' : 's'})`}));
    // molecules as columns, properties as rows: readable for many keys and few molecules
    const t = el('table');
    const hr = el('tr', {}, el('th', {text: 'property'}));
    names.forEach(m => hr.append(el('th', {text: m})));
    t.append(el('thead', {}, hr));
    const tb = el('tbody');
    for (const k of scalar.concat(arrays)) {
      const tr = el('tr', {}, el('td', {}, el('code', {text: k})));
      names.forEach(m => tr.append(cell(mols[m][k], prev[m] ? prev[m][k] : undefined, k)));
      tb.append(tr);
    }
    t.append(tb);
    box.append(el('div', {class: 'scroll'}, t));
  }
  if (prevStep) box.append(el('p', {class: 'small muted',
    text: 'Small grey/amber lines: change from the previous run of this test type (energies in kcal/mol).'}));
  return box;
}

function settingsView(step) {
  const t = el('table', {class: 'settings'}, el('thead', {}, el('tr', {}, el('th', {text: 'key'}), el('th', {text: 'value'}),
    el('th', {text: 'what it does'}), el('th', {text: 'in this test'}))));
  const tb = el('tbody');
  for (const r of step.settings || []) tb.append(el('tr', {},
    el('td', {}, el('code', {text: r.key})), el('td', {}, el('code', {text: JSON.stringify(r.value)})),
    el('td', {text: r.about || ''}), el('td', {text: r.why || ''})));
  t.append(tb);
  const box = el('div', {}, el('div', {class: 'scroll'}, t));
  if (step.about) box.append(el('details', {}, el('summary', {text: 'YAML header'}),
    el('div', {class: 'body'}, el('pre', {text: step.about}))));
  return box;
}

function testAbout(s) {
  // what a test does: the header comment of its YAML ("PERGAMONN --calc X test: ..."), up to
  // the first line about models, outputs or checks
  const lines = (s.about || '').split('\n');
  const out = [];
  for (const l of lines) {
    const t = l.trim();
    if (!t) { if (out.length) break; continue; }
    if (out.length && /^(Models?|results|JSON|Structures|check_|compare_|print_|Run from|Rules|Note|No reference|With |A larger|What the code|Settings|Paths)/.test(t)) break;
    out.push(out.length ? t : t.replace(/^PERGAMONN --calc \w+ test:\s*/, ''));
  }
  return out.join(' ') || (s.extra || '');
}

function stepView(step, prevStep) {
  const sum = el('summary', {}, badge(step.status), el('b', {text: step.item}),
    el('span', {class: 'muted small', text: [step.seconds !== '' ? step.seconds + ' s' : '', step.extra].filter(Boolean).join(' · ')}));
  const body = el('div', {class: 'body'});
  const tabs = el('div', {class: 'tabs'});
  const pane = el('div');
  const views = [];
  if (step.kind === 'test') {
    views.push(['Results', () => resultsView(step, prevStep)]);
    views.push(['Settings', () => settingsView(step)]);
    if (step.log) views.push(['Run log', () => el('pre', {text: step.log})]);
    if (step.plots && step.plots.length) views.push(['Plots', () => el('div', {class: 'plots'},
      ...step.plots.map(p => el('figure', {}, el('a', {href: p, target: '_blank'}, el('img', {src: p, loading: 'lazy'})),
        el('figcaption', {class: 'small muted', text: p.split('/').pop()}))))]);
    if (step.files && step.files.length) views.push(['Files', () => {
      const t = el('table', {}, el('thead', {}, el('tr', {}, el('th', {text: 'file (in savedir)'}), el('th', {text: 'bytes'}))));
      const tb = el('tbody'); step.files.forEach(f => tb.append(el('tr', {}, el('td', {}, el('code', {text: f.path})), el('td', {class: 'num', text: String(f.bytes)}))));
      t.append(tb); return t; }]);
  }
  if (step.output) views.push(['Runner output', () => el('pre', {text: step.output})]);
  views.forEach(([label, make], i) => {
    const b = el('button', {text: label, onclick: () => { [...tabs.children].forEach(x => x.classList.remove('on'));
      b.classList.add('on'); pane.replaceChildren(make()); }});
    tabs.append(b); if (i === 0) { b.classList.add('on'); pane.append(make()); }
  });
  body.append(tabs, pane);
  return el('details', {open: step.status === 'FAIL' ? '' : null}, sum, body);
}

function runView(key) {
  const suite = DATA.suites[key];
  const run = suite.runs[state.run];
  const prev = suite.runs[state.run + 1];
  const main = document.getElementById('main');
  main.replaceChildren();
  main.append(el('h2', {text: suite.name}));
  if (suite.runs.length > 1) {          // only with --keep > 1; by default one run is kept
    const sel = el('select', {onchange: e => { state.run = +e.target.value; runView(key); }});
    suite.runs.forEach((r, i) => { const o = el('option', {value: String(i), text: `${r.date}  —  ${r.n_pass}/${r.n_steps} passed${skipText(r)}`});
      if (i === state.run) o.selected = true; sel.append(o); });
    main.append(el('div', {class: 'muted small'}, 'Run: ', sel, `  (${suite.runs.length} runs kept)`));
  } else {
    main.append(el('div', {class: 'muted small', text: `Last run: ${run.date}`}));
  }
  const ok = run.n_pass === run.n_steps;
  main.append(el('div', {class: 'cards'},
    el('div', {class: 'card'}, el('div', {class: 'v', text: `${run.n_pass}/${run.n_steps}`}), el('div', {class: 'k', text: (ok ? 'steps passed' : 'steps passed — check the failures') + skipText(run)})),
    el('div', {class: 'card'}, el('div', {class: 'v', text: run.seconds ? `${Math.round(run.seconds)} s` : '-'}), el('div', {class: 'k', text: 'total time'})),
    el('div', {class: 'card'}, el('div', {class: 'v', text: run.date}), el('div', {class: 'k', text: 'date'})),
    el('div', {class: 'card'}, el('div', {class: 'v', text: shortVer(run.environment['torch'])}), el('div', {class: 'k', text: 'torch'}))));
  const env = el('table', {}, el('tbody', {}, ...[['host', run.host], ['test folder', run.suite_dir],
    ...Object.entries(run.environment)].map(([k, v]) => el('tr', {}, el('td', {text: k}), el('td', {}, el('code', {text: v}))))));
  main.append(el('details', {}, el('summary', {text: 'Machine and packages'}), el('div', {class: 'body'}, env)));
  const tests = run.steps.filter(s => s.kind === 'test');
  if (tests.length) {
    main.append(el('h3', {text: 'Test Details'}));
    main.append(el('table', {class: 'details'}, el('thead', {}, el('tr', {}, el('th', {text: 'YAML file'}), el('th', {text: 'test'}))),
      el('tbody', {}, ...tests.map(s => el('tr', {}, el('td', {}, el('code', {text: s.item})),
        el('td', {text: testAbout(s)}))))));
  }
  if (run.docs && run.docs.length) {
    const p = el('p', {class: 'small'}, 'Documentation in the test folder: ');
    run.docs.forEach((d, i) => { if (i) p.append(', ');
      p.append(el('a', {href: d, text: d})); });
    main.append(p);
  }
  if (run.comparison) main.append(...comparisonView(run.comparison));
  if (run.cross_check) main.append(...crossCheckView(run.cross_check));
  if (run.cross_check_opt) main.append(...crossCheckOptView(run.cross_check_opt));
  main.append(el('h3', {text: 'Test Steps'}));
  const prevSteps = {}; if (prev) prev.steps.forEach(s => prevSteps[s.item] = s);
  run.steps.forEach(s => main.append(stepView(s, prevSteps[s.item])));
  if (run.runlog) main.append(el('h3', {text: 'Complete runner log'}),
    el('details', {}, el('summary', {text: 'show'}), el('div', {class: 'body'}, el('pre', {text: run.runlog}))));
}

function crossCheckView(c) {
  const S = c.summary, f = (v, d) => v === null || v === undefined ? '-' : Number(v).toFixed(d);
  const e = (v) => v === null || v === undefined ? '-' : Number(v).toExponential(1);
  const out = [el('h3', {text: 'PergamoNN vs the packages that own the models'}),
    el('p', {class: 'small muted', text: `The same model file and the same coordinates, evaluated by PergamoNN ` +
      `and by the package the model comes from: aimnet2-2025:0 against aimnetcentral's own AIMNet2Calculator, ` +
      `mace-off24 against mace-torch's own MACECalculator. d = E(PergamoNN) - E(reference). ` +
      `OK: |d| <= ${e(S.tol_hartree)} hartree. A package that is not installed is skipped, not failed.`}),
    el('div', {class: 'cards'},
      el('div', {class: 'card'}, el('div', {class: 'v', text: `${S.n_ok}/${S.n_rows}`}), el('div', {class: 'k', text: `molecules that agree (${S.n_groups} group(s))`})),
      el('div', {class: 'card'}, el('div', {class: 'v', text: e(S.max_abs_d_hartree)}), el('div', {class: 'k', text: 'largest |d| (hartree)'})),
      el('div', {class: 'card'}, el('div', {class: 'v', text: e(S.max_abs_d_kcal)}), el('div', {class: 'k', text: 'largest |d| (kcal/mol)'})),
      el('div', {class: 'card'}, el('div', {class: 'v', text: `${S.n_failed_checks}`}), el('div', {class: 'k', text: 'failed checks'})))];
  c.groups.forEach(g => {
    const bad = g.note || g.rows.some(r => !r.ok);
    const sum = el('summary', {}, badge(g.note ? (g.note.startsWith('skipped') ? 'SKIP' : 'CHECK') : (bad ? 'CHECK' : 'OK')),
      el('b', {text: g.test}), el('span', {class: 'muted small', text: g.note ? `  ${g.note}` :
        `  ${g.model} (${g.label}) vs ${g.package}, ${g.rows.length} molecule(s)`}));
    const body = el('div', {class: 'body'});
    if (g.rows.length) {
      const head = el('tr', {}, ...['file', 'molecule', 'E PergamoNN (Ha)', 'E reference (Ha)', 'd (Ha)',
        'd (kcal/mol)', 'aimnet default D3 (Ha)'].map(h => el('th', {text: h})));
      const rows = g.rows.map(r => el('tr', {class: r.ok ? '' : 'rowwarn'},
        el('td', {text: r.file}), el('td', {class: 'num', text: String(r.molecule)}),
        el('td', {class: 'num', text: f(r.E_pergamonn_hartree, 10)}),
        el('td', {class: 'num', text: f(r.E_reference_hartree, 10)}),
        el('td', {class: 'num', text: e(r.d_hartree)}),
        el('td', {class: 'num', text: e(r.d_kcal)}),
        el('td', {class: 'num', text: r.d_aimnet_default_hartree === undefined ? '-' : e(r.d_aimnet_default_hartree)})));
      body.append(el('table', {}, el('thead', {}, head), el('tbody', {}, ...rows)));
    }
    out.push(el('details', {open: bad ? '' : null}, sum, body));
  });
  return out;
}

function crossCheckOptView(c) {
  const S = c.summary, f = (v, d) => v === null || v === undefined ? '-' : Number(v).toFixed(d);
  const e = (v) => v === null || v === undefined ? '-' : Number(v).toExponential(1);
  const out = [el('h3', {text: 'Local optimization vs the packages that own the models'}),
    el('p', {class: 'small muted', text: `Two checks per molecule. energy: the package's energy of the ` +
      `structure PergamoNN converged to, against the energy PergamoNN reports for it (a single point on a ` +
      `fixed geometry, so it must agree to ${e(S.tol_hartree)} hartree). minimum: an independent ` +
      `optimization with the package's own calculator and ASE LBFGS from the same input geometry to the same ` +
      `fmax, which has to reach the same minimum (|dE| <= ${S.tol_kcal} kcal/mol and heavy-atom RMSD <= ` +
      `${S.tol_rmsd} A). A package that is not installed is skipped, not failed.`}),
    el('div', {class: 'cards'},
      el('div', {class: 'card'}, el('div', {class: 'v', text: `${S.n_ok_energy}/${S.n_rows}`}), el('div', {class: 'k', text: `energies that agree (${S.n_groups} group(s))`})),
      el('div', {class: 'card'}, el('div', {class: 'v', text: `${S.n_ok_minimum}/${S.n_minimum_checked}`}), el('div', {class: 'k', text: 'same minimum as an independent run'})),
      el('div', {class: 'card'}, el('div', {class: 'v', text: e(S.max_abs_d_hartree)}), el('div', {class: 'k', text: 'largest |d| of the energy check (Ha)'})),
      el('div', {class: 'card'}, el('div', {class: 'v', text: f(S.max_abs_dE_min_kcal, 4)}), el('div', {class: 'k', text: 'largest |dE| vs the independent minimum (kcal/mol)'})),
      el('div', {class: 'card'}, el('div', {class: 'v', text: f(S.max_rmsd_A, 4)}), el('div', {class: 'k', text: 'largest heavy-atom RMSD (A)'})))];
  c.groups.forEach(g => {
    const bad = g.note || g.rows.some(r => !r.ok_energy || r.ok_minimum === false);
    const sum = el('summary', {}, badge(g.note ? (g.note.startsWith('skipped') ? 'SKIP' : 'CHECK') : (bad ? 'CHECK' : 'OK')),
      el('b', {text: g.test}), el('span', {class: 'muted small', text: g.note ? `  ${g.note}` :
        `  ${g.model} (${g.label}) vs ${g.package}, ${g.rows.length} molecule(s)`}));
    const body = el('div', {class: 'body'});
    if (g.rows.length) {
      const head = el('tr', {}, ...['file', 'molecule', 'E PergamoNN (Ha)', 'E reference (Ha)', 'd (Ha)',
        'd (kcal/mol)', 'dE vs independent min (kcal/mol)', 'heavy-atom RMSD (A)'].map(h => el('th', {text: h})));
      const rows = g.rows.map(r => el('tr', {class: (r.ok_energy && r.ok_minimum !== false) ? '' : 'rowwarn'},
        el('td', {text: r.file}), el('td', {}, el('code', {text: r.molecule})),
        el('td', {class: 'num', text: f(r.E_pergamonn_hartree, 10)}),
        el('td', {class: 'num', text: f(r.E_reference_hartree, 10)}),
        el('td', {class: 'num', text: e(r.d_hartree)}),
        el('td', {class: 'num', text: e(r.d_kcal)}),
        el('td', {class: 'num', text: r.dE_min_kcal === null ? '-' : f(r.dE_min_kcal, 4)}),
        el('td', {class: 'num', text: r.rmsd_A === null ? '-' : f(r.rmsd_A, 4)})));
      body.append(el('table', {}, el('thead', {}, head), el('tbody', {}, ...rows)));
    }
    out.push(el('details', {open: bad ? '' : null}, sum, body));
  });
  return out;
}

function comparisonView(c) {
  const S = c.summary, f = (v, d) => v === null || v === undefined ? '-' : Number(v).toFixed(d);
  const e = (v) => v === null || v === undefined ? '-' : Number(v).toExponential(1);
  const out = [el('h3', {text: 'Batched restrained optimizer vs ASE'}),
    el('p', {class: 'small muted', text: `Same molecules, models and restraints, run with engine: batched and ` +
      `engine: ase. dE = E(batched) - E(ASE) at the two restrained minima (negative: batched ended lower). ` +
      `RMSD between the two final structures (heavy atoms; all-atom also shown). dev = largest deviation of the restrained coordinates from their ` +
      `targets (ASE holds them exactly). OK: both converged, |dE| <= ${S.tol_kcal} kcal/mol and RMSD <= ${S.tol_rmsd} A. ` +
      `INFO: the molecule the original ASE run failed on, shown but not counted.`}),
    el('div', {class: 'cards'},
      el('div', {class: 'card'}, el('div', {class: 'v', text: `${S.n_ok}/${S.n_rows}`}), el('div', {class: 'k', text: `molecule/model pairs OK (${S.n_compared}/${S.n_tests} tests compared)`})),
      el('div', {class: 'card'}, el('div', {class: 'v', text: `${f(S.max_abs_dE_kcal, 4)}`}), el('div', {class: 'k', text: `max |dE| kcal/mol (mean ${f(S.mean_abs_dE_kcal, 4)})`})),
      el('div', {class: 'card'}, el('div', {class: 'v', text: `${f(S.max_rmsd_A, 4)}`}), el('div', {class: 'k', text: `max heavy-atom RMSD A (mean ${f(S.mean_rmsd_A, 4)})`})),
      el('div', {class: 'card'}, el('div', {class: 'v', text: `${S.batched_lower}/${S.n_rows}`}), el('div', {class: 'k', text: 'batched ended lower in energy'})),
      el('div', {class: 'card'}, el('div', {class: 'v', text: `${S.seconds_batched} s / ${S.seconds_ase} s`}), el('div', {class: 'k', text: 'time batched / ASE (compared tests)'})))];
  c.tests.forEach(t => {
    const bad = t.note || t.rows.some(r => !r.ok);
    const worst = t.rows.reduce((m, r) => Math.max(m, Math.abs(r.dE_kcal || 0)), 0);
    const sum = el('summary', {}, badge(t.info ? 'INFO' : (bad ? 'CHECK' : 'OK')), el('b', {text: t.test}),
      el('span', {class: 'muted small', text: t.note ? `  ${t.note}` :
        `  ${t.rows.length} pair(s), max |dE| ${worst.toFixed(4)} kcal/mol · time batched ${t.seconds_batched ?? '-'} s, ASE ${t.seconds_ase ?? '-'} s`}));
    const body = el('div', {class: 'body'});
    if (t.rows.length) {
      const head = el('tr', {}, ...['molecule', 'model', 'E batched (Ha)', 'E ASE (Ha)', 'dE kcal/mol', 'RMSD A (heavy)', 'RMSD A (all)',
        'dev batched', 'dev ASE', 'converged b / ASE', 'note'].map(h => el('th', {text: h})));
      const rows = t.rows.map(r => {
        const flag = (cond) => cond ? 'warn' : '';
        return el('tr', {class: r.ok ? '' : 'rowwarn'},
          el('td', {text: `${r.file}/${r.molecule}`}), el('td', {}, el('code', {text: r.model})),
          el('td', {class: 'num', text: f(r.E_batched_hartree, 6)}), el('td', {class: 'num', text: f(r.E_ase_hartree, 6)}),
          el('td', {class: 'num ' + flag(r.dE_kcal === null || Math.abs(r.dE_kcal) > S.tol_kcal), text: f(r.dE_kcal, 4)}),
          el('td', {class: 'num ' + flag(r.rmsd_A === null || r.rmsd_A > S.tol_rmsd), text: f(r.rmsd_A, 4)}),
          el('td', {class: 'num', text: f(r.rmsd_all_A, 4)}),
          el('td', {class: 'num', text: `${e(r.dev_batched)} ${r.dev_unit}`}), el('td', {class: 'num', text: `${e(r.dev_ase)} ${r.dev_unit}`}),
          el('td', {text: `${r.converged_batched} / ${r.converged_ase}`}),
          el('td', {class: 'small', text: [r.why, r.error_batched && `batched: ${r.error_batched}`, r.error_ase && `ASE: ${r.error_ase}`].filter(Boolean).join('; ')}));
      });
      body.append(el('table', {}, el('thead', {}, head), el('tbody', {}, ...rows)));
    }
    out.push(el('details', {open: bad && !t.info ? '' : null}, sum, body));
  });
  return out;
}

function nav() {
  const box = document.getElementById('suites');
  box.replaceChildren();
  const keys = Object.keys(DATA.suites);
  keys.forEach(k => {
    const s = DATA.suites[k], r = s.runs[0];
    const status = r.n_pass === r.n_steps ? 'PASS' : 'FAIL';
    const b = el('button', {class: 'suite' + (k === state.suite ? ' sel' : ''),
      onclick: () => { state.suite = k; state.run = 0; nav(); runView(k); }},
      el('b', {}, s.name, ' ', badge(status)), el('span', {text: `${r.date} · ${r.n_pass}/${r.n_steps}`}));
    box.append(b);
  });
  document.getElementById('updated').textContent = DATA.updated ? 'updated ' + DATA.updated.replace('T', ' ') : '';
}
const keys = Object.keys(DATA.suites || {});
if (keys.length) {
  // open the most recently updated test type
  state.suite = keys.reduce((a, b) => (DATA.suites[b].runs[0].added > DATA.suites[a].runs[0].added ? b : a));
  nav(); runView(state.suite);
}
})();
</script>
</body>
</html>
"""

if __name__ == '__main__':
    sys.exit(main())

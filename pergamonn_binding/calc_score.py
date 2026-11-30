"""Single-point binding score for an explicitly prepared nonperiodic pocket."""
import json
import tempfile
from pathlib import Path

import torch
import yaml

from pergamonn_binding.prepared_input import read_case
from pergamonn_binding.prepared_energy import evaluate, make_gas
from pergamonn_mlip.engrad import load_engrad_fn
from pergamonn_mlip import registry
from pergamonn_opt_tools.batched_instantaneous import DEFAULT_GPU_BATCHSIZE_ATOMS, resolve_device


def run_score(config, logfile=None):
    path = Path(config).resolve()
    try:
        cfg = yaml.safe_load(path.read_text())
    except yaml.YAMLError as err:
        raise ValueError(f'invalid score YAML: {err}') from err
    if not isinstance(cfg, dict):
        raise ValueError('score settings must be a YAML mapping')
    keys = {'cases', 'device', 'model_name', 'ensemble', 'model_no', 'gas_d3_range',
            'batchsize_atoms', 'only_inter', 'savedir', 'logfile'}
    if extra := cfg.keys() - keys:
        raise ValueError(f'unknown score settings: {extra}')
    for key in ('only_inter', 'ensemble'):
        if not isinstance(cfg.get(key, False), bool):
            raise ValueError(f'{key} must be a YAML boolean')
    only_inter = cfg.get('only_inter', False)
    ensemble = cfg.get('ensemble', False)
    model = cfg.get('model_name', 'aimnet2-2025')
    if model != 'aimnet2-2025':
        raise ValueError('score expects model_name: aimnet2-2025')
    member = cfg.get('model_no', 0)
    if type(member) is not int or not 0 <= member < registry.n_members(model, 'gas'):
        raise ValueError('model_no must identify a registered AIMNet2-2025 member')
    if ensemble and 'model_no' in cfg:
        raise ValueError('model_no selects a single member; omit it when ensemble is true')
    gas_key = model if ensemble else f'{model}:{member}'
    d3 = cfg.get('gas_d3_range', 'full')
    if d3 not in ('default', 'full') or (d3 == 'full' and ensemble):
        raise ValueError('gas_d3_range must be default or full; full requires a single gas member')
    batch = cfg.get('batchsize_atoms', DEFAULT_GPU_BATCHSIZE_ATOMS)
    if type(batch) is not int or batch < 1:
        raise ValueError('batchsize_atoms must be a positive integer')
    device = resolve_device(cfg.get('device', 'cpu'))
    if device.type not in {'cpu', 'cuda'} or (device.type == 'cuda' and not torch.cuda.is_available()):
        raise ValueError(f'CPU or an available CUDA device is required, got {device}')

    cases = cfg.get('cases')
    if not isinstance(cases, list) or not cases:
        raise ValueError('score requires a nonempty list of cases')
    systems = {}
    for case in cases:
        name = case.get('id') if isinstance(case, dict) else None
        if not isinstance(name, str) or not name.strip() or name in systems:
            raise ValueError('each case needs a unique, nonempty string id')
        try:
            systems[name] = read_case(case, path.parent, only_inter)
        except (ValueError, OSError) as err:
            raise ValueError(f'{name}: {err}') from err

    savedir = cfg.get('savedir', 'score_output')
    if not isinstance(savedir, str) or not savedir.strip():
        raise ValueError('savedir must be a directory name')
    outdir = (path.parent / savedir).resolve()
    output = outdir / 'score.json'
    protected = {path} | {(path.parent / case[key]).resolve() for case in cases
                          for key in ('pocket', 'bound_ligand', 'local_ligand')
                          if isinstance(case.get(key), str)}
    if output.resolve() in protected:
        raise ValueError('score.json would overwrite an input')
    log = logfile or cfg.get('logfile')
    if log:
        if not isinstance(log, str):
            raise ValueError('logfile must be a filename')
        log = (outdir / log).resolve()
        if log in protected or log == output.resolve() or log.parent != outdir:
            raise ValueError('logfile must be a separate output file inside savedir')
    gas = make_gas(gas_key, device, d3)
    cpcm = None if only_inter else load_engrad_fn('b973c_cpcm', device)
    results = {}
    for name, (pocket, bound, local) in systems.items():
        results[name] = {
            'pocket_charge': pocket[2], 'ligand_charge': bound[2],
            **evaluate(pocket, bound, local, gas, cpcm, batch),
        }
    report = {'gas_model': gas_key, 'gas_d3_range': d3,
              'cpcm_model': None if only_inter else 'b973c_cpcm',
              'device': str(device), 'only_inter': only_inter, 'cases': results}
    payload = json.dumps(report, indent=2, allow_nan=False) + '\n'
    outdir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=outdir, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(payload)
            tmp.close()
            tmp_path.replace(output)
        finally:
            tmp_path.unlink(missing_ok=True)
    summary = f'Scored {len(results)} prepared case(s) at fixed coordinates: {output}'
    if log:
        log.write_text(summary + '\n')
    print(summary)
    return report

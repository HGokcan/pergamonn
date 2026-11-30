"""Where a calculation reads its input from and where it writes its output.

Every calculation type uses the same four YAML keys, and nothing else decides a path:

    inp_path    base folder of the inputs.  default: the folder of the config YAML
    inp_dir     input folder inside inp_path.             default: input_files
    out_path    base folder of the outputs. default: the folder of the config YAML
    out_dir     output folder inside out_path.            default: the stem of the config YAML

so with the config file ``/xxx/yyy/zzz/my_calc.yaml``:

    (nothing given)                     -> inputs  /xxx/yyy/zzz/input_files/
                                           outputs /xxx/yyy/zzz/my_calc/
    inp_dir: my_inputs                  -> inputs  /xxx/yyy/zzz/my_inputs/
    inp_path: /aaa/bbb/ccc              -> inputs  /aaa/bbb/ccc/input_files/
    inp_path: /aaa/bbb/ccc              -> inputs  /aaa/bbb/ccc/my_inputs/
    inp_dir: my_inputs
    out_dir: my_outputs                 -> outputs /xxx/yyy/zzz/my_outputs/
    out_path: /aaa/bbb/ccc              -> outputs /aaa/bbb/ccc/my_calc/
    out_path: /aaa/bbb/ccc              -> outputs /aaa/bbb/ccc/my_outputs/
    out_dir: my_outputs

A relative inp_path / out_path is taken from the folder of the config YAML; an absolute one is
used as it is, and so is an absolute inp_dir / out_dir. Without a config file (the settings are
handed over as a dict, as the self-tests do) the current directory stands in for its folder and
the calculation type for its stem.

**Every output goes straight into the output folder**: the log, the results pickle, the
structures and the plots. There is no folder inside it, and no key to make one.
"""
import os
from pathlib import Path

INPUT_DIR_DEFAULT = 'input_files'          # inp_dir when the YAML does not give one
# the keys of the old scheme, and what they are read as now
OLD_PATH_KEYS = {'parentdir': ('inp_path', 'out_path'), 'inpdir': ('inp_dir',),
                 'savedir': ('out_dir',), 'min_dir': (), 'structures_dir': ()}


def config_base(config_file=None, calc=None):
    """(folder, stem) the defaults come from: those of the config YAML, else the current
    directory and the calculation type."""
    if config_file:
        p = Path(os.path.abspath(config_file))
        return str(p.parent), p.stem
    return os.getcwd(), (calc or 'pergamonn')


def _under(base, path, name):
    """base / path / name, where path and name may be absolute (then they win) or empty."""
    root = base if not path else (path if os.path.isabs(str(path))
                                  else os.path.join(base, str(path)))
    if not name:
        return os.path.abspath(root)
    return os.path.abspath(str(name) if os.path.isabs(str(name))
                           else os.path.join(root, str(name)))


def resolve_io(inp_path=None, inp_dir=None, out_path=None, out_dir=None,
               config_file=None, calc=None):
    """(input folder, output folder) from the four keys, as the module docstring describes."""
    base, stem = config_base(config_file, calc)
    return (_under(base, inp_path, inp_dir or INPUT_DIR_DEFAULT),
            _under(base, out_path, out_dir or stem))


def migrate_old_keys(config):
    """A copy of the YAML dict with the keys of the old path scheme read as the new ones.

    parentdir was the base of both the inputs and the outputs, so it is read as inp_path and
    out_path; inpdir is inp_dir and savedir is out_dir. min_dir and structures_dir named a
    folder inside the output folder, which does not exist any more: they are dropped. Returns
    (new dict, warnings)."""
    cfg, warn = dict(config or {}), []
    for old, new in OLD_PATH_KEYS.items():
        if old not in cfg:
            continue
        value = cfg.pop(old)
        if not new:
            warn.append(f'{old!r} is not used any more: every output (structures included) is '
                        f'written straight into the output folder; ignored')
            continue
        taken = [k for k in new if k not in cfg]
        for k in taken:
            cfg[k] = value
        warn.append(f'{old!r} is the old name of {" and ".join(repr(k) for k in new)}'
                    + (f'; read as {" and ".join(repr(k) for k in taken)}' if taken else
                       '; ignored, the new key is given too'))
    return cfg, warn


def input_file(input_path, name):
    """An input file named in the YAML: taken from the input folder unless it is absolute."""
    return os.path.abspath(str(name) if os.path.isabs(str(name))
                           else os.path.join(input_path, str(name)))


__all__ = ['INPUT_DIR_DEFAULT', 'OLD_PATH_KEYS', 'config_base', 'resolve_io', 'migrate_old_keys',
           'input_file']

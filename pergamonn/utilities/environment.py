"""The machine and the package versions of a run, printed in every log.

The section is printed right after the settings, in the same ``key : value`` layout, and is
the same information the test dashboard collects for a test run (test/lib_tests.sh), so a log
alone says where and with what the numbers were produced.

    from pergamonn.utilities.environment import print_environment
    print_environment()                 # the section
    info = environment_info()           # the same content as a dict (kept in the results)
"""
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime

from pergamonn.utilities.printing import SEPARATOR

# ---------------------------------------------------------------------------
# the MM / MD packages: --calc binding needs all of them, nothing else needs any
# ---------------------------------------------------------------------------
# bash install.sh --basic leaves this whole group out (the MM / MD block of
# environment.yml), so an installation either has all of it or none of it. Nothing records
# which install was used: whether --calc binding can run is decided by what is importable,
# so adding the packages later is the whole upgrade, with no reinstall and no flag to set.
#
# conda package -> how it is found. The five modules are located with find_spec, which does
# not execute them: importing openmm alone costs seconds and scans the GPU platforms.
# AmberTools has no module that matters here -- pergamonn.mm.charges reaches it through
# OpenFF's AmberToolsToolkitWrapper, which runs antechamber and sqm -- so it is the binaries
# that are looked for.
MM_PACKAGES = (
    ('openmm', 'openmm'),
    ('openmmforcefields', 'openmmforcefields'),
    ('openff-toolkit', 'openff.toolkit'),
    ('openff-nagl', 'openff.nagl'),
    ('openff-nagl-models', 'openff.nagl_models'),
)
MM_EXECUTABLES = (('ambertools', ('antechamber', 'sqm')),)


def missing_mm():
    """The conda names of the MM / MD packages this installation lacks, () if it has them all.

    Cheap enough to call before every --calc binding run: five find_spec lookups and two
    PATH searches, no imports.
    """
    import importlib.util
    out = []
    for name, module in MM_PACKAGES:
        try:
            found = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):      # a parent package that is itself missing
            found = False
        if not found:
            out.append(name)
    for name, exes in MM_EXECUTABLES:
        if not all(shutil.which(e) for e in exes):
            out.append(name)
    return tuple(out)


def mm_missing_text(missing, what='--calc binding', env=None):
    """The @ ERROR text for a run that needs the MM / MD packages and does not have them.

    what: what was asked for, named in the first line ('--calc binding', "the test suite
    'binding'"), so the same wording serves the command line and the test harness.
    """
    env = env or os.environ.get('CONDA_DEFAULT_ENV') or 'pergamonn'
    every = ' '.join(n for n, _ in MM_PACKAGES) + ' ambertools'
    return (f"{what} needs the MM / MD packages, and this installation does not have "
            f"them.\n"
            f"         missing: {', '.join(missing)}\n"
            f"         This is the group that bash install.sh --basic leaves out. Add it with\n"
            f"           bash install.sh                    (the full environment, in the "
            f"PERGAMONN folder)\n"
            f"         or, into this environment as it is,\n"
            f"           conda install -n {env} -c conda-forge {every}\n"
            f"         Nothing else has to change: --calc binding and its test suites work "
            f"again as soon as the packages are there.\n"
            f"         Every other calculation type (instant, opt, pes, lcse) runs without "
            f"them.")


# shown in this order; name in the log -> module to import
PACKAGES = (
    ('torch', 'torch'),
    ('aimnet', 'aimnet'),
    ('mace-torch', 'mace'),
    ('torchani', 'torchani'),
    ('numpy', 'numpy'),
    ('scipy', 'scipy'),
    ('rdkit', 'rdkit'),
    ('ase', 'ase'),
    ('openmm', 'openmm'),
    ('openff-toolkit', 'openff.toolkit'),
    ('openmmforcefields', 'openmmforcefields'),
    ('pyyaml', 'yaml'),
)


def _version(module):
    """Version of an importable module, 'installed' if it has none, None if it is missing."""
    try:
        m = __import__(module, fromlist=['__version__'] if '.' in module else [])
    except Exception:                      # not installed, or broken install
        return None
    return str(getattr(m, '__version__', 'installed'))


def _cpu_name():
    """CPU model, as the operating system reports it ('' when it will not say)."""
    try:
        if sys.platform == 'darwin' and shutil.which('sysctl'):
            out = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'],
                                 capture_output=True, text=True, timeout=5)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        if sys.platform.startswith('linux') and os.path.isfile('/proc/cpuinfo'):
            with open('/proc/cpuinfo') as fh:
                for line in fh:
                    if line.split(':')[0].strip() in ('model name', 'Model'):
                        return line.split(':', 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or ''


def _cores():
    """'<physical> cores, <logical> threads', as far as the machine tells us."""
    try:
        import psutil
        phys, log = psutil.cpu_count(logical=False), psutil.cpu_count(logical=True)
    except Exception:
        phys, log = None, os.cpu_count()
    if phys and log and phys != log:
        return f'{phys} cores, {log} threads'
    return f'{phys or log or "?"} cores'


def _memory():
    try:
        import psutil
        return f'{psutil.virtual_memory().total / 1024 ** 3:.1f} GB'
    except Exception:
        return 'unknown'


def _torch_devices():
    """What torch can compute on, in one line."""
    try:
        import torch
    except Exception:
        return 'torch not available'
    parts = [f'threads {torch.get_num_threads()}']
    if torch.cuda.is_available():
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        parts.append(f'cuda {torch.version.cuda}: ' + ', '.join(f'{i}: {n}' for i, n in enumerate(names)))
    else:
        parts.append('cuda not available')
    if getattr(getattr(torch.backends, 'mps', None), 'is_available', lambda: False)():
        parts.append('mps available')
    return '; '.join(parts)


def _pergamonn_version():
    try:
        from importlib.metadata import PackageNotFoundError, version
        try:
            return version('pergamonn')
        except PackageNotFoundError:
            return 'not installed (run from the source folder)'
    except Exception:
        return 'unknown'


def environment_info():
    """Machine, python and package versions of this run, as an ordered dict."""
    now = datetime.now().astimezone()
    info = {
        'date': now.strftime('%Y-%m-%d %H:%M:%S %Z'),
        'host': platform.node(),
        'system': f'{platform.system()} {platform.release()} ({platform.machine()})',
        'cpu': _cpu_name(),
        'cpu count': _cores(),
        'memory': _memory(),
        'python': f'{platform.python_version()} ({sys.executable})',
        'torch devices': _torch_devices(),
        'pergamonn': _pergamonn_version(),
        'working directory': os.getcwd(),
    }
    for name, module in PACKAGES:
        v = _version(module)
        info[name] = v if v is not None else 'not installed'
    return info


def print_environment(info=None):
    """Print the ENVIRONMENT section (right after the settings of a calculation)."""
    info = environment_info() if info is None else info
    print('ENVIRONMENT', flush=True)
    print(SEPARATOR, flush=True)
    print('', flush=True)
    for key, val in info.items():
        print('%-30s : %-50s' % (key, val), flush=True)
    print('', flush=True)
    print(SEPARATOR, flush=True)
    print('\n', flush=True)
    return info

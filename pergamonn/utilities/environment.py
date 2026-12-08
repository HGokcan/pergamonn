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

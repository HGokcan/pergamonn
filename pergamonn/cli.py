import os
import re
import sys
import textwrap
import argparse

import warnings
warnings.filterwarnings("ignore")



TEST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test')

# The suites, read from the runner that actually runs them, so the two cannot drift apart. The
# fallback is only for an installation whose test/ folder is missing: the error then names the
# script rather than a short list that looks authoritative.
TEST_SUITES_FALLBACK = ['units', 'batching', 'charge_mult', 'xyz_input', 'smiles_input',
                        'open_shell', 'mlip_models', 'qbc', 'instantaneous_props', 'solvation',
                        'local_optimization', 'restrained_optimization', 'pes_scan_1d',
                        'pes_scan_2d', 'lcse', 'mm_pocket', 'binding', 'score']


def test_suites():
    """The suite names of test/run_all_tests.sh (its ALL_SUITES line), else the fallback."""
    script = os.path.join(TEST_DIR, 'run_all_tests.sh')
    try:
        with open(script) as fh:
            for line in fh:
                if line.startswith('ALL_SUITES='):
                    names = line.split('=', 1)[1].strip().strip('"\'').split()
                    if names:
                        return names
    except OSError:
        pass
    return list(TEST_SUITES_FALLBACK)


TEST_SUITES = test_suites()


def mm_suites():
    """The test suites that need the MM / MD packages: those whose runner sets CALC=binding."""
    import glob
    import re
    out = []
    for script in sorted(glob.glob(os.path.join(TEST_DIR, '*', 'test_*.sh'))):
        try:
            with open(script) as fh:
                if re.search(r'(?m)^CALC=binding\b', fh.read()):
                    out.append(os.path.basename(os.path.dirname(script)))
        except OSError:
            pass
    return out


# --- the device of the test YAMLs -----------------------------------------------------------
# --gpu / --cpu rewrite the device of every test YAML in place, because a test's outputs go
# beside its config file: a modified copy somewhere else would move every output with it.
# Only the value is replaced, so each line keeps its own comment, and a marker records what
# was there before, so --cpu restores exactly that and removes what --gpu added.
MARK = 'set by pergamonn --test'
MARK_ADDED = 'added by pergamonn --test'
_VALUE = re.compile(r'^(?P<pre>\s*(?P<key>device|gpuid):\s*)(?P<val>\'[^\']*\'|"[^"]*"|\S+)'
                    r'(?P<rest>.*)$')
_WAS = re.compile(r'\s*\[' + MARK + r', was (?P<was>\'[^\']*\'|"[^"]*"|\S+)\]')


def _rewrite_value(line, value):
    """line with its value replaced by value, its comment kept, and the old value recorded."""
    m = _VALUE.match(line)
    if not m:
        return line
    if MARK_ADDED in line:                   # a line --gpu added: no value to remember
        return f'{m.group("pre")}{value}{m.group("rest")}'
    rest, was = m.group('rest'), m.group('val')
    old = _WAS.search(rest)
    if old:                                  # already ours: keep the first recorded value
        was = old.group('was')
        rest = re.sub(r'\s*#\s*$', '', _WAS.sub('', rest))
    quoted = was.startswith(("'", '"'))
    new = f"'{value}'" if quoted and not str(value).lstrip('-').isdigit() else str(value)
    # the marker is a comment: a line without one needs its own '#', or the brackets would be
    # read as a YAML flow sequence in the value
    note = f'   [{MARK}, was {was}]' if '#' in rest else f'   # [{MARK}, was {was}]'
    return f'{m.group("pre")}{new}{rest}{note}'


def _restore_value(line):
    """line with the recorded value put back and the marker removed; None to delete the line."""
    if MARK_ADDED in line:
        return None
    m = _WAS.search(line)
    if not m:
        return line
    v = _VALUE.match(line)
    if not v:
        return line
    rest = _WAS.sub('', v.group('rest'))
    rest = re.sub(r'\s*#\s*$', '', rest)     # the '#' the marker needed, when there was none
    return f'{v.group("pre")}{m.group("was")}{rest}'


def set_test_device(device, gpuid=None, folder=None):
    """Set device (and gpuid) in every test YAML; returns (files changed, files seen, folder).

    device 'gpu' also writes gpuid (0 when none is given); device 'cpu' puts back what was
    there before --gpu and drops the lines --gpu added. Both are idempotent.
    """
    import glob
    folder = folder or TEST_DIR
    files = sorted(glob.glob(os.path.join(folder, '*', '*.yaml')))
    changed = 0
    for path in files:
        with open(path) as fh:
            lines = fh.read().split('\n')
        has = {m.group('key') for m in (_VALUE.match(ln) for ln in lines) if m}
        out, seen = [], set()
        for line in lines:
            m = _VALUE.match(line)
            key = m.group('key') if m else None
            if key in ('device', 'gpuid'):
                seen.add(key)
                if device == 'cpu':
                    kept = _restore_value(line)
                    if kept is None:
                        continue
                    line = kept
                elif key == 'device':
                    line = _rewrite_value(line, device)
                else:
                    line = _rewrite_value(line, 0 if gpuid is None else int(gpuid))
            out.append(line)
            if key == 'device' and device == 'gpu' and 'gpuid' not in has:
                out.append(f'gpuid: {0 if gpuid is None else int(gpuid)}'
                           f'                  # {MARK_ADDED} --gpu')
                seen.add('gpuid')
        if device == 'gpu' and 'device' not in has:         # a YAML that took the default
            while out and not out[-1].strip():
                out.pop()
            out += [f'device: gpu                  # {MARK_ADDED} --gpu',
                    f'gpuid: {0 if gpuid is None else int(gpuid)}'
                    f'                  # {MARK_ADDED} --gpu', '']
        new = '\n'.join(out)
        with open(path) as fh:
            if fh.read() != new:
                with open(path, 'w') as wh:
                    wh.write(new)
                changed += 1
    return changed, len(files), folder

TEST_HELP = """\
usage: pergamonn --test [SUITE ...] [--gpu [--gpuid N] | --cpu] [--quick] [--clean] [--no-ase]

Run the PERGAMONN test suites (test/run_all_tests.sh of this package) instead of a
calculation. Without SUITE every suite runs, in this order:

  units                    the conversion factors of pergamonn/utilities/units.py: inverses and
                           derived factors, the values against ase.units / scipy.constants, no
                           hard-coded number anywhere else, the bohr / hartree model wrapper
  batching                 the padded batches: the sort by size, the batch boundaries and the
                           charges that travel with them, against a one-molecule reference
  charge_mult              every way an SDF or an XYZ can state a charge or a multiplicity,
                           which source each molecule's values came from, and the
                           electron-parity check
  xyz_input                XYZ input: one molecule per file, in_charges / comment line /
                           config / defaults, the bonds perceived from the coordinates, and
                           lcse and binding refusing XYZ
  smiles_input             SMILES input (--calc opt only): the four row shapes, the charge
                           read off the SMILES, the generated geometry, broken rows
  open_shell               radicals and triplets end to end, and a closed-shell model
                           refusing them while computing the rest
  mlip_models              model registry, downloads and checksums, element / charge /
                           multiplicity checks, every model (padding, ensemble = mean,
                           forces = -dE/dx, ASE calculator, timing); water single point
                           with aimnet2-2025:0, aimnet2-nse, mace-off24, mace-omol-0
                           (energy table in the log); downloads the model files on first use
  qbc                      --calc instant: QBC with the 4 members of aimnet2-2025 (ethanol)
  instantaneous_props      --calc instant: wb97m ensemble and member 0, one SDF file and a folder
  solvation                --calc instant: E(CPCM) - E(gas), b973c + b973c_cpcm (water, ethanol)
  local_optimization       --calc opt: local optimization, aimnet2-2025:0, mace-off24, mace-omol-0
  restrained_optimization  --calc opt: bond, angle, dihedral and all-torsion restraints on
                           ethanol, batched and ASE engines, batched vs ASE comparison
  pes_scan_1d              --calc pes: hexafluoroacetone dihedral scans (every pes_start,
                           pes_preopt, pes_constraint, pes_jitter option), angle scan, MACE
                           bond scans, two inputs that must stop with @ ERROR
  pes_scan_2d              --calc pes: both CF3 rotors (144 points), aimnet2-2025:0 and ANI-2x
  lcse                     --calc lcse: local and global LCSE of the test ligands, bad inputs
  mm_pocket                the MM minimization (OpenMM) and pocket steps of --calc binding on
                           their own: protonation states, caps, cofactors, bad inputs, the
                           pocket charge and geometry, CPU against GPU
  binding                  --calc binding: the binding energy proxy of the tyk2 ligands (MM
                           minimization, pocket, bound ligand, the three energy terms); the ASE
                           and opt_in_pocket YAMLs are skipped (run them by hand)
  score                    --calc binding with extract_pocket: False, the prepared-pocket
                           route: a pose scored without redoing the MM steps

options:
  SUITE ...   run only these suites, anywhere after --test, with or without "--":
              pergamonn --test qbc lcse,  pergamonn --test --clean --lcse
  --gpu       run on a GPU: device: gpu is written into every test YAML, with
              gpuid: N (--gpuid N, default 0). The YAMLs all say cpu, so that they
              run anywhere; this rewrites them in place, because a test writes its
              outputs beside its own config file. The change lasts until --cpu
  --gpuid N   with --gpu: which GPU (default 0)
  --cpu       put the YAMLs back: the device each one had before --gpu, and the
              gpuid lines --gpu added are removed
  --quick     skip the slow tests: the MACE runs and the whole 2D PES suite (QUICK=1)
  --clean     delete the output folder of every test before running it    (CLEAN=1)
  --no-ase    restrained_optimization: skip the ASE twins and the batched vs ASE
              comparison                                                    (ASE=0)
  -h, --help  this help (pergamonn --test --help)

Outputs: test/run_all_tests.log (environment, every suite's summary), one log per suite
(test/<suite>/test_*.log) and test/tests_dashboard.html (all runs, settings, results, logs).
Exit code 0 only if every suite passed. A single suite can also be run with
bash test/<suite>/test_*.sh (variables CLEAN, ONLY=pattern, QUICK, PYTHON, DASHBOARD).
"""


def run_tests(suites, quick=False, clean=False, ase=True):
    """Run test/run_all_tests.sh of this package (all suites, or the ones named); returns its
    exit code. The test folder is next to cli.py (editable install: the package folder)."""
    import shutil
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(here, 'test', 'run_all_tests.sh')
    if not os.path.isfile(script):
        print(f'@ ERROR: test suites not found: {script} (install PERGAMONN with pip install -e .)')
        return 1
    if shutil.which('bash') is None:
        print('@ ERROR: the test suites need bash')
        return 1
    env = dict(os.environ, PYTHON=sys.executable)
    if suites:
        env['SUITES'] = ' '.join(suites)
    if quick:
        env['QUICK'] = '1'
    if clean:
        env['CLEAN'] = '1'
    if not ase:
        env['ASE'] = '0'
    return subprocess.call(['bash', script], env=env)


def main():
    """Command line: pergamonn --calc <type> --config <settings.yaml> (installed as the
    pergamonn command; python -m pergamonn ... works the same way)."""

    ht1=textwrap.dedent('''\
         calculation type (default: binding). Can be;
           * binding  binding energy proxy of protein-ligand pairs: MM minimization of every
               complex (OpenMM), the pocket (one sphere over all ligands of a pair, H caps),
               the bound conformation of the ligand, then E_interaction (gas model) +
               E_desolvation + E_conformation (AIMNet2 CPCM) = E_binding_proxy
               part of pergamonn.binding
           * lcse     ligand conformational strain energy (LCSE), AIMNet2 CPCM:
               lcse_type: global (bound - global minimum from a conformer search, RDKit or
               OMEGA) or local (bound - local minimum of the bound pose)
               part of pergamonn.lcse
           * opt      optimization: local (everything free) or restrained (bonds, angles,
               dihedrals, or every rotatable torsion held), batched (GPU-capable) or ASE
               part of pergamonn.opt_tools
           * instant  instantaneous (single-point) energies, forces and charges: gas and/or
               CPCM, the solvation energy E_CPCM - E_gas, and QBC (the spread of the ensemble
               members) for gas models
               part of pergamonn.opt_tools
           * pes      relaxed potential energy surface scan of 1 or 2 bonds, angles or
               dihedrals; every grid point is a restrained optimization
               part of pergamonn.opt_tools
         The calculation types that are planned but not implemented (simulation,
         parametrization, explicit solvation, ML/MM, ...) are listed in
         docs/TODO_documentation.md.
         ''')

    ht2 = textwrap.dedent('''\
         yaml file with the settings of the calculation; required
         ''')

    ht3 = textwrap.dedent('''\
         log file of the calculation, written inside the output folder (savedir); it overrides
         logfile of the yaml file. Without it, and without logfile in the yaml, the run is
         printed to the terminal
         ''')
                          
    if '--test' in sys.argv[1:] and ({'-h', '--help'} & set(sys.argv[1:])):
        print(TEST_HELP)
        sys.exit(0)

    parser = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--calc', type=str, default='binding', help=ht1)
    parser.add_argument('--config', type=str, default=None,help=ht2)
    parser.add_argument('--logfile', type=str, default=None, help=ht3)
    parser.add_argument('--test', nargs='*', metavar='SUITE', default=None, help=textwrap.dedent('''\
         run the test suites (test/run_all_tests.sh) instead of a calculation:
           pergamonn --test                    every suite
           pergamonn --test qbc lcse           only these suites
           pergamonn --test --gpu --gpuid 1    every suite on GPU 1
         suites: units batching charge_mult xyz_input smiles_input open_shell mlip_models
                 qbc instantaneous_props solvation local_optimization
                 restrained_optimization pes_scan_1d pes_scan_2d lcse mm_pocket binding score
         with --gpu / --gpuid N / --cpu (the device of the test YAMLs), --quick (skip the
         slow tests), --clean (delete old test outputs first),
         --no-ase (skip the ASE twins of the restrained tests);
         pergamonn --test --help for the list of suites and options'''))
    parser.add_argument('--gpu', action='store_true',
                        help='with --test: set device: gpu (and gpuid) in every test YAML')
    parser.add_argument('--cpu', action='store_true',
                        help='with --test: put the test YAMLs back to device: cpu')
    parser.add_argument('--gpuid', type=int, default=None, metavar='N',
                        help='with --test --gpu: the GPU number (default 0)')
    parser.add_argument('--quick', action='store_true', help='with --test: QUICK=1, skip the slow tests')
    parser.add_argument('--clean', action='store_true', help='with --test: CLEAN=1, delete old test outputs first')
    parser.add_argument('--no-ase', action='store_true', help='with --test: ASE=0, skip the ASE twins')

    if '--test' in sys.argv[1:]:
        # suite names may come anywhere after --test, with or without leading dashes:
        #   pergamonn --test lcse --clean   ==   pergamonn --test --clean --lcse
        args, extra = parser.parse_known_args()
        suites = list(args.test or [])
        for tok in extra:
            name = tok.lstrip('-')
            if name not in TEST_SUITES:
                print(f'@ ERROR: unknown test suite or option {tok!r}; suites: {" ".join(TEST_SUITES)}'
                      f' (pergamonn --test --help)')
                sys.exit(2)
            suites.append(name)
        bad = [x for x in suites if x not in TEST_SUITES]
        if bad:
            print(f'@ ERROR: unknown test suite(s) {" ".join(bad)}; suites: {" ".join(TEST_SUITES)}')
            sys.exit(2)
        # A suite named by hand that this installation cannot run is an error, not a skip: a
        # whole run skips those suites instead (test/run_all_tests.sh), but somebody who asked
        # for one of them by name is owed the reason.
        named_mm = [x for x in suites if x in mm_suites()]
        if named_mm:
            from pergamonn.utilities.environment import missing_mm, mm_missing_text
            gone = missing_mm()
            if gone:
                what = ('the test suites ' if len(named_mm) > 1 else 'the test suite ') + \
                       ', '.join(repr(x) for x in named_mm)
                print('@ ERROR: ' + mm_missing_text(gone, what=what))
                sys.exit(2)
        if args.gpu and args.cpu:
            print('@ ERROR: --gpu and --cpu cannot both be given')
            sys.exit(2)
        if args.gpuid is not None and not args.gpu:
            print('@ ERROR: --gpuid needs --gpu (pergamonn --test --gpu --gpuid 1)')
            sys.exit(2)
        if args.gpuid is not None and args.gpuid < 0:
            print(f'@ ERROR: --gpuid {args.gpuid}: the GPU number is 0 or more')
            sys.exit(2)
        if args.gpu or args.cpu:
            dev = 'gpu' if args.gpu else 'cpu'
            try:
                changed, total, folder = set_test_device(dev, args.gpuid)
            except OSError as err:
                print(f'@ ERROR: cannot rewrite the test YAMLs ({err}). The suites are in the '
                      f'installed package, which needs write access; run them from a clone '
                      f'instead')
                sys.exit(2)
            what = f'device: {dev}' + (f', gpuid: {args.gpuid or 0}' if args.gpu else
                                       ', gpuid removed')
            print(f'test YAMLs: {changed} of {total} updated in {folder} ({what})', flush=True)
            if not total:
                print('@ WARNING: no test YAML found: nothing was changed')
        sys.exit(run_tests(suites, quick=args.quick, clean=args.clean, ase=not args.no_ase))

    args = parser.parse_args()

    if(args.config is None):
       print('a yaml file for calculation settings should be provided with --config yamlfile.yaml')
       sys.exit(-1)    
    
    if(args.calc=='binding'):
        '''
        ############################################################
        BINDING ENERGY PROXY CALCULATIONS
        ############################################################
        '''

        # before the import: a basic installation has no MM / MD packages, and the reason
        # belongs on the screen before a log file is opened or a model is loaded
        from pergamonn.utilities.environment import missing_mm, mm_missing_text
        gone = missing_mm()
        if gone:
            print('@ ERROR: ' + mm_missing_text(gone))
            sys.exit(1)
        from pergamonn.binding.calc_binding import calc_binding
        calc_binding(config=args.config, logfile=args.logfile).run()

    elif(args.calc=='lcse'):
        '''
        ############################################################
        CONFORMATIONAL STRAIN IN SOLUTION
        ############################################################
        '''

        from pergamonn.lcse.calc_lcse import calc_lcse
        calc_lcse(config=args.config, logfile=args.logfile).run()
        
    elif(args.calc=='opt'):
        '''
        ############################################################
        OPTIMIZATIONS
        ############################################################
        '''   
        from pergamonn.opt_tools.calc_optimization import calc_optimization
        optimizer=calc_optimization(config=args.config, logfile=args.logfile)
        optimizer.run()


    elif(args.calc=='instant'):
        '''
        ############################################################
        INSTANTANEOUS ENERGY CALCULATIONS
        ############################################################
        '''   
        from pergamonn.opt_tools.calc_instantaneous import calc_instantaneous
        inst_calculator=calc_instantaneous(config=args.config, logfile=args.logfile)
        inst_calculator.run()
        
    elif(args.calc=='pes'):
        '''
        ############################################################
        PES SCANS
        ############################################################
        '''   
        from pergamonn.opt_tools.calc_pes import calc_pes
        pes_finder=calc_pes(config=args.config, logfile=args.logfile)
        pes_finder.run()


                        
    else:
        print(f'@ ERROR: unknown calculation type --calc {args.calc}; it must be one of '
              f'binding, lcse, opt, instant, pes (pergamonn --help)')
        sys.exit(1)


if __name__ == "__main__":
    main()

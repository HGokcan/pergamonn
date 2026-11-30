import os
import sys
import textwrap
import argparse

import warnings
warnings.filterwarnings("ignore")



TEST_SUITES = ['units', 'mlip_models', 'qbc', 'instantaneous_props', 'solvation', 'local_optimization',
               'restrained_optimization', 'pes_scan_1d', 'pes_scan_2d', 'lcse', 'mm_pocket',
               'binding']

TEST_HELP = """\
usage: pergamonn --test [SUITE ...] [--quick] [--clean] [--no-ase]

Run the PERGAMONN test suites (test/run_all_tests.sh of this package) instead of a
calculation. Without SUITE every suite runs, in this order:

  units                    the conversion factors of pergamonn_utilities/units.py: inverses and
                           derived factors, the values against ase.units / scipy.constants, no
                           hard-coded number anywhere else, the bohr / hartree model wrapper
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

options:
  SUITE ...   run only these suites, anywhere after --test, with or without "--":
              pergamonn --test qbc lcse,  pergamonn --test --clean --lcse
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
    exit code. The test folder is next to pergamonn.py (editable install: the package folder)."""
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
    pergamonn command; python pergamonn.py ... works the same way)."""

    ht1=textwrap.dedent('''\
         calculation type (default: binding). Can be;
           * binding  binding energy proxy of protein-ligand pairs: MM minimization of every
               complex (OpenMM), the pocket (one sphere over all ligands of a pair, H caps),
               the bound conformation of the ligand, then E_interaction (gas model) +
               E_desolvation + E_conformation (AIMNet2 CPCM) = E_binding_proxy
               part of pergamonn_binding
           * score    score a prepared pocket and ligand at fixed coordinates; no OpenMM
               or ligand minimization. Full scoring needs bound and local ligand geometries.
           * lcse     ligand conformational strain energy (LCSE), AIMNet2 CPCM:
               lcse_type: global (bound - global minimum from a conformer search, RDKit or
               OMEGA) or local (bound - local minimum of the bound pose)
               part of pergamonn_lcse
           * opt      optimization: local (everything free) or restrained (bonds, angles,
               dihedrals, or every rotatable torsion held), batched (GPU-capable) or ASE
               part of pergamonn_opt_tools
           * instant  instantaneous (single-point) energies, forces and charges: gas and/or
               CPCM, the solvation energy E_CPCM - E_gas, and QBC (the spread of the ensemble
               members) for gas models
               part of pergamonn_opt_tools
           * pes      relaxed potential energy surface scan of 1 or 2 bonds, angles or
               dihedrals; every grid point is a restrained optimization
               part of pergamonn_opt_tools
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
         suites: units mlip_models qbc instantaneous_props solvation local_optimization
                 restrained_optimization pes_scan_1d pes_scan_2d lcse mm_pocket binding
         with --quick (skip the slow tests), --clean (delete old test outputs first),
         --no-ase (skip the ASE twins of the restrained tests);
         pergamonn --test --help for the list of suites and options'''))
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
        sys.exit(run_tests(suites, quick=args.quick, clean=args.clean, ase=not args.no_ase))

    args = parser.parse_args()

    if(args.config is None):
       print('a yaml file for calculation settings should be provided with --config yamlfile.yaml')
       sys.exit(-1)    
    
    if(args.calc=='binding'):
        from pergamonn_binding.calc_binding import calc_binding
        calc_binding(config=args.config, logfile=args.logfile).run()

    elif args.calc == 'score':
        from pergamonn_binding.calc_score import run_score
        try:
            run_score(args.config, logfile=args.logfile)
        except (ValueError, OSError, RuntimeError) as err:
            parser.exit(1, f'@ ERROR: {err}\n')

    elif(args.calc=='lcse'):
        # ligand conformational strain energy (pergamonn_lcse)
        from pergamonn_lcse.calc_lcse import calc_lcse
        calc_lcse(config=args.config, logfile=args.logfile).run()

    elif(args.calc=='strain'):
        print('@ ERROR: --calc strain is now --calc lcse (ligand conformational strain energy)')
        sys.exit(1)
        
    elif(args.calc=='opt'):
        '''
        ############################################################
        EXTRACT SUBSTRUCTURES
        ############################################################
        '''   
        from pergamonn_opt_tools.calc_optimization import calc_optimization
        optimizer=calc_optimization(config=args.config, logfile=args.logfile)
        optimizer.run()


    elif(args.calc=='instant'):
        '''
        ############################################################
        EXTRACT SUBSTRUCTURES
        ############################################################
        '''   
        from pergamonn_opt_tools.calc_instantaneous import calc_instantaneous
        inst_calculator=calc_instantaneous(config=args.config, logfile=args.logfile)
        inst_calculator.run()
        
    elif(args.calc=='pes'):
        '''
        ############################################################
        EXTRACT SUBSTRUCTURES
        ############################################################
        '''   
        from pergamonn_opt_tools.calc_pes import calc_pes
        pes_finder=calc_pes(config=args.config, logfile=args.logfile)
        pes_finder.run()


                        
    else:
        print(f'@ ERROR: unknown calculation type --calc {args.calc}; it must be one of '
              f'binding, score, lcse, opt, instant, pes (pergamonn --help)')
        sys.exit(1)


if __name__ == "__main__":
    main()

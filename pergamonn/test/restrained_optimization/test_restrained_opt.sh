#!/usr/bin/env bash
# PERGAMONN restrained optimization tests (aimnet2-2025 member 0, batched and ASE)
# Writes ONE combined log: test_restrained_opt.log (and updates test/tests_dashboard.html).
#
# Usage (from anywhere):   bash test_restrained_opt.sh
# Environment variables: CLEAN=1, ONLY=pattern, QUICK=1, PYTHON=..., DASHBOARD=0 (see ../lib_tests.sh)
#   MOL=nitrotyr   run only the 3-nitrotyrosine tests (nitrotyr_*: one bond, one angle, one
#                  torsion, all torsions; batched and ASE, then the comparison of the two)
#   MOL=ethanol    run only the ethanol tests (*_aimnet2_2025_m0*)
#                  MOL is a shortcut for ONLY; ONLY=pattern still works on its own
#
# Steps: self_test_restrained_opt.py (restraint maths, batched restraints on model potentials),
# every batched *.yaml followed by its *_ase.yaml twin, check_results.py (converged, restrained
# coordinates within the tolerance), compare_engines.py (batched vs ASE: energy and structure).
# ASE=0 skips the ASE twins and the engine comparison.
cd "$(dirname "$0")" || exit 1
case "${MOL:-}" in                       # MOL: the molecule whose tests to run (see above)
  '')        ;;
  nitrotyr*|3nitro*|nitrotyrosine) ONLY="${ONLY:-nitrotyr_*.yaml}" ;;
  ethanol)   ONLY="${ONLY:-*aimnet2_2025_m0*.yaml}" ;;
  *) echo "MOL must be nitrotyr or ethanol, got '$MOL'" >&2; exit 2 ;;
esac
export ONLY
SUITE_TITLE="PERGAMONN restrained optimization tests (aimnet2-2025 member 0, batched and ASE)"
CALC=opt
LOGNAME=test_restrained_opt.log
source ../lib_tests.sh

suite_start
run_step "self_test_restrained_opt.py" "restraints on model potentials" "$PYTHON" self_test_restrained_opt.py
declare -a ASE_RAN
for y in *.yaml; do
  case "$y" in *_ase.yaml) continue ;; esac
  run_yaml "$y"
  twin="${y%.yaml}_ase.yaml"
  if [ -f "$twin" ]; then
    if [ "${ASE:-1}" = "0" ]; then skip_step "$twin" "ASE twin, skipped with ASE=0"
    else
      run_yaml "$twin"
      case " ${RAN[*]} " in *" ${twin%.yaml} "*) ASE_RAN+=("${y%.yaml}") ;; esac
    fi
  fi
done
run_checks
if [ ${#ASE_RAN[@]} -gt 0 ]; then
  rm -f engine_comparison.json
  run_step "compare_engines.py" "batched vs ASE on the same restraints" \
    "$PYTHON" ../compare_engines.py . --kind restrained --tests "${ASE_RAN[@]}"
fi
suite_end

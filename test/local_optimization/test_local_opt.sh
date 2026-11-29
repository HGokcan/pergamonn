#!/usr/bin/env bash
# PERGAMONN local optimization tests (aimnet2-2025 member 0, MACE)
# Writes ONE combined log: test_local_opt.log (and updates test/tests_dashboard.html).
#
# Usage (from anywhere):   bash test_local_opt.sh
# Environment variables: CLEAN=1, ONLY=pattern, QUICK=1, PYTHON=..., DASHBOARD=0 (see ../lib_tests.sh)
#
# Steps: self_test_local_opt.py (batched optimizer on model potentials, no NNP), every *.yaml
# (--calc opt, local) -- each batched YAML followed by its *_ase.yaml twin, if there is one --
# then check_results.py (converged, fmax) and compare_engines.py (batched vs ASE: energy and
# structure of the same local minima).
# QUICK=1 skips the MACE runs (the MACE models are slow on a CPU).
cd "$(dirname "$0")" || exit 1
SUITE_TITLE="PERGAMONN local optimization tests (aimnet2-2025 member 0, MACE)"
CALC=opt
LOGNAME=test_local_opt.log
source ../lib_tests.sh

suite_start
quick_skip() { case "$1" in *mace*) return 0 ;; esac; return 1; }
run_step "self_test_local_opt.py" "batched optimizer on model potentials" "$PYTHON" self_test_local_opt.py
declare -a ASE_RAN
for y in *.yaml; do
  case "$y" in *_ase.yaml) continue ;; esac          # the twins run right after their batched run
  run_yaml "$y"
  twin="${y%.yaml}_ase.yaml"
  if [ -f "$twin" ]; then
    run_yaml "$twin"
    case " ${RAN[*]} " in
      *" ${y%.yaml} "*) case " ${RAN[*]} " in *" ${twin%.yaml} "*) ASE_RAN+=("${y%.yaml}") ;; esac ;;
    esac
  fi
done
run_checks
if [ ${#ASE_RAN[@]} -gt 0 ]; then
  run_step "compare_engines.py" "batched vs ASE on the same local minima" \
    "$PYTHON" ../compare_engines.py . --kind local --tests "${ASE_RAN[@]}"
fi
suite_end

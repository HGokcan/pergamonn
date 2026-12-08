#!/usr/bin/env bash
# PERGAMONN binding energy proxy tests (--calc binding, tyk2: 3 ligands)
# Writes ONE combined log: test_binding.log (and updates test/tests_dashboard.html).
#
# Usage (from anywhere):   bash test_binding.sh
# Environment variables: CLEAN=1, ONLY=pattern, QUICK=1, PYTHON=..., DASHBOARD=0 (see ../lib_tests.sh)
#
# Steps: binding_default.yaml (the default route: restrained ligand, all seven steps) and
# binding_only_inter.yaml (stops after the interaction energy), then self_test_binding.py --check,
# which checks the results pickle and the structures those runs wrote (nothing is computed twice).
#
# Always skipped, and run by hand when wanted:
#   binding_ase.yaml           engine: ase       bash: ONLY=binding_ase.yaml bash test_binding.sh
#   binding_opt_in_pocket.yaml opt_in_pocket     (~2500 atoms per optimizer step: slow on a CPU)
# The YAMLs use 100 MM steps and 20 x 50 optimizer steps (500 / 1000 in production).
cd "$(dirname "$0")" || exit 1
SUITE_TITLE="PERGAMONN binding tests (--calc binding, aimnet2-2025 gas + b973c_cpcm, tyk2)"
CALC=binding
LOGNAME=test_binding.log
source ../lib_tests.sh

suite_start
for y in binding_default.yaml binding_only_inter.yaml; do run_yaml "$y"; done
for y in binding_ase.yaml binding_opt_in_pocket.yaml; do
  if [ -n "$ONLY" ]; then
    # shellcheck disable=SC2254
    case "$y" in $ONLY) run_yaml "$y"; continue ;; esac
  fi
  skip_step "$y" "run it by hand: ONLY=$y bash test_binding.sh"
done
# the checks of everything that ran (binding_default -> default, ...)
CHECK=()
for t in "${RAN[@]}"; do CHECK+=("${t#binding_}"); done
if [ ${#CHECK[@]} -gt 0 ]; then
  run_step "self_test_binding.py" "checks of the results (${CHECK[*]})" \
    "$PYTHON" self_test_binding.py --check "${CHECK[@]}"
fi
suite_end

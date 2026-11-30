#!/usr/bin/env bash
# PERGAMONN instantaneous property tests (wb97m, ensemble and member 0) and the
# cross-checks of PergamoNN energies against aimnetcentral and mace-torch
# Writes ONE combined log: test_instant.log (and updates test/tests_dashboard.html).
#
# Usage (from anywhere):   bash test_instant.sh
# Environment variables: CLEAN=1, ONLY=pattern, QUICK=1, PYTHON=..., DASHBOARD=0 (see ../lib_tests.sh)
#
# Steps: every *.yaml (--calc instant: one SDF file, and every SDF file of input_files/), then
# check_results.py (every molecule computed, energies finite, charges sum to 0), then
# cross_check_models.py: the energies of cross_aimnet2_2025_m0.yaml and cross_mace_off24.yaml
# against the packages that own those models (aimnetcentral and mace-torch), on water and
# ethanol. A package that is not installed is a SKIP there, not a failure.
cd "$(dirname "$0")" || exit 1
SUITE_TITLE="PERGAMONN instantaneous property tests (wb97m; cross-checks vs aimnetcentral and mace-torch)"
CALC=instant
LOGNAME=test_instant.log
source ../lib_tests.sh

suite_start
for y in *.yaml; do run_yaml "$y"; done
run_checks
# the cross-checks of the runs that produced results (nothing is computed twice on our side)
CROSS=()
for t in "${RAN[@]}"; do case "$t" in cross_*) CROSS+=("$t") ;; esac; done
if [ ${#CROSS[@]} -gt 0 ]; then
  run_step "cross_check_models.py" "PergamoNN vs aimnetcentral / mace-torch (${CROSS[*]})" \
    "$PYTHON" cross_check_models.py --tests "${CROSS[@]}"
fi
suite_end

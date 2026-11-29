#!/usr/bin/env bash
# PERGAMONN instantaneous property tests (wb97m, ensemble and member 0)
# Writes ONE combined log: test_instant.log (and updates test/tests_dashboard.html).
#
# Usage (from anywhere):   bash test_instant.sh
# Environment variables: CLEAN=1, ONLY=pattern, QUICK=1, PYTHON=..., DASHBOARD=0 (see ../lib_tests.sh)
#
# Steps: every *.yaml (--calc instant: one SDF file, and every SDF file of input_files/), then
# check_results.py (every molecule computed, energies finite, charges sum to 0).
cd "$(dirname "$0")" || exit 1
SUITE_TITLE="PERGAMONN instantaneous property tests (wb97m, ensemble and member 0)"
CALC=instant
LOGNAME=test_instant.log
source ../lib_tests.sh

suite_start
for y in *.yaml; do run_yaml "$y"; done
run_checks
suite_end

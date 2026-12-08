#!/usr/bin/env bash
# PERGAMONN electronic solvation energy tests (b973c gas + b973c_cpcm)
# Writes ONE combined log: test_solvation.log (and updates test/tests_dashboard.html).
#
# Usage (from anywhere):   bash test_solvation.sh
# Environment variables: CLEAN=1, ONLY=pattern, QUICK=1, PYTHON=..., DASHBOARD=0 (see ../lib_tests.sh)
#
# Steps: every *.yaml (--calc instant, compute_solvation), then check_results.py
# (E_solvation = E(CPCM) - E(gas) < 0 for every molecule).
cd "$(dirname "$0")" || exit 1
SUITE_TITLE="PERGAMONN electronic solvation energy tests (b973c gas + b973c_cpcm)"
CALC=instant
LOGNAME=test_solvation.log
source ../lib_tests.sh

suite_start
for y in *.yaml; do run_yaml "$y"; done
run_checks
suite_end

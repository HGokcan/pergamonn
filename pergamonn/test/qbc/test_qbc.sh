#!/usr/bin/env bash
# PERGAMONN QBC tests (aimnet2-2025 members 0-3, single point)
# Writes ONE combined log: test_qbc.log (and updates test/tests_dashboard.html).
#
# Usage (from anywhere):   bash test_qbc.sh
# Environment variables: CLEAN=1, ONLY=pattern, QUICK=1, PYTHON=..., DASHBOARD=0 (see ../lib_tests.sh)
#
# Steps: every *.yaml (--calc instant), then check_results.py (ensemble = mean of the members,
# Egas_std = their std, nothing dropped).
cd "$(dirname "$0")" || exit 1
SUITE_TITLE="PERGAMONN QBC tests (aimnet2-2025 members 0-3, single point)"
CALC=instant
LOGNAME=test_qbc.log
source ../lib_tests.sh

suite_start
for y in *.yaml; do run_yaml "$y"; done
run_checks
suite_end

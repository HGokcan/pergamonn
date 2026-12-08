#!/usr/bin/env bash
# PERGAMONN 2D PES scan tests (hexafluoroacetone, aimnet2-2025 member 0 and ANI-2x)
# Writes ONE combined log: test_pes_2d.log (and updates test/tests_dashboard.html).
#
# Usage (from anywhere):   bash test_pes_2d.sh
# Environment variables: CLEAN=1, ONLY=pattern, QUICK=1, PYTHON=..., DASHBOARD=0 (see ../lib_tests.sh)
#
# Steps: every *.yaml (--calc pes: 2D dihedral scans of both CF3 rotors, 144 points each,
# pes_start lowest and relaxed, MMFF pre-optimization), then check_results.py.
# QUICK=1 skips the whole suite (the slowest tests).
cd "$(dirname "$0")" || exit 1
SUITE_TITLE="PERGAMONN 2D PES scan tests (hexafluoroacetone, aimnet2-2025 member 0 and ANI-2x)"
CALC=pes
LOGNAME=test_pes_2d.log
source ../lib_tests.sh

suite_start
quick_skip() { return 0; }
for y in *.yaml; do run_yaml "$y"; done
run_checks
suite_end

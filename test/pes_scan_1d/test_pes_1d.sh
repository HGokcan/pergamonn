#!/usr/bin/env bash
# PERGAMONN 1D PES scan tests (hexafluoroacetone)
# Writes ONE combined log: test_pes_1d.log (and updates test/tests_dashboard.html).
#
# Usage (from anywhere):   bash test_pes_1d.sh
# Environment variables: CLEAN=1, ONLY=pattern, QUICK=1, PYTHON=..., DASHBOARD=0 (see ../lib_tests.sh)
#
# Steps: self_test_pes.py (grid, settings, every pes_start on model potentials), every *.yaml
# (--calc pes: 1D dihedral scans with every start / pre-optimization / constraint option,
# 1D bond scans with the MACE models, two expect_error_* inputs that must stop with @ ERROR),
# then check_results.py (every point converged, coordinates held, no jumps).
# QUICK=1 skips the MACE bond scans.
cd "$(dirname "$0")" || exit 1
SUITE_TITLE="PERGAMONN 1D PES scan tests (hexafluoroacetone)"
CALC=pes
LOGNAME=test_pes_1d.log
source ../lib_tests.sh

suite_start
quick_skip() { case "$1" in *mace*) return 0 ;; esac; return 1; }
run_step "self_test_pes.py" "PES scan logic on model potentials" "$PYTHON" self_test_pes.py
for y in *.yaml; do run_yaml "$y"; done
run_checks
suite_end

#!/usr/bin/env bash
# PERGAMONN open-shell tests: radicals and triplets, and the models that can compute them
# Writes ONE combined log: test_open_shell.log (and updates test/tests_dashboard.html).
#
# Usage (from anywhere):   bash test_open_shell.sh
# Environment variables: CLEAN=1, ONLY=pattern, QUICK=1, PYTHON=..., DASHBOARD=0 (see ../lib_tests.sh)
#
# Steps:
#   1. self_test_open_shell.py -- with no model: which models the registry marks open_shell
#      (aimnet2-nse and mace-omol-0, both gas phase, so there is no open-shell CPCM run),
#      and the three ways a run learns a molecule is open shell -- an M  RAD line or a
#      multiplicity property in an SDF, in_charges or a comment line for an XYZ, and mult in
#      the config for a file that states nothing. Seconds, no model files.
#   2. nse_sdf.yaml, nse_xyz.yaml, nse_mult_config.yaml -- the same doublet and triplet
#      computed with aimnet2-nse, told three different ways (4 x 9 MB on first use)
#   3. expect_warning_closed_shell_model.yaml -- aimnet2-2025 refusing the open-shell
#      molecules and computing the closed-shell one
#   4. check_results.py for the runs that produced results
#
# --calc instant is enough here: the point is the model and the multiplicity reaching it, not
# an optimization. QUICK=1 runs only the self-test.
cd "$(dirname "$0")" || exit 1
SUITE_TITLE="PERGAMONN open-shell tests (aimnet2-nse; doublets and triplets)"
CALC=instant
LOGNAME=test_open_shell.log
source ../lib_tests.sh

suite_start
run_step "self_test_open_shell.py" \
  "the open-shell model of the registry, and the three sources of a multiplicity" \
  "$PYTHON" self_test_open_shell.py

if [ "${QUICK:-0}" != "1" ]; then
  for y in *.yaml; do run_yaml "$y"; done
  run_checks
fi
suite_end

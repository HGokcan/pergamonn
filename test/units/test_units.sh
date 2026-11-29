#!/usr/bin/env bash
# PERGAMONN unit-conversion tests (pergamonn_utilities/units.py)
# Writes ONE combined log: test_units.log (and updates test/tests_dashboard.html).
#
# Usage (from anywhere):   bash test_units.sh
# Environment variables: PYTHON=..., DASHBOARD=0 (see ../lib_tests.sh)
#
# One step: self_test_units.py --
#   1. every pair is each other's inverse and the derived factors follow from the base ones
#   2. the values against ase.units and scipy.constants (CODATA), 1e-7 relative; PERGAMONN
#      pins CODATA 2018 on purpose, so these libraries are a typo check, not the source
#   3. no .py file of the package writes a conversion number of its own (units.py is the one
#      place), the dashboard's JavaScript copy included
#   4. the model units of the registry (`units:` length / energy) and EnGrad_Units, the wrapper
#      that converts a bohr / hartree model to angstrom and eV
# Needs no model file and no network; it runs in a few seconds.
cd "$(dirname "$0")" || exit 1
SUITE_TITLE="PERGAMONN unit conversion tests (pergamonn_utilities/units.py)"
CALC=instant
LOGNAME=test_units.log
source ../lib_tests.sh

suite_start
run_step "self_test_units.py" "conversion factors, reference values, model units" \
  "$PYTHON" self_test_units.py
suite_end

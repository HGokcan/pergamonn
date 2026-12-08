#!/usr/bin/env bash
# PERGAMONN charge and multiplicity tests: where the charge and the spin multiplicity of
# every molecule come from, for SDF and for XYZ input.
# Writes ONE combined log: test_charge_mult.log (and updates test/tests_dashboard.html).
#
# Usage (from anywhere):   bash test_charge_mult.sh
# Environment variables: CLEAN=1, ONLY=pattern, QUICK=1, PYTHON=..., DASHBOARD=0 (see ../lib_tests.sh)
#
# Steps:
#   1. self_test_charge_mult.py -- the two decision tables, with no model: the charge read
#      from an SDF and the fact that the config cannot change it; the multiplicity order
#      (SD property, then an M  RAD line, then the config mult, then 1) and the warnings that
#      name which molecules each reached; the trap that a radical with no marker reads as a
#      closed-shell molecule; the XYZ order (in_charges, the comment line, the config keys,
#      the defaults); and the electron-parity check on both formats. Seconds, no model files.
#   2. sdf_markers.yaml      -- the six molecules of markers.sdf with aimnet2-nse, the one
#                               model that takes a spin
#      sdf_mult_config.yaml  -- mult: 2 saying what the file forgot to
#      xyz_charges.yaml      -- the XYZ counterparts, with in_charges and a comment line
#   3. the expected outcomes: a closed-shell model refusing the open-shell molecules and
#      computing the rest (warnings, exit 0); a radical with no marker and no mult (@ ERROR);
#      mult without charge on XYZ input (@ ERROR)
#   4. check_results.py for the runs that produced results
#
# QUICK=1 runs only the self-test, which needs no model file.
cd "$(dirname "$0")" || exit 1
SUITE_TITLE="PERGAMONN charge and multiplicity tests (SDF markers, XYZ sources, parity)"
CALC=instant
LOGNAME=test_charge_mult.log
source ../lib_tests.sh

suite_start
run_step "self_test_charge_mult.py" \
  "the charge and multiplicity rules of both formats, and the parity check" \
  "$PYTHON" self_test_charge_mult.py

if [ "${QUICK:-0}" != "1" ]; then
  for y in *.yaml; do run_yaml "$y"; done
  run_checks
fi
suite_end

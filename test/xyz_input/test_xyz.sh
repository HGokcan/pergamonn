#!/usr/bin/env bash
# PERGAMONN XYZ input tests: one molecule per file, the charge and the multiplicity the user
# gives, the electron-parity check, and the bonds perceived from the coordinates.
# Writes ONE combined log: test_xyz.log (and updates test/tests_dashboard.html).
#
# Usage (from anywhere):   bash test_xyz.sh
# Environment variables: CLEAN=1, ONLY=pattern, QUICK=1, PYTHON=..., DASHBOARD=0 (see ../lib_tests.sh)
#
# Steps:
#   1. self_test_xyz.py -- the input layer itself, with no model: which files are read, the
#      readers and their error messages, the comment line, in_charges, the source order,
#      electron parity, bond perception, the calculations that refuse XYZ, and the extended
#      XYZ this package writes. Needs no model file; runs in a second.
#   2. instant_xyz.yaml  -- single points on three XYZ files (aimnet2-2025), with in_charges
#      covering two of them and a comment line covering the third
#      opt_xyz.yaml      -- a local optimization of the same files; the bonds are perceived
#      with the charge that was given, and the structures come back as extended XYZ
#   3. the expected failures: a multi-frame file, an in_charges entry with half the values,
#      a config charge without a multiplicity
#      and expect_warning_parity.yaml, which finishes with one molecule dropped
#   4. check_results.py for the runs that produced results (the dropped molecule is expected,
#      so the counts come from the '_run' metadata of the pickle)
#
# QUICK=1 runs only the self-test and the instant run.
cd "$(dirname "$0")" || exit 1
SUITE_TITLE="PERGAMONN XYZ input tests (charge and multiplicity from the run, perceived bonds)"
CALC=instant
LOGNAME=test_xyz.log
source ../lib_tests.sh

suite_start
run_step "self_test_xyz.py" "readers, charge and multiplicity, parity, perception, refusals" \
  "$PYTHON" self_test_xyz.py

run_yaml instant_xyz.yaml
run_yaml expect_warning_parity.yaml
run_yaml expect_error_two_frames.yaml
run_yaml expect_error_half_entry.yaml
run_yaml expect_error_charge_without_mult.yaml
if [ "${QUICK:-0}" != "1" ]; then
  run_yaml opt_xyz.yaml opt          # this one is an optimization, the rest are single points
fi

# check_results.py takes one --calc at a time, and this suite runs two
INST=(); OPT=()
for t in "${RAN[@]}"; do
  case "$t" in
    opt_*)  OPT+=("$t") ;;
    expect_error_*) ;;                 # no results file: the run stopped on purpose
    *)      INST+=("$t") ;;
  esac
done
if [ ${#INST[@]} -gt 0 ]; then
  run_step "check_results.py (instant)" "results of the instant runs" \
    "$PYTHON" ../check_results.py --calc instant --tests "${INST[@]}"
fi
if [ ${#OPT[@]} -gt 0 ]; then
  run_step "check_results.py (opt)" "results of the opt runs" \
    "$PYTHON" ../check_results.py --calc opt --tests "${OPT[@]}"
fi
suite_end

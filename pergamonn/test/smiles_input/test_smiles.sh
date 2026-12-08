#!/usr/bin/env bash
# PERGAMONN SMILES input tests (.smi, --calc opt only)
# Writes ONE combined log: test_smiles.log (and updates test/tests_dashboard.html).
#
# Usage (from anywhere):   bash test_smiles.sh
# Environment variables: CLEAN=1, ONLY=pattern, QUICK=1, PYTHON=..., DASHBOARD=0 (see ../lib_tests.sh)
#
# Steps:
#   1. self_test_smiles.py -- the reader, with no model: the four row shapes and the rows that
#      stop the run, the charge read off the SMILES and a charge column checked against it,
#      the multiplicity from the radicals (announced as an assumption only when the SMILES is
#      ambiguous), hydrogens (RDKit normalises them away, AddHs puts them back, a bracket atom
#      keeps its radical), the generated geometry and its fixed seed, which calculations refuse
#      .smi, and an optimization with a stand-in potential. Seconds, no model files.
#   2. opt_smiles.yaml -- the real run, with aimnet2-nse because the file holds a doublet and
#      a triplet; then the expected failures: a charge column that contradicts its SMILES
#      (@ ERROR) and a SMILES RDKit cannot read (dropped, the run finishes)
#   3. check_results.py for the runs that produced results
#
# QUICK=1 runs only the self-test, which needs no model file (aimnet2-nse is 4 x 9 MB).
cd "$(dirname "$0")" || exit 1
SUITE_TITLE="PERGAMONN SMILES input tests (.smi, --calc opt)"
CALC=opt
LOGNAME=test_smiles.log
source ../lib_tests.sh

suite_start
run_step "self_test_smiles.py" \
  "the .smi reader, the charge and spin rules, the generated geometry, the refusals" \
  "$PYTHON" self_test_smiles.py

if [ "${QUICK:-0}" != "1" ]; then
  for y in *.yaml; do run_yaml "$y"; done
  run_checks
fi
suite_end

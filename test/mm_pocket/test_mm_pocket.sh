#!/usr/bin/env bash
# PERGAMONN MM + pocket tests (the first steps of --calc binding, run standalone)
# Writes ONE combined log: test_mm_pocket.log (and updates test/tests_dashboard.html).
#
# Usage (from anywhere):   bash test_mm_pocket.sh
# Environment variables: CLEAN=1, QUICK=1, PYTHON=..., DASHBOARD=0 (see ../lib_tests.sh)
#
# One step: self_test_mm_pocket.py, which checks the two steps --calc binding starts with, in
# more detail than the binding suite does -- protonation states from the input hydrogens
# (HIP, CYX, CYM), ACE / NME caps, chain ends that are not NH3+ / COO- and a hetero group
# without cofactor_sdf (both must stop the run), waters removed, NAGL charges with the
# antechamber fallback, the MM energy going down, the cap hydrogens (length and direction),
# unique atom names per residue, the PDB round trip, the pocket charge against the MM residue
# charges, one sphere per ligand file, and the same pocket for every ligand -- plus the same
# tyk2 run on a GPU platform when OpenMM has one, compared with the CPU.
# It has no YAMLs: it drives pergamonn_mm / pergamonn_protein_tools directly (tyk2 and bace).
# QUICK=1 runs 100 MM minimization steps instead of 1000.
cd "$(dirname "$0")" || exit 1
SUITE_TITLE="PERGAMONN MM + pocket tests (OpenMM minimization, spherical pocket with H caps)"
CALC=binding
LOGNAME=test_mm_pocket.log
source ../lib_tests.sh

suite_start
if [ "${CLEAN:-0}" = "1" ] && [ -d self_test_output ]; then
  rm -rf self_test_output && logq "cleaned       : removed old self_test_output/"
fi
ARGS=()
[ "${QUICK:-0}" = "1" ] && ARGS+=(--quick)
run_step "self_test_mm_pocket.py" "MM minimization (OpenMM) and the spherical pocket with H caps" \
  "$PYTHON" self_test_mm_pocket.py "${ARGS[@]}"
suite_end

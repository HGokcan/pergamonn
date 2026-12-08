#!/usr/bin/env bash
# PERGAMONN batching tests: the molecules of every input file go into the same model calls,
# and the grouping does not change the answer.
# Writes ONE combined log: test_batching.log (and updates test/tests_dashboard.html).
#
# Usage (from anywhere):   bash test_batching.sh
# Environment variables: PYTHON=..., DASHBOARD=0 (see ../lib_tests.sh)
#
# One step: self_test_batching.py --
#   1. --calc instant: sorting the molecules by atom count before the call moves nothing
#      (bit-identical energies)
#   2. --calc opt, unrestrained: one bucket or one bucket per size, bit-identical
#   3. --calc opt, restrained: the two groupings agree to 1e-5 hartree but are not
#      bit-identical, because the augmented-Lagrangian penalty rounds are a batch-level loop
#   4. _buckets itself, against brute force: the partition it picks is the cheapest one
#      (padded atoms plus CALL_OVERHEAD_ATOMS per model call), including the two cases a
#      size ratio cannot see -- one small molecule beside a medium one is worth grouping,
#      twenty are not
#   5. the results are grouped back per input file and one structure file is written per
#      input file, whatever the buckets were
# A stand-in potential stands in for the NNP, so this suite needs no model file and no
# network; it runs in a few seconds. The ligand SDFs of the lcse suite are used for the
# restrained check, because the small molecules it writes itself have no rotatable torsion.
cd "$(dirname "$0")" || exit 1
SUITE_TITLE="PERGAMONN batching tests (one call per model, grouped by size)"
CALC=opt
LOGNAME=test_batching.log
source ../lib_tests.sh

suite_start
run_step "self_test_batching.py" "single points, optimizations, buckets, output grouping" \
  "$PYTHON" self_test_batching.py
suite_end

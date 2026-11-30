#!/usr/bin/env bash
# PERGAMONN tests of the prepared-pocket route (--calc binding with extract_pocket: False):
# two conformations of the tyk2 pocket, each with its own pose, already minimized, already
# extracted and already capped, so STEP 0-2 (pocket selection, MM minimization, extraction) are
# skipped and the run starts at the bound conformation. Every setting except the input, the
# output names, extract_pocket and protein_charge is left at its default.
# Writes ONE combined log: test_score.log (and updates test/tests_dashboard.html).
#
# Usage (from anywhere):   bash test_score.sh
# Environment variables: CLEAN=1, ONLY=pattern, QUICK=1, PYTHON=..., DASHBOARD=0 (see ../lib_tests.sh)
#
# Steps: score_default.yaml (the route itself), expect_error_no_charge.yaml (the same input
# without protein_charge must stop with @ ERROR), then self_test_score.py --check, which checks
# the input protonation, the results pickle and the structures the first run wrote (nothing is
# computed twice).
cd "$(dirname "$0")" || exit 1
SUITE_TITLE="PERGAMONN prepared-pocket tests (--calc binding, extract_pocket: False, tyk2)"
CALC=binding
LOGNAME=test_score.log
source ../lib_tests.sh

suite_start
for y in score_default.yaml expect_error_no_charge.yaml; do run_yaml "$y"; done
# the checks of the run that produced results
case " ${RAN[*]} " in
  *" score_default "*)
    run_step "self_test_score.py" "checks of the results (score_default)" \
      "$PYTHON" self_test_score.py --check ;;
esac
suite_end

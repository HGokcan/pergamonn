#!/usr/bin/env bash
# PERGAMONN MLIP model tests
# Writes ONE combined log: test_mlip.log (and updates test/tests_dashboard.html).
#
# Usage (from anywhere):   bash test_mlip.sh
# Environment variables: CLEAN=1, ONLY=pattern, QUICK=1, PYTHON=..., DASHBOARD=0 (see ../lib_tests.sh)
#
# Steps: self_test_mlip.py (registry, element / charge / multiplicity checks; every model of the
# registry checked for being downloadable, by an HTTP HEAD request on its url, without
# downloading it; then padding, forces = -dE/dx, ASE calculator and timing for the models this
# suite runs), a single point of water.sdf with each of them (water_*.yaml), then
# print_energies.py (a table of the water energies).
#
# Only three models are downloaded (into mlip_models/ of this package, if they are not already
# there) and run: aimnet2-2025 member 0 (~9 MB, the default gas model), b973c_cpcm (~34 MB, the
# CPCM model) and mace-off24 (~18 MB, the smallest MACE model). The other registry models
# (aimnet2-nse, aimnet2-pd, b973c, wb97m, mace-omol-0 at 422 MB, ...) are only checked for
# being downloadable, so this suite stays small.
# self_test_mlip.py variables: OFFLINE=1 (no network at all),
# MODELS='aimnet2-nse mace-omol-0' (download and run these instead), DEVICE=cpu.
cd "$(dirname "$0")" || exit 1
SUITE_TITLE="PERGAMONN MLIP model tests"
CALC=instant
LOGNAME=test_mlip.log
source ../lib_tests.sh

suite_start
run_step "self_test_mlip.py" "registry, files and every model" "$PYTHON" self_test_mlip.py
for y in water_*.yaml; do run_yaml "$y"; done
skip_step "water_aimnet2_pd" "aimnet2-pd: no test SDF with Pd yet"
skip_step "water_aimnet2_nse" "only checked for being downloadable (4 x 9 MB); MODELS='aimnet2-nse' to run it"
skip_step "water_mace_omol_0" "only checked for being downloadable (422 MB); MODELS='mace-omol-0' to run it"
if [ ${#RAN[@]} -gt 0 ]; then
  run_step "print_energies.py" "water energy of every model" "$PYTHON" print_energies.py "${RAN[@]}"
fi
suite_end

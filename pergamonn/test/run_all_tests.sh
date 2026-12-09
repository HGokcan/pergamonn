#!/usr/bin/env bash
# Run every PERGAMONN test suite, one after the other, with one command:
#
#   bash test/run_all_tests.sh                 (from the package folder, or from anywhere)
#
# Suites, in this order (each keeps its own log and updates test/tests_dashboard.html):
#   units                     test_units.sh           the conversion factors of
#                                                     pergamonn/utilities/units.py (seconds, no models)
#   mlip_models               test_mlip.sh            model registry, downloads, element / charge /
#                                                     multiplicity checks, every model, water single
#                                                     points (first: it downloads the model files)
#   qbc                       test_qbc.sh             --calc instant, QBC with aimnet2-2025 members 0-3
#   instantaneous_props       test_instant.sh         --calc instant, wb97m ensemble and member 0
#   solvation                 test_solvation.sh       --calc instant, E(CPCM) - E(gas), b973c + b973c_cpcm
#   local_optimization        test_local_opt.sh       --calc opt, local (aimnet2-2025:0, MACE)
#   restrained_optimization   test_restrained_opt.sh  --calc opt, restrained, batched and ASE
#   pes_scan_1d               test_pes_1d.sh          --calc pes, 1D (torsion options, MACE bond scans)
#   pes_scan_2d               test_pes_2d.sh          --calc pes, 2D torsions (aimnet2-2025:0, ANI-2x)
#   lcse                      test_lcse.sh            --calc lcse (ligand conformational strain energy)
#   mm_pocket                 test_mm_pocket.sh       the MM minimization and pocket steps of
#                                                     --calc binding on their own (tyk2, bace)
#   binding                   test_binding.sh         --calc binding (binding energy proxy, tyk2; the
#                                                     ASE and opt_in_pocket YAMLs are skipped)
#   score                     test_score.sh           --calc binding on prepared pockets
#                                                     (extract_pocket: False, tyk2, two poses)
#
# Environment variables (passed on to every suite):
#   SUITES='pes_scan_1d local_optimization'   run only these suites (default: all, in the order above)
#   CLEAN=1       delete each test's output folder before running it
#   QUICK=1       skip the slow tests: the MACE runs (local optimization, 1D bond scans), the whole
#                 2D PES suite
#   ASE=0         restrained_optimization: skip the ASE twins and the engine comparison
#   PYTHON=...    python executable (default: python)
#   DASHBOARD=0   do not update the dashboard
# A suite that fails does not stop the others. Exit code 0 only if every suite passed.
#
# Writes test/run_all_tests.log: the environment, each suite's SUMMARY block, and the
# overall table. The full details stay in each suite's own log.

cd "$(dirname "$0")" || exit 1
TEST_DIR="$(pwd)"
PKG_PARENT="$(cd "$TEST_DIR/../.." && pwd)"     # so an uninstalled package is importable
LOG="$TEST_DIR/run_all_tests.log"
PYTHON="${PYTHON:-python}"
export PYTHON CLEAN QUICK ASE DASHBOARD
LINE="================================================================================="
# between two suites: a loud separator, so the start of a suite is easy to find in the
# terminal and in the log
HASHES="#################################################################################"

ALL_SUITES="units batching charge_mult xyz_input smiles_input open_shell mlip_models qbc instantaneous_props solvation local_optimization restrained_optimization pes_scan_1d pes_scan_2d lcse mm_pocket binding score"
# runner script and log of each suite (plain functions: macOS ships bash 3.2, which has
# no associative arrays)
runner_of() {
  case "$1" in
    units)                   echo test_units.sh ;;
    batching)                echo test_batching.sh ;;
    xyz_input)               echo test_xyz.sh ;;
    charge_mult)             echo test_charge_mult.sh ;;
    smiles_input)            echo test_smiles.sh ;;
    open_shell)              echo test_open_shell.sh ;;
    mlip_models)             echo test_mlip.sh ;;
    qbc)                     echo test_qbc.sh ;;
    instantaneous_props)     echo test_instant.sh ;;
    solvation)               echo test_solvation.sh ;;
    local_optimization)      echo test_local_opt.sh ;;
    restrained_optimization) echo test_restrained_opt.sh ;;
    pes_scan_1d)             echo test_pes_1d.sh ;;
    pes_scan_2d)             echo test_pes_2d.sh ;;
    lcse)                    echo test_lcse.sh ;;
    mm_pocket)               echo test_mm_pocket.sh ;;
    binding)                 echo test_binding.sh ;;
    score)                   echo test_score.sh ;;
  esac
}
log_of() { r="$(runner_of "$1")"; [ -n "$r" ] && echo "${r%.sh}.log"; }
read -r -a SUITES_RUN <<< "${SUITES:-$ALL_SUITES}"

log() { printf '%s\n' "$*" | tee -a "$LOG"; }

: > "$LOG"
log "PERGAMONN: all test suites"
log "date          : $(date '+%Y-%m-%d %H:%M:%S %Z')"
log "host          : $(uname -sm)"
log "python        : $(command -v "$PYTHON")"
arch="$("$PYTHON" -c 'import platform; print(platform.machine())' 2>/dev/null)"
log "python arch   : ${arch:-unknown}"
if command -v pergamonn >/dev/null 2>&1; then
  log "pergamonn     : $(command -v pergamonn)"
else
  log "@ WARNING: the pergamonn command is not installed (pip install -e . in the package folder);"
  log "           the tests use python -m pergamonn instead"
fi
if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ] && [ "$arch" = "x86_64" ]; then
  log "@ WARNING: Apple-silicon Mac but an Intel (x86_64) Python: it runs under Rosetta and is"
  log "           much slower. Activate the native environment (mamba activate pergamonn)."
fi
log "suites        : ${SUITES_RUN[*]}"
log "settings      : CLEAN=${CLEAN:-0} QUICK=${QUICK:-0} ASE=${ASE:-1} DASHBOARD=${DASHBOARD:-1}"
log ""

# The MM / MD packages: --calc binding needs all of them, so the suites whose runner sets
# CALC=binding cannot run without them (bash install.sh --basic leaves the group out). A whole
# run skips those suites; a run that named one of them is an error, because somebody asked for
# it. missing_mm() is the one place that decides, shared with the command line.
mm_missing="$(PYTHONPATH="$PKG_PARENT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -c \
  'from pergamonn.utilities.environment import missing_mm; print(" ".join(missing_mm()))' \
  2>/dev/null)"
needs_mm() { grep -q '^CALC=binding' "$1" 2>/dev/null; }

declare -a ROWS
n_fail=0
n_skip=0
t_all=$(date +%s)
for suite in "${SUITES_RUN[@]}"; do
  runner="$(runner_of "$suite")"
  if [ -z "$runner" ]; then
    log "@ WARNING: unknown suite '$suite' (known: $ALL_SUITES)"
    ROWS+=("$(printf '%-6s %7s  %-26s %s' "FAIL" "-" "$suite" "unknown suite")")
    n_fail=$((n_fail + 1))
    continue
  fi
  if [ ! -f "$TEST_DIR/$suite/$runner" ]; then
    log "@ WARNING: $suite/$runner not found"
    ROWS+=("$(printf '%-6s %7s  %-26s %s' "FAIL" "-" "$suite" "runner not found")")
    n_fail=$((n_fail + 1))
    continue
  fi
  if [ -n "$mm_missing" ] && needs_mm "$TEST_DIR/$suite/$runner"; then
    if [ -n "${SUITES:-}" ]; then          # named by hand: say why, and fail
      log ""
      PYTHONPATH="$PKG_PARENT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -c \
        "from pergamonn.utilities.environment import missing_mm, mm_missing_text
print('@ ERROR: ' + mm_missing_text(missing_mm(), what=\"the test suite '$suite'\"))" | tee -a "$LOG"
      ROWS+=("$(printf '%-6s %7s  %-26s %s' "FAIL" "-" "$suite" "needs the MM / MD packages: $mm_missing")")
      n_fail=$((n_fail + 1))
      continue
    fi
    log ""
    log "SKIP  $suite: it needs the MM / MD packages, which this installation does not have"
    log "      (missing: $mm_missing; bash install.sh --basic leaves that group out)"
    ROWS+=("$(printf '%-6s %7s  %-26s %s' "SKIP" "-" "$suite" "needs the MM / MD packages ($mm_missing)")")
    n_skip=$((n_skip + 1))
    continue
  fi
  log ""
  log "$HASHES"
  log "#  SUITE $((${#ROWS[@]} + 1))/${#SUITES_RUN[@]}: $suite   ($runner, started $(date '+%H:%M:%S'))"
  log "$HASHES"
  log ""
  start=$(date +%s)
  bash "$TEST_DIR/$suite/$runner"          # the suite prints its own progress
  status=$?
  dt=$(( $(date +%s) - start ))
  slog="$TEST_DIR/$suite/$(log_of "$suite")"
  summary=""
  if [ -f "$slog" ]; then                  # the suite's SUMMARY block, for this log
    summary="$(awk '/^SUMMARY/{f=1} f' "$slog" | grep -v '^dashboard updated' )"
    printf '%s\n' "$summary" >> "$LOG"
  fi
  head_line="$(printf '%s\n' "$summary" | head -1 | sed 's/^SUMMARY *//')"
  if [ $status -eq 0 ]; then st="PASS"; else st="FAIL"; n_fail=$((n_fail + 1)); fi
  log "suite result  : $st (exit code $status, $dt s)"
  log ""
  ROWS+=("$(printf '%-6s %6ss  %-26s %s' "$st" "$dt" "$suite" "$head_line")")
done

log "$LINE"
log "ALL SUITES ($(( ${#ROWS[@]} - n_fail - n_skip ))/$(( ${#ROWS[@]} - n_skip )) passed$(
     [ $n_skip -gt 0 ] && printf ', %d skipped' "$n_skip"), total $(( $(date +%s) - t_all )) s)"
for r in "${ROWS[@]}"; do log "$r"; done
log ""
log "this log : $LOG"
log "details  : test/<suite>/<suite log>, dashboard: test/tests_dashboard.html"
[ $n_fail -eq 0 ]

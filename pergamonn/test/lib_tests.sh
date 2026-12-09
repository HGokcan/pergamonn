# Shared functions of the PERGAMONN test runners (sourced by every test/<suite>/test_*.sh).
#
# A runner sets, before sourcing this file:
#   SUITE_TITLE  title of the log, e.g. "PERGAMONN QBC tests"
#   CALC         pergamonn --calc type of its YAMLs (instant, opt, pes, lcse)
#   LOGNAME      log file name, e.g. test_qbc.log
# and then calls:
#   suite_start
#   run_step  NAME "description" CMD ...   a python step (self-test, result check, table)
#   run_yaml  YAML                         one pergamonn run; expect_error_*.yaml must stop
#                                          with "@ ERROR" (PASS), every other YAML must finish
#   skip_step NAME "reason"
#   suite_end                               SUMMARY block, dashboard, exit code
#
# Environment variables (all runners):
#   CLEAN=1       delete each test's output folder before running it
#   ONLY=pattern  run only the YAMLs matching the shell pattern (self-tests always run)
#   QUICK=1       skip the YAMLs a runner marks as slow (quick_skip)
#   PYTHON=...    python executable (default: python)
#   DASHBOARD=0   do not update the test dashboard (test/tests_dashboard.html)
# Written for bash 3.2 (macOS): no associative arrays.

ROOT="$(pwd)"
LOG="$ROOT/$LOGNAME"
SUMMARY_TSV="$ROOT/.last_run_summary.tsv"     # machine-readable summary for the dashboard
PYTHON="${PYTHON:-python}"
PKG="$(cd "$ROOT/../.." && pwd)"
# the folder that holds pergamonn/, for `python -m pergamonn` without an install
PKG_PARENT="$(cd "$PKG/.." && pwd)"
# the installed command (pip install -e ., environment.yml) when it runs this package;
# otherwise python -m pergamonn
if command -v pergamonn >/dev/null 2>&1; then PGN=(pergamonn)
else PGN=(env "PYTHONPATH=$PKG_PARENT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -m pergamonn); fi
LINE="================================================================================="

declare -a SUMMARY
declare -a RAN                   # YAML stems that ran and passed (for the result checks)
n_fail=0
n_skip=0

log()  { printf '%s\n' "$*" | tee -a "$LOG"; }
logq() { printf '%s\n' "$*" >> "$LOG"; }
row()  { printf '%-5s %6ss  %s' "$1" "$2" "$3"; }
yaml_get() {
  "$PYTHON" -c "import sys, yaml; c = yaml.safe_load(open(sys.argv[1])) or {}; print(c.get(sys.argv[2]) or '')" "$1" "$2"
}
# The output folder of a YAML, resolved exactly as every --calc resolves it
# (pergamonn/utilities/paths.py): out_path/out_dir, with the folder of the YAML and its stem as
# the defaults. An absolute out_dir or out_path wins.
out_dir_of() {
  local yaml="$1" base stem op od
  base="$(cd "$(dirname "$yaml")" && pwd)"
  stem="$(basename "$yaml" .yaml)"
  op="$(yaml_get "$yaml" out_path)"
  od="$(yaml_get "$yaml" out_dir)"
  [ -z "$od" ] && od="$stem"
  case "$od" in /*) printf '%s' "$od"; return ;; esac
  case "$op" in
    '') printf '%s/%s' "$base" "$od" ;;
    /*) printf '%s/%s' "$op" "$od" ;;
    *)  printf '%s/%s/%s' "$base" "$op" "$od" ;;
  esac
}
collapse() {          # repeated identical lines (e.g. library warnings) shown once
  awk '{ if ($0 == prev) { n++ } else { if (n) print "    (previous line repeated " n " more times)"; print; n = 0 }; prev = $0 }
       END { if (n) print "    (previous line repeated " n " more times)" }'
}
# title of a step: one ==== line above it in the log file (the dashboard splits the log into
# steps there); the terminal shows the title line alone
title() { logq "$LINE"; log "$1"; }
record() {            # status seconds item extra
  SUMMARY+=("$(row "$1" "$2" "$3")")
  printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" >> "$SUMMARY_TSV"
}

suite_start() {
  # A runner started by hand on an installation without the MM / MD packages: say why and
  # stop. A whole run never gets here, run_all_tests.sh skips those suites before this point.
  if [ "${CALC:-}" = binding ]; then
    local gone
    gone="$(env "PYTHONPATH=$PKG_PARENT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -c \
      'from pergamonn.utilities.environment import missing_mm; print(" ".join(missing_mm()))' \
      2>/dev/null)"
    if [ -n "$gone" ]; then
      env "PYTHONPATH=$PKG_PARENT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -c \
        "from pergamonn.utilities.environment import missing_mm, mm_missing_text
print('@ ERROR: ' + mm_missing_text(missing_mm(), what='this test suite'))"
      exit 2
    fi
  fi
  : > "$LOG"
  : > "$SUMMARY_TSV"
  title "$SUITE_TITLE"
  logq "date          : $(date '+%Y-%m-%d %H:%M:%S %Z')"
  logq "host          : $(uname -a)"
  logq "test folder   : $ROOT"
  logq "pergamonn     : ${PGN[*]}"
  logq "python        : $(command -v "$PYTHON")"
  "$PYTHON" - >> "$LOG" 2>&1 <<'EOF'
import sys, platform
print(f"python ver    : {sys.version.split()[0]} ({platform.machine()})")
def ver(name, mod):
    try:
        m = __import__(mod)
        print(f"{name:<14}: {getattr(m, '__version__', 'installed')}")
    except Exception as err:
        print(f"{name:<14}: NOT AVAILABLE ({err.__class__.__name__}: {err})")
for n, m in (("torch", "torch"), ("aimnet", "aimnet"), ("mace-torch", "mace"), ("torchani", "torchani"),
             ("numpy", "numpy"), ("rdkit", "rdkit"), ("ase", "ase"), ("pyyaml", "yaml")):
    ver(n, m)
EOF
  logq "CLEAN         : ${CLEAN:-0}"
  logq "ONLY          : ${ONLY:-(all)}"
  logq "QUICK         : ${QUICK:-0}"
  logq ""
  T_ALL=$(date +%s)
}

skip_step() {
  title "TEST: $1"
  logq "step          : $1"
  log "result        : SKIP ($2)"
  record "SKIP" "0" "$1" "$2"
  n_skip=$((n_skip + 1))
}

run_step() {          # NAME "description" CMD ...
  local name="$1" what="$2"; shift 2
  title "$name: $what"
  logq "step          : $name"
  local start out status dt st
  start=$(date +%s)
  out="$("$@" 2>&1)"; status=$?
  dt=$(( $(date +%s) - start ))
  printf '%s\n' "$out" | collapse >> "$LOG"
  printf '%s\n' "$out" | grep '  FAIL ' || true          # failed checks also on the terminal
  if [ $status -eq 0 ]; then st="PASS"; else st="FAIL"; n_fail=$((n_fail + 1)); fi
  local sumline
  sumline="$(printf '%s\n' "$out" | grep '^SUMMARY:' | sed 's/^SUMMARY: //')"
  log "result        : $st (exit code $status, $dt s) ${sumline}"
  record "$st" "$dt" "$name" "${sumline:-$what}"
}

is_quick_skip() {     # runners define quick_skip YAML (return 0 = skip with QUICK=1)
  [ "${QUICK:-0}" = "1" ] && type quick_skip >/dev/null 2>&1 && quick_skip "$1"
}

run_yaml() {                 # YAML [CALC]   (CALC defaults to the suite's $CALC)
  local yaml="$1" calc="${2:-$CALC}" savedir testlog start out status dt result extra
  if [ -n "$ONLY" ]; then
    # shellcheck disable=SC2254
    case "$yaml" in $ONLY) ;; *) return 0 ;; esac
  fi
  if is_quick_skip "$yaml"; then skip_step "$yaml" "slow test, skipped with QUICK=1"; return 0; fi
  savedir="$(out_dir_of "$yaml")"
  testlog="$(yaml_get "$yaml" logfile)"
  title "TEST: $yaml"
  logq "step          : $yaml"
  logq "command       : ${PGN[*]} --calc $calc --config $yaml"
  if [ "${CLEAN:-0}" = "1" ] && [ -n "$savedir" ] && [ -d "$savedir" ]; then
    rm -rf -- "$savedir" && logq "cleaned       : removed old $savedir/"
  fi
  logq "--- settings ($yaml, comment lines removed) ---"
  grep -v '^[[:space:]]*#' "$yaml" | grep -v '^[[:space:]]*$' >> "$LOG"
  logq "started       : $(date '+%H:%M:%S')"
  start=$(date +%s)
  out="$("${PGN[@]}" --calc "$calc" --config "$yaml" 2>&1)"; status=$?
  dt=$(( $(date +%s) - start ))
  case "$yaml" in
    expect_error_*)
      local err
      err="$(printf '%s\n' "$out" | grep -m1 '@ ERROR')"
      if [ $status -ne 0 ] && [ -n "$err" ]; then
        result="PASS"; extra="expected error: ${err#@ ERROR: }"
        log "result        : PASS (expected error; exit code $status: $err)"
      else
        result="FAIL"; n_fail=$((n_fail + 1)); extra="expected an @ ERROR stop, got exit code $status"
        log "result        : FAIL ($extra)"
      fi ;;
    *)
      if [ $status -eq 0 ]; then
        result="PASS"; RAN+=("${yaml%.yaml}"); extra="$dt s"
      else
        result="FAIL"; n_fail=$((n_fail + 1)); extra="exit code $status"
      fi
      log "result        : $result (exit code $status, $dt s)" ;;
  esac
  logq "--- terminal output / errors ---"
  if [ -n "$out" ]; then printf '%s\n' "$out" | collapse >> "$LOG"; else logq "(none)"; fi
  logq "--- test log: ${savedir:+$savedir/}$testlog ---"
  if [ -n "$testlog" ] && [ -f "${savedir:+$savedir/}$testlog" ]; then
    collapse < "${savedir:+$savedir/}$testlog" >> "$LOG"
  else
    logq "(not found)"
  fi
  logq "--- output files ---"
  if [ -n "$savedir" ] && [ -d "$savedir" ]; then
    (cd "$savedir" && find . -type f | sed 's|^\./|  |' | sort) >> "$LOG"
  fi
  logq ""
  record "$result" "$dt" "$yaml" "$extra"
}

run_checks() {        # result checks (check_results.py) of the YAMLs that ran: [CALC [YAML ...]]
  local calc="${1:-$CALC}"
  shift 2>/dev/null || true
  local tests=("$@")
  [ ${#tests[@]} -gt 0 ] || tests=("${RAN[@]}")
  if [ ${#tests[@]} -gt 0 ]; then
    run_step "check_results.py" "results of the tests that ran" \
      "$PYTHON" "$ROOT/../check_results.py" --calc "$calc" --tests "${tests[@]}"
  fi
}

suite_end() {
  local n_run=$(( ${#SUMMARY[@]} - n_skip ))
  logq "$LINE"
  log "SUMMARY ($(( n_run - n_fail ))/$n_run passed, $n_skip skipped, total $(( $(date +%s) - T_ALL )) s)"
  log "$(printf '%-5s %7s  %s' "" "time" "step")"
  local s
  for s in "${SUMMARY[@]}"; do log "$s"; done
  log ""
  log "full log: $LOG"
  if [ "${DASHBOARD:-1}" = "1" ]; then
    local dash_out dash_status
    dash_out="$("$PYTHON" "$ROOT/../dashboard.py" "$ROOT" --summary "$SUMMARY_TSV" --runlog "$LOG" 2>&1)"
    dash_status=$?
    log "$dash_out"
    [ $dash_status -eq 0 ] || log "warning: the dashboard could not be updated (exit code $dash_status)"
  fi
  [ $n_fail -eq 0 ]
}

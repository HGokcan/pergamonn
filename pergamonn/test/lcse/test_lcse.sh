#!/usr/bin/env bash
# Run the ligand conformational strain energy tests (--calc lcse) and write ONE
# combined log: test_lcse.log
#
# Usage (from anywhere):
#   bash test_lcse.sh
#
# Environment variables:
#   CLEAN=1       delete each test's output folder before running it
#   ONLY=pattern  run only the YAMLs matching the shell pattern, e.g. ONLY='global_*'
#                 (the self-test always runs)
#   QUICK=1       accepted (no LCSE test is skipped: they are all short)
#   PYTHON=...    python executable (default: python)
#   DASHBOARD=0   do not update the test dashboard (test/tests_dashboard.html)
#
# Steps
#   1. self_test_lcse.py: settings (the CPCM-model rule and cpcm_model: True among them),
#      structure / stereo checks, RDKit conformers, early removal per molecule, properties,
#      open-shell input dropped (no AIMNet model)
#   2. every *.yaml in this folder with: pergamonn --calc lcse --config <yaml>
#      (the installed command; python ../../cli.py when it is not installed)
#        local_lig_test             local LCSE of 4 ligands
#        global_rdkit_lig_test      global LCSE of 4 ligands, RDKit conformers
#        bad_inputs_local           nothing dropped: unreadable / no-hydrogen entries reported
#        expect_warning_gas_model   PASS when the run finishes with the solvent-model warning
#        expect_error_gas_model_name a gas-phase model_name: LCSE needs a CPCM model
#        expect_error_*             PASS when pergamonn stops with "@ ERROR"
#   3. check_lcse_results.py: nothing dropped, convergence, torsions held, global >= local,
#      shared global minima, structure files, NTM_2B7N_B_1002 LCSE 1.31 kcal/mol
#   4. summary: PASS/FAIL (exit code), ligands computed, time

cd "$(dirname "$0")" || exit 1
ROOT="$(pwd)"
LOG="$ROOT/test_lcse.log"
SUMMARY_TSV="$ROOT/.last_run_summary.tsv"   # machine-readable summary for the dashboard
PYTHON="${PYTHON:-python}"
PKG="$(cd ../.. && pwd)"
# the folder that holds pergamonn/, for `python -m pergamonn` without an install
PKG_PARENT="$(cd "$PKG/.." && pwd)"
if command -v pergamonn >/dev/null 2>&1; then PGN=(pergamonn)
else PGN=(env "PYTHONPATH=$PKG_PARENT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -m pergamonn); fi

LINE="================================================================================="
log()  { printf '%s\n' "$*" | tee -a "$LOG"; }
logq() { printf '%s\n' "$*" >> "$LOG"; }

yaml_get() {
  "$PYTHON" -c "import sys, yaml; c = yaml.safe_load(open(sys.argv[1])) or {}; print(c.get(sys.argv[2]) or '')" "$1" "$2"
}
# The output folder of a YAML, resolved exactly as every --calc resolves it
# (pergamonn/utilities/paths.py): out_path/out_dir, with the folder of the YAML and its stem as
# the defaults. This runner does not source ../lib_tests.sh, so it carries its own copy.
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
pickle_stats() {      # "<computed>/<ligands><TAB><ligands with errors>" of an LCSE results pickle
  "$PYTHON" -c '
import pickle, sys
with open(sys.argv[1], "rb") as fh:
    d = pickle.load(fh)
d = {k: v for k, v in d.items() if k != "timings"}
ligs = [l for f in d.values() for l in f.values()]
ok = sum(1 for l in ligs if l.get("lcse_local_kcal") is not None)
bad = sum(1 for l in ligs if l.get("errors"))
print(f"{ok}/{len(ligs)}\t{bad}")
' "$1" 2>/dev/null || printf -- '-\t-\n'
}
collapse() {          # collapse repeated identical lines (e.g. Intel MKL warnings)
  awk '{ if ($0 == prev) { n++ } else { if (n) print "    (previous line repeated " n " more times)"; print; n = 0 }; prev = $0 }
       END { if (n) print "    (previous line repeated " n " more times)" }'
}

# ---------------------------------------------------------------------------
: > "$LOG"
: > "$SUMMARY_TSV"
logq "$LINE"
log "PERGAMONN LCSE (ligand conformational strain energy) tests"
logq "date          : $(date '+%Y-%m-%d %H:%M:%S %Z')"
logq "host          : $(uname -a)"
logq "test folder   : $ROOT"
logq "pergamonn     : ${PGN[*]}"
logq "python        : $(command -v "$PYTHON")"
"$PYTHON" - >> "$LOG" 2>&1 <<'EOF'
import sys, platform
print(f"python ver    : {sys.version.split()[0]} ({platform.machine()})")
def ver(name, get):
    try: print(f"{name:<14}: {get()}")
    except Exception as err: print(f"{name:<14}: NOT AVAILABLE ({err.__class__.__name__}: {err})")
ver("torch", lambda: __import__("torch").__version__)
ver("numpy", lambda: __import__("numpy").__version__)
ver("rdkit", lambda: __import__("rdkit").__version__)
ver("pyyaml", lambda: __import__("yaml").__version__)
EOF
logq "CLEAN         : ${CLEAN:-0}"
logq "ONLY          : ${ONLY:-(all)}"
logq "QUICK         : ${QUICK:-0}"
logq ""

declare -a SUMMARY
declare -a RAN
n_fail=0
n_skip=0
t_all=$(date +%s)
row() { printf '%-5s %5ss  %-9s %-7s %s' "$1" "$2" "$3" "$4" "$5"; }

# 1. self-test ---------------------------------------------------------------
logq "$LINE"
log "SELF-TEST: LCSE building blocks (no AIMNet model)"
logq "step          : self_test_lcse.py"
start=$(date +%s)
out="$("$PYTHON" self_test_lcse.py 2>&1)"; status=$?
dt=$(( $(date +%s) - start ))
printf '%s\n' "$out" | collapse >> "$LOG"
if [ $status -eq 0 ]; then st="PASS"; else st="FAIL"; n_fail=$((n_fail + 1)); fi
log "result        : $st (exit code $status, $dt s)"
SUMMARY+=("$(row "$st" "$dt" "-" "-" "self_test_lcse.py")")
printf '%s\t%s\t%s\t%s\n' "$st" "$dt" "self_test_lcse.py" "settings, structure/stereo checks, conformers, early removal, properties" >> "$SUMMARY_TSV"

# 2. tests -------------------------------------------------------------------
for yaml in *.yaml; do
  case "$yaml" in ${ONLY:-*}) ;; *) continue ;; esac
  name="${yaml%.yaml}"
  logq "$LINE"
  log "TEST: $yaml"
  logq "step          : $yaml"
  why=""
  if [ -n "$why" ]; then
    log "result        : SKIP ($why)"
    logq ""
    SUMMARY+=("$(row "SKIP" "0" "-" "-" "$yaml")")
    printf '%s\t%s\t%s\t%s\n' "SKIP" "0" "$yaml" "$why" >> "$SUMMARY_TSV"
    n_skip=$((n_skip + 1))
    continue
  fi
  savedir="$(out_dir_of "$yaml")"; results="$(yaml_get "$yaml" pickle_out)"; tl="$(yaml_get "$yaml" logfile)"
  logq "command       : ${PGN[*]} --calc lcse --config $yaml"
  if [ "${CLEAN:-0}" = "1" ] && [ -n "$savedir" ] && [ -d "$savedir" ]; then
    rm -rf -- "$savedir" && logq "cleaned       : removed old $savedir/"
  fi
  logq "--- settings ($yaml, comment lines removed) ---"
  grep -v '^[[:space:]]*#' "$yaml" | grep -v '^[[:space:]]*$' >> "$LOG"
  start=$(date +%s)
  logq "started       : $(date '+%H:%M:%S')"
  out="$("${PGN[@]}" --calc lcse --config "$yaml" 2>&1)"; status=$?
  dt=$(( $(date +%s) - start ))
  comp="-"; nerr="-"
  testlog=""
  [ -n "$tl" ] && [ -f "${savedir:-.}/$tl" ] && testlog="$(cat "${savedir:-.}/$tl")"
  if [ "${name#expect_error_}" != "$name" ]; then
    err_line="$(printf '%s\n%s\n' "$out" "$testlog" | grep -m1 '@ ERROR')"
    if [ $status -ne 0 ] && [ -n "$err_line" ]; then result="PASS"; else result="FAIL"; n_fail=$((n_fail + 1)); fi
    extra="expected error; exit code $status: ${err_line:-no @ ERROR message}"
    log "result        : $result ($extra)"
  else
    if [ -f "${savedir:-.}/$results" ]; then
      stats="$(pickle_stats "${savedir:-.}/$results")"
      comp="${stats%%$'\t'*}"; nerr="${stats#*$'\t'}"
    fi
    if [ $status -eq 0 ]; then result="PASS"; else result="FAIL"; fi
    extra="ligands computed $comp, with errors $nerr"
    if [ "${name#expect_warning_}" != "$name" ]; then
      if printf '%s\n%s\n' "$out" "$testlog" | grep -q 'Auto3D'; then
        extra="$extra; solvent-model warning printed"
      else
        result="FAIL"; extra="$extra; solvent-model warning NOT printed"
      fi
    fi
    [ "$result" = "FAIL" ] && n_fail=$((n_fail + 1))
    [ $status -eq 0 ] && RAN+=("$name")
    log "result        : $result (exit code $status, ${dt} s, $extra)"
  fi
  logq "--- terminal output / errors ---"
  if [ -n "$out" ]; then printf '%s\n' "$out" | collapse >> "$LOG"; else logq "(none)"; fi
  logq "--- test log: ${savedir:-.}/$tl ---"
  if [ -n "$testlog" ]; then printf '%s\n' "$testlog" | collapse >> "$LOG"; else logq "(not found)"; fi
  logq "--- output files ---"
  if [ -n "$savedir" ] && [ -d "$savedir" ]; then (cd "$savedir" && find . -type f | sort | sed 's|^\./|  |') >> "$LOG"; fi
  logq ""
  SUMMARY+=("$(row "$result" "$dt" "$comp" "$nerr" "$yaml")")
  printf '%s\t%s\t%s\t%s\n' "$result" "$dt" "$yaml" "$extra" >> "$SUMMARY_TSV"
done

# 3. result checks ---------------------------------------------------------------
if [ ${#RAN[@]} -gt 0 ]; then
  logq "$LINE"
  log "CHECKS: results of the tests that ran"
  logq "step          : check_lcse_results.py"
  start=$(date +%s)
  out="$("$PYTHON" check_lcse_results.py --tests "${RAN[@]}" 2>&1)"; status=$?
  dt=$(( $(date +%s) - start ))
  printf '%s\n' "$out" >> "$LOG"
  printf '%s\n' "$out" | grep '  FAIL ' || true          # failed checks also on the terminal
  if [ $status -eq 0 ]; then st="PASS"; else st="FAIL"; n_fail=$((n_fail + 1)); fi
  sumline="$(printf '%s\n' "$out" | grep '^SUMMARY:' | sed 's/^SUMMARY: //')"
  log "result        : $st (exit code $status) ${sumline}"
  SUMMARY+=("$(row "$st" "$dt" "-" "-" "check_lcse_results.py")")
  printf '%s\t%s\t%s\t%s\n' "$st" "$dt" "check_lcse_results.py" "${sumline:-no results}" >> "$SUMMARY_TSV"
fi

# 4. summary -------------------------------------------------------------------
n_run=$(( ${#SUMMARY[@]} - n_skip ))
logq "$LINE"
log "SUMMARY ($(( n_run - n_fail ))/$n_run passed, $n_skip skipped, total $(( $(date +%s) - t_all )) s)"
log "$(printf '%-5s %6s  %-9s %-7s %s' "" "time" "computed" "errors" "test")"
for s in "${SUMMARY[@]}"; do log "$s"; done
log ""
log "full log: $LOG"

# dashboard ---------------------------------------------------------------------
if [ "${DASHBOARD:-1}" = "1" ]; then
  dash_out="$("$PYTHON" ../dashboard.py "$ROOT" --summary "$SUMMARY_TSV" --runlog "$LOG" 2>&1)"
  dash_status=$?
  log "$dash_out"
  [ $dash_status -eq 0 ] || log "warning: the dashboard could not be updated (exit code $dash_status)"
fi
[ $n_fail -eq 0 ]

#!/usr/bin/env bash
# Stage-1 machine tests: gates A-C of the Stage-1/2 review (workflows/results/23_stage12_build/review.md, section 3, "Order of machine
# tests"). Written 2026-12-18 by the integrator; NOT YET RUN ANYWHERE. Run it on the rented machine only (SUMO 1.24 with libsumo, gcc,
# Python 3.12), from the repository root that holds cloud_integration/:
#
#     cd /workspace/RD2002-exp && bash cloud_integration/run_stage1_tests.sh [--from A|B|C] [--workers 16] [--overwrite]
#
# It stops at the first failed gate and always writes $REPORT_DIR/report.md, with every step's log, gate_b.json, c_tests_info*.json,
# tests_c_tod.json and jobs/*.json beside it. Every invocation gets its own REPORT_DIR (default $REPORT_ROOT/<UTC time>_from_<gate>,
# REPORT_ROOT default /workspace/out/stage1_tests), so a rerun (e.g. --from B) never erases an earlier record; a REPORT_DIR given by hand
# that already holds report.md is refused unless --overwrite is given (checker 24, finding 3). Environment: REPORT_ROOT, REPORT_DIR,
# ANALYSIS_DIR (the folder of jobs_stage1.py and test_stats_c.py; default <root>/analysis/campaign_c), PY (default "python -u"),
# RUN_NOLINK (1: train the five no-link models on the GPU during gate C and test them; default 1 if nvidia-smi works, else 0).
#
# Upload (gate A0 checks it): no __pycache__ and no run results, e.g. on the workstation
#     tar --exclude=__pycache__ --exclude='results/campaign/*.jsonl' -czf stage1.tgz cloud_integration analysis/campaign_c ...
# and results/campaign/models/general_s0..4.pth (from vast_results/campaign_a/final/out/models) for the matched with-link arm.
#
# Gate A (no SUMO): upload hygiene, fingerprints of the protected files, SUMO 1.24 and gcc present; tests_planner_cap.py (P2's gate:
#   "3000 of 3000; largest cost difference: 0.0" for plan and plan_multi); tests_campaign_c.py (grammar, guards, run classes);
#   tests_selfcontrol.py; c_tod.py selftest; c_tests_info.py
#   --parts pure routes; tests_stage2_networks.py --local; test_stats_c.py --quick; the Stage-1 round-1 and smoke job lists written and
#   every arm parsed by campaign_c (jobs_stage1.py tune / smoke).
# Gate B (SUMO): campaign_c against campaign B bit for bit on flows (stage1_gates.py identity): none/h25/w1/aydt2 base x55 101 =
#   18.578069918358803 s; Stage 0's /g70 none, shared, compact and truth arms on base x100 101 (stage1_identity_refs.json, from
#   vast_results/stage0/s0_grid.jsonl); fixed:/coord:/act: through c_pedestrians.run_plain = standard.run_plain.
# Gate C (SUMO): c_tests_info.py --parts identity fidelity cv timing (the oracle's identity bitwise, fork fidelity max_abs 0; the timing
#   ratio sets the oracle budget, reported); tests_policies_sumo.py; tests_c_tod.py; with RUN_NOLINK=1 the five no-link trainings
#   (started in the background at the start of gate C) and c_tests_info.py --parts nolink.
set -u -o pipefail

FROM=A
WORKERS=16
OVERWRITE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --from) FROM="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --overwrite) OVERWRITE=1; shift ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
done
case "$FROM" in A|B|C) ;; *) echo "--from A, B or C"; exit 2 ;; esac

[ -f /workspace/env.sh ] && source /workspace/env.sh
ROOT="$(pwd)"
CODE="$ROOT/cloud_integration"
[ -f "$CODE/campaign_c.py" ] || { echo "run from the repository root (cloud_integration/campaign_c.py not found under $ROOT)"; exit 2; }
ANALYSIS_DIR="${ANALYSIS_DIR:-$ROOT/analysis/campaign_c}"
REPORT_ROOT="${REPORT_ROOT:-/workspace/out/stage1_tests}"
REPORT_DIR="${REPORT_DIR:-$REPORT_ROOT/$(date -u '+%Y%m%d_%H%M%S')_from_$FROM}"   # one folder per invocation (checker 24, finding 3)
if [ -e "$REPORT_DIR/report.md" ] && [ "$OVERWRITE" != 1 ]; then
  echo "$REPORT_DIR/report.md exists: give another REPORT_DIR (or none: a new folder per run), or --overwrite"; exit 2
fi
PY="${PY:-python -u}"
export LIBSUMO_AS_TRACI="${LIBSUMO_AS_TRACI:-1}"      # fork-mode rollouts need libsumo (c_oracle.py)
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-/tmp/stage1_pycache}"   # no __pycache__ in the code folders
export CLOUD_INTEGRATION="$CODE"
if [ -z "${RUN_NOLINK:-}" ]; then
  if nvidia-smi > /dev/null 2>&1; then RUN_NOLINK=1; else RUN_NOLINK=0; fi
fi
mkdir -p "$REPORT_DIR"
REPORT_DIR="$(cd "$REPORT_DIR" && pwd)"     # absolute: several steps run inside "cd $CODE"
REPORT="$REPORT_DIR/report.md"
{
  echo "# Stage-1 machine tests, $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  echo
  echo "Host $(hostname); root $ROOT; workers $WORKERS; from gate $FROM; LIBSUMO_AS_TRACI=$LIBSUMO_AS_TRACI; RUN_NOLINK=$RUN_NOLINK"
  echo "Report folder (this invocation only): $REPORT_DIR"
  echo
} > "$REPORT"
echo "report: $REPORT"

log() { echo "$*" | tee -a "$REPORT"; }

finish() {   # finish <exit code> <message>
  log ""
  log "**$2**"
  log ""
  log "Finished $(date -u '+%Y-%m-%d %H:%M:%S UTC'). Logs: $REPORT_DIR/*.log"
  exit "$1"
}

# step <name> <command...>: runs the command with its output in <name>.log; FAIL stops the script
step() {
  local name="$1"; shift
  local t0=$(date +%s)
  if "$@" > "$REPORT_DIR/$name.log" 2>&1; then
    log "- PASS $name ($(( $(date +%s) - t0 )) s)"
  else
    local code=$?
    log "- FAIL $name (exit code $code, $(( $(date +%s) - t0 )) s); last lines of $name.log:"
    log '```'
    tail -n 25 "$REPORT_DIR/$name.log" | tee -a "$REPORT"
    log '```'
    finish 1 "STOPPED at $name"
  fi
}

# expect <name> <extended regex> [count]: the log of step <name> must hold the pattern (at least <count> times)
expect() {
  local n
  n=$(grep -E -c "$2" "$REPORT_DIR/$1.log" || true)
  if [ "$n" -ge "${3:-1}" ]; then
    log "  - found in $1.log: $2"
  else
    log "- FAIL $1: the log lacks \"$2\" (found $n, need ${3:-1})"
    finish 1 "STOPPED at $1 (expected output missing)"
  fi
}

gate_a() {
  log ""
  log "## Gate A: upload, pure and C tests"
  # A0 upload hygiene and the code that runs
  local caches results
  caches=$(find "$ROOT" -name __pycache__ -type d -not -path "*/site-packages/*" 2>/dev/null | head -5)
  results=$(find "$CODE/results/campaign" -maxdepth 1 -name "*.jsonl" 2>/dev/null | head -5)
  if [ -n "$caches" ] || [ -n "$results" ]; then
    log "- FAIL A0 upload: __pycache__ or run results came with the upload (re-upload with tar --exclude=__pycache__ and without results/campaign/*.jsonl):"
    log "  $caches $results"
    finish 1 "STOPPED at A0"
  fi
  local bad=0
  while read -r want file; do
    got=$(sha256sum "$CODE/$file" 2>/dev/null | cut -c1-16)
    if [ "$got" != "$want" ]; then log "  - fingerprint differs: $file ($got, expected $want)"; bad=1; fi
  done <<'EOF'
130be931280b02c0 campaign.py
469581d6e0a5739b campaign_b.py
b6ef29a1cfc7e682 network_sim.py
df9c7a383d0d60e3 planners.py
e3f3cc8752e1b40b planner.c
c57086a888f0596b shared_plans.py
fe160918a9f47145 standard.py
559c5e0699e4e974 schedule_driven.py
effcb10aed99f176 schic.c
e289d442ade5a172 forecasters.py
c2cf825a1f8c776d extra_forecasters.py
9430da99fdcb0dba scenarios.py
d6cca5b69374a787 generalization_arterial.py
ba8a085b590c2faa pressure_controller.py
c4c7360dcd220358 lookahead.py
b11083e85ade48c1 chronos2_forecaster.py
dd82cca14add591d kpis.py
495c8c5cf1af18f4 traffic_features.py
89b3f88b2878ce76 train_visu_arterial.py
EOF
  [ "$bad" = 0 ] || finish 1 "STOPPED at A0: a protected file differs from its campaign-B fingerprint"
  log "- PASS A0 upload clean; 19 protected files have their campaign-B fingerprints"
  for f in campaign_c.py tests_campaign_c.py stage1_gates.py stage1_identity_refs.json c_routes.py c_oracle.py c_connected.py c_isolated.py c_pedestrians.py \
           c_networks.py c_tod.py c_selfcontrol.py planners_cap.py planner_cap.c c_tests_info.py tests_policies_sumo.py tests_c_tod.py \
           tests_planner_cap.py tests_selfcontrol.py tests_stage2_networks.py models/visu_arterial_general.pth; do
    [ -f "$CODE/$f" ] || finish 1 "STOPPED at A0: $CODE/$f is missing"
  done
  for f in jobs_stage1.py stats_c.py test_stats_c.py fake_runs_c.py; do
    [ -f "$ANALYSIS_DIR/$f" ] || finish 1 "STOPPED at A0: $ANALYSIS_DIR/$f is missing (set ANALYSIS_DIR)"
  done
  local missing=""
  for s in 0 1 2 3 4; do [ -f "$CODE/results/campaign/models/general_s$s.pth" ] || missing="$missing general_s$s"; done
  [ -z "$missing" ] && log "- INFO general_s0..4.pth present" || log "- INFO missing:$missing (needed by the matched with-link arm general_s<k> before the Stage-1 smoke run; not by gates A-C)"
  local sumo_v
  sumo_v=$(sumo --version 2>/dev/null | head -1)
  case "$sumo_v" in *1.24*|*1_24*) log "- PASS SUMO: $sumo_v" ;; *) finish 1 "STOPPED at A0: SUMO 1.24 needed, found '$sumo_v'" ;; esac
  command -v gcc > /dev/null || finish 1 "STOPPED at A0: gcc not found"
  log "- INFO $(python --version 2>&1); gcc $(gcc -dumpversion)"

  ( cd "$CODE" && step A1_tests_planner_cap $PY tests_planner_cap.py ) || exit 1
  expect A1_tests_planner_cap "2a plan: +identical decisions: 3000 of 3000; largest cost difference: 0\.0$"
  expect A1_tests_planner_cap "2a plan_multi: +identical decisions and planned changes: 3000 of 3000; largest cost difference: 0\.0$"
  expect A1_tests_planner_cap "^ALL [0-9]+ CHECKS PASSED$"
  ( cd "$CODE" && step A1b_tests_campaign_c $PY tests_campaign_c.py ) || exit 1
  expect A1b_tests_campaign_c "^ALL [0-9]+ CHECKS PASSED$"
  ( cd "$CODE" && step A2_tests_selfcontrol $PY tests_selfcontrol.py ) || exit 1
  expect A2_tests_selfcontrol "^ALL [0-9]+ CHECKS PASSED$"
  ( cd "$CODE" && step A3_c_tod_selftest $PY c_tod.py selftest ) || exit 1
  expect A3_c_tod_selftest "^selftest: [0-9]+ groups of checks passed$"
  step A4_c_tests_info_pure $PY "$CODE/c_tests_info.py" --parts pure routes --report "$REPORT_DIR/c_tests_info_pure.json"
  expect A4_c_tests_info_pure " 0 failed"
  step A5_tests_stage2_local $PY "$CODE/tests_stage2_networks.py" --local
  expect A5_tests_stage2_local " passed, 0 failed$"
  ( cd "$ANALYSIS_DIR" && step A6_test_stats_c $PY test_stats_c.py --quick ) || exit 1
  expect A6_test_stats_c "^all checks passed"
  mkdir -p "$REPORT_DIR/jobs"
  step A7_jobs_stage1_round1 $PY "$ANALYSIS_DIR/jobs_stage1.py" tune "$REPORT_DIR/jobs" --code "$CODE"
  step A7_jobs_stage1_smoke $PY "$ANALYSIS_DIR/jobs_stage1.py" smoke "$REPORT_DIR/jobs" --code "$CODE"
  step A7_campaign_c_check $PY "$CODE/campaign_c.py" --check --jobs "$REPORT_DIR/jobs/tune_stage1_r1.json"
  log "  - $(tail -n 1 "$REPORT_DIR/A7_jobs_stage1_round1.log")"
}

gate_b() {
  log ""
  log "## Gate B: campaign_c against campaign B, bit for bit, on flows"
  step B_identity $PY "$CODE/stage1_gates.py" identity --workers "$WORKERS" --report "$REPORT_DIR/gate_b.json"
  log "  - $(tail -n 1 "$REPORT_DIR/B_identity.log")"
}

gate_c() {
  log ""
  log "## Gate C: SUMO component tests through campaign_c"
  local M="$CODE/results/campaign/models" D="$CODE/training_data" F="arrivals,far,zone_cars,zone_queue,green,travel_time" trained=0
  if [ "$RUN_NOLINK" = 1 ]; then
    mkdir -p "$M"
    for s in 0 1 2 3 4; do
      [ -f "$M/nolink_s$s.pth" ] || ( $PY "$CODE/train_visu_arterial.py" --device cuda --seed $s --data "$D/visu_arterial_general.npz" --features "$F" \
          --out "$M/nolink_s$s.tmp" > "$REPORT_DIR/C4_train_nolink_s$s.log" 2>&1 && mv "$M/nolink_s$s.tmp" "$M/nolink_s$s.pth" ) &
    done
    trained=1
    log "- INFO the five no-link trainings started in the background (c_nolink.md)"
  else
    log "- SKIP no-link trainings (no GPU or RUN_NOLINK=0); run them later: c_nolink.md, then c_tests_info.py --parts nolink"
  fi
  step C1_c_tests_info $PY "$CODE/c_tests_info.py" --parts identity fidelity cv timing --workers "$WORKERS" --report "$REPORT_DIR/c_tests_info.json"
  expect C1_c_tests_info " 0 failed"
  log "  - oracle timing (sets the oracle budget of Stage 1; the plan budgets 13x, worst case 30x):"
  grep -E "^(PASS|FAIL|INFO) +timing" "$REPORT_DIR/C1_c_tests_info.log" | cut -c1-400 | sed 's/^/    /' | tee -a "$REPORT"
  ( cd "$CODE" && step C2_tests_policies_sumo $PY tests_policies_sumo.py ) || exit 1
  expect C2_tests_policies_sumo "^ALL SUMO CHECKS PASSED$"
  ( cd "$CODE" && step C3_tests_c_tod $PY tests_c_tod.py --report "$REPORT_DIR/tests_c_tod.json" ) || exit 1
  expect C3_tests_c_tod "^ALL PASSED"
  if [ "$trained" = 1 ]; then
    wait
    local have=0
    for s in 0 1 2 3 4; do [ -f "$M/nolink_s$s.pth" ] && have=$((have + 1)); done
    [ "$have" = 5 ] || finish 1 "STOPPED at C4: $have of 5 no-link models trained (logs C4_train_nolink_s*.log)"
    step C4_nolink $PY "$CODE/c_tests_info.py" --parts nolink --workers 4 --report "$REPORT_DIR/c_tests_info_nolink.json"
    expect C4_nolink " 0 failed"
  fi
}

case "$FROM" in
  A) gate_a; gate_b; gate_c ;;
  B) gate_b; gate_c ;;
  C) gate_c ;;
  *) echo "--from A, B or C"; exit 2 ;;
esac
finish 0 "ALL GATES PASSED (A-C). Next: Stage 1 (STAGE1.md section 9, step D)."

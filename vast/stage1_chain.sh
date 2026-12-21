#!/bin/bash
# Stage 1 on the rented machine, in the order of STAGE1.md section 9.
# Stops at the first failure. Every step is logged in /workspace/out/s1/chain.log. Restartable: campaign_c skips runs already in a results
# file, and a step whose marker exists in /workspace/out/s1/steps/ is skipped.
#     cd /workspace/RD2002-exp && setsid nohup bash vast/stage1_chain.sh > /workspace/out/s1/chain.out 2>&1 < /dev/null &
# Results: cloud_integration/results/campaign -> /workspace/out/s1 (symlink made at set-up), so the cost guard sees the output.
# After the last step (or a failure) the machine is kept from the guard's idle stop for a while (KEEP_AFTER_DONE / KEEP_AFTER_FAIL
# seconds), so the results can be fetched and Stage 2 prepared; after that the idle rule applies again. MAX_HOURS stays in force.
set -u -o pipefail
cd /workspace/RD2002-exp
source /workspace/env.sh
export LIBSUMO_AS_TRACI=1 PYTHONPYCACHEPREFIX=/tmp/stage1_pycache CLOUD_INTEGRATION=/workspace/RD2002-exp/cloud_integration
C=/workspace/RD2002-exp/cloud_integration; A=/workspace/RD2002-exp/analysis/campaign_c; O=/workspace/out/s1; J=$O/jobs; ST=$O/steps
W=${WORKERS:-56}; KEEP_AFTER_DONE=${KEEP_AFTER_DONE:-10800}; KEEP_AFTER_FAIL=${KEEP_AFTER_FAIL:-3600}
mkdir -p "$J" "$ST"
say() { echo "$(date -u '+%F %T') $*" | tee -a "$O/chain.log"; }
keep_for() {   # touch the guard's watched folder every 4 min for $1 seconds, then stop
  ( end=$(( $(date +%s) + $1 )); while [ "$(date +%s)" -lt "$end" ]; do touch /workspace/out/KEEPALIVE; sleep 240; done ) > /dev/null 2>&1 < /dev/null &
}
fail() { say "FAILED: $*"; keep_for "$KEEP_AFTER_FAIL"; exit 1; }
done_step() { [ -f "$ST/$1" ]; }
mark() { date -u '+%F %T' > "$ST/$1"; }
count() { python -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$1"; }
run() {   # run <results name> <job file>: campaign_c with $W workers (oracle files get fresh workers by themselves)
  local name=$1 jobs=$2
  [ -s "$jobs" ] || { say "skip $name: no jobs"; return 0; }
  say "start $name: $(count "$jobs") runs"
  python -u "$C/campaign_c.py" --file "$name" --jobs "$jobs" --workers "$W" >> "$O/$name.log" 2>&1 || fail "$name (see $O/$name.log)"
  local got; got=$(cat "$O/$name.jsonl" 2>/dev/null | wc -l)
  say "done $name: $got result lines"
}

say "chain started on $(hostname), $W workers"

# 1. machine tests, gates A-C
if ! done_step gates; then
  say "gates A-C start"
  bash "$C/run_stage1_tests.sh" > "$O/gates.out" 2>&1 || fail "machine tests (see $O/gates.out and the report folder under /workspace/out/stage1_tests)"
  grep -q "ALL GATES PASSED" "$O/gates.out" || fail "machine tests did not report ALL GATES PASSED"
  mark gates; say "gates A-C passed: $(grep -m1 '^report:' "$O/gates.out")"
fi

# 2. trajectories for the figure and the video (figures only; a failure here is logged and does not stop Stage 1)
if ! done_step trajectories; then
  ( python -u "$C/c_trajectories.py" "$O/trajectories" --check --plans /workspace/RD2002-exp/config/standard_plans.json > "$O/trajectories.log" 2>&1 \
      && mark trajectories && say "trajectories recorded: $(tail -1 "$O/trajectories.log")" \
      || say "trajectories FAILED (figures only; Stage 1 goes on): $(tail -2 "$O/trajectories.log" | tr '\n' ' ')" ) &
fi

# 3. smoke run of every ready arm (base, x100e, seed 104), then the smoke check
if ! done_step smoke; then
  python -u "$A/jobs_stage1.py" smoke "$J" --code "$C" >> "$O/jobs.log" 2>&1 || fail "jobs_stage1.py smoke"
  run smoke_stage1 "$J/smoke_stage1.json"
  [ -f "$J/smoke_stage1_oracle.json" ] && run smoke_stage1_oracle "$J/smoke_stage1_oracle.json"
  files="$O/smoke_stage1.jsonl $J/smoke_stage1.json"
  [ -f "$J/smoke_stage1_oracle.json" ] && files="$files $O/smoke_stage1_oracle.jsonl $J/smoke_stage1_oracle.json"
  python -u "$A/jobs_stage1.py" smokecheck $files > "$O/smokecheck.log" 2>&1 || fail "smoke check: $(tail -3 "$O/smokecheck.log" | tr '\n' ' ')"
  mark smoke; say "smoke check passed: $(grep -m1 'smoke runs found' "$O/smokecheck.log")"
fi

# 4. tuning, round 1 (reference, P1, P3, P4; the oracle in its own file), pick
if ! done_step tune_r1; then
  python -u "$A/jobs_stage1.py" tune "$J" --code "$C" >> "$O/jobs.log" 2>&1 || fail "jobs_stage1.py tune (round 1)"
  run tune_stage1_r1 "$J/tune_stage1_r1.json"
  [ -f "$J/tune_stage1_r1_oracle.json" ] && run tune_stage1_r1_oracle "$J/tune_stage1_r1_oracle.json"
  r1="$O/tune_stage1_r1.jsonl"; [ -f "$O/tune_stage1_r1_oracle.jsonl" ] && r1="$r1 $O/tune_stage1_r1_oracle.jsonl"
  python -u "$A/jobs_stage1.py" pick "$O/settings_r1.json" $r1 > "$O/pick_r1.log" 2>&1 || fail "pick round 1: $(tail -3 "$O/pick_r1.log" | tr '\n' ' ')"
  mark tune_r1; say "round 1 picked: $O/settings_r1.json"
fi

# 5. tuning, round 2 (P2's terms on each arm's P1 setting), pick with both rounds
if ! done_step tune_r2; then
  python -u "$A/jobs_stage1.py" tune "$J" "$O/settings_r1.json" --code "$C" >> "$O/jobs.log" 2>&1 || fail "jobs_stage1.py tune (round 2)"
  run tune_stage1_r2 "$J/tune_stage1_r2.json"
  [ -f "$J/tune_stage1_r2_oracle.json" ] && run tune_stage1_r2_oracle "$J/tune_stage1_r2_oracle.json"
  all=$(ls "$O"/tune_stage1_r*.jsonl | tr '\n' ' ')
  python -u "$A/jobs_stage1.py" pick "$O/settings.json" $all > "$O/pick.log" 2>&1 || fail "pick: $(tail -3 "$O/pick.log" | tr '\n' ' ')"
  mark tune_r2; say "settings fixed: $O/settings.json (sha256 $(sha256sum "$O/settings.json" | cut -c1-16))"
fi

# 6. test runs (seeds 401-410): the forecast-free and other ordinary parts first, the oracle files last
if ! done_step test; then
  python -u "$A/jobs_stage1.py" test "$J" "$O/settings.json" --code "$C" >> "$O/jobs.log" 2>&1 || fail "jobs_stage1.py test"
  for f in $(python -c "import json; [print(p['file']) for p in json.load(open('$J/test_plan_stage1.json')) if 'oracle' not in p['file']]"); do
    run "${f%.json}" "$J/$f"
  done
  for f in $(python -c "import json; [print(p['file']) for p in json.load(open('$J/test_plan_stage1.json')) if 'oracle' in p['file']]"); do
    run "${f%.json}" "$J/$f"
  done
  mark test; say "test runs done"
fi

# 7. standard control: time-of-day design (c55/c85, seeds 101-105), then its test and pilot, cross-level, known-demand, max-pressure re-check
if ! done_step standard; then
  say "time-of-day design start"
  python -u "$C/c_tod.py" tune --workers "$W" > "$O/tod_design.log" 2>&1 || fail "c_tod.py tune (see $O/tod_design.log)"
  best="$C/results/campaign/tod_design_best.json"; [ -f "$best" ] || fail "no $best"
  python -u "$A/jobs_stage1.py" standard "$J" --plans /workspace/RD2002-exp/config/standard_plans.json --best "$best" --code "$C" >> "$O/jobs.log" 2>&1 \
    || fail "jobs_stage1.py standard"
  for part in tod_test tod_dev cross known mp_recheck; do run "stage1_$part" "$J/stage1_$part.json"; done
  mark standard; say "standard control done"
fi

wait   # the trajectories, if still running
date -u '+%F %T' > "$O/STAGE1_DONE"
say "STAGE 1 COMPLETE; the machine is kept for $((KEEP_AFTER_DONE / 60)) min for the copy and Stage 2's preparation"
keep_for "$KEEP_AFTER_DONE"

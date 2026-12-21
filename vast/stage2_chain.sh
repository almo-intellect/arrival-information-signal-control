#!/bin/bash
# Stage 2 after the pilot, on the rented machine, in two parts (CAMPAIGN_C.md section 13; review wf_93c91f3e-7f8):
#   stage2_chain.sh freeze   checks, then the route files of seeds 301-320 (ROUTES.txt), the fingerprints and the freeze (FROZEN.txt); stops
#                            with FREEZE_DONE. Needs EXPECT_PROTOCOL_SHA and EXPECT_DEVIATIONS_SHA (the SHA-256 of the reviewed local
#                            CAMPAIGN_C.md and CAMPAIGN_C_DEVIATIONS.md) and /workspace/out/s2/expected_code_rows.txt (the SHA-256 of the
#                            reviewed local copy of every code and model file the freeze records): the files frozen must be the files reviewed.
#   stage2_chain.sh run      only after the freeze is recorded on the workstation (FROZEN.txt, FINGERPRINTS.txt and ROUTES.txt copied and
#                            checked, the SHA-256 and the UTC time in PROGRESS.md; then /workspace/out/s2/FREEZE_RECORDED is created): the
#                            time-of-day design on the Stage-2 networks (seeds 101-105), the confirmation job lists and the runs (ordinary
#                            files first, oracle files last), each file checked complete; STAGE2_DONE at the end.
# Stops at the first failure; restartable (a step whose marker exists in /workspace/out/s2/steps is skipped; campaign_c skips finished runs).
#     cd /workspace/RD2002-exp && EXPECT_PROTOCOL_SHA=... EXPECT_DEVIATIONS_SHA=... setsid nohup bash vast/stage2_chain.sh freeze > /workspace/out/s2/freeze.out 2>&1 < /dev/null &
#     cd /workspace/RD2002-exp && setsid nohup bash vast/stage2_chain.sh run > /workspace/out/s2/run.out 2>&1 < /dev/null &
set -u -o pipefail
MODE=${1:-}
[ "$MODE" = freeze ] || [ "$MODE" = run ] || { echo "usage: stage2_chain.sh freeze|run"; exit 2; }
cd /workspace/RD2002-exp
source /workspace/env.sh
export LIBSUMO_AS_TRACI=1 PYTHONPYCACHEPREFIX=/tmp/stage2_pycache CLOUD_INTEGRATION=/workspace/RD2002-exp/cloud_integration
C=/workspace/RD2002-exp/cloud_integration; A=/workspace/RD2002-exp/analysis/campaign_c; O=/workspace/out/s2; ST=$O/steps; J=$O/jobs
P=/workspace/RD2002-exp/experiments/CAMPAIGN_C.md; D=/workspace/RD2002-exp/experiments/CAMPAIGN_C_DEVIATIONS.md
SET=/workspace/out/s1/settings.json; W=${WORKERS:-56}; FROZEN=$C/stage2_networks/FROZEN.txt
KEEP_AFTER_DONE=${KEEP_AFTER_DONE:-10800}; KEEP_AFTER_FAIL=${KEEP_AFTER_FAIL:-3600}; NEED_HOURS=${NEED_HOURS:-8}; EXPECT_JOBS=${EXPECT_JOBS:-24800}
mkdir -p "$J" "$ST"
say() { echo "$(date -u '+%F %T') $*" | tee -a "$O/chain.log"; }
keep_for() {   # touch the guard's watched folder every 4 min for $1 seconds, then stop
  ( end=$(( $(date +%s) + $1 )); while [ "$(date +%s)" -lt "$end" ]; do touch /workspace/out/KEEPALIVE; sleep 240; done ) > /dev/null 2>&1 < /dev/null &
}
fail() { say "FAILED: $*"; keep_for "$KEEP_AFTER_FAIL"; exit 1; }
done_step() { [ -f "$ST/$1" ]; }
mark() { date -u '+%F %T' > "$ST/$1"; }
step() {   # step <marker> <log> <command...>
  local name=$1 log=$2; shift 2
  done_step "$name" && { say "skip $name (done)"; return 0; }
  say "start $name"
  "$@" > "$O/$log" 2>&1 || fail "$name (see $O/$log)"
  mark "$name"; say "done $name: $(tail -1 "$O/$log" | cut -c1-220)"
}
count() { python -c "import json, sys; print(len(json.load(open(sys.argv[1]))))" "$1"; }
missing() {   # jobs of file $1 without a result line in $2 (lines that do not decode are skipped, as campaign_c.run_queue skips them)
  python - "$1" "$2" <<'PY'
import json, sys
jobs = {tuple(j) for j in json.load(open(sys.argv[1]))}
done, bad = set(), 0
try:
    for line in open(sys.argv[2]):
        if line.strip():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            done.add((r["arm"], r["condition"], r["scenario"], r["seed"]))
except FileNotFoundError:
    pass
if bad:
    print(f"{sys.argv[2]}: {bad} lines that do not decode, skipped", file=sys.stderr)
print(len(jobs - done))
PY
}
run() {   # run <results name> <job file>: confirm mode; oracle files get fresh workers by themselves; a second pass retries what is missing
  local name=$1 jobs=$2 left
  [ -s "$jobs" ] || { say "skip $name: no jobs"; return 0; }
  for attempt in 1 2; do
    say "start $name: $(count "$jobs") runs (pass $attempt)"
    python -u "$C/campaign_c.py" --file "$name" --jobs "$jobs" --workers "$W" --stage 2 --purpose confirm --campaign-c "$P" >> "$O/$name.log" 2>&1 \
      || fail "$name (see $O/$name.log)"
    left=$(missing "$jobs" "$O/$name.jsonl")
    say "done $name: $(cat "$O/$name.jsonl" 2>/dev/null | wc -l) result lines, $left jobs without a result"
    [ "$left" = 0 ] && return 0
  done
  fail "$name: $left jobs without a result after two passes (refused or failed runs; see $O/$name.log)"
}
[ "$(readlink "$C/results/campaign")" = "$O" ] || fail "results/campaign does not point to $O"

if [ "$MODE" = freeze ]; then
  [ -f "$O/PILOT_DONE" ] || fail "the pilot has not finished (vast/stage2_prep.sh)"
  [ -n "${EXPECT_PROTOCOL_SHA:-}" ] && [ -n "${EXPECT_DEVIATIONS_SHA:-}" ] || fail "EXPECT_PROTOCOL_SHA and EXPECT_DEVIATIONS_SHA are needed"
  [ "$(sha256sum "$P" | cut -d' ' -f1)" = "$EXPECT_PROTOCOL_SHA" ] || fail "$P is not the reviewed CAMPAIGN_C.md (SHA-256 differs)"
  [ "$(sha256sum "$D" | cut -d' ' -f1)" = "$EXPECT_DEVIATIONS_SHA" ] || fail "$D is not the reviewed deviations file (SHA-256 differs)"
  [ -s "$O/expected_code_rows.txt" ] || fail "$O/expected_code_rows.txt (the reviewed code and model SHA-256) is missing"
  # the code and models the freeze will record must be the reviewed ones: the same rows, the same SHA-256
  python - "$O/expected_code_rows.txt" <<'PY' > "$O/code_check.log" 2>&1 || fail "the code or models on the machine differ from the reviewed copies (see $O/code_check.log)"
import sys
sys.path.insert(0, "/workspace/RD2002-exp/cloud_integration")
import c_networks as cn
want = dict(l.split()[::-1] for l in open(sys.argv[1]) if l.strip())
have = {f"code/{r}": d for r, d in cn.code_rows()} | {f"model/{r}": d for r, d in cn.model_rows()}
bad = sorted([f"differs {k}" for k in want if k in have and have[k] != want[k]] + [f"missing {k}" for k in want if k not in have]
             + [f"not reviewed {k}" for k in have if k not in want])
print("\n".join(bad) or f"code and models match the reviewed copies: {len(have)} files")
sys.exit(1 if bad else 0)
PY
  say "stage-2 freeze started on $(hostname); protocol ${EXPECT_PROTOCOL_SHA:0:16}, deviations ${EXPECT_DEVIATIONS_SHA:0:16}; $(tail -1 "$O/code_check.log")"
  # the values block: nothing open, settings.json as frozen, the run-time constants, np_subset = the N-p networks the pilot keeps (default 6)
  python - "$P" "$SET" "$O" <<'PY' >> "$O/freeze_checks.log" 2>&1 || fail "values block (see $O/freeze_checks.log)"
import glob, hashlib, json, os, sys
sys.path[:0] = ["/workspace/RD2002-exp/analysis/campaign_c", "/workspace/RD2002-exp/cloud_integration"]
import jobs_stage2 as J2, c_networks as cn, campaign_c as cc
protocol, settings, out = sys.argv[1:4]
v = J2.read_values(protocol)
left = J2.open_values(v)
assert not left, f"open values {left}"
assert hashlib.sha256(open(settings, "rb").read()).hexdigest() == v["settings_sha256"], "settings.json differs from settings_sha256"
cc.check_values(v)
nets = J2.networks(v)
jam = sorted({r["condition"] for f in glob.glob(os.path.join(out, "stage2_pilot_*.jsonl")) for r in map(json.loads, open(f))
              if r.get("jam") and r["condition"] in cn.N_P and r["scenario"].startswith("x55")})
keep = [n for n in cn.N_P if n not in jam]
assert nets["N-p"] == keep, f"np_subset {nets['N-p']} differs from the pilot's rule (default 6): keep {keep}, jammed at 55% {jam}"
print(f"values ok: {len(nets['N-a'])} N-a, {len(nets['N-p'])} N-p ({', '.join(nets['N-p'])}), {len(nets['N-i'])} N-i; jammed at 55% in the pilot: {jam or 'none'}")
PY
  say "$(tail -1 "$O/freeze_checks.log")"
  if ! done_step routes; then   # after the route step ROUTES.txt exists and the fingerprints of 20:09 no longer list every file
    python -u "$C/c_networks.py" --verify > "$O/verify_before_freeze.log" 2>&1
    grep -q "^fingerprints match" "$O/verify_before_freeze.log" || fail "the Stage-2 files differ from the fingerprints of 20:09 (see $O/verify_before_freeze.log)"
    say "Stage-2 files match the fingerprints written before the pilot"
  fi
  step routes routes.log python -u "$C/c_networks.py" --routes x40ed,x55ed,x70ed,x85ed,x100ed 301-320
  step fingerprints_frozen fingerprints_frozen.log python -u "$C/c_networks.py" --fingerprints
  step freeze freeze.log python -u "$C/c_networks.py" --freeze "$P"
  row() { grep "  $1\$" "$FROZEN" | cut -d' ' -f1; }
  [ "$(row CAMPAIGN_C.md)" = "$EXPECT_PROTOCOL_SHA" ] || fail "FROZEN.txt: CAMPAIGN_C.md row differs from the reviewed file"
  [ "$(row CAMPAIGN_C_DEVIATIONS.md)" = "$EXPECT_DEVIATIONS_SHA" ] || fail "FROZEN.txt: no or a different CAMPAIGN_C_DEVIATIONS.md row"
  grep -q "^# CAMPAIGN_C_DEVIATIONS.md bytes: " "$FROZEN" || fail "FROZEN.txt: no byte count of the deviations file"
  NCODE=$(grep -c "  code/" "$FROZEN"); NMODEL=$(grep -c "  model/" "$FROZEN")
  [ "$NCODE" -ge 90 ] && grep -q "  code/vast/stage2_chain.sh$" "$FROZEN" || fail "FROZEN.txt: $NCODE code rows (at least 90 with vast/stage2_chain.sh expected)"
  [ "$NMODEL" -ge 11 ] || fail "FROZEN.txt: $NMODEL model rows (11 or more expected)"
  python -c "import sys; sys.path.insert(0, '$C'); import c_networks as cn; cn.check_frozen('$P'); print('check_frozen passes')" >> "$O/freeze.log" 2>&1 \
    || fail "check_frozen refuses after the freeze (see $O/freeze.log)"
  date -u '+%F %T' > "$O/FREEZE_DONE"
  say "FREEZE DONE ($(head -1 "$FROZEN" | sed 's/^# //'); $NCODE code and $NMODEL model rows). Next: copy FROZEN.txt, FINGERPRINTS.txt and ROUTES.txt to the workstation, record them, create FREEZE_RECORDED, then 'stage2_chain.sh run'"
  exit 0
fi

# ---------------------------------------------------------------------------------------------------------------- run
[ -f "$O/FREEZE_DONE" ] || fail "the freeze part has not finished (stage2_chain.sh freeze)"
[ -f "$O/FREEZE_RECORDED" ] || fail "the freeze is not recorded on the workstation yet (FREEZE_RECORDED)"
python -c "import sys; sys.path.insert(0, '$C'); import c_networks as cn; cn.check_frozen('$P')" > /dev/null 2>&1 || fail "check_frozen refuses"
ARMED=$(grep -m1 'guard armed' /workspace/out/guard.log 2>/dev/null | cut -c1-19)
[ -n "$ARMED" ] || fail "no 'guard armed' line in /workspace/out/guard.log"
START=$(date -u -d "$ARMED UTC" +%s)     # guard.sh writes UTC times
HOURS=$(cat /workspace/out/MAX_HOURS 2>/dev/null || echo 0)
LEFT=$(( START + HOURS * 3600 - $(date +%s) ))
[ "$START" -gt 0 ] && [ "$LEFT" -ge $(( NEED_HOURS * 3600 )) ] \
  || fail "the guard stops the machine in $((LEFT / 60)) min (MAX_HOURS $HOURS from $(date -u -d @$START '+%F %T')); $NEED_HOURS h are needed: raise /workspace/out/MAX_HOURS first"
touch /workspace/out/QUEUE_STARTED            # the guard's idle rule from now on: no new output in /workspace/out for 30 min stops the machine
say "stage-2 runs started on $(hostname), $W workers; the guard's limit is $((LEFT / 3600)) h $((LEFT % 3600 / 60)) min away"

# 1. the time-of-day design on every Stage-2 network kept (after the freeze; seeds 101-105)
NETS=$(python -c "
import sys; sys.path[:0] = ['$A', '$C']
import jobs_stage2 as J2
n = J2.networks(J2.read_values('$P'))
print(' '.join(n['N-a'] + n['N-p'] + n['N-i']))")
[ -n "$NETS" ] || fail "no Stage-2 networks from the values block"
step tod_design tod_design_stage2.log python -u "$C/campaign_c.py" --tod-design --streets $NETS --workers "$W" --stage 2 --purpose confirm --campaign-c "$P"
python - "$O/tod_design_stage2_best.json" $NETS <<'PY' >> "$O/tod_design_stage2.log" 2>&1 || fail "the time-of-day design is incomplete (see $O/tod_design_stage2.log)"
import json, sys
best, nets = json.load(open(sys.argv[1])), sys.argv[2:]
cells = {k.split("|")[0] for k, v in best.items() if v.get("fixed") and v.get("coord")}
assert cells == set(nets) and len(best) == 2 * len(nets), f"{len(best)} cells for {len(nets)} networks; missing {sorted(set(nets) - cells)}"
print(f"time-of-day design complete: {len(best)} cells")
PY

# 2. the confirmation job lists and layout_stage2.json
step jobs jobs_confirm.log python -u "$A/jobs_stage2.py" confirm "$J" --settings "$SET" --campaign-c "$P" --tod-best "$O/tod_design_stage2_best.json" --code "$C"
TOTAL=$(python -c "import glob, json; print(sum(len(json.load(open(f))) for f in glob.glob('$J/stage2_*.json')))")
[ "$TOTAL" = "$EXPECT_JOBS" ] || fail "$TOTAL confirmation jobs, $EXPECT_JOBS expected (CAMPAIGN_C.md section 14)"

# 3. the runs: ordinary files first, the oracle files last; every file complete before the next
if ! done_step runs; then
  for f in $(ls "$J"/stage2_*.json | grep -v oracle) $(ls "$J"/stage2_*oracle*.json 2>/dev/null); do
    run "$(basename "$f" .json)" "$f"
  done
  mark runs
fi
date -u '+%F %T' > "$O/STAGE2_DONE"
say "STAGE 2 COMPLETE: every job file has a result for every job; the machine is kept for $((KEEP_AFTER_DONE / 60)) min for the copy"
keep_for "$KEEP_AFTER_DONE"

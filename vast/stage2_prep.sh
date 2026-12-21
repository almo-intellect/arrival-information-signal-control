#!/bin/bash
# Stage 2, before the freeze, on the rented machine (CAMPAIGN_C.md sections 13-14; c_networks.py's order): build the 16 Stage-2 networks and the
# calibration streets, measure discharge, fingerprint, run the networks' machine test, then the timing pilot (run times and the reference arm's
# jam indicator only; allowed before the freeze by default 12). Stops at the first failure. Log: /workspace/out/s2/chain.log.
#     cd /workspace/RD2002-exp && setsid nohup bash vast/stage2_prep.sh > /workspace/out/s2/prep.out 2>&1 < /dev/null &
set -u -o pipefail
cd /workspace/RD2002-exp
source /workspace/env.sh
export LIBSUMO_AS_TRACI=1 PYTHONPYCACHEPREFIX=/tmp/stage2_pycache CLOUD_INTEGRATION=/workspace/RD2002-exp/cloud_integration
C=/workspace/RD2002-exp/cloud_integration; A=/workspace/RD2002-exp/analysis/campaign_c; O=/workspace/out/s2; ST=$O/steps
P=/workspace/RD2002-exp/experiments/CAMPAIGN_C.md; SET=/workspace/out/s1/settings.json; W=${WORKERS:-56}
mkdir -p "$O/pilot_jobs" "$ST"
rm -f "$O/PREP_END"     # a restart after a failure (fail() writes PREP_END): the keep-alive loop below must run again (review wf_93c91f3e-7f8)
say() { echo "$(date -u '+%F %T') $*" | tee -a "$O/chain.log"; }
done_step() { [ -f "$ST/$1" ]; }
mark() { date -u '+%F %T' > "$ST/$1"; }
( while [ ! -f "$O/PREP_END" ]; do touch /workspace/out/KEEPALIVE; sleep 240; done ) > /dev/null 2>&1 < /dev/null &
fail() { say "FAILED: $*"; date -u '+%F %T' > "$O/PREP_END"; exit 1; }
say "stage-2 preparation started on $(hostname), $W workers"

# results of Stage 2 in their own folder; the models of Stage 1 (general_s<k>, nolink_s<k>) reachable from it
[ -e "$O/models" ] || ln -s /workspace/out/s1/models "$O/models"
ln -sfn "$O" "$C/results/campaign"
say "results/campaign -> $(readlink "$C/results/campaign"); models: $(ls "$O/models" | tr '\n' ' ')"

step() {   # step <marker> <log> <command...>
  local name=$1 log=$2; shift 2
  done_step "$name" && { say "skip $name (done)"; return 0; }
  say "start $name"
  "$@" > "$O/$log" 2>&1 || fail "$name (see $O/$log)"
  mark "$name"; say "done $name: $(tail -1 "$O/$log" | cut -c1-200)"
}
step build build.log python -u "$C/c_networks.py" --build all
step discharge discharge.log python -u "$C/c_networks.py" --discharge
step fingerprints fingerprints.log python -u "$C/c_networks.py" --fingerprints
step machine_test machine_test.log python -u "$C/tests_stage2_networks.py" --machine
grep -q " 0 failed" "$O/machine_test.log" || fail "the networks' machine test did not end with 0 failed (see $O/machine_test.log)"

# timing pilot: job lists from Stage 1's settings and this protocol's values (pilot seeds 101-102, levels x55ed and x100ed)
if ! done_step pilot; then
  python -u "$A/jobs_stage2.py" pilot "$O/pilot_jobs" --settings "$SET" --campaign-c "$P" --code "$C" > "$O/pilot_jobs.log" 2>&1 \
    || fail "jobs_stage2.py pilot (see $O/pilot_jobs.log)"
  JAM=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['P1|none']['arm'])" "$SET")
  say "pilot job lists: $(grep -m1 ' runs in ' "$O/pilot_jobs.log"); jam arm $JAM"
  for f in $(ls "$O"/pilot_jobs/stage2_pilot_*.json | grep -v oracle) $(ls "$O"/pilot_jobs/stage2_pilot_*oracle*.json 2>/dev/null); do
    name=$(basename "$f" .json)
    say "start $name: $(python -c "import json, sys; print(len(json.load(open(sys.argv[1]))))" "$f") runs"
    python -u "$C/campaign_c.py" --file "$name" --jobs "$f" --workers "$W" --stage 2 --purpose pilot --campaign-c "$P" --jam-arm "$JAM" \
      >> "$O/$name.log" 2>&1 || fail "$name (see $O/$name.log)"
    say "done $name: $(cat "$O/$name.jsonl" 2>/dev/null | wc -l) result lines"
  done
  mark pilot
fi
date -u '+%F %T' > "$O/PILOT_DONE"
say "PILOT DONE: network cost multipliers and the N-p subset (default 6) are read from the pilot before the freeze"
date -u '+%F %T' > "$O/PREP_END"

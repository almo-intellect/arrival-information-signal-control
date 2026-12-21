#!/bin/bash
# Deviation 1, earlier stages (2026-12-20): repeat of the true-position and connected-vehicle runs of Stage 1, Stage 0 and Study 1
# (campaign B), with the truth tuning as a check, on a fresh machine set up by vast/setup_stage1.sh and vast/rerun2_launch.sh. Adapted
# from vast/rerun_chain.sh (deviation 1, reviewed in wf_4a7593bc-c5b). Steps (each marked in $O/steps; a restart skips the steps done;
# a lock refuses a second chain while one runs):
#   check     the machine's environment as on the Stage-1/2 machines (Python 3.12.3, SUMO 1.24.0, numpy 2.4.3, scipy 1.18.1, torch
#             2.11.0+cu128, AMD CPU with AVX2 and no AVX-512), the three compiled planners, and every code and model row of FROZEN.txt
#             equal to its file here (the frozen code, before the fix)
#   gate_old  frozen code: Stage 1 102 jobs (campaign_c.py), Stage 0 40 and Study 1 54 (campaign_b.py), affected and untouched arms; each
#             result must equal its stored row except the run-time fields (Study-1 rows: their 12 stored fields), compared through
#             SHA-256 digests (no stored result is on this machine); all three are run before a difference stops the chain
#   fix       the four fixed files of deviation 1 copied in and checked against rerun1/FIXED.sha256
#   tests     c_tests_info.py --parts pure cv and tests_campaign_c.py with the fixed code
#   gate_new  fixed code: the untouched arms of the three gates again (46, 24, 42 jobs), each equal to its stored row
#   runs      Stage 1: s1_test_p0/p1/p3/p4 (2,800) and the tuning check s1_tune_r1/r2 (1,920), campaign_c.py in Stage-1 mode;
#             Stage 0: s0_truth (192) and Study 1: b_test_main, b_test_cases, b_tune (1,000), campaign_b.py; two passes each, every job
#             must have a result
#   traj      c_trajectories.py --check: the 7 runs of the Stage-1 time-space figure (seed 104), one of them true positions; figures
#             only, so a failure is logged (steps/traj_failed) and does not hold back the manifest and DONE
# Then $O/MANIFEST.sha256, $O/DONE and /workspace/out/DONE. Nothing here stops or destroys the machine. The guard (vast/onstart.sh)
# stops it FETCH_WAIT_MINUTES after /workspace/out/DONE; the machine's output is kept fresh for 90 min after the end (60 min after a
# failure, after which the guard's idle rule stops it). Only a FETCHED file, never written here, would destroy it.
#     cd /workspace/RD2002-exp && setsid nohup bash vast/rerun2_chain.sh >> /workspace/out/rerun2/chain.out 2>&1 < /dev/null &
set -u -o pipefail
cd /workspace/RD2002-exp
source /workspace/env.sh
export LIBSUMO_AS_TRACI=1 PYTHONPYCACHEPREFIX=/tmp/rerun2_pycache CLOUD_INTEGRATION=/workspace/RD2002-exp/cloud_integration
R=/workspace/RD2002-exp; C=$R/cloud_integration; O=/workspace/out/rerun2; ST=$O/steps; RJ=$R/rerun2/jobs; V=$R/vast
W=${WORKERS:-56}; FROZEN=$C/stage2_networks/FROZEN.txt; FIELDS_B=$(cat "$RJ/FIELDS_B.txt")
mkdir -p "$ST"
exec 9> "$O/.lock"
flock -n 9 || { echo "$(date -u '+%F %T') another rerun2_chain.sh holds $O/.lock: not started"; exit 1; }
say() { echo "$(date -u '+%F %T') $*" | tee -a "$O/chain.log"; }
keep_for() {   # touch the guard's watched folder every 4 min for $1 seconds (the loop closes the lock's descriptor: a restart may start)
  ( exec 9>&-; end=$(( $(date +%s) + $1 )); while [ "$(date +%s)" -lt "$end" ]; do touch /workspace/out/KEEPALIVE; sleep 240; done ) > /dev/null 2>&1 < /dev/null &
}
fail() { say "FAILED: $*"; keep_for 3600; exit 1; }
done_step() { [ -f "$ST/$1" ]; }
mark() { date -u '+%F %T' > "$ST/$1"; }
rows_ok() {   # rows_ok [fixed list]: every code/model row of FROZEN.txt equals its file (a row in the fixed list: the SHA-256 given there)
  python - "$FROZEN" "${1:-}" <<'PY'
import hashlib, os, sys
root = "/workspace/RD2002-exp"; ci = os.path.join(root, "cloud_integration")
rows = [l.split("  ", 1) for l in open(sys.argv[1], encoding="utf-8").read().splitlines() if "  " in l and not l.startswith("#")]
code = {name[5:] for _, name in rows if name.startswith("code/")}
fixed = {}
if sys.argv[2]:
    for line in open(sys.argv[2], encoding="utf-8").read().splitlines():
        if line.strip():
            sha, rel = line.split("  ", 1)
            fixed[rel] = sha
bad, n = [], 0
for sha, name in rows:
    if name.startswith("code/"):
        rel, path = name[5:], os.path.join(root, name[5:])
    elif name.startswith("model/"):
        rel, path = None, os.path.join(ci, name[6:])
    else:
        continue
    n += 1
    want = fixed.get(rel, sha) if rel else sha
    got = hashlib.sha256(open(path, "rb").read()).hexdigest() if os.path.exists(path) else "missing"
    if got != want:
        bad.append(f"{name}: {got[:12]} (expected {want[:12]})")
stray = sorted(set(fixed) - code)
print(f"{n} code and model rows, {len(fixed)} of them with the fixed SHA-256; {len(bad)} differ" + (f"; not code rows of FROZEN.txt: {stray}" if stray else ""))
for b in bad:
    print("  " + b)
sys.exit(1 if bad or stray else 0)
PY
}
count() { python -c "import json, sys; print(len(json.load(open(sys.argv[1]))))" "$1"; }
missing() {   # jobs of file $1 without a result line in $2
  python - "$1" "$2" <<'PY'
import json, sys
jobs = {tuple(j) for j in json.load(open(sys.argv[1]))}
done = set()
try:
    for line in open(sys.argv[2]):
        if line.strip():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add((r["arm"], r["condition"], r["scenario"], r["seed"]))
except FileNotFoundError:
    pass
print(len(jobs - done))
PY
}
run() {   # run <runner: c|b> <results name> <job file>: campaign_c.py in Stage-1 mode (c) or campaign_b.py (b); a second pass retries
  local runner=$1 name=$2 jobs=$3 left script
  case "$runner" in c) script="$C/campaign_c.py" ;; b) script="$C/campaign_b.py" ;; *) fail "unknown runner $runner" ;; esac
  for attempt in 1 2; do
    say "start $name: $(count "$jobs") runs ($(basename "$script"), pass $attempt)"
    python -u "$script" --file "$name" --jobs "$jobs" --workers "$W" >> "$O/$name.log" 2>&1 || fail "$name (see $O/$name.log)"
    left=$(missing "$jobs" "$O/$name.jsonl")
    say "done $name: $(wc -l < "$O/$name.jsonl") result lines, $left jobs without a result"
    [ "$left" = 0 ] && return 0
  done
  fail "$name: $left jobs without a result after two passes (see $O/$name.log)"
}
GATE_BAD=""
gate() {   # gate <old|new> <stage s1|s0|b> <runner c|b>: runs the gate list and compares; a difference is noted in GATE_BAD (the caller
           # fails after all three stages' gates, so one failure still shows the other gates' results; review wf_8cd4a6a8-cca)
  local when=$1 st=$2 runner=$3 extra=()
  [ "$st" = b ] && extra=(--fields "$FIELDS_B")
  run "$runner" "${st}_gate_$when" "$RJ/${st}_gate_$when.json"
  if python -u "$V/rerun2_compare.py" "$O/${st}_gate_$when.jsonl" "$RJ/${st}_gate_expected.sha256" "$RJ/${st}_gate_$when.json" "${extra[@]}" \
       > "$O/${st}_gate_${when}_compare.log" 2>&1; then
    say "done gate_$when $st: $(tail -1 "$O/${st}_gate_${when}_compare.log" | cut -c1-120)"
  else
    GATE_BAD="$GATE_BAD $st"; say "gate_$when $st DIFFERS: $(tail -1 "$O/${st}_gate_${when}_compare.log" | cut -c1-120)"
  fi
}
[ "$(readlink "$C/results/campaign")" = "$O" ] || fail "results/campaign does not point to $O"
say "earlier-stages repeat chain on $(hostname): $(nproc) threads seen, $W workers, $(lscpu | grep 'Model name' | sed 's/.*: *//')"

if ! done_step check; then
  say "start check"
  {
    python -VV; "$SUMO_HOME/bin/sumo" --version | head -1
    python -m pip freeze 2>/dev/null | grep -iE "^(numpy|scipy|eclipse-sumo|libsumo|traci|sumolib|torch)==" | sort
    gcc -dumpfullversion 2>/dev/null; lscpu | grep 'Model name'
  } > "$O/environment.txt" 2>&1
  python - "$O/environment.txt" > "$O/environment_check.log" 2>&1 <<'PY' || fail "the machine's environment differs (see $O/environment_check.log)"
import re, sys
text = open(sys.argv[1]).read()
want = ["Python 3.12.3", "Eclipse SUMO sumo Version 1.24.0", "eclipse-sumo==1.24.0", "libsumo==1.24.0", "numpy==2.4.3", "scipy==1.18.1",
        "sumolib==1.24.0", "torch==2.11.0+cu128", "traci==1.24.0"]
cpu = open("/proc/cpuinfo").read()
flags = set(re.search(r"^flags\s*:\s*(.*)$", cpu, re.M).group(1).split())
bad = [w for w in want if w not in text]
if "avx2" not in flags or "fma" not in flags:
    bad.append("the CPU lacks avx2 or fma")
if any(f.startswith("avx512") for f in flags):
    bad.append("the CPU has AVX-512 (the Stage-1/2 machines, AMD EPYC 7763 and 7B13, had none)")
if "AuthenticAMD" not in cpu:
    bad.append("not an AMD CPU")
print("environment as on the Stage-1/2 machines" if not bad else "DIFFERS: " + "; ".join(bad))
sys.exit(1 if bad else 0)
PY
  ( cd "$C" && sha256sum -c "$R/rerun1/SO.sha256" ) > "$O/so_check.log" 2>&1 || fail "the compiled planners are not the Stage-2 machine's (see $O/so_check.log)"
  rows_ok > "$O/rows_frozen.log" 2>&1 || fail "code or model rows differ from FROZEN.txt before the fix (see $O/rows_frozen.log)"
  mark check; say "done check: $(cat "$O/environment_check.log"); $(head -1 "$O/rows_frozen.log")"
fi

if ! done_step gate_old; then
  touch /workspace/out/QUEUE_STARTED          # the guard's idle rule from now on
  rows_ok > "$O/rows_gate_old.log" 2>&1 || fail "the code is not the frozen code at gate_old (see $O/rows_gate_old.log)"
  gate old s1 c; gate old s0 b; gate old b b
  [ -z "$GATE_BAD" ] || fail "gate_old: the frozen code does not reproduce the stored rows of:$GATE_BAD (see $O/*_gate_old_compare.log); no repeat run starts"
  mark gate_old
fi

if ! done_step fix; then
  say "start fix"
  while read -r sha rel; do
    [ -n "$sha" ] || continue
    src="$R/fix1/$rel"; [ -f "$src" ] || fail "fix: $src missing"
    [ "$(sha256sum "$src" | cut -d' ' -f1)" = "$sha" ] || fail "fix: $src is not the reviewed fixed file"
    cp -p "$src" "$R/$rel"
  done < "$R/rerun1/FIXED.sha256"
  rows_ok "$R/rerun1/FIXED.sha256" > "$O/rows_fixed.log" 2>&1 || fail "after the fix (see $O/rows_fixed.log)"
  rm -rf /tmp/rerun2_pycache
  mark fix; say "done fix: $(head -1 "$O/rows_fixed.log")"
fi

if ! done_step tests; then
  say "start tests"
  rows_ok "$R/rerun1/FIXED.sha256" > /dev/null 2>&1 || fail "tests: the code is not the fixed code"
  python -u "$C/c_tests_info.py" --parts pure cv --workers 8 --report "$O/c_tests_info_fixed.json" > "$O/c_tests_info_fixed.log" 2>&1 \
    || fail "c_tests_info --parts pure cv (see $O/c_tests_info_fixed.log)"
  grep -q " 0 failed" "$O/c_tests_info_fixed.log" || fail "c_tests_info reports failures (see $O/c_tests_info_fixed.log)"
  python -u "$C/tests_campaign_c.py" > "$O/tests_campaign_c_fixed.log" 2>&1 || fail "tests_campaign_c (see $O/tests_campaign_c_fixed.log)"
  grep -q "CHECKS PASSED" "$O/tests_campaign_c_fixed.log" || fail "tests_campaign_c did not pass (see $O/tests_campaign_c_fixed.log)"
  mark tests; say "done tests: $(grep -E 'checks,' "$O/c_tests_info_fixed.log" | tail -1); $(tail -1 "$O/tests_campaign_c_fixed.log")"
fi

if ! done_step gate_new; then
  rows_ok "$R/rerun1/FIXED.sha256" > /dev/null 2>&1 || fail "gate_new: the code is not the fixed code"
  gate new s1 c; gate new s0 b; gate new b b
  [ -z "$GATE_BAD" ] || fail "gate_new: the fixed code changed untouched arms of:$GATE_BAD (see $O/*_gate_new_compare.log); no repeat run starts"
  mark gate_new
fi

if ! done_step runs; then
  rows_ok "$R/rerun1/FIXED.sha256" > "$O/rows_runs.log" 2>&1 || fail "runs: the code is not the fixed code (see $O/rows_runs.log)"
  for f in s1_test_p0 s1_test_p1 s1_test_p3 s1_test_p4 s1_tune_r1 s1_tune_r2; do run c "$f" "$RJ/$f.json"; done
  for f in s0_truth b_test_main b_test_cases b_tune; do run b "$f" "$RJ/$f.json"; done
  mark runs
fi

if ! done_step traj && ! done_step traj_failed; then   # figures only: a failure is logged and does not hold back the runs' manifest
  rows_ok "$R/rerun1/FIXED.sha256" > /dev/null 2>&1 || fail "traj: the code is not the fixed code"
  say "start trajectories (7 runs of the time-space figure, each run twice with --check)"
  rm -rf "$O/trajectories"                  # a restart starts the folder anew (c_trajectories appends to runs.jsonl)
  if python -u "$C/c_trajectories.py" "$O/trajectories" --check --plans "$R/config/standard_plans.json" > "$O/trajectories.log" 2>&1; then
    mark traj; say "done trajectories: $(wc -l < "$O/trajectories/runs.jsonl") runs recorded"
  else
    mark traj_failed; say "TRAJECTORIES FAILED (figures only; see $O/trajectories.log); the runs' results are complete"
  fi
fi

say "EARLIER-STAGES REPEAT COMPLETE. Collect with vast/rerun2_collect.sh (the machine is kept 90 min)"
( cd "$O" && find . -type f ! -name MANIFEST.sha256 ! -name DONE ! -name chain.log ! -name chain.out ! -name '*.tmp' ! -name .lock \
    ! -path './models/*' -print0 | sort -z | xargs -0 sha256sum ) > /tmp/rerun2_manifest.tmp && [ -s /tmp/rerun2_manifest.tmp ] \
  && mv /tmp/rerun2_manifest.tmp "$O/MANIFEST.sha256" || fail "manifest"
keep_for 5400
date -u '+%F %T' > "$O/DONE"
date -u '+%F %T' > /workspace/out/DONE

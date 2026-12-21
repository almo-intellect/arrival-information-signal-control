#!/bin/bash
# Addendum MH1 (experiments/CAMPAIGN_C_DEVIATIONS.md, 2026-12-20; exploratory): the 720 matched-horizon runs (true positions at the
# oracle's setting, truth/h60/w1/aydt4/g70, and the oracle at true positions' setting, rollout/h40/w1/aydt3/g70; P1; the 12 corridor
# networks; x40ed, x55ed, x70ed; seeds 301-310) with the code of deviation 1 (the frozen code with its four fixed files), on a fresh
# machine set up by vast/setup_stage1.sh and vast/mh1_launch.sh. Adapted from vast/rerun_chain.sh. Steps (each marked in $O/steps; a
# restart skips the steps already done; a lock refuses a second chain while one runs):
#   check     the machine: Python, numpy, scipy, SUMO and torch at the Stage-2 versions, an AMD CPU with AVX2 and FMA and without
#             AVX-512 (Zen 3, as the Stage-2 machine's EPYC 7763), the three compiled planners of the Stage-2 machine; the record: the
#             protocol, FINGERPRINTS.txt and the networks are the frozen ones (c_networks check_frozen and --verify), the first 714 bytes
#             of the deviations file are the frozen ones, and every code and model row of FROZEN.txt equals its file (before the fix)
#   fix       deviation 1's four fixed files (fix1/) copied in; their SHA-256 equal mh1/FIXED.sha256, every other row is still frozen
#   tests     with the fixed code: c_tests_info.py --parts pure cv and tests_campaign_c.py, as in deviation 1
#   gate      with the fixed code: 8 stored runs of truth/h40/w1/aydt3/g70 (deviation 1's repeat) and 4 stored runs of
#             rollout/h60/w1/aydt4/g70 (Stage 2) must equal their stored rows (run-time fields aside; SHA-256 digests only, no stored
#             result is on this machine), else nothing runs
#   runs      mh1/jobs/mh1_truth.json (360), then mh1/jobs/mh1_oracle.json (360; oracle arms in their own file), confirm mode (the
#             runner's flag for seeds 301-320 with its freeze check; the runs stay exploratory), two passes; every job must have a result
# Then $O/MANIFEST.sha256, $O/DONE and /workspace/out/DONE. Nothing here stops or destroys the machine. The guard (vast/onstart.sh)
# stops it FETCH_WAIT_MINUTES (90 on this machine) after /workspace/out/DONE. QUEUE_STARTED is touched when the chain starts, so after a
# failure in any step the output is kept fresh for 60 min and the guard's idle rule then stops the machine (review wf_b915cbcc-2a2).
# Only a FETCHED file, never written here, would destroy it.
#     cd /workspace/RD2002-exp && setsid nohup bash vast/mh1_chain.sh >> /workspace/out/mh1/chain.out 2>&1 < /dev/null &
set -u -o pipefail
cd /workspace/RD2002-exp
source /workspace/env.sh
export LIBSUMO_AS_TRACI=1 PYTHONPYCACHEPREFIX=/tmp/mh1_pycache CLOUD_INTEGRATION=/workspace/RD2002-exp/cloud_integration
R=/workspace/RD2002-exp; C=$R/cloud_integration; O=/workspace/out/mh1; ST=$O/steps; RJ=$R/mh1/jobs; V=$R/vast
P=$R/experiments/CAMPAIGN_C.md; DEV=$R/experiments/CAMPAIGN_C_DEVIATIONS.md; W=${WORKERS:-56}; FROZEN=$C/stage2_networks/FROZEN.txt
mkdir -p "$ST"
exec 9> "$O/.lock"
flock -n 9 || { echo "$(date -u '+%F %T') another mh1_chain.sh holds $O/.lock: not started"; exit 1; }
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
run() {   # run <results name> <job file>: confirm mode; a second pass retries what is missing
  local name=$1 jobs=$2 left
  for attempt in 1 2; do
    say "start $name: $(count "$jobs") runs (pass $attempt)"
    if [ -s "$O/$name.jsonl" ] && [ -n "$(tail -c1 "$O/$name.jsonl")" ]; then echo >> "$O/$name.jsonl"; say "$name: a cut last line ended"; fi
    python -u "$C/campaign_c.py" --file "$name" --jobs "$jobs" --workers "$W" --stage 2 --purpose confirm --campaign-c "$P" >> "$O/$name.log" 2>&1 \
      || fail "$name (see $O/$name.log)"
    left=$(missing "$jobs" "$O/$name.jsonl")
    say "done $name: $(wc -l < "$O/$name.jsonl") result lines, $left jobs without a result"
    [ "$left" = 0 ] && return 0
  done
  fail "$name: $left jobs without a result after two passes (see $O/$name.log)"
}
touch /workspace/out/QUEUE_STARTED          # the guard's idle rule from now on: any failure ends in a stop about 60 + IDLE_MINUTES min later
[ "$(readlink "$C/results/campaign")" = "$O" ] || fail "results/campaign does not point to $O"
say "MH1 matched-horizon chain on $(hostname): $(nproc) threads seen, $W workers, $(lscpu | grep 'Model name' | sed 's/.*: *//')"

if ! done_step check; then
  say "start check"
  {
    python -VV; "$SUMO_HOME/bin/sumo" --version | head -1
    python -m pip freeze 2>/dev/null | grep -iE "^(numpy|scipy|eclipse-sumo|libsumo|traci|sumolib|torch)==" | sort
    gcc -dumpfullversion 2>/dev/null; lscpu | grep 'Model name'; grep -m1 -o -w -E "avx2|avx512f" /proc/cpuinfo | sort -u | tr '\n' ' '; echo
  } > "$O/environment.txt" 2>&1
  python - "$O/environment.txt" > "$O/environment_check.log" 2>&1 <<'PY' || fail "the machine's environment differs from the Stage-2 machine's (see $O/environment_check.log)"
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
    bad.append("the CPU has AVX-512 (the Stage-2 machine, AMD EPYC 7763, had none)")
if "AuthenticAMD" not in cpu:
    bad.append("not an AMD CPU")
print("environment as on the Stage-2 machine" if not bad else "DIFFERS: " + "; ".join(bad))
sys.exit(1 if bad else 0)
PY
  ( cd "$C" && sha256sum -c "$R/mh1/SO.sha256" ) > "$O/so_check.log" 2>&1 || fail "the compiled planners are not the Stage-2 machine's (see $O/so_check.log)"
  python -u "$C/c_networks.py" --verify > "$O/verify.log" 2>&1
  grep -q "^fingerprints match" "$O/verify.log" || fail "c_networks --verify (see $O/verify.log)"
  python -c "import sys; sys.path.insert(0, '$C'); import c_networks as cn; cn.check_frozen('$P'); print('check_frozen passed')" >> "$O/verify.log" 2>&1 \
    || fail "check_frozen (see $O/verify.log)"
  python - "$FROZEN" "$DEV" >> "$O/verify.log" 2>&1 <<'PY' || fail "the deviations file's frozen bytes (see $O/verify.log)"
import hashlib, sys
lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
sha = next(l.split("  ", 1)[0] for l in lines if l.endswith("  CAMPAIGN_C_DEVIATIONS.md"))
n = int(next(l.rsplit(" ", 1)[1] for l in lines if l.startswith("# CAMPAIGN_C_DEVIATIONS.md bytes:")))
data = open(sys.argv[2], "rb").read()
ok = hashlib.sha256(data[:n]).hexdigest() == sha
print(f"deviations file: {len(data)} bytes; its first {n} bytes {'equal' if ok else 'DIFFER from'} the frozen file")
sys.exit(0 if ok else 1)
PY
  grep -q "Addendum MH1" "$DEV" || fail "the deviations file has no entry for Addendum MH1: these runs are written down before they run"
  rows_ok > "$O/rows_frozen.log" 2>&1 || fail "code or model rows differ from FROZEN.txt before the fix (see $O/rows_frozen.log)"
  mark check; say "done check: $(cat "$O/environment_check.log"); $(tail -1 "$O/verify.log"); $(head -1 "$O/rows_frozen.log")"
fi

if ! done_step fix; then
  say "start fix"
  while read -r sha rel; do
    [ -n "$sha" ] || continue
    src="$R/fix1/$rel"; [ -f "$src" ] || fail "fix: $src missing"
    [ "$(sha256sum "$src" | cut -d' ' -f1)" = "$sha" ] || fail "fix: $src is not the reviewed fixed file"
    cp -p "$src" "$R/$rel"
  done < "$R/mh1/FIXED.sha256"
  rows_ok "$R/mh1/FIXED.sha256" > "$O/rows_fixed.log" 2>&1 || fail "after the fix (see $O/rows_fixed.log)"
  rm -rf /tmp/mh1_pycache
  mark fix; say "done fix: $(head -1 "$O/rows_fixed.log")"
fi

if ! done_step tests; then
  say "start tests"
  rows_ok "$R/mh1/FIXED.sha256" > /dev/null 2>&1 || fail "tests: the code is not the fixed code"
  python -u "$C/c_tests_info.py" --parts pure cv --workers 8 --report "$O/c_tests_info_fixed.json" > "$O/c_tests_info_fixed.log" 2>&1 \
    || fail "c_tests_info --parts pure cv (see $O/c_tests_info_fixed.log)"
  grep -q " 0 failed" "$O/c_tests_info_fixed.log" || fail "c_tests_info reports failures (see $O/c_tests_info_fixed.log)"
  python -u "$C/tests_campaign_c.py" > "$O/tests_campaign_c_fixed.log" 2>&1 || fail "tests_campaign_c (see $O/tests_campaign_c_fixed.log)"
  grep -q "CHECKS PASSED" "$O/tests_campaign_c_fixed.log" || fail "tests_campaign_c did not pass (see $O/tests_campaign_c_fixed.log)"
  mark tests; say "done tests: $(grep -E 'checks,' "$O/c_tests_info_fixed.log" | tail -1); $(tail -1 "$O/tests_campaign_c_fixed.log")"
fi

if ! done_step gate; then
  rows_ok "$R/mh1/FIXED.sha256" > /dev/null 2>&1 || fail "gate: the code is not the fixed code"
  run gate_truth "$RJ/gate_truth.json"
  python -u "$V/mh1_compare.py" "$O/gate_truth.jsonl" "$RJ/gate_expected.sha256" "$RJ/gate_truth.json" > "$O/gate_truth_compare.log" 2>&1 \
    || fail "gate: true positions do not reproduce deviation 1's rows (see $O/gate_truth_compare.log)"
  run gate_oracle "$RJ/gate_oracle.json"
  python -u "$V/mh1_compare.py" "$O/gate_oracle.jsonl" "$RJ/gate_expected.sha256" "$RJ/gate_oracle.json" > "$O/gate_oracle_compare.log" 2>&1 \
    || fail "gate: the oracle does not reproduce Stage 2's rows (see $O/gate_oracle_compare.log)"
  mark gate; say "done gate: truth $(tail -1 "$O/gate_truth_compare.log"); oracle $(tail -1 "$O/gate_oracle_compare.log")"
fi

if ! done_step runs; then
  rows_ok "$R/mh1/FIXED.sha256" > "$O/rows_runs.log" 2>&1 || fail "runs: the code is not the fixed code (see $O/rows_runs.log)"
  run mh1_truth "$RJ/mh1_truth.json"
  run mh1_oracle "$RJ/mh1_oracle.json"
  mark runs
fi

say "MH1 COMPLETE: $(wc -l < "$O/mh1_truth.jsonl") + $(wc -l < "$O/mh1_oracle.jsonl") result lines. Collect with vast/mh1_collect.sh (the machine is kept 90 min)"
( cd "$O" && find . -type f ! -name MANIFEST.sha256 ! -name DONE ! -name chain.log ! -name chain.out ! -name '*.tmp' ! -name .lock \
    ! -path './models/*' -print0 | sort -z | xargs -0 sha256sum ) > /tmp/mh1_manifest.tmp && [ -s /tmp/mh1_manifest.tmp ] \
  && mv /tmp/mh1_manifest.tmp "$O/MANIFEST.sha256" || fail "manifest"
keep_for 5400
date -u '+%F %T' > "$O/DONE"
date -u '+%F %T' > /workspace/out/DONE

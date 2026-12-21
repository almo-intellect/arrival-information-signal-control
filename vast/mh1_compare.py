"""
Addendum MH1 (experiments/CAMPAIGN_C_DEVIATIONS.md, 2026-12-20; exploratory): compare the gate runs of the MH1 machine with the stored rows.

    python mh1_compare.py <results.jsonl> <expected.sha256> <jobs.json>

<expected.sha256> holds, per job, the SHA-256 of the stored row without its run-time fields, as canonical JSON (sorted keys, no spaces):
no result value goes to the rented machine, only these digests. The run-time fields are the row's seconds and finished, and, in rows of
the rollout oracle, the wall-clock values inside "oracle" (seconds, ms_per_rollout, slowest_ms; its other values, mode, after, rollouts
and truncated, are compared: truncated counts rollouts that reached the simulation's end, never a time limit). Every job of <jobs.json>
must have exactly one result row and one digest, and the digest of the new row must equal the stored one. Prints one line per
difference and a summary; exit 0 only if all are equal. Adapted from vast/rerun_compare.py (deviation 1).
"""
import hashlib
import json
import sys

RUN_TIME = {"seconds", "finished"}
ORACLE_CLOCK = {"seconds", "ms_per_rollout", "slowest_ms"}


def digest(row):
    core = {k: v for k, v in row.items() if k not in RUN_TIME}
    if isinstance(core.get("oracle"), dict):
        core["oracle"] = {k: v for k, v in core["oracle"].items() if k not in ORACLE_CLOCK}
    return hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def key(arm, condition, scenario, seed):
    return f"{arm}|{condition}|{scenario}|{seed}"


def main(results, expected, jobs):
    got = {}
    bad = 0
    for n, line in enumerate(open(results, encoding="utf-8"), 1):
        if line.strip():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:   # a line cut by a hard stop: the runner skips it and runs the job again
                print(f"UNDECODABLE line {n} of {results}")
                bad += 1
                continue
            k = key(r["arm"], r["condition"], r["scenario"], r["seed"])
            if k in got:
                print(f"TWICE {k} (line {n})")
                bad += 1
                continue
            got[k] = r
    want = {}
    for line in open(expected, encoding="utf-8").read().splitlines():
        if line.strip():
            d, k = line.split("  ", 1)
            want[k] = d
    keys = [key(*j) for j in json.load(open(jobs))]
    for k in keys:
        if k not in got or k not in want:
            print(f"MISSING {k}: result {'yes' if k in got else 'no'}, digest {'yes' if k in want else 'no'}")
            bad += 1
        elif digest(got[k]) != want[k]:
            print(f"DIFFERS {k}: delay {got[k].get('after', {}).get('all', {}).get('delay')}")
            bad += 1
    extra = sorted(set(got) - set(keys))
    if extra:
        print(f"EXTRA result rows not in the job list: {len(extra)}, e.g. {extra[:3]}")
        bad += 1
    print(f"{len(keys) - min(bad, len(keys))} of {len(keys)} jobs equal to the stored rows (run-time fields aside); {bad} problems")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))

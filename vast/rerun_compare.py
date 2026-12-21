"""
Deviation 1 (experiments/CAMPAIGN_C_DEVIATIONS.md, 2026-12-20): compare the gate runs of the re-run machine with the original Stage-2 rows.

    python rerun_compare.py <results.jsonl> <expected.sha256> <jobs.json>

<expected.sha256> holds, per job, the SHA-256 of the original row without its run-time fields (seconds, finished), as canonical JSON
(sorted keys, no spaces): no result value goes to the rented machine, only these digests. Every job of <jobs.json> must have exactly
one result row and one digest, and the digest of the new row must equal the original's. Prints one line per difference and a summary;
exit 0 only if all are equal. Used on the machine by vast/rerun_chain.sh (gate_old: frozen code; gate_new: fixed code on arms the fix
does not touch); vast_results/stage2/rerun1/local_only/gate_expected.jsonl keeps the original rows on the workstation for a diff.
"""
import hashlib
import json
import sys

RUN_TIME = {"seconds", "finished"}   # the only wall-clock fields of the gate arms' rows; rollout arms (not in the gates) also carry
                                     # wall-clock values inside "oracle" (seconds, ms_per_rollout, slowest_ms)


def digest(row):
    core = {k: v for k, v in row.items() if k not in RUN_TIME}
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
    print(f"{len(keys) - min(bad, len(keys))} of {len(keys)} jobs equal to the original rows (run-time fields aside); {bad} problems")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))

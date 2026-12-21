"""
Deviation 1, earlier stages (2026-12-20): compare the gate runs of the repeat machine with the stored rows of Stage 0, Stage 1 and Study 1.
vast/rerun_compare.py (deviation 1) with one addition: --fields, for campaign-B rows, which hold 12 fields (the current campaign_b.py
also writes green_max and green_mean): the new row is restricted to those fields before its digest is taken.

    python rerun2_compare.py <results.jsonl> <expected.sha256> <jobs.json> [--fields a,b,c]

<expected.sha256> holds, per job, the SHA-256 of the stored row without its run-time fields (seconds, finished) as canonical JSON (sorted
keys, no spaces; with --fields only those fields): no stored result goes to the rented machine, only these digests. Every job must have
exactly one result row and one digest, and the digests must be equal. Exit 0 only if all are equal.
"""
import hashlib
import json
import sys

RUN_TIME = {"seconds", "finished"}


def digest(row, fields=None):
    core = {k: v for k, v in row.items() if k not in RUN_TIME and (fields is None or k in fields)}
    return hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def key(arm, condition, scenario, seed):
    return f"{arm}|{condition}|{scenario}|{seed}"


def main(results, expected, jobs, fields=None):
    bad = 0
    got = {}
    for n, line in enumerate(open(results, encoding="utf-8"), 1):
        if line.strip():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                print(f"UNDECODABLE line {n} of {results}")
                bad += 1
                continue
            k = key(r["arm"], r["condition"], r["scenario"], r["seed"])
            if k in got:
                print(f"TWICE {k} (line {n})")
                bad += 1
                continue
            got[k] = r
    want = dict(reversed(line.split("  ", 1)) for line in open(expected, encoding="utf-8").read().splitlines() if line.strip())
    keys = [key(*j) for j in json.load(open(jobs))]
    for k in keys:
        if k not in got or k not in want:
            print(f"MISSING {k}: result {'yes' if k in got else 'no'}, digest {'yes' if k in want else 'no'}")
            bad += 1
        elif digest(got[k], fields) != want[k]:
            print(f"DIFFERS {k}: delay {got[k].get('after', {}).get('all', {}).get('delay')}")
            bad += 1
    extra = sorted(set(got) - set(keys))
    if extra:
        print(f"EXTRA result rows not in the job list: {len(extra)}, e.g. {extra[:3]}")
        bad += 1
    print(f"{len(keys) - min(bad, len(keys))} of {len(keys)} jobs equal to the stored rows (run-time fields aside"
          f"{'; fields ' + ','.join(sorted(fields)) if fields else ''}); {bad} problems")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    args = sys.argv[1:]
    fields = None
    if "--fields" in args:
        i = args.index("--fields")
        fields = set(args[i + 1].split(","))
        args = args[:i] + args[i + 2:]
    sys.exit(main(*args[:3], fields=fields))

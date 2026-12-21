"""
Deviation 1 (experiments/CAMPAIGN_C_DEVIATIONS.md, 2026-12-20): what the fix changed, from the original and the repeated runs and from the
two frozen analyses. Descriptive; simulation results.

    python dev1_compare.py <original analysis_input> <stage2_rerun1.jsonl> <stage2_stats.json> <stage2_stats_dev1.json> <out.json>

1. Run by run (same arm, network, level and seed; the same vehicles): delay of the repeated run minus the original, in seconds per
   vehicle, by arm, network kind and demand level (mean, SD over seeds' differences, share of runs changed).
2. The analyses: H1-H3 (primary, by kind, by network) must be equal in every number; the secondary values that changed are listed with
   their old and new values (dominance labels by band and level, the decomposition's information values, the connected-vehicle shares,
   the isolated signals' rows, the P3/P4 truth rows, the table of mean delays for the affected arms).
"""
import collections
import json
import math
import os
import sys

KINDS = {"na": "N-a", "np": "N-p", "ni": "N-i"}


def rows(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out[(r["arm"], r["condition"], r["scenario"], r["seed"])] = r
    return out


def flat(o, prefix=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flat(v, f"{prefix}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from flat(v, f"{prefix}[{i}]")
    else:
        yield prefix, o


def main(src, rerun_path, old_stats, new_stats, out):
    rerun = rows(rerun_path)
    orig = {}
    for name in os.listdir(src):
        if name.endswith(".jsonl"):
            orig.update({k: v for k, v in rows(os.path.join(src, name)).items() if k in rerun})
    assert set(orig) == set(rerun), "the repeated runs do not match the original jobs"
    cells = collections.defaultdict(list)
    for k, new in rerun.items():
        arm, cond, sc, seed = k
        old = orig[k]
        d = new["after"]["all"]["delay"] - old["after"]["all"]["delay"]
        cells[(arm, KINDS[cond[:2]], sc.replace("ed", ""))].append(d)
    runs = {}
    for (arm, kind, level), ds in sorted(cells.items()):
        n = len(ds); m = sum(ds) / n
        sd = math.sqrt(sum((x - m) ** 2 for x in ds) / (n - 1)) if n > 1 else 0.0
        runs.setdefault(arm, {}).setdefault(kind, {})[level] = {"runs": n, "mean_delay_change_s": round(m, 4), "sd_s": round(sd, 4),
                                                                "changed": sum(abs(x) > 1e-12 for x in ds)}
    A, B = json.load(open(old_stats)), json.load(open(new_stats))
    prim = {"primary_equal": A["primary"] == B["primary"], "by_kind_equal": A["by_kind"] == B["by_kind"],
            "by_network_equal": A["by_network"] == B["by_network"],
            "networks_outside_H1_margin_equal": A["networks_outside_H1_margin"] == B["networks_outside_H1_margin"]}
    fa, fb = dict(flat(A["secondary"])), dict(flat(B["secondary"]))
    changed = {k: (fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)}
    groups = collections.Counter(k.split("/")[1] for k in changed)
    res = {"note": "deviation 1: repeated runs of truth and cv<p> against the original runs (simulation); seconds per vehicle",
           "runs_by_arm_kind_level": runs, "primary": prim, "secondary_values_changed": len(changed),
           "secondary_values_total": len(fa), "secondary_changed_by_block": dict(groups)}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(prim))
    print(f"secondary values changed: {len(changed)} of {len(fa)}; by block {dict(groups)}")
    for arm, kinds in runs.items():
        print(arm)
        for kind, levels in kinds.items():
            print("   ", kind, {lv: (v["mean_delay_change_s"], f"{v['changed']}/{v['runs']}") for lv, v in levels.items()})


if __name__ == "__main__":
    main(*sys.argv[1:6])

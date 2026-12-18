"""
Statistics of campaign B, fixed before any test run (experiments/CAMPAIGN_B.md).

    python stats_b.py <folder with main.jsonl, seeds.jsonl, cases.jsonl, fm.jsonl, standard_test.jsonl, original.jsonl, schedule.jsonl> <arms.json> <out.json>

Delay of a run: mean over all vehicles that should have started after the warm-up of (time lost on the way + time waiting to enter), finished or not.
d = 100 * (delay X - delay Y) / delay of the corrected controller without a forecast, same street, demand and seed ("points").
Estimate: mean of the cell means (cell = street x demand), all cells with the same weight. Interval: bootstrap of the seeds within cells, spread
widened by sqrt(k / (k - 1)). Test: sign flips of whole seeds' differences within cells (10,000), statistic = the estimate, two-sided. Holm within
each family. Equivalent: 90% interval inside +-2 points. Streets: t interval over the street means.
"""
import collections
import json
import os
import sys

import numpy as np
from scipy import stats

B, MARGIN, SEED = 10_000, 2.0, 20261218
LOADS = ["x40", "x55", "x70", "x85", "x100"]


def read(path):
    out = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line); out[(r["arm"], r["condition"], r["scenario"], r["seed"])] = r
    return out


def delay(r, group="all", what="delay"):
    return r["after"][group][what]


def holm(p):
    order, out, running = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i]); out[i] = min(running, 1.0)
    return [float(v) for v in out]


def cells(runs, x, y, ref, conditions, loads, value=delay):
    """{cell: differences in points by seed}; only seeds that all three arms have"""
    out = {}
    for c in conditions:
        for l in loads:
            seeds = sorted(s for (a, cc, ll, s) in runs if a == x and cc == c and ll == l and (y, c, l, s) in runs and (ref, c, l, s) in runs)
            if seeds:
                out[(c, l)] = np.array([100 * (value(runs[(x, c, l, s)]) - value(runs[(y, c, l, s)])) / value(runs[(ref, c, l, s)]) for s in seeds])
    return out


def summary(cell, rng=None):
    rng = rng or np.random.default_rng(SEED)
    means = np.array([v.mean() for v in cell.values()]); est = float(means.mean())
    boot, flip = np.zeros(B), np.zeros(B)
    for v in cell.values():
        k = len(v)
        pick = v[rng.integers(0, k, (B, k))].mean(axis=1) - v.mean()
        boot += pick * np.sqrt(k / max(k - 1, 1)); flip += (v * rng.choice([-1.0, 1.0], (B, k))).mean(axis=1)
    boot, flip = est + boot / len(cell), flip / len(cell)
    lo, hi = np.percentile(boot, [5, 95]); streets = collections.defaultdict(list)
    for (c, _), v in cell.items():
        streets[c].append(v.mean())
    m = np.array([np.mean(v) for v in streets.values()])
    out = {"d": est, "ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])], "ci90": [float(lo), float(hi)], "equivalent": bool(-MARGIN < lo and hi < MARGIN),
           "p": float((1 + np.sum(np.abs(flip) >= abs(est) - 1e-12)) / (B + 1)), "runs": int(sum(len(v) for v in cell.values())), "cells": len(cell),
           "better": int(sum((v < 0).sum() for v in cell.values())), "worse": int(sum((v > 0).sum() for v in cell.values())), "street_means": {c: float(np.mean(v)) for c, v in streets.items()}}
    if len(m) > 2:
        half = stats.t.ppf(0.975, len(m) - 1) * m.std(ddof=1) / np.sqrt(len(m)); out["ci95_over_streets"] = [float(est - half), float(est + half)]
    return out


def family(rows):
    rows = [r for r in rows if r]
    for r, p in zip(rows, holm([r["p"] for r in rows])):
        r["holm"] = p
    return rows


def compare(runs, x, y, ref, conditions, loads, **tags):
    c = cells(runs, x, y, ref, conditions, loads)
    return dict(summary(c), x=x, y=y, **tags) if c else None


def levels(runs, arms, conditions, loads, ref):
    """Mean delay and other measures of every arm, only over runs that all arms of the list have"""
    keys = set.intersection(*[{k[1:] for k in runs if k[0] == a and k[1] in conditions and k[2] in loads} for a in arms]) if arms else set()
    out = {"runs": len(keys)}
    for a in arms:
        rows = [runs[(a, *k)] for k in sorted(keys)]
        if rows:
            out[a] = {"delay": float(np.mean([delay(r) for r in rows])), "main": float(np.mean([delay(r, "arterial") for r in rows])), "cross": float(np.mean([delay(r, "cross") for r in rows])),
                      "p95": float(np.mean([delay(r, what="delay_p95") for r in rows])), "stops": float(np.mean([delay(r, what="stops") for r in rows])), "stopped": float(np.mean([delay(r, what="stopped") for r in rows])),
                      "not_entered": int(sum(r["after"]["all"]["vehicles"] - r["after"]["all"]["entered"] for r in rows)), "error_20s": (float(np.mean([r["forecast_error"]["next_20s"] for r in rows])) if rows[0].get("forecast_error") else None),
                      "by_load": {l: float(np.mean([delay(runs[(a, *k)]) for k in keys if k[1] == l])) for l in loads if any(k[1] == l for k in keys)}}
    return out


def over_models(runs, models, y, ref, conditions, loads):
    """Re-trained models against one arm: model means, and an interval from resampling models and seeds together"""
    c = [cells(runs, m, y, ref, conditions, loads) for m in models]
    if not all(c):
        return None
    rng, names = np.random.default_rng(SEED), list(c[0]); est = [float(np.mean([v.mean() for v in q.values()])) for q in c]
    boot = np.zeros(B)
    for b in range(B):
        pick = rng.integers(0, len(models), len(models)); total = 0.0
        for n in names:
            k = len(c[0][n]); s = rng.integers(0, k, k); total += np.mean([c[m][n][s].mean() for m in pick])
        boot[b] = total / len(names)
    return {"y": y, "models": dict(zip(models, est)), "d": float(np.mean(est)), "sd": float(np.std(est, ddof=1)), "ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])]}


def main(folder, arms_file, out):
    A = json.load(open(arms_file)); none, streets, F = A["none"], A["streets"], lambda n: read(os.path.join(folder, n + ".jsonl"))
    runs, res = F("main"), {}
    res["primary"] = family([compare(runs, A["compact"], A[k], none, streets, LOADS, name=f"trained model minus {k}") for k in ("projection", "shared")])
    res["against_none"] = family([compare(runs, A[k], none, none, streets, LOADS, name=k) for k in ("recent", "projection", "dispersed", "shared", "ridge", "compact", "truth")])
    res["by_load"] = family([compare(runs, A["compact"], A[k], none, streets, [l], name=k, load=l) for k in ("projection", "shared") for l in LOADS])
    res["by_street"] = family([compare(runs, A["compact"], A[k], none, [s], LOADS, name=k, street=s) for k in ("projection", "shared") for s in streets])
    res["none_by_load"] = family([compare(runs, A[k], none, none, streets, [l], name=k, load=l) for k in ("projection", "shared", "compact", "truth") for l in LOADS])
    res["others"] = family([compare(runs, A[x], A[y], none, streets, LOADS, name=f"{x} minus {y}") for x, y in (("shared", "projection"), ("ridge", "compact"), ("truth", "compact"), ("dispersed", "projection"))])
    res["levels"] = levels(runs, [A[k] for k in ("none", "recent", "projection", "dispersed", "shared", "ridge", "compact", "truth")], streets, LOADS, none)
    seeds = {**runs, **F("seeds")}
    res["re_trained"] = [over_models(seeds, A["models"], A[k] if k != "none" else none, none, streets, LOADS) for k in ("none", "projection", "shared")]
    cases = F("cases")
    res["cases"] = {k: family([compare(cases, A[x], A[y] if y != "none" else none, none, [c], loads, name=f"{x} minus {y}", case=c) for c, loads in A["cases"].items()]) for k, x, y in
                    (("compact - projection", "compact", "projection"), ("compact - shared", "compact", "shared"), ("compact - none", "compact", "none"), ("projection - none", "projection", "none"), ("shared - none", "shared", "none"))}
    res["cases_levels"] = {c: levels(cases, [A[k] for k in ("none", "projection", "shared", "ridge", "compact", "truth")], [c], loads, none) for c, loads in A["cases"].items()}
    fm = F("fm")
    res["foundation"] = family([compare(fm, A["foundation"], A[k] if k != "none" else none, none, A["fm_streets"], ["w55", "w85"], name=f"foundation model minus {k}") for k in ("compact", "projection", "shared", "none")])
    res["foundation_levels"] = levels(fm, [A[k] for k in ("none", "projection", "shared", "compact", "foundation")], A["fm_streets"], ["w55", "w85"], none)
    best = {}
    for (a, c, l, s), r in F("standard_test").items():
        best[(a.split(":")[0], c, l, s)] = r
    both = {**runs, **best}; kinds = ("fixed", "coord", "act", "mp")
    res["standard"] = family([compare(both, k, none, none, streets, LOADS, name=f"{k} minus look-ahead without a forecast") for k in kinds])
    res["standard_best"] = {f"{c}|{l}": min(((float(np.mean([delay(r) for q, r in best.items() if q[0] == k and q[1] == c and q[2] == l])), k) for k in kinds if any(q[0] == k and q[1] == c and q[2] == l for q in best)), default=None) for c in streets for l in LOADS}
    res["standard_levels"] = levels(both, list(kinds) + [none, A["projection"], A["shared"], A["compact"]], streets, LOADS, none)
    old = {**runs, **F("original")}
    res["original"] = family([compare(old, A["original"][k], none, none, streets, LOADS, name=f"original controller, {k}, minus corrected without a forecast") for k in ("none", "projection", "compact", "positions")]
                             + [compare(old, A["original"]["compact"], A["original"]["projection"], none, streets, LOADS, name="original controller: trained model minus projection")])
    sched = {**runs, **F("schedule")}
    res["schedule"] = family([compare(sched, A["schedule"][k], A["schedule"]["none"], none, streets, LOADS, name=f"schedule-driven: {k} minus none") for k in ("projection", "shared", "compact")]
                             + [compare(sched, A["schedule"]["none"], none, none, streets, LOADS, name="schedule-driven minus look-ahead, both without a forecast")])
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    for r in res["primary"]:
        print(f"{r['name']}: {r['d']:+.2f} {np.round(r['ci95'], 2)} over streets {np.round(r.get('ci95_over_streets', [np.nan, np.nan]), 2)} Holm p {r['holm']:.4f} equivalent within {MARGIN}: {r['equivalent']} ({r['runs']} runs, {r['better']} better, {r['worse']} worse)")


if __name__ == "__main__":
    main(*sys.argv[1:4])

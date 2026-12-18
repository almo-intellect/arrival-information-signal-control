"""
Statistics of campaign A, by the rules of experiments/CAMPAIGN_A.md (fixed before any run).

    python stats.py <runs.jsonl> <out.json>

d(X - Y) = 100 * (wait X - wait Y) / wait of none/h20, per run (same street, scenario and seed).
Wilcoxon signed-rank (two-sided, exact also with ties, zeros dropped), Holm within a family, bootstrap
over the 15 pairs with the seeds resampled inside each scenario (10,000 resamples).

Changed after the code review of 2026-12-17, before any result was read: the bootstrap spread is widened by
sqrt(k / (k - 1)) for k seeds per scenario (plain percentile intervals covered 88% instead of 95%); rule 2
counts equivalence after Holm like the other rules; the direction of a difference is that of the rank test,
and a mean of the other sign is flagged; families have one test per street and comparison, as planned;
controllers that never read the loops are not repeated on the two fault conditions; the accuracy slope
compares variants within the same run; minimum detectable differences use t quantiles.
"""
import json
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

STREETS = ["base", "short", "long", "slow", "fast", "mixed", "six"]
FAULTS, TURNS = ["miss20", "far_dead"], ["turns20", "turns35", "mixed_turns", "cross1_turns", "wide_turns"]
NINE, ALL = STREETS + FAULTS, STREETS + FAULTS + TURNS
SCENARIOS, SEEDS = ["moderate", "heavy", "rush"], [1, 2, 3, 4, 5]
LOOP_FREE = ("none", "positions", "pressure", "maxpressure", "greenwave", "actuated", "fixed", "plan:")
REF, MARGIN, B = "none/h20", 3.0, 10_000
COMPACT, PROJECTION = "compact/h25/w0.5", "projection/h25/w0.5"
TUNE = {"none": [f"none/h{h}" for h in (15, 20, 25, 30)]}
TUNE.update({k: [f"{k}/h25/w{w}" for w in ("0.25", "0.5", "0.75", "1")] for k in ("compact", "projection", "positions")})
PLANS = [f"plan:{c}-{s}-{p}" for c in (60, 80, 100) for s in (0.6, 0.7) for p in ("simultaneous", "eb", "wb", "alternate")]


class Runs:
    def __init__(self, path):
        self.by = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                self.by[(r["arm"], r["condition"], r["scenario"], r["seed"])] = r

    def run(self, arm, condition, scenario, seed):
        if condition in FAULTS and arm.startswith(LOOP_FREE):
            condition = "base"  # these controllers never read the loops
        return self.by.get((arm, condition, scenario, seed))

    def waits(self, arm, condition):
        """[3 scenarios, 5 seeds], or None if a run is missing"""
        rows = [[self.run(arm, condition, sc, s) for s in SEEDS] for sc in SCENARIOS]
        return None if any(r is None for row in rows for r in row) else np.array([[r["wait"] for r in row] for row in rows])

    def mean_of(self, arm, condition, get):
        values = [get(self.run(arm, condition, sc, s)) for sc in SCENARIOS for s in SEEDS]
        return float(np.mean([v for v in values if v is not None])) if any(v is not None for v in values) else None


def holm(ps):
    """Holm-adjusted p-values; None entries stay None and do not count"""
    idx = [i for i, p in enumerate(ps) if p is not None]
    out, running = [None] * len(ps), 0.0
    for rank, i in enumerate(sorted(idx, key=lambda i: ps[i])):
        running = max(running, min(1.0, (len(idx) - rank) * ps[i]))
        out[i] = running
    return out


def resamples(seed=20261217):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 5, size=(B, 3, 5))


PICK = resamples()


def widen(dist, k):
    """A bootstrap over k values has (k - 1) / k of the true variance; undo that"""
    return dist.mean() + (dist - dist.mean()) * np.sqrt(k / (k - 1))


def boot(values):
    """Bootstrap distribution of the mean of a [3, 5] array, seeds resampled within scenarios"""
    return widen(np.take_along_axis(np.broadcast_to(values, (B, 3, 5)), PICK, axis=2).mean(axis=(1, 2)), 5)


def signed_ranks(d):
    """(W+ - W-) over the non-zero differences, with mid-ranks: its sign is the direction of the rank test"""
    d = d[np.abs(d) > 0]
    return float((np.sign(d) * stats.rankdata(np.abs(d))).sum()) if len(d) else 0.0


def wilcoxon(d):
    """Exact two-sided p-value over all sign assignments (mid-ranks for ties); beyond 20 pairs scipy's exact or normal one"""
    d = d[np.abs(d) > 0]
    if len(d) == 0:
        return 1.0
    ranks = stats.rankdata(np.abs(d))
    if len(d) > 20:
        ties = len(np.unique(ranks)) < len(d)
        return float(stats.wilcoxon(d, method="approx" if ties else "exact").pvalue)
    doubled = np.rint(2 * ranks).astype(int)  # whole numbers also with mid-ranks
    ways = np.zeros(doubled.sum() + 1)
    ways[0] = 1
    for r in doubled:
        ways[r:] = ways[r:] + ways[:-r].copy()
    ways /= 2.0 ** len(d)
    w = doubled[d > 0].sum()
    return float(min(1.0, 2 * min(ways[:w + 1].sum(), ways[w:].sum())))


def compare(runs, x, y, condition):
    wx, wy, w0 = (runs.waits(a, condition) for a in (x, y, REF))
    if wx is None or wy is None or w0 is None:
        return None
    d = 100 * (wx - wy) / w0
    dist = boot(d)
    flat = d.ravel()
    sd = float(flat.std(ddof=1))
    se = sd / np.sqrt(15)
    # two one-sided t-tests against the margin, and the 90% interval they correspond to
    p_low, p_high = (1 - stats.t.cdf((flat.mean() + MARGIN) / se, 14), stats.t.cdf((flat.mean() - MARGIN) / se, 14)) if se else (0.0, 0.0)
    ratio = [100 * (np.take_along_axis(np.broadcast_to(w, (B, 3, 5)), PICK, axis=2)).mean(axis=(1, 2)) for w in (wx, wy)]
    change = widen(ratio[0] / ratio[1] * 100 - 100, 5)
    pair = [runs.run(a, condition, sc, s) for a in (x, y, REF) for sc in SCENARIOS for s in SEEDS]
    assert len({(r.get("interface"), r.get("end")) for r in pair}) == 1, "runs of one comparison differ in interface or length"
    direction = float(np.sign(signed_ranks(flat)))
    return {"x": x, "y": y, "condition": condition, "mean_wait_x": float(wx.mean()), "mean_wait_y": float(wy.mean()),
            "d": float(flat.mean()), "ci95": [float(v) for v in np.percentile(dist, [2.5, 97.5])],
            "sd": sd, "wins": int((flat < 0).sum()), "ties": int((flat == 0).sum()), "losses": int((flat > 0).sum()),
            "direction": direction, "mean_disagrees": bool(direction and np.sign(flat.mean()) != direction),
            "p": wilcoxon(flat), "p_equivalence": float(max(p_low, p_high)),
            "change_of_means_pct": float(100 * (wx.mean() / wy.mean() - 1)),
            "change_ci95": [float(v) for v in np.percentile(change, [2.5, 97.5])]}


def family(runs, pairs, conditions):
    """One Holm family: every (x, y) pair on every condition (fault conditions only for arms that read the loops)"""
    rows = [compare(runs, x, y, c) for x, y in pairs for c in conditions
            if not (c in FAULTS and x.startswith(LOOP_FREE) and y.startswith(LOOP_FREE))]
    for r, p, e in zip([r for r in rows if r], holm([r["p"] if r else None for r in rows if r]),
                       holm([r["p_equivalence"] if r else None for r in rows if r])):
        r["holm"], r["holm_equivalence"] = p, e
        # smallest difference found with 80% power at the strictest Holm level
        z = stats.t.ppf(1 - 0.05 / len([q for q in rows if q]) / 2, 14) + stats.t.ppf(0.8, 14)
        r["minimum_detectable"] = float(z * r["sd"] / np.sqrt(15))
    return {"tests": len([r for r in rows if r]), "missing": sum(r is None for r in rows), "rows": [r for r in rows if r]}


def best(runs, arms, condition):
    scores = {}
    for arm in arms:
        w = [runs.run(arm, condition, sc, s) for sc in ("moderate", "heavy") for s in (101, 102, 103)]
        if any(r is None for r in w):
            return None, {}
        scores[arm] = float(np.mean([r["wait"] for r in w]))
    return min(scores, key=lambda a: (scores[a], arms.index(a))), scores


def oracle(runs, street, kind, variants):
    """
    Waiting change of every oracle run against the error of its own forecasts in the loop. Main slope: between the
    variants of the same run (scenario and seed removed), so that demand does not enter; the pooled one is kept beside it
    """
    arms = [f"{kind}-{v}/h25/w0.5" for v in variants]
    err, d, names = [], [], []
    for a in arms:
        for i, sc in enumerate(SCENARIOS):
            for j, s in enumerate(SEEDS):
                r, r0 = runs.run(a, street, sc, s), runs.run(REF, street, sc, s)
                if r is None or r0 is None:
                    return None
                err.append(r["forecast_error"]["next_20s"]); d.append(100 * (r["wait"] - r0["wait"]) / r0["wait"]); names.append((a, i, j))
    err, d = np.array(err).reshape(len(arms), 3, 5), np.array(d).reshape(len(arms), 3, 5)
    pooled = lambda e, y: float(np.polyfit(e.ravel(), y.ravel(), 1)[0])
    inside = lambda z: z - z.mean(axis=0, keepdims=True)
    slope = lambda e, y: float((inside(e) * inside(y)).sum() / (inside(e) ** 2).sum())
    rng = np.random.default_rng(20261217)
    dist = []
    for _ in range(B):  # a paired run (scenario, seed) is resampled with all its variants
        pick = rng.integers(0, 5, (3, 5))
        take = lambda z: np.stack([z[:, i, pick[i]] for i in range(3)], axis=1)
        dist.append(slope(take(err), take(d)))
    own = runs.mean_of(COMPACT, street, lambda r: r["forecast_error"]["next_20s"])
    per = {a: {"error": float(err[k].mean()), "d": float(d[k].mean())} for k, a in enumerate(arms)}
    span = [min(p["error"] for p in per.values()), max(p["error"] for p in per.values())]
    dist = widen(np.array(dist), 5)
    return {"street": street, "oracle": kind, "slope_points_per_car": slope(err, d), "slope_pooled": pooled(err, d), "ci95": [float(v) for v in np.percentile(dist, [2.5, 97.5])],
            "compact_error": own, "span": span, "informative": span[0] <= own - 0.3 and span[1] >= own + 0.3, "variants": per}


def main(path, out):
    runs = Runs(path)
    res = {"runs": len(runs.by), "reference": REF, "margin_points": MARGIN, "bootstrap": B}
    F = res["families"] = {}
    F["primary_projection_vs_compact"] = family(runs, [(PROJECTION, COMPACT)], NINE)
    rows = F["primary_projection_vs_compact"]["rows"]
    compact_better = sum(r["holm"] < 0.05 and r["direction"] > 0 for r in rows)
    projection_better = sum(r["holm"] < 0.05 and r["direction"] < 0 for r in rows)
    equivalent = sum(r["holm_equivalence"] < 0.05 for r in rows)
    res["primary_counts"] = {"compact_better": compact_better, "projection_better": projection_better, "equivalent": equivalent, "of": len(rows),
                             "better_and_equivalent": sum(r["holm"] < 0.05 and r["holm_equivalence"] < 0.05 for r in rows),
                             "mean_disagrees_with_rank_test": sum(r["mean_disagrees"] for r in rows)}
    res["rule_3_abstract_must_name_it"] = [r["condition"] for r in rows if r["holm"] < 0.05 and r["direction"] < 0]
    res["primary_rule"] = ("1: the learned forecaster adds value beyond a projection" if compact_better >= 5 else
                           "3: the conclusion is reversed" if projection_better >= 5 else
                           "2: 'a forecast', not 'a learned forecaster'" if equivalent >= 5 else "4: reported condition by condition")
    F["horizon_none"] = family(runs, [("none/h25", REF)], STREETS)
    F["horizon_matched_compact"] = family(runs, [(COMPACT, "none/h25")], STREETS)
    res["horizon_share"] = {}
    for c in STREETS:
        w = [runs.waits(a, c) for a in (REF, "none/h25", COMPACT)]
        if all(x is not None for x in w):
            gain, part = w[0].mean() - w[2].mean(), w[0].mean() - w[1].mean()
            res["horizon_share"][c] = float(part / gain) if gain > 0 else None
    F["equal_horizon_20"] = family(runs, [("compact/h20/w0.5", REF)], ALL)
    F["horizon_matched_compact_turning_and_faults"] = family(runs, [(COMPACT, "none/h25")], FAULTS + TURNS)
    F["horizon_matched_projection"] = family(runs, [(PROJECTION, "none/h25")], ALL)
    for arm in (COMPACT, PROJECTION, "recent/h25/w0.5", "stock/h25/w0.5", "ridge/h25/w0.5", "positions/h25/w1", "positions/h25/w0.5"):
        F[f"{arm} vs {REF}"] = family(runs, [(arm, REF)], ALL)
    for k in ("recent", "stock", "ridge"):
        F[f"{k}_vs_compact"] = family(runs, [(f"{k}/h25/w0.5", COMPACT)], ALL)
    F["projection_vs_compact_turning"] = family(runs, [(PROJECTION, COMPACT)], TURNS)
    F["check"] = family(runs, [("compact+check/h25/w0.5", COMPACT)], ALL)
    F["projection_weight"] = family(runs, [("projection/h25/w1", PROJECTION)], ALL)
    tuned = {k: best(runs, arms, "base") for k, arms in TUNE.items()}
    res["tuning"] = {k: {"best": b, "mean_waits": s} for k, (b, s) in tuned.items()}
    if tuned["none"][0]:
        for k in ("compact", "projection", "positions"):
            if tuned[k][0]:
                F[f"tuned_{k}_vs_tuned_none"] = family(runs, [(tuned[k][0], tuned["none"][0])], STREETS)
        F["tuned_projection_vs_tuned_compact"] = family(runs, [(tuned["projection"][0], tuned["compact"][0])], STREETS)
    plans = {c: best(runs, PLANS, c) for c in STREETS}
    res["plans"] = {c: {"best": b, "mean_wait": s.get(b)} for c, (b, s) in plans.items()}
    for a in ("actuated", "maxpressure_cars", "pressure", "greenwave", "fixed"):
        F[f"none_vs_{a}"] = family(runs, [(REF, a)], STREETS)
    rows = [compare(runs, REF, b, c) for c, (b, _) in plans.items() if b]
    rows = [r for r in rows if r]
    for r, p in zip(rows, holm([r["p"] for r in rows])):
        r["holm"] = p
    F["none_vs_best_plan"] = {"tests": len(rows), "rows": rows}
    replay = ("exact", "jitter5", "jitter10", "jitter20", "swap25", "swap50", "bias08", "bias12", "late1", "early1")
    first = ("exact", "noise025", "noise05", "noise10", "noise20", "bias08", "bias12", "late1", "late2", "early1")
    res["accuracy_against_waiting"] = [o for o in (oracle(runs, s, k, v) for k, v in (("replay", replay), ("oracle", first)) for s in ("base", "long", "slow")) if o]
    waiting = [(r["statistics"] or {}).get("vehicles_waiting") or 0 for r in runs.by.values()]
    res["cars_never_inserted"] = {"runs_with_any": int(sum(w > 0 for w in waiting)), "most_in_one_run": int(max(waiting))}
    # descriptive measures
    arms = sorted({a for a, *_ in runs.by if not a.startswith("plan:")})
    table = res["measures"] = defaultdict(dict)
    get = lambda *path: (lambda r: None if r is None else __import__("functools").reduce(lambda d, k: d.get(k) if isinstance(d, dict) else None, path, r))
    for a in arms:
        for c in ALL:
            if runs.waits(a, c) is None:
                continue
            table[a][c] = {"wait": runs.mean_of(a, c, get("wait")), "wait_sd": float(runs.waits(a, c).std(ddof=1)),
                           "stops": runs.mean_of(a, c, get("trips", "all", "stops")), "time_loss": runs.mean_of(a, c, get("trips", "all", "time_loss")),
                           "time_loss_p95": runs.mean_of(a, c, get("trips", "all", "time_loss_p95")),
                           "arterial_time_loss": runs.mean_of(a, c, get("trips", "arterial", "time_loss")),
                           "cross_time_loss": runs.mean_of(a, c, get("trips", "cross", "time_loss")),
                           "depart_delay": runs.mean_of(a, c, get("trips", "all", "depart_delay")),
                "total_delay_h": runs.mean_of(a, c, get("trips", "total_delay_h")), "unfinished": runs.mean_of(a, c, get("trips", "unfinished")),
                           "never_inserted": runs.mean_of(a, c, get("statistics", "vehicles_waiting")),
                           "teleports": runs.mean_of(a, c, get("statistics", "teleports_total")),
                           "forecast_error_20s": runs.mean_of(a, c, get("forecast_error", "next_20s")),
                           "forecast_bias_20s": runs.mean_of(a, c, get("forecast_error", "bias_20s")),
                           "saturation_arterial_max": runs.mean_of(a, c, get("saturation", "arterial_max")),
                           "saturation_cross_max": runs.mean_of(a, c, get("saturation", "cross_max")), "check_off": runs.mean_of(a, c, get("check_off"))}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(f"{res['runs']} runs; families: {len(F)}; written to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])

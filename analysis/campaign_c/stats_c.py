"""
Statistics of Stage 1 (discovery, exploratory) and Stage 2 (confirmation, campaign C). Its SHA-256 is recorded in FROZEN.txt when
experiments/CAMPAIGN_C.md is frozen; after that it changes only by a written deviation (experiments/CAMPAIGN_C_DEVIATIONS.md). Tested on
invented data with known answers (test_stats_c.py); Stage 1 ran through it on 2026-12-18.

    python stats_c.py stage1 <runs folder> <layout.json> <out.json>     every *.jsonl in the folder is read
    python stats_c.py stage2 <runs folder> <layout.json> <out.json>
    python stats_c.py power  <runs folder> <layout.json> <out.json>     variance parts of H1 and its power in the Stage-2 design

Layout file (written by jobs_stage1.py for Stage 1; by jobs_stage2.py confirm for Stage 2, layout_stage2.json):
    {"streets": [...], "levels": ["x40", ...], "reference": <arm whose delay is the denominator of points>,
     "policies": {"P0": {"none": <arm>, "shared": <arm>, ...}, "P1": {...}, ...},     arms starting with "TODO:" or "TUNE:" are ignored
     "forecasts": [information levels the oracle must dominate], "standard": {<name>: <arm or label>}, optional "signals": {street: count},
     optional "standard_best": campaign B's standard_best_extended.json (path), for relabel() and the cross-level analysis,
     optional "lost_per_cycle": {street: s of green lost per cycle} for the lost-time share in the table,
     Stage 2 only: "primary": [12 corridor networks], "kinds": {"N-a": [...], "N-p": [...], "N-i": [...]}, "B": bound of H2 in s,
     optional "h3": {"x": [policy, info], "y": [policy, info]} for H3 restated or reversed, "isolated": {name: arm} (N-i only arms),
     "aliases": {"P2": "P1"} when P2's arms equal P1's}

Input of stats_c.py stage2 (CAMPAIGN_C.md section 12): the results of the job files of jobs_stage2.py confirm only (stage2_primary*,
stage2_secondary*, stage2_standard, stage2_isolated*, stage2_tod), with layout_stage2.json. A pilot row (seconds only, no "after") is
refused by read().

Scenario names (review finding 1, 2026-12-18): read() turns each run's scenario into its demand level (x55e, x55ed, x55 -> x55; the name is
kept in "scenario_name"), so the layout's levels stay x40..x100; one (arm, street, level, seed) on two route kinds (flows and explicit
vehicles) raises, and so does a (street, level, seed) cell whose runs differ in route kind or in the route file's SHA-256 (check_cells,
2026-12-18: arms are paired by seed only on the same vehicles). relabel() puts the models rotated over the seeds (nolink_s<k>,
general_s<k>) under one label (nolink, general).

Delay of a run, as in campaign B: mean over all vehicles that should have started after the warm-up of (time lost on the way + time waiting
to enter), finished or not: run["after"]["all"]["delay"]. Other measures: what = "stopped" (time standing still), "delay_p95", "stops";
group = "arterial" (main street) or "cross".

Unit. Seconds per vehicle first. Points beside them: 100 x (contrast in seconds) / (delay of the reference arm), seed by seed in the same
street, demand level and seed, then averaged like the seconds.

Cells. A cell is street x demand level. Every comparison is a linear contrast of arms (X minus Y; or the interaction of four arms), taken
seed by seed in each cell, on the seeds that every arm of the contrast and the reference have (pairs by seed).

Estimate. Mean of the cell means; every cell has the same weight.

Interval. Bootstrap of the seeds within cells (stratified by cell), B = 10,000. In each cell the deviation of the resampled mean from the cell
mean is widened by sqrt(k / (k - 1)) for k seeds (as stats_b.py). New here: the summed deviations are also multiplied by
t(0.95, df) / z(0.95), df = sum over cells of (k - 1), so that one-sided 5% decisions keep their size with few seeds (a single cell of 10
seeds: factor 1.114; 35 cells of 10 seeds: 1.003). 90% and 95% percentile intervals.

Tests, by inverting the same bootstrap distribution b (one rule for tests and intervals):
    two-sided, theta = 0:          p = min(1, 2 min(#(b <= 0) + 1, #(b >= 0) + 1) / (B + 1))
    superiority, theta < 0:        p = (#(b >= 0) + 1) / (B + 1)
    non-inferiority, theta > -m:   p = (#(b <= -m) + 1) / (B + 1)     (p < 0.05 when the lower end of the 90% interval is above -m)
    equivalence, |theta| < m:      p = the larger of the two one-sided p (p < 0.05 when the 90% interval lies inside (-m, m))
Holm within each family. Over networks: t interval of the network means (a network's mean = mean of its cell means), n - 1 degrees of
freedom. For H1 the two intervals are co-primary: the p of H1 is the largest of the one-sided p of both intervals and of both measures.

Ceiling (dominance rule). In a cell, the oracle "dominates" when, for every forecast arm F under the same policy, the upper end of the 90%
interval of (oracle - F) is below DELTA (0.25 s): the oracle is shown to be no worse than any forecast by more than DELTA. Only such cells
may be called a ceiling. A cell is "beaten" when some F is better than the oracle (one-sided p of oracle - F > 0, Holm over the arms of
the cell, below 0.05); otherwise "undecided". The literal rule (every point estimate of oracle - F <= 0) is reported beside it.

Decomposition (J = mean delay of policy P with information I; base policy P0 unless stated):
    value of information under P       J(I, P) - J(none, P)
    value of a policy at information I  J(I, P) - J(I, base)
    interaction                        [J(I, P) - J(none, P)] - [J(I, base) - J(none, base)]
    Shapley split of J(I, P) - J(none, base): information = mean of the two information steps, policy = mean of the two policy steps;
    the two parts add up to the total exactly.
Negative values mean less delay. Share of the gap: [J(none) - J(F)] / [J(none) - J(oracle)] under the same policy (ratio of the pooled
means, bootstrap of seeds within cells); "gap shown" only when the 95% interval of the gap J(none) - J(oracle) lies above 0.
"""
import collections
import glob
import json
import math
import os
import re
import sys

import numpy as np
from scipy import stats

B, SEED = 10_000, 20261218
LEVELS = ["x40", "x55", "x70", "x85", "x100"]
BELOW, NEAR = ["x40", "x55", "x70"], ["x85", "x100"]
MARGIN_H1 = 0.25            # s per vehicle, H1 (plan, section 5)
B_PLANNED, B_CAP = 0.5, 1.0  # s per vehicle, H2: planned value and cap of the rule that fixes B after Stage 1
DELTA = 0.25                # s per vehicle, tolerance of the dominance rule (approved by the lead author, 2026-12-18)
ALPHA = 0.05
SKIP = ("TODO:", "TUNE:")


# ----------------------------------------------------------------------------------------------------------------- reading
SCENARIO = re.compile(r"^([xw])(\d+)(e?)(d?)$")   # the names of cloud_integration/c_routes.parse_scenario (same pattern)


def parse_scenario(name):
    """c_routes.parse_scenario, copied (that module lives with the simulation code): 'x85e' -> {'level': 'x85', 'explicit': True, 'day': False};
    None for other names (c55 design runs, stored scenarios)"""
    m = SCENARIO.match(str(name))
    if not m or (m.group(4) and not m.group(3)):
        return None
    return {"level": f"{m.group(1)}{m.group(2)}", "explicit": bool(m.group(3)), "day": bool(m.group(4))}


def normalise(r):
    """Review finding 1: a run's scenario becomes its demand level (x55e, x55ed and x55 -> x55); the original name is kept in
    r["scenario_name"] and the route kind in r["routes_kind"] ("explicit" or "flows"). Other names (c55, heavy) stay as they are."""
    if "scenario_name" in r:
        return r
    sc = parse_scenario(r["scenario"])
    r = dict(r, scenario_name=r["scenario"])
    if sc:
        r["scenario"], r["routes_kind"] = sc["level"], "explicit" if sc["explicit"] else "flows"
    return r


def _add(out, r, where):
    k = (r["arm"], r["condition"], r["scenario"], r["seed"])
    old = out.get(k)
    if old is not None:
        if old.get("routes_kind") != r.get("routes_kind"):
            raise ValueError(f"{where}: run {k} exists with two route kinds ({old['scenario_name']} and {r['scenario_name']}): runs on flows and on "
                             f"explicit vehicles are never pooled")
        if old["after"] != r["after"]:
            raise ValueError(f"{where}: run {k} appears twice with different results")
    out[k] = r


def check_cells(runs, where=""):
    """Every run of one (street, level, seed) cell must have the same route kind and the same vehicle route file (the `routes` SHA-256;
    None on flows): the arms of a cell are paired seed by seed, so they must have driven the same vehicles (checker 24, finding 0).
    Raises ValueError naming the cell and one arm of each kind or route file"""
    seen = collections.defaultdict(dict)
    for (a, c, l, sd), r in runs.items():
        seen[(c, l, sd)].setdefault((r.get("routes_kind"), r.get("routes")), a)
    for cell, kinds in seen.items():
        if len(kinds) > 1:
            shown = "; ".join(f"{a}: {k} {str(sha)[:12]}" for (k, sha), a in sorted(kinds.items(), key=lambda x: x[1]))
            raise ValueError(f"{where}: cell {cell} holds runs on different route files or route kinds ({shown}); runs are paired by seed only on "
                             f"the same vehicles")
    return runs


def read(path):
    out = {}
    for n, line in enumerate(open(path, encoding="utf-8"), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if "after" not in r:      # review wf_93c91f3e-7f8: pilot rows hold seconds only and are never analysis input
            raise ValueError(f"{path}:{n}: a run without results ('after' missing; a pilot row?): pilot files are not analysis input")
        _add(out, normalise(r), f"{path}:{n}")
    return check_cells(out, path)


def read_folder(folder):
    runs = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.jsonl"))):
        for r in read(path).values():
            _add(runs, r, path)
    return check_cells(runs, folder)


ROTATED = re.compile(r"^(nolink|general)_s\d+$")


def relabel(runs, best=None):
    """Standard-control runs under one label for all streets (their plans differ by street): tod-fixed:<plans> -> "tod-fixed",
    tod-coord:<plans> -> "tod-coord" (c_tod.py); with campaign B's standard_best (dict or path), the known-demand plan of each street and level
    -> "fixed", "coord", "act", "mp". The original keys stay, so cross-level runs keep their own plan names.
    Models rotated over the seeds (review finding 9; jobs_stage1.ROTATED): nolink_s<k>/<setting> -> nolink/<setting>, general_s<k>/<setting>
    -> general/<setting>; two models on one (setting, street, level, seed) raise."""
    if isinstance(best, str):
        best = json.load(open(best))
    out = dict(runs)
    source = {}
    for (a, c, l, sd), r in runs.items():
        kind = a.split("/")[0]
        if ROTATED.match(kind):
            label = "/".join([kind.rsplit("_s", 1)[0]] + a.split("/")[1:])
            k = (label, c, l, sd)
            if k in source and source[k] != a:
                raise ValueError(f"two models of one rotated arm on the same run: {source[k]} and {a} ({c} {l} {sd})")
            source[k] = a
            out[k] = r
            continue
        if ":" not in a:
            continue
        kind = a.split(":")[0]
        if kind in ("tod-fixed", "tod-coord"):
            out[(kind, c, l, sd)] = r
        elif best and (best.get(f"{c}|x{l[1:]}", {}).get(kind) or {}).get("arm") == a:
            out[(kind, c, l, sd)] = r
    return out


def value(r, group="all", what="delay"):
    return r["after"][group][what]


def usable(arm):
    return isinstance(arm, str) and not arm.startswith(SKIP)


class Runs:
    """Runs indexed by (arm, street, level) -> {seed: run}"""

    def __init__(self, runs):
        self.runs, self.idx = runs, collections.defaultdict(dict)
        for (a, c, l, s), r in runs.items():
            self.idx[(a, c, l)][s] = r

    def has(self, arm):
        return any(k[0] == arm for k in self.idx)

    def matrix(self, contrasts, conditions, levels, ref=None, what="delay", group="all", seeds=None):
        """{(street, level): array (k seeds, m contrasts [+ reference delay])}; contrasts = list of {arm: weight}"""
        arms = sorted({a for w in contrasts for a in w})
        if ref and not usable(ref):
            ref = None
        if not arms or not all(usable(a) for a in arms):
            return {}
        out = {}
        for c in conditions:
            for l in levels:
                have = [self.idx.get((a, c, l), {}) for a in arms]
                common = sorted(set.intersection(*[set(h) for h in have])) if have else []
                if seeds is not None:
                    common = [s for s in common if s in seeds]
                if not common:
                    continue
                cols = [[sum(w * value(self.idx[(a, c, l)][s], group, what) for a, w in wt.items()) for s in common] for wt in contrasts]
                if ref:   # the reference never restricts the seeds: without every seed of the cell, no points for this contrast
                    r = self.idx.get((ref, c, l), {})
                    cols.append([value(r[s]) if s in r else np.nan for s in common])
                out[(c, l)] = np.asarray(cols, float).T
        return out

    def contrast(self, weights, conditions, levels, ref=None, **kw):
        """{cell: array (k, 2)}: seconds and points of one contrast (points only when ref is given; else a column of nan)"""
        m = self.matrix([weights], conditions, levels, ref, **kw)
        return {k: (np.column_stack([v[:, 0], 100.0 * v[:, 0] / v[:, 1]]) if ref else np.column_stack([v[:, 0], np.full(len(v), np.nan)])) for k, v in m.items()}


def diff(x, y):
    """weights of x minus y"""
    w = collections.defaultdict(float); w[x] += 1.0; w[y] -= 1.0
    return dict(w)


def combine(*parts):
    """sum of weighted weight dicts: combine((1, w1), (-0.5, w2))"""
    w = collections.defaultdict(float)
    for f, d in parts:
        for a, v in d.items():
            w[a] += f * v
    return {a: v for a, v in w.items() if abs(v) > 1e-12}


# ---------------------------------------------------------------------------------------------------------- bootstrap core
def boot(mats, rng, nboot=None, calibrate=True, cell_weights=None):
    """Cell-stratified bootstrap of seeds. mats: list of (k, m) arrays (one per cell). Returns (estimate (m,), replicates (nboot, m), df).
    estimate = sum_c w_c mean_c (w_c = 1/n by default); replicate = estimate + factor * sum_c w_c (resampled mean_c - mean_c) sqrt(k/(k-1))"""
    nboot = nboot or B
    n = len(mats); w = np.full(n, 1.0 / n) if cell_weights is None else np.asarray(cell_weights, float)
    est = sum(wc * M.mean(axis=0) for wc, M in zip(w, mats))
    dev = np.zeros((nboot, mats[0].shape[1]))
    df = sum(len(M) - 1 for M in mats)
    for wc, M in zip(w, mats):
        k = len(M)
        if k < 2:
            continue
        pick = rng.integers(0, k, (nboot, k))
        dev += wc * (M[pick].mean(axis=1) - M.mean(axis=0)) * math.sqrt(k / (k - 1))
    factor = stats.t.ppf(0.95, df) / stats.norm.ppf(0.95) if calibrate and df > 0 else 1.0
    return est, est + factor * dev, df


def p_two(b, null=0.0):
    return float(min(1.0, 2 * min(np.sum(b <= null) + 1, np.sum(b >= null) + 1) / (len(b) + 1)))


def p_below(b, bound):
    """H1: theta < bound"""
    return float((np.sum(b >= bound) + 1) / (len(b) + 1))


def p_above(b, bound):
    """H1: theta > bound"""
    return float((np.sum(b <= bound) + 1) / (len(b) + 1))


def holm(p):
    p = list(p)
    if not p:
        return []
    order, out, running = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i]); out[i] = min(running, 1.0)
    return [float(v) for v in out]


def family(rows, key="p"):
    """Holm over the rows (None rows dropped); the bootstrap replicates are dropped"""
    rows = [strip(r) for r in rows if r]
    for r, q in zip(rows, holm([r[key] for r in rows])):
        r["holm"] = q
    return rows


def pct(x, a, b):
    return [float(v) for v in np.percentile(x, [a, b])]


# --------------------------------------------------------------------------------------------------------------- summaries
def over_networks(cellmap):
    """t interval over networks of the network means (seconds); None with fewer than 3 networks"""
    by = collections.defaultdict(list)
    for (c, _), M in cellmap.items():
        by[c].append(M[:, 0].mean())
    means = {c: float(np.mean(v)) for c, v in by.items()}
    m = np.array(list(means.values())); n = len(m)
    if n < 3:
        return {"means": means, "n": n}
    est, sd = float(m.mean()), float(m.std(ddof=1)); se = sd / math.sqrt(n)
    q90, q95 = float(stats.t.ppf(0.95, n - 1)), float(stats.t.ppf(0.975, n - 1))
    return {"means": means, "n": n, "est": est, "sd": sd, "se": se, "ci90": [est - q90 * se, est + q90 * se], "ci95": [est - q95 * se, est + q95 * se],
            "p": float(2 * stats.t.sf(abs(est) / se, n - 1)) if se > 0 else (0.0 if est != 0 else 1.0)}


def t_p_below(T, bound):
    if T.get("se", 0) <= 0:
        return 0.0 if T["est"] < bound else 1.0
    return float(stats.t.cdf((T["est"] - bound) / T["se"], T["n"] - 1))


def t_p_above(T, bound):
    if T.get("se", 0) <= 0:
        return 0.0 if T["est"] > bound else 1.0
    return float(stats.t.sf((T["est"] - bound) / T["se"], T["n"] - 1))


def summary(cellmap, rng=None, nboot=None, calibrate=True, keep=True):
    """Estimate, intervals and two-sided p of a contrast given as {cell: array (k, 2) seconds, points}. With keep, the bootstrap
    replicates of the seconds stay in the key "_b" for the tests below (removed before writing)."""
    if not cellmap:
        return None
    rng = rng if rng is not None else np.random.default_rng(SEED)
    mats = list(cellmap.values())
    est, b, df = boot(mats, rng, nboot, calibrate)
    sec = b[:, 0]
    within = np.concatenate([M[:, 0] - M[:, 0].mean() for M in mats])
    out = {"sec": float(est[0]), "sec_ci90": pct(sec, 5, 95), "sec_ci95": pct(sec, 2.5, 97.5), "p": p_two(sec),
           "cells": len(mats), "runs": int(sum(len(M) for M in mats)), "df": int(df),
           "seed_sd": float(math.sqrt((within ** 2).sum() / df)) if df > 0 else None,
           "better": int(sum((M[:, 0] < 0).sum() for M in mats)), "worse": int(sum((M[:, 0] > 0).sum() for M in mats)),
           "networks": over_networks(cellmap)}
    if not np.isnan(est[1]):
        out.update(pts=float(est[1]), pts_ci90=pct(b[:, 1], 5, 95), pts_ci95=pct(b[:, 1], 2.5, 97.5))
    if keep:
        out["_b"] = sec
    return out


def compare(runs, weights, conditions, levels, ref, rng=None, what="delay", group="all", **tags):
    s = summary(runs.contrast(weights, conditions, levels, ref, what=what, group=group), rng)
    return dict(s, **tags) if s else None


def equivalence(s, margin, t_coprimary=True):
    """|theta| < margin: bootstrap 90% interval and (when co-primary) the t interval over networks both inside the margin"""
    pb = max(p_below(s["_b"], margin), p_above(s["_b"], -margin))
    out = {"margin": margin, "p_boot": pb, "inside90_boot": bool(-margin < s["sec_ci90"][0] and s["sec_ci90"][1] < margin)}
    T = s.get("networks") or {}
    if t_coprimary and "se" in T:
        pt = max(t_p_below(T, margin), t_p_above(T, -margin))
        out.update(p_t=pt, inside90_t=bool(-margin < T["ci90"][0] and T["ci90"][1] < margin))
        out["p"] = max(pb, pt)
    else:
        out["p"] = pb
    out["equivalent"] = bool(out["p"] < ALPHA)
    return out


def at_least(s, bound, t_too=False):
    """theta > bound (non-inferiority): lower end of the 90% interval above bound"""
    out = {"bound": bound, "p_boot": p_above(s["_b"], bound), "lower90": s["sec_ci90"][0]}
    T = s.get("networks") or {}
    if t_too and "se" in T:
        out["p_t"] = t_p_above(T, bound); out["p"] = max(out["p_boot"], out["p_t"])
    else:
        out["p"] = out["p_boot"]
    out["holds"] = bool(out["p"] < ALPHA)
    return out


def below(s, bound=0.0):
    """theta < bound (superiority of X over Y when theta = X - Y and bound = 0)"""
    out = {"bound": bound, "p": p_below(s["_b"], bound), "upper90": s["sec_ci90"][1]}
    out["holds"] = bool(out["p"] < ALPHA)
    return out


def band_difference(runs, weights, conditions, band1, band2, rng=None, nboot=None):
    """(mean contrast over the cells of band1) minus (over band2), e.g. the oracle's value at 85-100% minus at 40-70% (seconds)"""
    c1, c2 = runs.contrast(weights, conditions, band1), runs.contrast(weights, conditions, band2)
    if not c1 or not c2:
        return None
    rng = rng if rng is not None else np.random.default_rng(SEED)
    mats = [M[:, :1] for M in c1.values()] + [M[:, :1] for M in c2.values()]
    w = [1 / len(c1)] * len(c1) + [-1 / len(c2)] * len(c2)
    est, b, df = boot(mats, rng, nboot, True, w)
    return {"sec": float(est[0]), "sec_ci90": pct(b[:, 0], 5, 95), "sec_ci95": pct(b[:, 0], 2.5, 97.5), "p": p_two(b[:, 0]), "cells": len(mats), "df": int(df)}


def share_of_gap(runs, part, start, end, conditions, levels, rng=None, nboot=None):
    """[J(start) - J(part)] / [J(start) - J(end)]: e.g. the transformer's share of the gap from none to the oracle"""
    if not all(usable(a) for a in (part, start, end)):
        return None
    m = runs.matrix([diff(start, part), diff(start, end)], conditions, levels)
    if not m:
        return None
    rng = rng if rng is not None else np.random.default_rng(SEED)
    est, b, df = boot(list(m.values()), rng, nboot)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = b[:, 0] / b[:, 1]
    gap95 = pct(b[:, 1], 2.5, 97.5)
    shown = gap95[0] > 0
    return {"part": part, "start": start, "end": end, "gain_sec": float(est[0]), "gap_sec": float(est[1]), "gap_ci95": gap95, "gap_shown": bool(shown),
            "share": float(est[0] / est[1]) if est[1] != 0 else None, "share_ci90": pct(ratio, 5, 95) if shown else None,
            "share_ci95": pct(ratio, 2.5, 97.5) if shown else None, "cells": len(m)}


# ------------------------------------------------------------------------------------------------------- layout helpers
def arm(A, policy, info):
    a = A["policies"].get(policy, {}).get(info)
    return a if usable(a) else None


def infos_of(A, policy):
    return [i for i, a in A["policies"].get(policy, {}).items() if usable(a)]


# ------------------------------------------------------------------------------------------------------ dominance map
def dominance(runs, A, policy, forecasts, conditions, levels, delta=DELTA, oracle="oracle", rng=None, nboot=None):
    """Per cell, and pooled over streets by level and by band: is the oracle no worse than every forecast arm (see the module text)?"""
    o = arm(A, policy, oracle)
    F = {f: arm(A, policy, f) for f in forecasts if f != oracle and arm(A, policy, f)}
    if not o or not F:
        return None
    rng = rng if rng is not None else np.random.default_rng(SEED)

    def judge(conds, levs):
        per = {}
        for f, a in F.items():
            s = summary(runs.contrast(diff(o, a), conds, levs, A.get("reference")), rng, nboot)
            if s:
                per[f] = {"sec": s["sec"], "ci90": s["sec_ci90"], "p_oracle_worse": p_above(s["_b"], 0.0)}
        if not per:
            return None
        names = list(per)
        for f, q in zip(names, holm([per[f]["p_oracle_worse"] for f in names])):
            per[f]["holm_oracle_worse"] = q
        if all(v["ci90"][1] < delta for v in per.values()):
            status = "ceiling"
        elif any(v["holm_oracle_worse"] < ALPHA for v in per.values()):
            status = "beaten"
        else:
            status = "undecided"
        worst = max(per, key=lambda f: per[f]["ci90"][1])
        return {"status": status, "point_dominant": bool(all(v["sec"] <= 0 for v in per.values())), "worst_arm": worst,
                "worst_upper90": per[worst]["ci90"][1], "arms": per}

    out = {"policy": policy, "oracle": o, "delta": delta, "cells": {}, "by_level": {}, "by_band": {}}
    for c in conditions:
        for l in levels:
            j = judge([c], [l])
            if j:
                out["cells"][f"{c}|{l}"] = j
    for l in levels:
        j = judge(conditions, [l])
        if j:
            out["by_level"][l] = j
    for name, band in (("40-70", BELOW), ("85-100", NEAR)):
        band = [l for l in band if l in levels]
        j = judge(conditions, band) if band else None
        if j:
            out["by_band"][name] = j
    out["map"] = render_map(out, conditions, levels)
    return out


def render_map(d, conditions, levels):
    sign = {"ceiling": "C", "beaten": "b", "undecided": "?"}
    rows = ["street      " + " ".join(f"{l:>6}" for l in levels)]
    for c in conditions:
        rows.append(f"{c:<11} " + " ".join(f"{sign.get(d['cells'].get(f'{c}|{l}', {}).get('status'), '-'):>6}" for l in levels))
    rows.append("all streets " + " ".join(f"{sign.get(d['by_level'].get(l, {}).get('status'), '-'):>6}" for l in levels))
    return rows


# ------------------------------------------------------------------------------------------------------ decomposition
def decomposition(runs, A, policies, infos, base, conditions, levels, rng=None, nboot=None, none="none"):
    """Value of information under each policy, value of each policy (against base) at each information level, their interaction, and the
    Shapley split of J(I, P) - J(none, base). Holm within each family (a family = one policy, or one information level)."""
    rng = rng if rng is not None else np.random.default_rng(SEED)
    ref = A.get("reference")

    def S(w, **tags):
        s = summary(runs.contrast(w, conditions, levels, ref), rng, nboot)
        return dict(strip(s), **tags) if s else None
    out = {"base": base, "levels": levels, "information": {}, "policy": {}, "interaction": [], "shapley": []}
    for P in policies:
        z = arm(A, P, none)
        rows = [S(diff(arm(A, P, I), z), policy=P, info=I, name=f"{P}: {I} minus {none}") for I in infos if I != none and arm(A, P, I) and z]
        out["information"][P] = family(rows)
    for I in infos:
        b = arm(A, base, I)
        rows = [S(diff(arm(A, P, I), b), policy=P, info=I, name=f"{I}: {P} minus {base}") for P in policies if P != base and arm(A, P, I) and b]
        out["policy"][I] = family(rows)
    inter, shap = [], []
    for P in policies:
        for I in infos:
            if P == base or I == none:
                continue
            a = {k: arm(A, *k) for k in ((P, I), (P, none), (base, I), (base, none))}
            if not all(a.values()):
                continue
            inter.append(S(combine((1, diff(a[(P, I)], a[(P, none)])), (-1, diff(a[(base, I)], a[(base, none)]))), policy=P, info=I,
                           name=f"interaction {P} x {I}"))
            info_part = combine((0.5, diff(a[(base, I)], a[(base, none)])), (0.5, diff(a[(P, I)], a[(P, none)])))
            pol_part = combine((0.5, diff(a[(P, none)], a[(base, none)])), (0.5, diff(a[(P, I)], a[(base, I)])))
            tot = S(diff(a[(P, I)], a[(base, none)])); si, sp = S(info_part), S(pol_part)
            if tot and si and sp:
                shap.append({"policy": P, "info": I, "total": strip(tot), "information": strip(si), "policy_part": strip(sp),
                             "check_sum": float(si["sec"] + sp["sec"] - tot["sec"])})
    out["interaction"] = family(inter)
    out["shapley"] = shap
    return out


def table(runs, A, policies, infos, conditions, levels):
    """Mean measures of every (policy, information) arm by level, over the runs that all listed arms have in that level"""
    sig = A.get("signals", {"six": 6})
    lost = A.get("lost_per_cycle", {})   # s of green lost per cycle by street: 2 x (yellow + start-up loss - yellow used), campaign_b.discharge
    arms = {(P, I): arm(A, P, I) for P in policies for I in infos if arm(A, P, I) and runs.has(arm(A, P, I))}
    out = {}
    for l in levels:
        here = {pi: a for pi, a in arms.items() if any(runs.idx.get((a, c, l)) for c in conditions)}
        keys = None
        for a in here.values():
            k = {(c, s) for c in conditions for s in runs.idx.get((a, c, l), {})}
            keys = k if keys is None else keys & k
        if not keys:
            continue
        row = {}
        for (P, I), a in here.items():
            rs = [(c, runs.idx[(a, c, l)][s]) for c, s in sorted(keys)]
            cyc = [2 * 3600.0 * sig.get(c, 4) / r["greens"] for c, r in rs if r.get("greens")]
            row[f"{P}|{I}"] = {"arm": a, "runs": len(rs), "delay": float(np.mean([value(r) for _, r in rs])),
                               "main": float(np.mean([value(r, "arterial") for _, r in rs])), "cross": float(np.mean([value(r, "cross") for _, r in rs])),
                               "stopped": float(np.mean([value(r, what="stopped") for _, r in rs])), "stops": float(np.mean([value(r, what="stops") for _, r in rs])),
                               "p95": float(np.mean([value(r, what="delay_p95") for _, r in rs])),
                               "not_entered": int(sum(r["after"]["all"]["vehicles"] - r["after"]["all"]["entered"] for _, r in rs)),
                               "teleports": int(sum((r.get("statistics") or {}).get("teleports_total", 0) for _, r in rs)),
                               "cycle": float(np.mean(cyc)) if cyc else None,
                               "lost_share": (float(np.mean([lost[c] * r["greens"] / (2 * 3600.0 * sig.get(c, 4)) for c, r in rs if r.get("greens") and c in lost]))
                                              if lost else None),
                               "error_20s": (float(np.mean(err)) if (err := [r["forecast_error"]["next_20s"] for _, r in rs if r.get("forecast_error")]) else None)}
        out[l] = row
    return out


def cross_level(runs, best, streets, levels, kinds=("fixed", "coord"), rng=None, nboot=None):
    """Cost of not knowing the demand (item 1d): the plan designed for level A run at level B, minus the plan designed for B, same street
    and seed (seconds). best = campaign B's standard_best (dict or path). A plan chosen for both levels gives exactly 0."""
    if isinstance(best, str):
        best = json.load(open(best))
    rows = []
    for k in kinds:
        for a_ in levels:
            for b_ in levels:
                if a_ == b_:
                    continue
                cm = {}
                for c in streets:
                    x, y = best[f"{c}|x{a_[1:]}"][k]["arm"], best[f"{c}|x{b_[1:]}"][k]["arm"]
                    if x == y:
                        n = len(runs.idx.get((y, c, b_), {}))
                        if n:
                            cm[(c, b_)] = np.column_stack([np.zeros(n), np.full(n, np.nan)])
                    else:
                        cm.update(runs.contrast(diff(x, y), [c], [b_]))
                q = summary(cm, rng, nboot)
                if q:
                    rows.append(dict(q, kind=k, designed=a_, run=b_, name=f"{k}: plan for {a_} run at {b_} minus plan for {b_}"))
    return family(rows)


# ------------------------------------------------------------------------------------------------------ hypotheses
def h1(runs, A, conditions, levels=BELOW, policy="P1", margin=MARGIN_H1, rng=None, nboot=None):
    """Transformer minus shared plans under P1 at 40-70%: delay within +-margin (bootstrap and t over networks, both 90% intervals), and
    the transformer not better than the shared plans by more than margin on time standing still (both lower 90% ends above -margin)"""
    x, y = arm(A, policy, "compact"), arm(A, policy, "shared")
    if not x or not y:
        return None
    d = summary(runs.contrast(diff(x, y), conditions, levels, A.get("reference")), rng, nboot)
    st = summary(runs.contrast(diff(x, y), conditions, levels, A.get("reference"), what="stopped"), rng, nboot)
    if not d or not st:
        return None
    e = equivalence(d, margin, True); s2 = at_least(st, -margin, t_too=True)
    return {"name": "H1: transformer minus shared plans, P1, 40-70%", "x": x, "y": y, "delay": strip(d), "equivalence": e, "stopped": strip(st),
            "stopped_not_better": s2, "p": max(e["p"], s2["p"])}


def h2(runs, A, conditions, levels=BELOW, policy="P1", bound=B_PLANNED, rng=None, nboot=None):
    """Oracle minus shared plans under P1 at 40-70%: the lower end of the 90% interval is above -B"""
    x, y = arm(A, policy, "oracle"), arm(A, policy, "shared")
    if not x or not y:
        return None
    d = summary(runs.contrast(diff(x, y), conditions, levels, A.get("reference")), rng, nboot)
    if not d:
        return None
    t = at_least(d, -bound)
    return {"name": f"H2: oracle minus shared plans, P1, 40-70%, B = {bound} s", "x": x, "y": y, "delay": strip(d), "test": t, "p": t["p"]}


def h3(runs, A, conditions, levels=NEAR, x=("P2", "none"), y=("P1", "oracle"), rng=None, nboot=None):
    """X minus Y at 85-100% below 0 (one-sided superiority). As planned X = P2 with zone detectors only, Y = P1 with the oracle; for Stage 2
    the layout's form (reversed after Stage 1: X = P0 with the oracle, Y = P1 with zone detectors only)"""
    a, b = arm(A, *x), arm(A, *y)
    if not a or not b:
        return None
    d = summary(runs.contrast(diff(a, b), conditions, levels, A.get("reference")), rng, nboot)
    if not d:
        return None
    t = below(d, 0.0)
    return {"name": f"H3: {x[0]} {x[1]} minus {y[0]} {y[1]}, 85-100%", "x": a, "y": b, "delay": strip(d), "test": t, "p": t["p"]}


def fix_B(h2_stage1):
    """The rule of the plan, written before Stage 1: B = max(0.5 s, the Stage-1 upper 90% bound of the oracle's gain over the shared plans
    rounded up to 0.1 s), capped at 1.0 s. The gain is shared minus oracle, so its upper 90% bound is minus the lower end of (oracle minus shared)."""
    upper = -h2_stage1["delay"]["sec_ci90"][0]
    rounded = math.ceil(upper * 10 - 1e-9) / 10
    return {"stage1_upper90_gain": upper, "rounded": rounded, "B": min(B_CAP, max(B_PLANNED, rounded)), "capped": bool(rounded > B_CAP)}


def h3_form(runs, A, conditions, threshold=1.0, rng=None, nboot=None):
    """Stage-1 rule for the form of H3 (STAGE1.md section 8): P2 "adds something" when, without a forecast at 85-100%, P2 minus P1 has a
    one-sided p below 0.05 and a point estimate of at least `threshold` s per vehicle less delay. Otherwise H3 is restated as P1 (zone
    detectors only) against P0 (oracle). The threshold of 1 s was approved by the lead author (2026-12-18); in Stage 1 it did not bind
    (P2 = P1, p = 1)."""
    x, y = arm(A, "P2", "none"), arm(A, "P1", "none")
    if not x or not y:
        return None
    d = summary(runs.contrast(diff(x, y), conditions, NEAR, A.get("reference")), rng, nboot)
    if not d:
        return None
    t = below(d, 0.0); adds = bool(t["holds"] and d["sec"] <= -threshold)
    return {"P2_minus_P1_none": strip(d), "p": t["p"], "threshold": threshold, "P2_adds": adds,
            "H3": {"x": ["P2", "none"], "y": ["P1", "oracle"]} if adds else {"x": ["P1", "none"], "y": ["P0", "oracle"]}}


def confirm(runs, A, rng=None, nboot=None):
    """H1-H3 with Holm over the three (Stage 2); also run on Stage-1 runs as a preview, labelled exploratory"""
    nets = A.get("primary", A["streets"])
    h3x, h3y = (tuple(A["h3"]["x"]), tuple(A["h3"]["y"])) if "h3" in A else (("P2", "none"), ("P1", "oracle"))
    hs = [h1(runs, A, nets, rng=rng, nboot=nboot), h2(runs, A, nets, bound=A.get("B", B_PLANNED), rng=rng, nboot=nboot),
          h3(runs, A, nets, x=h3x, y=h3y, rng=rng, nboot=nboot)]
    present = [h for h in hs if h]
    for h, q in zip(present, holm([h["p"] for h in present])):
        h["holm"] = q; h["holds"] = bool(q < ALPHA)
    return hs


# ------------------------------------------------------------------------------------------------------ power
def variance_parts(runs, x, y, conditions, levels):
    """Of X minus Y in seconds: within-cell seed SD, SD of the true network means (observed SD minus the seed part), SD of the cell means
    around their network mean (minus the seed part). Method-of-moments, floored at 0."""
    cm = runs.contrast(diff(x, y), conditions, levels)
    if not cm:
        return None
    k = np.array([len(M) for M in cm.values()]); within = np.concatenate([M[:, 0] - M[:, 0].mean() for M in cm.values()])
    s2 = float((within ** 2).sum() / (k - 1).sum())
    by = collections.defaultdict(list)
    for (c, l), M in cm.items():
        by[c].append(M[:, 0].mean())
    L = np.mean([len(v) for v in by.values()]); kbar = float(k.mean())
    net = np.array([np.mean(v) for v in by.values()])
    resid = np.concatenate([np.asarray(v) - np.mean(v) for v in by.values()])
    cell_var = max(0.0, float((resid ** 2).sum() / max(len(resid) - len(by), 1)) - s2 / kbar)
    net_var = max(0.0, float(net.var(ddof=1)) - cell_var / L - s2 / (L * kbar)) if len(net) > 1 else 0.0
    return {"x": x, "y": y, "mean": float(np.mean([M[:, 0].mean() for M in cm.values()])), "seed_sd": math.sqrt(s2), "network_sd": math.sqrt(net_var),
            "cell_sd": math.sqrt(cell_var), "networks": len(by), "levels": float(L), "seeds": kbar}


def simulate(kind, seed_sd, network_sd, cell_sd, networks=12, levels=3, seeds=20, bound=MARGIN_H1, true=0.0, trials=400, nboot=2000, seed=1,
             holm_rank=1, n_hyp=3):
    """Power by simulation, cells = network effect + cell effect + seed noise (normal). kind: "equivalence" (H1's delay part, both
    intervals inside +-bound), "noninferiority" (H2, lower 90% end above -bound), "superiority" (H3, upper 90% end below 0).
    holm_rank: the test must pass at 0.05 / (n_hyp - holm_rank + 1), its level if it is the holm_rank-th smallest of n_hyp p values
    (1 = the strictest Holm step, 0.05 / 3). Also the share of networks whose own 90% interval misses the claim (equivalence only)."""
    rng = np.random.default_rng(seed); passed = passed_holm = 0; outside = []
    level = ALPHA / (n_hyp - holm_rank + 1)
    for _ in range(trials):
        u = rng.normal(0, network_sd, networks)
        cm = {(n, l): np.column_stack([true + u[n] + rng.normal(0, cell_sd) + rng.normal(0, seed_sd, seeds), np.full(seeds, np.nan)])
              for n in range(networks) for l in range(levels)}
        q = summary(cm, rng, nboot)
        p = equivalence(q, bound)["p"] if kind == "equivalence" else (at_least(q, -bound)["p"] if kind == "noninferiority" else below(q, 0.0)["p"])
        passed += p < ALPHA; passed_holm += p < level
        if kind == "equivalence":
            per = 0
            for n in range(networks):
                sn = summary({k: v for k, v in cm.items() if k[0] == n}, rng, nboot)
                per += not (-bound < sn["sec_ci90"][0] and sn["sec_ci90"][1] < bound)
            outside.append(per / networks)
    out = {"kind": kind, "power": passed / trials, "power_at_holm_step": passed_holm / trials, "holm_level": level, "trials": trials, "true": true, "bound": bound,
           "design": {"networks": networks, "levels": levels, "seeds": seeds}, "inputs": {"seed_sd": seed_sd, "network_sd": network_sd, "cell_sd": cell_sd}}
    if outside:
        out["networks_outside_margin"] = float(np.mean(outside))
    return out


def simulate_h1(seed_sd, network_sd, cell_sd, networks=12, levels=3, seeds=20, margin=MARGIN_H1, true=0.0, trials=400, nboot=2000, seed=1):
    return simulate("equivalence", seed_sd, network_sd, cell_sd, networks, levels, seeds, margin, true, trials, nboot, seed)


# ------------------------------------------------------------------------------------------------------ helpers
def strip(d):
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if k != "_b"}
    if isinstance(d, list):
        return [strip(v) for v in d]
    if isinstance(d, (np.floating, np.integer)):
        return d.item()
    return d


def dump(obj, path):
    json.dump(strip(obj), open(path, "w", encoding="utf-8"), indent=1)


# ------------------------------------------------------------------------------------------------------ stages
def stage1(folder, layout, out, nboot=None, runs=None):
    """Stage 1, all descriptive with intervals (labelled exploratory)"""
    A = json.load(open(layout)) if isinstance(layout, str) else layout
    R = runs if runs is not None else Runs(relabel(read_folder(folder), A.get("standard_best")))
    S, L, ref = A["streets"], A["levels"], A.get("reference")
    rng = np.random.default_rng(SEED)
    pols = [p for p in A["policies"] if infos_of(A, p)]
    infos = list(dict.fromkeys(i for p in pols for i in infos_of(A, p)))
    res = {"note": "Stage 1: exploratory; intervals by bootstrap of seeds within street x level cells; seconds per vehicle first", "layout": A}
    res["table"] = table(R, A, pols, infos, S, L)
    bands = {"40-70": [l for l in BELOW if l in L], "85-100": [l for l in NEAR if l in L], **{l: [l] for l in L}}
    res["decomposition"] = {name: decomposition(R, A, pols, infos, A.get("base", "P0"), S, band, rng, nboot) for name, band in bands.items() if band}
    if "P1" in pols and "P2" in pols:
        res["decomposition_P2_vs_P1"] = {name: decomposition(R, A, ["P1", "P2"], infos, "P1", S, band, rng, nboot) for name, band in bands.items() if band}
    res["dominance"] = {p: dominance(R, A, p, A.get("forecasts", infos), S, L, rng=rng, nboot=nboot) for p in pols if arm(A, p, "oracle")}
    res["share_of_gap"] = {p: {f: {name: share_of_gap(R, arm(A, p, f), arm(A, p, "none"), arm(A, p, "oracle"), S, band, rng, nboot) for name, band in bands.items() if band}
                               for f in A.get("forecasts", infos) if arm(A, p, f) and f != "oracle"} for p in pols if arm(A, p, "oracle") and arm(A, p, "none")}
    pairs = [("nolink", "projection1s"), ("compact", "shared"), ("compact", "nolink"), ("general", "nolink"), ("shared", "projection1s"), ("truth", "compact"),
             ("oracle", "truth")]   # general - nolink: the data link's value with the model family matched (review finding 9)
    res["equal_information"] = {p: family([compare(R, diff(arm(A, p, x), arm(A, p, y)), S, band, ref, rng, name=f"{p}: {x} minus {y}", band=name)
                                           for x, y in pairs if arm(A, p, x) and arm(A, p, y) for name, band in bands.items() if band and name in ("40-70", "85-100")]) for p in pols}
    sens = A.get("sensitivity", {})
    if sens:
        res["common_setting"] = family([compare(R, diff(sens[x], sens[y]), S, band, ref, rng, name=f"common setting: {x} minus {y}", band=name)
                                        for x, y in (("compact", "shared"), ("compact", "projection1s"), ("shared", "projection1s")) if usable(sens.get(x)) and usable(sens.get(y))
                                        for name, band in bands.items() if name in ("40-70", "85-100") and band])
    std = {k: a for k, a in A.get("standard", {}).items() if usable(a)}
    if std:
        res["against_standard"] = {k: family([compare(R, diff(arm(A, p, i), a), S, [l], ref, rng, name=f"{p} {i} minus {k}", level=l)
                                              for p in pols for i in ("none", "shared", "compact") if arm(A, p, i) for l in L]) for k, a in std.items()}
    if A.get("standard_best"):
        res["cross_level"] = cross_level(R, A["standard_best"], S, L, rng=rng, nboot=nboot)
    res["preview_of_hypotheses"] = confirm(R, A, rng, nboot)
    h2s = res["preview_of_hypotheses"][1]
    res["B_rule"] = fix_B(h2s) if h2s else None
    res["H3_form"] = h3_form(R, A, S, rng=rng, nboot=nboot)
    if arm(A, "P1", "compact") and arm(A, "P1", "shared"):
        v = variance_parts(R, arm(A, "P1", "compact"), arm(A, "P1", "shared"), S, [l for l in BELOW if l in L])
        res["variance_h1"] = v
    if out:
        dump(res, out)
    return res


def stage2(folder, layout, out, nboot=None, runs=None):
    """Stage 2: H1-H3 with Holm over the three, then the secondary families (each with Holm)"""
    A = json.load(open(layout)) if isinstance(layout, str) else layout
    R = runs if runs is not None else Runs(relabel(read_folder(folder), A.get("standard_best")))
    rng = np.random.default_rng(SEED); ref = A.get("reference")
    nets, kinds = A["primary"], A.get("kinds", {})
    require_primary(R, A)
    res = {"note": "Stage 2 (campaign C); primary: H1-H3, Holm over the three", "layout": A}
    res["primary"] = confirm(R, A, rng, nboot)
    by_kind, by_net = [], []
    for kind, members in kinds.items():      # every kind, the isolated signals included (secondary, descriptive for N-i)
        by_kind += [dict(h, kind=kind) for h in hyps_on(R, A, members, rng, nboot) if h]
    for n in A["streets"]:
        by_net += [dict(h, network=n, primary=n in nets) for h in hyps_on(R, A, [n], rng, nboot) if h]
    res["by_kind"], res["by_network"] = family(by_kind), family(by_net)
    eq = [h for h in by_net if h["name"].startswith("H1") and h["primary"]]
    res["networks_outside_H1_margin"] = {"count": int(sum(not h["equivalence"]["inside90_boot"] for h in eq)), "of": len(eq)}
    sec = {}
    sec["nolink_vs_projection"] = family([compare(R, diff(arm(A, p, "nolink"), arm(A, p, "projection1s")), nets, BELOW, ref, rng, name=f"{p}: nolink minus projection1s")
                                          for p in A["policies"] if arm(A, p, "nolink") and arm(A, p, "projection1s")])
    sp = "P2" if arm(A, "P2", "oracle") and arm(A, "P2", "none") else "P1"     # P2 = P1 after Stage 1: the layout then has P1 only
    sec["spencer"] = band_difference(R, diff(arm(A, sp, "oracle"), arm(A, sp, "none")), nets, NEAR, BELOW, rng, nboot) if arm(A, sp, "oracle") and arm(A, sp, "none") else None
    if sec["spencer"] is not None:
        sec["spencer"]["policy"] = sp
    # keyed by arm and by where it ran: cv25 on the corridor networks and the isolated signals, cv10 and cv50 on the isolated signals only
    # (jobs_stage2's 'isolated' group). The first version keyed by band only, so cv50 overwrote cv25 (review wf_93c91f3e-7f8)
    ni = kinds.get("N-i", [])
    sec["connected_vehicles"] = {p: {f: {where: {name: share_of_gap(R, arm(A, p, f), arm(A, p, "none"), arm(A, p, "truth"), on, band, rng, nboot)
                                                 for name, band in (("40-70", BELOW), ("85-100", NEAR))}
                                         for where, on in (("corridors", nets), ("N-i", ni)) if on}
                                     for f in ("cv10", "cv25", "cv50") if arm(A, p, f)}
                                 for p in A["policies"] if arm(A, p, "truth") and arm(A, p, "none")}
    # beside H3: P1's rules against P0's, both with zone detectors only (70-s maximum green with P1's own setting against 50 s with P0's;
    # not the cap alone). P0 without a forecast is secondary: seeds 301-310
    if arm(A, "P1", "none") and arm(A, "P0", "none"):
        w = diff(arm(A, "P1", "none"), arm(A, "P0", "none"))
        sec["P1_rules"] = {"name": "P1 none minus P0 none (P1's rules against P0's, both with zone detectors only)",
                           "bands": family([compare(R, w, nets, band, ref, rng, name=f"P1 none minus P0 none, {bn}", band=bn)
                                            for bn, band in (("40-70", BELOW), ("85-100", NEAR))]),
                           "levels": family([compare(R, w, nets, [l], ref, rng, name=f"P1 none minus P0 none, {l}", level=l) for l in LEVELS])}
    pols = [p for p in A["policies"] if infos_of(A, p)]
    infos = list(dict.fromkeys(i for p in pols for i in infos_of(A, p)))
    bands = {"40-70": BELOW, "85-100": NEAR, **{l: [l] for l in LEVELS}}
    sec["table"] = table(R, A, pols, infos, nets, LEVELS)
    sec["decomposition"] = {name: decomposition(R, A, pols, infos, A.get("base", "P0"), nets, band, rng, nboot) for name, band in bands.items()}
    if ni:
        sec["isolated"] = isolated(R, A, ni, rng, nboot)
    if kinds.get("N-p"):
        sec["pedestrians"] = pedestrians(R, A, kinds["N-p"], LEVELS)
    for P in ("P3", "P4"):
        sec[P] = family([compare(R, diff(arm(A, P, i), arm(A, P, "none")), nets, band, ref, rng, name=f"{P}: {i} minus none", band=bn)
                         for i in ("projection1s", "shared", "compact", "truth") if arm(A, P, i) and arm(A, P, "none") for bn, band in (("40-70", BELOW), ("85-100", NEAR))])
    std = {k: a for k, a in A.get("standard", {}).items() if usable(a)}
    sec["against_standard"] = {k: family([compare(R, diff(arm(A, p, i), a), nets, [l], ref, rng, name=f"{p} {i} minus {k}", level=l)
                                          for p in A["policies"] for i in A["policies"][p] if arm(A, p, i) for l in LEVELS]) for k, a in std.items()}
    sec["dominance"] = {p: dominance(R, A, p, A.get("forecasts", []), nets, LEVELS, rng=rng, nboot=nboot) for p in A["policies"] if arm(A, p, "oracle")}
    res["secondary"] = sec
    if out:
        dump(res, out)
    for h in res["primary"]:
        if h:
            d = h["delay"]
            print(f"{h['name']}: {d['sec']:+.3f} s [{d['sec_ci90'][0]:+.3f}, {d['sec_ci90'][1]:+.3f}] (90%), {d.get('pts', float('nan')):+.2f} points; "
                  f"p {h['p']:.4f}, Holm {h['holm']:.4f}, holds: {h['holds']}")
    return res


def require_primary(R, A):
    """Stage 2: every arm of H1-H3 must be in the layout and have runs (verification wf_96c3ada9-f39: confirm() leaves out a hypothesis whose
    arm is missing, so Holm would run over fewer than three without a word); raises ValueError"""
    for name, pairs in (("H1", (("P1", "compact"), ("P1", "shared"))), ("H2", (("P1", "oracle"), ("P1", "shared")))):
        for p, i in pairs:
            a = arm(A, p, i)
            if not (a and R.has(a)):
                raise ValueError(f"{name}: the arm {p} {i} ({a}) is missing from the layout or has no runs")
    if A.get("h3"):
        layout_h3(A, R)
    else:
        for p, i in (("P2", "none"), ("P1", "oracle")):
            a = arm(A, p, i)
            if not (a and R.has(a)):
                raise ValueError(f"H3: the arm {p} {i} ({a}) is missing from the layout or has no runs")


def isolated(R, A, ni, rng=None, nboot=None):
    """The isolated signals (N-i), descriptive (CAMPAIGN_C.md section 9.8): mean measures by level of P1 without a forecast, P1 with true
    positions and every arm of the layout's "isolated" group (detection range range<m>, connected vehicles cv10/cv50, the clairvoyant
    reference), and each of them minus P1 without a forecast by band and by level (Holm within each arm's family)"""
    ref = A.get("reference")
    arms = {"none": arm(A, "P1", "none"), "truth": arm(A, "P1", "truth")}
    arms.update({k: a for k, a in (A.get("isolated") or {}).items() if usable(a)})
    arms = {k: a for k, a in arms.items() if usable(a) and R.has(a)}
    out = {"networks": ni, "arms": arms, "table": table(R, dict(A, policies={"N-i": arms}), ["N-i"], list(arms), ni, LEVELS)}
    if arms.get("none"):
        out["minus_none"] = {k: family([compare(R, diff(a, arms["none"]), ni, band, ref, rng, name=f"N-i: {k} minus none, {bn}", band=bn)
                                        for bn, band in [("40-70", BELOW), ("85-100", NEAR)] + [(l, [l]) for l in LEVELS]])
                             for k, a in arms.items() if k != "none"}
    return out


def pedestrians(R, A, conditions, levels):
    """N-p, descriptive (CAMPAIGN_C.md section 9.9): per arm and level, the mean person delay (persons that should have started after the
    warm-up; run["persons"]) and the pedestrian check summed over the runs (calls, served, called greens shorter than the pedestrian
    minimum: 0 expected), from run["pedestrians"] (look-ahead controllers, CallBook) or run["pedestrian_check"] (SUMO's programmes and the
    time-of-day plans, Supervisor); runs_without_check counts runs that carry neither"""
    arms = {f"{p}|{i}": a for p in A["policies"] for i, a in A["policies"][p].items() if usable(a)}
    arms.update({k: a for k, a in (A.get("standard") or {}).items() if usable(a)})
    out = {}
    for name, a in arms.items():
        for l in levels:
            rs = [r for c in conditions for r in R.idx.get((a, c, l), {}).values()]
            if not rs:
                continue
            book = [r.get("pedestrians") or r.get("pedestrian_check") or {} for r in rs]
            pd = [d for d in ((r.get("persons") or {}).get("delay") for r in rs) if d is not None]
            out.setdefault(name, {})[l] = {"arm": a, "runs": len(rs), "person_delay": float(np.mean(pd)) if pd else None,
                                           "calls": int(sum(b.get("calls", 0) for b in book)), "served": int(sum(b.get("served", 0) for b in book)),
                                           "violations": int(sum(b.get("violations", 0) for b in book)),
                                           "runs_without_check": int(sum(1 for b in book if not b))}
    return out


def hyps_on(R, A, nets, rng, nboot):
    h3x, h3y = (tuple(A["h3"]["x"]), tuple(A["h3"]["y"])) if "h3" in A else (("P2", "none"), ("P1", "oracle"))
    return [h1(R, A, nets, rng=rng, nboot=nboot), h2(R, A, nets, bound=A.get("B", B_PLANNED), rng=rng, nboot=nboot), h3(R, A, nets, x=h3x, y=h3y, rng=rng, nboot=nboot)]


def layout_h3(A, R):
    """(x arm, y arm) of the layout's H3; raises when either is missing from the layout or has no runs"""
    x, y = tuple(A["h3"]["x"]), tuple(A["h3"]["y"])
    a, b = arm(A, *x), arm(A, *y)
    if not (a and b and R.has(a) and R.has(b)):
        raise ValueError(f"the layout's H3 arms {x} -> {a}, {y} -> {b} are missing or have no runs (no fallback to another pair)")
    return a, b


def power(folder, layout, out, runs=None, trials=400):
    """The power note of CAMPAIGN_C from Stage-1 runs: variance parts of each hypothesis' contrast (under the policies of Stage 2; P0 when
    the P1 or P2 arm is missing) and the power of H1-H3 in the Stage-2 design (12 networks; 3 levels for H1 and H2, 2 for H3; 20 seeds),
    at the Stage-1 point estimate and at stated alternatives, unadjusted and at the strictest Holm step (0.05 / 3)."""
    A = json.load(open(layout)) if isinstance(layout, str) else layout
    R = runs if runs is not None else Runs(relabel(read_folder(folder), A.get("standard_best")))   # rotated models under one label
    S, below_, near_ = A["streets"], [l for l in BELOW if l in A["levels"]], [l for l in NEAR if l in A["levels"]]
    first = lambda pairs: next(((arm(A, *x), arm(A, *y)) for x, y in pairs if arm(A, *x) and arm(A, *y) and R.has(arm(A, *x)) and R.has(arm(A, *y))), None)
    res = {"note": "power by simulation from Stage-1 variance parts; normal model; see stats_c.simulate"}
    h = {"H1": (first([(("P1", "compact"), ("P1", "shared")), (("P0", "compact"), ("P0", "shared"))]), below_, "equivalence", MARGIN_H1, 3, [0.0, 0.1]),
         "H2": (first([(("P1", "oracle"), ("P1", "shared")), (("P0", "oracle"), ("P0", "shared")), (("P1", "truth"), ("P1", "shared")), (("P0", "truth"), ("P0", "shared"))]),
                below_, "noninferiority", A.get("B", B_PLANNED), 3, [0.0, -0.25]),
         # H3: the layout's form when it has one (restated or reversed before Stage 2; audit wf_2c8e5d7d-f61), and then only that pair
         # (review wf_93c91f3e-7f8: a missing or mistyped arm fell back silently to the planned pair); else the planned pairs
         "H3": (layout_h3(A, R) if A.get("h3") else first([(("P2", "none"), ("P1", "oracle")), (("P1", "none"), ("P0", "oracle")), (("P1", "none"), ("P0", "truth"))]),
                near_, "superiority", 0.0, 2, [-0.5, -1.0, -2.0])}
    for name, (pair, levs, kind, bound, nlev, alts) in h.items():
        if not pair:
            res[name] = None; continue
        v = variance_parts(R, *pair, S, levs)
        trues = [v["mean"]] + alts
        res[name] = {"contrast": pair, "variance": v, "power": [simulate(kind, v["seed_sd"], v["network_sd"], v["cell_sd"], levels=nlev, bound=bound, true=t, trials=trials)
                                                                 for t in trues]}
    if out:
        dump(res, out)
    return res


if __name__ == "__main__":
    what, args = sys.argv[1], sys.argv[2:5]
    {"stage1": stage1, "stage2": stage2, "power": power}[what](*args)

"""
E5: what survives training variance. Rules of PLAN.md E5, fixed before the runs.

    python stats_seeds.py <runs.jsonl> <out.json>

For a model type, training seed and condition, the change is 100 * (mean wait / mean wait of none/h20 - 1)
over the 15 paired runs. Differences between types: Welch's t-test on 5 against 5 seeds. Effects of the
online check: the same model with and without it, so a paired t-test over the 5 seeds. Holm in each family.

Added after the code review of 2026-12-17, before any E5 wait existed: the equivalence test of the travel-time input
(90% interval inside +-3 points) and the number of missing comparisons. Not done, against the plan: the mixed models
on log waits (the hierarchical bootstrap covers both sources of variation) and the model type without inputs 6 and 7.
"""
import json
import sys

import numpy as np
from scipy import stats

from stats import ALL, NINE, REF, STREETS, TURNS, Runs, holm, widen

SEEDS = [0, 1, 2, 3, 4]
B = 10_000


def arm(kind, seed, check=False):
    return f"{kind}_s{seed}{'+check' if check else ''}/h25/w0.5"


def changes(runs, kind, condition, check=False):
    """Change against none/h20 for each training seed, or None"""
    w0 = runs.waits(REF, condition)
    w = [runs.waits(arm(kind, s, check), condition) for s in SEEDS]
    if w0 is None or any(x is None for x in w):
        return None
    return np.array([100 * (x.mean() / w0.mean() - 1) for x in w])


def hierarchical(runs, kind, condition, check):
    """95% interval of the mean change: training seeds resampled, then the runs within each scenario"""
    rng = np.random.default_rng(20261217)
    w0 = runs.waits(REF, condition)
    w = np.stack([runs.waits(arm(kind, s, check), condition) for s in SEEDS])
    out = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, 5, (3, 5))
        take = lambda z: np.take_along_axis(z, pick, axis=1).mean()
        base = take(w0)
        out[b] = np.mean([100 * (take(w[k]) / base - 1) for k in rng.integers(0, 5, 5)])
    return [float(v) for v in np.percentile(widen(out, 5), [2.5, 97.5])]


def level(runs, kind, conditions, check):
    """Each condition: mean over seeds, seed SD, t interval over seeds, hierarchical interval, test against zero"""
    rows = []
    for c in conditions:
        x = changes(runs, kind, c, check)
        if x is None:
            continue
        half = stats.t.ppf(0.975, 4) * x.std(ddof=1) / np.sqrt(5)
        rows.append({"type": kind, "check": check, "condition": c, "mean": float(x.mean()), "seed_sd": float(x.std(ddof=1)), "by_seed": x.tolist(),
                     "ci95_seeds": [float(x.mean() - half), float(x.mean() + half)], "ci95_hierarchical": hierarchical(runs, kind, c, check),
                     "p": float(stats.ttest_1samp(x, 0).pvalue)})
    for r, p in zip(rows, holm([r["p"] for r in rows])):
        r["holm"] = p
    return rows


def between(runs, a, b, conditions, check):
    """Type a minus type b at seed level (Welch)"""
    rows = []
    for c in conditions:
        x, y = changes(runs, a, c, check), changes(runs, b, c, check)
        if x is None or y is None:
            continue
        t = stats.ttest_ind(x, y, equal_var=False)
        ci, narrow = t.confidence_interval(0.95), t.confidence_interval(0.90)
        rows.append({"a": a, "b": b, "check": check, "condition": c, "difference": float(x.mean() - y.mean()), "ci95": [float(ci.low), float(ci.high)],
                     "ci90": [float(narrow.low), float(narrow.high)], "equivalent_within_3": bool(-3 < narrow.low and narrow.high < 3), "p": float(t.pvalue), "sd_a": float(x.std(ddof=1)), "sd_b": float(y.std(ddof=1))})
    n = len(rows)
    for r, p in zip(rows, holm([r["p"] for r in rows])):
        r["holm"] = p
        sd = np.sqrt((r["sd_a"] ** 2 + r["sd_b"] ** 2) / 2)
        r["minimum_detectable"] = float((stats.t.ppf(1 - 0.05 / n / 2, 8) + stats.t.ppf(0.8, 8)) * sd * np.sqrt(2 / 5))
    return rows


def check_effect(runs, kind, conditions):
    rows = []
    for c in conditions:
        on, off = changes(runs, kind, c, True), changes(runs, kind, c, False)
        if on is None or off is None:
            continue
        d = on - off
        p = 1.0 if np.allclose(d, 0) else float(stats.ttest_1samp(d, 0).pvalue)
        off_share = [runs.mean_of(arm(kind, s, True), c, lambda r: r["check_off"]) for s in SEEDS]
        half = stats.t.ppf(0.975, 4) * d.std(ddof=1) / np.sqrt(5)
        rows.append({"type": kind, "condition": c, "effect": float(d.mean()), "ci95": [float(d.mean() - half), float(d.mean() + half)], "by_seed": d.tolist(), "p": p, "off_share": off_share})
    for r, p in zip(rows, holm([r["p"] for r in rows])):
        r["holm"] = p
    return rows


def main(path, out):
    runs = Runs(path)
    res = {"levels": {}, "between": {}, "check": {}}
    for kind, conditions, check in (("general", NINE, False), ("general", ALL, True), ("single", NINE, False), ("single", NINE, True),
                                    ("notime", STREETS, False), ("turns", ALL, True), ("turnsnoside", ["turns20", "turns35", "cross1_turns", "wide_turns"], True)):
        res["levels"][f"{kind}{'+check' if check else ''}"] = level(runs, kind, conditions, check)
    res["between"]["many_layouts_minus_one_street"] = between(runs, "general", "single", NINE, False)
    res["between"]["with_minus_without_travel_time"] = between(runs, "general", "notime", STREETS, False)
    res["between"]["turning_minus_general_model"] = between(runs, "turns", "general", ALL, True)
    res["between"]["turning_model_with_minus_without_input9"] = between(runs, "turns", "turnsnoside", ["turns20", "turns35", "cross1_turns", "wide_turns"], True)
    res["check"]["general"], res["check"]["single"] = check_effect(runs, "general", NINE), check_effect(runs, "single", NINE)
    expected = {"many_layouts_minus_one_street": 9, "with_minus_without_travel_time": 7, "turning_minus_general_model": 14, "turning_model_with_minus_without_input9": 4}
    res["missing_comparisons"] = {k: n - len(res["between"][k]) for k, n in expected.items()}
    w = {c: (runs.waits("compact/h25/w0.5", c), runs.waits(REF, c)) for c in ALL}
    res["stored_model"] = {c: float(100 * (a.mean() / b.mean() - 1)) for c, (a, b) in w.items() if a is not None and b is not None}
    errors = {}
    for kind in ("general", "single", "notime"):
        for c in (NINE if kind != "notime" else STREETS):
            errors.setdefault(kind, {})[c] = [runs.mean_of(arm(kind, s), c, lambda r: r["forecast_error"]["next_20s"]) for s in SEEDS if runs.waits(arm(kind, s), c) is not None]
    res["forecast_error_in_the_loop"] = errors
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    print({k: len(v) for k, v in res["levels"].items()}, {k: len(v) for k, v in res["between"].items()}, "written to", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])

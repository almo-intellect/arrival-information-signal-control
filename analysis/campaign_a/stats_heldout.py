"""
E1: accuracy on held-out hours and streets. Rules of PLAN.md E1, fixed before the runs.

    python stats_heldout.py <folder with the .npz files> <out.json>

Measure: mean absolute error of the cars arriving in the next 20 s. Primary: compact forecaster minus Timestral 123M
(far covariate, 720 bins, mean) on the 36 test hours, interval from resampling whole hours (10,000, seed 20261212),
one test. Secondary (Holm, 14 tests): the same difference on 12 streets and 2 fault conditions, p-value and interval
from resampling the 15 hours within demand scenarios (a Wilcoxon test on the hourly differences is given beside it).
Further: compact minus ridge on the test hours; windows with at least 30 min of history; accuracy of the E5 models
by training seed. After the code review of 2026-12-17, before any E1 difference was read: bootstrap spread widened
by sqrt(k / (k - 1)), bootstrap p-values instead of Wilcoxon, and the last three analyses, which the plan promised.

The single-street models were trained on the reference arterial: base, miss20, far_dead, turns20 and turns35 are not
unseen streets for them.
"""
import glob
import json
import os
import sys

import numpy as np

from scipy import stats as st

from stats import ALL, holm, widen, wilcoxon

B, SEED = 10_000, 20261212
COMPACT, FM = "compact", "timestral-123M-far-mean"
COLUMNS = {"next_10s": (0, 2), "next_20s": (1, 4), "next_30s": (2, 6)}


def hourly(data, key, column, warm=False):
    """Mean absolute error of one forecaster in every simulated hour (warm: only windows with 30 min of history)"""
    i, k = COLUMNS[column]
    err = np.abs(data[key][:, i] - data["truth"][:, :k].astype(np.float64).sum(1))
    hours = data["hour"]
    if warm:
        use = data["ends"][:, 1] >= 360
        err, hours = err[use], hours[use]
    return np.array([err[hours == h].mean() for h in np.unique(hours)])  # every hour has the same number of windows


def resample(x, by_scenario):
    rng = np.random.default_rng(SEED)
    if by_scenario:  # 3 scenarios x 5 seeds
        pick = (rng.integers(0, 5, (B, 3, 5)) + np.arange(3)[None, :, None] * 5).reshape(B, 15)
    else:
        pick = rng.integers(0, len(x), (B, len(x)))
    return widen(x[pick].mean(axis=1), 5 if by_scenario else len(x))


def interval(x, by_scenario):
    return [float(v) for v in np.percentile(resample(x, by_scenario), [2.5, 97.5])]


def bootstrap_p(x, by_scenario):
    """Two-sided: how often the resampled mean falls on the other side of zero (at least 1 in B)"""
    dist = resample(x, by_scenario)
    return float(min(1.0, 2 * max(min((dist <= 0).mean(), (dist >= 0).mean()), 1 / B)))


def main(folder, out):
    res = {"primary": None, "secondary": [], "table": {}}
    for name in ["general"] + ALL:
        path = os.path.join(folder, f"{name}.npz")
        if not os.path.exists(path):
            continue
        data = np.load(path)
        streets = name != "general"
        keys = [k for k in data.files if "|" not in k and data[k].ndim == 2 and data[k].shape[1] == 4]
        table = {}
        for k in keys:
            row = {"per_bin": float(data[k][:, 3].mean())}
            for c in COLUMNS:
                h = hourly(data, k, c)
                row[c] = float(h.mean())
                if c == "next_20s":
                    row["ci95"] = interval(h, streets)
                    row["minus_compact"] = float((h - hourly(data, COMPACT, c)).mean())
                    row["minus_compact_ci95"] = interval(h - hourly(data, COMPACT, c), streets)
            table[k] = row
        for k in data.files:
            if k.endswith(("|crps", "|coverage80", "|ms")):
                table.setdefault("probabilistic", {})[k] = float(np.mean(data[k]))
        table["windows"], table["pooled_lag"] = int(len(data["hour"])), int(data["pooled_lag"])
        res["table"][name] = table
        if FM in keys:
            d = hourly(data, COMPACT, "next_20s") - hourly(data, FM, "next_20s")
            row = {"dataset": name, "hours": len(d), "compact": table[COMPACT]["next_20s"], "timestral_123M": table[FM]["next_20s"],
                   "difference": float(d.mean()), "ci95": interval(d, streets), "hours_compact_better": int((d < 0).sum())}
            if streets:
                row["p"], row["p_wilcoxon"] = bootstrap_p(d, True), wilcoxon(d)
                res["secondary"].append(row)
            else:
                res["primary"] = row
                r = hourly(data, COMPACT, "next_20s") - hourly(data, "ridge", "next_20s") if "ridge" in keys else None
                if r is not None:
                    res["compact_minus_ridge"] = {"difference": float(r.mean()), "ci95": interval(r, False)}
                seeds = {t: [table[f"{t}_s{s}"]["next_20s"] for s in range(5) if f"{t}_s{s}" in table] for t in ("general", "single", "notime")}
                res["e5_models_test_hours"] = {t: {"next_20s": v, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for t, v in seeds.items() if len(v) == 5}
                for a, b in (("general", "single"), ("general", "notime")):
                    if len(seeds[a]) == len(seeds[b]) == 5:
                        w = st.ttest_ind(seeds[a], seeds[b], equal_var=False)
                        res["e5_models_test_hours"][f"{a} minus {b}"] = {"difference": float(np.mean(seeds[a]) - np.mean(seeds[b])), "ci95": [float(v) for v in w.confidence_interval(0.95)], "p": float(w.pvalue)}
            if "ends" in data.files:
                g = hourly(data, COMPACT, "next_20s", True) - hourly(data, FM, "next_20s", True)
                row["warm"] = {"compact": float(hourly(data, COMPACT, "next_20s", True).mean()), "timestral_123M": float(hourly(data, FM, "next_20s", True).mean()),
                               "difference": float(g.mean()), "ci95": interval(g, streets)}
    for r, p in zip(res["secondary"], holm([r["p"] for r in res["secondary"]])):
        r["holm"] = p
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    print("datasets:", list(res["table"]), "| primary:", bool(res["primary"]), "| secondary tests:", len(res["secondary"]), "of 14", "| written to", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])

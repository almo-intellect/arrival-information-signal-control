"""
E4: the foundation model in closed loop. Rules of PLAN.md E4, fixed before the runs.

    python stats_fm.py <runs.jsonl> <out.json>

d = 100 * (X - Y) / wait of none/h20 per run. Primary: Timestral 123M with check (F1) minus the compact forecaster
with check (C2) on four networks; interval = bootstrap with seeds resampled within scenarios; Wilcoxon, Holm over 4;
"equivalent" only if the 90% interval lies inside +-3 points. Secondary family: 21 tests.
After the code review of 2026-12-17, before any E4 result existed: bootstrap spread widened by sqrt(k / (k - 1)),
direction taken from the rank test, the anchor uses the stored SDs, and missing comparisons are reported.
"""
import json
import sys

import numpy as np
from scipy import stats

from stats import Runs, holm, signed_ranks, widen, wilcoxon

C1, C2, C3 = "none/h20", "compact+check/h25/w0.5", "compact/h25/w0.5"
F1 = "timestral-123M+check/h25/w0.5"
NETS, LONG_RUNS = ["base", "long", "slow", "city"], ("base", "long")
SCENARIOS, B, MARGIN = ["moderate", "heavy", "rush"], 10_000, 3.0
# stored means of October 2026 on the actuated base (manuscript Table 10), s
ANCHOR = {F1: (2.25, 2.56, 2.41), C2: (2.19, 2.56, 2.36)}
ANCHOR_SD = {F1: (0.06, 0.07, 0.10), C2: (0.03, 0.05, 0.05)}


def waits(runs, arm, net, seeds):
    rows = [[runs.by.get((arm, net, sc, s)) for s in seeds] for sc in SCENARIOS]
    return None if any(r is None for row in rows for r in row) else np.array([[r["wait"] for r in row] for row in rows])


def compare(runs, x, y, net, seeds):
    w = [waits(runs, a, net, seeds) for a in (x, y, C1)]
    if any(v is None for v in w):
        return None
    d, k = 100 * (w[0] - w[1]) / w[2], len(seeds)
    pick = np.random.default_rng(20261217).integers(0, k, (B, 3, k))
    dist = widen(np.take_along_axis(np.broadcast_to(d, (B, 3, k)), pick, axis=2).mean(axis=(1, 2)), k)
    used = {(runs.by[(a, net, sc, s)].get("interface"), runs.by[(a, net, sc, s)].get("end")) for a in (x, y, C1) for sc in SCENARIOS for s in seeds}
    assert len(used) == 1, f"runs of one comparison differ in interface or length: {used}"
    flat = d.ravel()
    lo, hi = np.percentile(dist, [5, 95])
    return {"x": x, "y": y, "network": net, "n": flat.size, "mean_wait_x": float(w[0].mean()), "mean_wait_y": float(w[1].mean()), "mean_wait_none": float(w[2].mean()),
            "d": float(flat.mean()), "sd": float(flat.std(ddof=1)), "ci95": [float(v) for v in np.percentile(dist, [2.5, 97.5])], "ci90": [float(lo), float(hi)],
            "equivalent_within_3": bool(-MARGIN < lo and hi < MARGIN), "direction": float(np.sign(signed_ranks(flat))),
            "mean_disagrees": bool(np.sign(signed_ranks(flat)) * np.sign(flat.mean()) < 0), "p": wilcoxon(flat), "wins": int((flat < 0).sum()), "losses": int((flat > 0).sum())}


MISSING = {}


def family(rows, name):
    MISSING[name] = sum(r is None for r in rows)
    rows = [r for r in rows if r]
    for r, p in zip(rows, holm([r["p"] for r in rows])):
        r["holm"] = p
        r["minimum_detectable"] = float((stats.t.ppf(1 - 0.05 / len(rows) / 2, r["n"] - 1) + stats.t.ppf(0.8, r["n"] - 1)) * r["sd"] / np.sqrt(r["n"]))
    return rows


def main(path, out):
    runs, ten, twenty = Runs(path), list(range(1, 11)), list(range(1, 21))
    res = {"anchor": {}}
    for arm, old in ANCHOR.items():
        w = waits(runs, arm, "base_act", [1, 2, 3, 4, 5])
        if w is not None:
            new, sd = w.mean(axis=1), w.std(axis=1, ddof=1)
            res["anchor"][arm] = {"new": new.tolist(), "stored": old, "sd": sd.tolist(), "stored_sd": ANCHOR_SD[arm],
                                  "within_rule": bool(all(abs(n - o) <= 3 * s / np.sqrt(5) for n, o, s in zip(new, old, ANCHOR_SD[arm])))}
    res["primary"] = family([compare(runs, F1, C2, n, twenty if n in LONG_RUNS else ten) for n in NETS], "primary")
    second = [compare(runs, f"timestral-{v}", F1, n, ten) for v in ("123M/h25/w0.5", "28M+check/h25/w0.5", "5M+check/h25/w0.5", "123M+check/h25/w1") for n in NETS]
    second += [compare(runs, F1, C1, n, ten) for n in NETS] + [compare(runs, "timestral-123M-median+check/h25/w0.5", F1, "base", ten)]
    res["secondary"] = family(second, "secondary")
    res["compact_vs_none"] = family([compare(runs, C2, C1, n, twenty if n in LONG_RUNS else ten) for n in NETS], "compact_vs_none")
    res["check_on_compact"] = family([compare(runs, C2, C3, n, ten) for n in NETS], "check_on_compact")
    res["city_adapted_vs_compact"] = family([compare(runs, f"{m}+check/h25/w0.5", C2, "city", ten) for m in ("cityft", "cityscratch")], "city_adapted")
    res["missing_comparisons"] = MISSING
    res["measures"] = {}
    for (arm, net, sc, s), r in runs.by.items():
        if net in NETS and s <= 10 and (arm.startswith("timestral") or arm in (C1, C2, C3)):
            res["measures"].setdefault(arm, {}).setdefault(net, []).append((r["forecast_error"] or {}).get("next_20s"))
            res["measures"].setdefault(arm + "|check_off", {}).setdefault(net, []).append(r["check_off"])
            res["measures"].setdefault(arm + "|forecast_seconds", {}).setdefault(net, []).append(r.get("forecast_seconds"))
    res["measures"] = {a: {n: (float(np.mean([v for v in vs if v is not None])) if any(v is not None for v in vs) else None) for n, vs in d.items()} for a, d in res["measures"].items()}
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    print("primary tests:", len(res["primary"]), "secondary:", len(res["secondary"]), "anchor:", {k: v["within_rule"] for k, v in res["anchor"].items()}, "missing:", MISSING, "written to", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])

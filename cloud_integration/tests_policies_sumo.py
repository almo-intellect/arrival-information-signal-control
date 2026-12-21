"""
P2 and P3 inside SUMO, on the rented machine only:   python tests_policies_sumo.py  [--quick]

Runs through campaign_c.run_job (review finding 15, 2026-12-18: the Stage-1 runner holds the P2/P3 hooks planners_cap.split_all,
setup_run and policy_decide; campaign_b.py is not changed and no longer patched in this process). Street: reference ("base"), seed 101
(development), explicit vehicles (x100e, x55e: every arm of a seed gets the same vehicles).

Checks (the script stops at the first that fails):
  1  P2 with every term off (option L0) repeats P1 exactly: same delay, vehicles and number of greens (none/h25/w1/aydt2/g70, 100%).
     L0 runs through campaign_c's copy of RunB._decide and planners_cap.policy_decide; P1 runs through campaign_b's own RunB._decide.
  2  Storage-capped shared plans with a storage too large to bind (B1000) repeat the shared plans exactly (shared/h60/w0.5/aydt4/g70).
  3  P2 with terms on and P3 run to the end; no green longer than the maximum green (70 s) or shorter than the minimum (10 s, 1 s
     tolerance for the actuator); self-control takes decisions in both regimes at 100% (stabilising decisions > 0 is EXPECTED, printed,
     not required).
Printed for the record, no expected value: delay, number of greens, mean green, seconds per run, how often the storage cap bound.
"""
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import campaign_b as b  # noqa: E402
import campaign_c as cc  # noqa: E402

QUICK = "--quick" in sys.argv
b.BINS = tempfile.mkdtemp(prefix="bins_test_")          # run_job stores the arrivals of runs without a forecast; keep them out of results/


def run(arm, scenario="x100e", seed=101):
    t = time.time()
    r = cc.run_job((arm, "base", scenario, seed), 28000 + os.getpid() % 900)
    row = {"arm": arm, "scenario": scenario, "delay": round(r["after"]["all"]["delay"], 3), "vehicles": r["after"]["all"]["vehicles"], "arrived": r["after"]["all"]["arrived"],
           "greens": r["greens"], "green_mean": r["green_mean"], "green_min": r.get("green_min"), "green_max": r["green_max"], "seconds": round(time.time() - t, 1)}
    for k in ("storage_cap_bound", "selfcontrol"):
        if k in r:
            row[k] = r[k]
    print(row, flush=True)
    return row, r


def same(r1, r2):
    return r1["after"] == r2["after"] and r1["greens"] == r2["greens"] and r1["green_mean"] == r2["green_mean"] and r1.get("routes") == r2.get("routes")


def limits(row, top=70.0):
    ok = row["green_max"] is not None and row["green_max"] <= top + 1.0 and row["green_min"] is not None and row["green_min"] >= 9.0
    assert ok, f"green outside [10, {top}] s: {row}"


if __name__ == "__main__":
    print("1  P2 with the terms off = P1")
    p1, r1 = run("none/h25/w1/aydt2/g70")
    p2, r2 = run("none/h25/w1/aydt2L0/g70")
    assert same(r1, r2), "P2 with every term off differs from P1"
    print("   PASSED: identical")

    print("2  storage cap too large to bind = shared plans")
    s1, q1 = run("shared/h60/w0.5/aydt4/g70")
    s2, q2 = run("shared/h60/w0.5/aydt4B1000/g70")
    assert same(q1, q2), "SharedCapped with a storage that cannot bind differs from Shared"
    assert s2.get("storage_cap_bound") == 0
    print("   PASSED: identical")

    print("3  P2 with terms on, P3")
    arms = ["none/h25/w1/aydt2K1E30/g70", "shared/h60/w0.5/aydt4L3E60B/g70",
            "none/h60/w1/aydX90/g70", "shared/h60/w0.7/aydX90/g70", "truth/h60/w1/aydX90/g70"]
    if QUICK:
        arms = arms[:1] + arms[2:3]
    rows = [run(a)[0] for a in arms] + ([] if QUICK else [run("none/h60/w1/aydX90/g70", "x55e")[0], run("none/h25/w1/aydt2/g70", "x55e")[0]])
    for row in rows:
        limits(row)
    for row in rows:
        if "selfcontrol" in row and row["scenario"] == "x100e":
            print(f"   {row['arm']} at 100%: stabilising decisions {row['selfcontrol']['stabilising']} (expected > 0, not required)")
    print("   PASSED: all runs finished, greens within [10, 70] s")
    print("ALL SUMO CHECKS PASSED")

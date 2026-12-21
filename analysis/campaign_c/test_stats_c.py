"""
stats_c.py on invented data with known answers (pure Python, no SUMO).   python test_stats_c.py [--quick]

Part A: Stage-1 and Stage-2 analyses end to end on invented runs (fake_runs_c.py): known effects must come back.
Part B: Monte Carlo error rates of the inference rule: coverage of the 90% and 95% intervals, size of the two-sided, one-sided,
        equivalence and non-inferiority tests, the dominance rule, Holm, the t interval over networks, the share of the gap.
"""
import json
import math
import os
import sys
import tempfile
import time
import zlib

import numpy as np

import fake_runs_c as F
import stats_c as s

QUICK = "--quick" in sys.argv
T0 = time.time()
near = lambda x, y, tol: abs(x - y) <= tol
F.EFFECT["P1"]["oracle"] = (-1.6, -6.0)   # under P1 near capacity the true positions (-7.0) beat the oracle: the map must say "beaten"


def layout(streets, levels):
    return {"streets": streets, "levels": levels, "reference": "P0|none", "base": "P0",
            "policies": {p: {i: f"{p}|{i}" for i in F.EFFECT[p]} for p in F.EFFECT},
            "forecasts": ["projection1s", "shared", "compact", "nolink", "cv10", "cv25", "cv50", "truth"],
            "standard": {"tod_fixed": "std|tod_fixed", "tod_coord": "std|tod_coord"}, "signals": {"six": 6},
            "sensitivity": {"compact": "P0|compact", "shared": "P0|shared", "projection1s": "P0|projection1s"}}


def truth(p, i, band):
    return F.EFFECT[p][i][band]


# ======================================================================================================== Part A: Stage 1
STREETS = ["base", "short", "long", "slow", "fast", "mixed", "six"]
A = layout(STREETS, s.LEVELS)
runs, _ = F.make_runs(A, range(401, 411))
with tempfile.TemporaryDirectory() as tmp:
    open(os.path.join(tmp, "a.jsonl"), "w").write("\n".join(json.dumps(r) for r in runs.values()))
    json.dump(A, open(os.path.join(tmp, "layout.json"), "w"))
    s.stage1(tmp, os.path.join(tmp, "layout.json"), os.path.join(tmp, "out.json"), nboot=2000)
    r = json.load(open(os.path.join(tmp, "out.json")))
print(f"Stage 1 on {len(runs)} invented runs: analysed in {time.time() - T0:.0f} s")
D = r["decomposition"]
info = {q["name"]: q for q in D["40-70"]["information"]["P0"]}
tol_low, tol_high = 0.12, 0.6       # about 3.5 standard errors of a pooled estimate at 40-70% and at 85-100%
checks = []
def check(label, ok, got):
    checks.append((label, ok)); print(f"  {'ok ' if ok else 'BAD'} {label}: {got}")
    assert ok, label


def raises(fn, kind=ValueError):
    try:
        fn()
    except kind:
        return True
    return False


def refused_pilot():
    with tempfile.TemporaryDirectory() as t:
        path = os.path.join(t, "stage2_pilot_primary.jsonl")
        open(path, "w").write(json.dumps({"arm": "P1|none", "condition": "n06", "scenario": "x55ed", "seed": 101, "seconds": 9.5}) + "\n")
        return raises(lambda: s.read_folder(t))
check("P0 shared minus none, 40-70% (true -1.3 s)", near(info["P0: shared minus none"]["sec"], -1.3, tol_low), round(info["P0: shared minus none"]["sec"], 3))
info_n = {q["name"]: q for q in D["85-100"]["information"]["P0"]}
check("P0 shared minus none, 85-100% (true +1.0 s)", near(info_n["P0: shared minus none"]["sec"], 1.0, tol_high), round(info_n["P0: shared minus none"]["sec"], 3))
pol = {q["name"]: q for q in D["85-100"]["policy"]["none"]}
check("none: P1 minus P0, 85-100% (true -4.0 s)", near(pol["none: P1 minus P0"]["sec"], -4.0, tol_high), round(pol["none: P1 minus P0"]["sec"], 3))
inter = {q["name"]: q for q in D["85-100"]["interaction"]}
check("interaction P1 x compact, 85-100% (true -2.0 s)", near(inter["interaction P1 x compact"]["sec"], -2.0, tol_high), round(inter["interaction P1 x compact"]["sec"], 3))
sh = next(q for q in D["85-100"]["shapley"] if q["policy"] == "P1" and q["info"] == "compact")
check("Shapley P1 x compact, 85-100%: information -1.5, policy -5.0, parts add up exactly",
      near(sh["information"]["sec"], -1.5, tol_high) and near(sh["policy_part"]["sec"], -5.0, tol_high) and abs(sh["check_sum"]) < 1e-9,
      (round(sh["information"]["sec"], 3), round(sh["policy_part"]["sec"], 3), sh["check_sum"]))
check("points beside seconds (P0 shared minus none, 40-70%)", "pts" in info["P0: shared minus none"], round(info["P0: shared minus none"].get("pts", float("nan")), 2))
g = r["share_of_gap"]["P0"]["compact"]["40-70"]
check("transformer's share of none-to-oracle gap, P0, 40-70% (true 1.3/1.7 = 0.765)", g["gap_shown"] and near(g["share"], 1.3 / 1.7, 0.08), round(g["share"], 3))
g2 = r["share_of_gap"]["P0"]["compact"]["85-100"]
check("transformer's share of the gap, P0, 85-100% (true 0.5/1.0 = 0.5)", g2["gap_shown"] and near(g2["share"], 0.5, 0.35), round(g2["share"], 3))
dom = r["dominance"]
check("dominance P0: ceiling at 40-70% and at 85-100% (pooled over streets)", dom["P0"]["by_band"]["40-70"]["status"] == "ceiling" and dom["P0"]["by_band"]["85-100"]["status"] == "ceiling",
      (dom["P0"]["by_band"]["40-70"]["status"], dom["P0"]["by_band"]["85-100"]["status"]))
check("dominance P1: ceiling at 40-70%, beaten at 85-100% (true positions 1 s better than the oracle)",
      dom["P1"]["by_band"]["40-70"]["status"] == "ceiling" and dom["P1"]["by_band"]["85-100"]["status"] == "beaten" and dom["P1"]["by_band"]["85-100"]["worst_arm"] == "truth",
      (dom["P1"]["by_band"]["40-70"]["status"], dom["P1"]["by_band"]["85-100"]["status"], dom["P1"]["by_band"]["85-100"]["worst_arm"]))
print("  map of P1 (C ceiling, b beaten, ? undecided):"); print("\n".join("    " + x for x in dom["P1"]["map"]))
H = r["preview_of_hypotheses"]
check("preview H1 (true 0): equivalent within 0.25 s by both intervals", H[0]["equivalence"]["inside90_boot"] and H[0]["equivalence"]["inside90_t"] and H[0]["holds"],
      (round(H[0]["delay"]["sec"], 3), [round(v, 3) for v in H[0]["delay"]["sec_ci90"]]))
check("preview H2 (true -0.3 s, B 0.5): holds", H[1]["holds"] and near(H[1]["delay"]["sec"], -0.3, tol_low), round(H[1]["delay"]["sec"], 3))
check("preview H3 (true -4.0 s): holds", H[2]["holds"] and near(H[2]["delay"]["sec"], -4.0, tol_high), round(H[2]["delay"]["sec"], 3))
check("B rule after Stage 1 (upper 90% gain about 0.33 -> 0.4 -> B = 0.5)", r["B_rule"]["B"] == 0.5, r["B_rule"])
check("H3 form: P2 adds something without a forecast at 85-100% (true -6.0 s), so H3 keeps P2 none against P1 oracle",
      r["H3_form"]["P2_adds"] and r["H3_form"]["H3"]["x"] == ["P2", "none"] and near(r["H3_form"]["P2_minus_P1_none"]["sec"], -6.0, tol_high),
      (r["H3_form"]["P2_adds"], round(r["H3_form"]["P2_minus_P1_none"]["sec"], 3)))
hand3 = {}
for ci, c in enumerate(["s1", "s2", "s3"]):
    for li, l in enumerate(s.NEAR):
        for k in range(10):
            g = np.random.default_rng(1000 * ci + 100 * li + k); common = 40 + g.normal(0, 3)
            hand3[("p2n", c, l, k)] = {"after": {"all": {"delay": common - 0.3 + g.normal(0, 1)}}}
            hand3[("p1n", c, l, k)] = {"after": {"all": {"delay": common + g.normal(0, 1)}}}
f3 = s.h3_form(s.Runs(hand3), {"policies": {"P2": {"none": "p2n"}, "P1": {"none": "p1n"}}}, ["s1", "s2", "s3"], nboot=1000)
check("H3 form: P2 only 0.3 s better (below the 1-s threshold) -> H3 restated as P1 none against P0 oracle",
      not f3["P2_adds"] and f3["H3"] == {"x": ["P1", "none"], "y": ["P0", "oracle"]}, round(f3["P2_minus_P1_none"]["sec"], 3))
fake = {"delay": {"sec_ci90": [-0.62, 0.1]}}; fake2 = {"delay": {"sec_ci90": [-1.43, 0.1]}}; fake3 = {"delay": {"sec_ci90": [-0.5, 0.1]}}
check("B rule hand cases: lower ends -0.62, -1.43, -0.5 give B 0.7, 1.0 (capped), 0.5", (s.fix_B(fake)["B"], s.fix_B(fake2)["B"], s.fix_B(fake3)["B"]) == (0.7, 1.0, 0.5),
      (s.fix_B(fake)["B"], s.fix_B(fake2)["B"], s.fix_B(fake3)["B"]))
eq = {(q["name"], q["band"]): q for q in r["equal_information"]["P0"]}
e1, e2 = eq[("P0: nolink minus projection1s", "40-70")], eq[("P0: nolink minus projection1s", "85-100")]
check("equal information: P0 nolink minus projection1s, 40-70% (true 0) and 85-100% (true +0.1)", near(e1["sec"], 0.0, tol_low) and near(e2["sec"], 0.1, tol_high),
      (round(e1["sec"], 3), round(e2["sec"], 3)))
check("table: mean cycle of the six-signal street uses 6 signals", near(r["table"]["x40"]["P0|none"]["cycle"], 52.0, 0.5), round(r["table"]["x40"]["P0|none"]["cycle"], 2))
check("Holm", s.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06], s.holm([0.01, 0.04, 0.03]))
check("placeholders are skipped", s.arm({"policies": {"P2": {"none": "TODO:x"}}}, "P2", "none") is None, "TODO: and TUNE: arms give None")

# ======================================================================================================== Part A: Stage 2
NETS = [f"n{k:02d}" for k in range(1, 13)]
A2 = layout(NETS + ["i1", "i2", "i3", "i4"], s.LEVELS)
A2.update(primary=NETS, kinds={"N-a": NETS[:5], "N-p": NETS[5:], "N-i": ["i1", "i2", "i3", "i4"]}, B=0.5, reference="P1|none")
runs2, _ = F.make_runs(A2, range(301, 321), het=0.07)
t1 = time.time()
r2 = s.stage2(None, A2, None, nboot=2000, runs=s.Runs(runs2))
print(f"Stage 2 on {len(runs2)} invented runs: analysed in {time.time() - t1:.0f} s")
P = r2["primary"]
check("Stage 2: H1, H2, H3 hold with Holm (true 0, -0.3 with B 0.5, -4.0)", all(h["holds"] for h in P), [round(h["holm"], 4) for h in P])
check("Stage 2: by network (16 networks x 3) and by kind (3 x 3) are computed", len(r2["by_network"]) == 48 and len(r2["by_kind"]) == 9, (len(r2["by_network"]), len(r2["by_kind"])))
print(f"  networks whose own 90% interval of H1 is not inside +-0.25 s (street deviation SD 0.07 s per arm): {r2['networks_outside_H1_margin']}")
A3 = dict(A2, h3={"x": ["P1", "none"], "y": ["P0", "oracle"]})
P3 = s.confirm(s.Runs(runs2), A3, np.random.default_rng(1), 2000)
check("restated H3 (P1 none minus P0 oracle, true -3.0 s) holds", P3[2]["holds"] and near(P3[2]["delay"]["sec"], -3.0, tol_high), round(P3[2]["delay"]["sec"], 3))
sp = r2["secondary"]["spencer"]
check("Spencer contrast under P2 (oracle value at 85-100 minus at 40-70: -2.5 - (-1.7) = -0.8 s)", near(sp["sec"], -0.8, 0.5), round(sp["sec"], 3))

# review wf_93c91f3e-7f8: the code paths changed before the freeze (H3 reversed, P2 as an alias of P1, the secondary analyses of section 9)
A5 = dict(A2, h3={"x": ["P0", "oracle"], "y": ["P1", "none"]})
P5 = s.confirm(s.Runs(runs2), A5, np.random.default_rng(1), 2000)
check("reversed H3 (P0 oracle minus P1 none, true -1.0 - (-4.0) = +3.0 s): x minus y, does not hold", near(P5[2]["delay"]["sec"], 3.0, tol_high) and not P5[2]["holds"]
      and P5[2]["x"] == "P0|oracle" and P5[2]["y"] == "P1|none", (round(P5[2]["delay"]["sec"], 3), P5[2]["holds"]))
check("power: the layout's H3 pair only (reversed: P0 oracle, P1 none); a missing or mistyped arm raises instead of falling back",
      s.layout_h3(A5, s.Runs(runs2)) == ("P0|oracle", "P1|none") and raises(lambda: s.power(None, dict(A2, h3={"x": ["P0", "orcale"], "y": ["P1", "none"]}), None, runs=s.Runs(runs2))),
      s.layout_h3(A5, s.Runs(runs2)))
A6 = dict(A2, policies={p: d for p, d in A2["policies"].items() if p != "P2"}, aliases={"P2": "P1"}, h3={"x": ["P0", "oracle"], "y": ["P1", "none"]})   # as layout_stage2.json
r6 = s.stage2(None, A6, None, nboot=1000, runs=s.Runs(runs2))
sp6 = r6["secondary"]["spencer"]
check("Spencer contrast under P1 when the layout has no P2 (P2 = P1; this file's P1 oracle -1.6/-6.0 s): (-6.0 + 4.0) - (-1.6) = -0.4 s, policy recorded",
      sp6["policy"] == "P1" and near(sp6["sec"], -0.4, 0.5),
      (sp6["policy"], round(sp6["sec"], 3)))
rules = {q["band"]: q for q in r6["secondary"]["P1_rules"]["bands"]}
check("P1's rules beside H3: P1 none minus P0 none, 0 at 40-70% and -4.0 s at 85-100%", near(rules["40-70"]["sec"], 0.0, tol_low) and near(rules["85-100"]["sec"], -4.0, tol_high),
      {k: round(v["sec"], 3) for k, v in rules.items()})
pol6 = {q["name"]: q for q in r6["secondary"]["decomposition"]["85-100"]["policy"]["none"]}
check("Stage-2 decomposition on the corridors (none: P1 minus P0 at 85-100%, true -4.0 s)", near(pol6["none: P1 minus P0"]["sec"], -4.0, tol_high), round(pol6["none: P1 minus P0"]["sec"], 3))
# connected vehicles keyed by arm: cv25 on the corridors and N-i, cv10 and cv50 on N-i only (they run only there)
F.EFFECT["P1"].update(cv10=(-0.3, -4.5), cv50=(-1.0, -6.0))
A7 = dict(A6, policies=dict(A6["policies"], P1=dict(A6["policies"]["P1"], cv10="P1|cv10", cv50="P1|cv50")))
sub = dict(A7, policies={"P1": {"cv10": "P1|cv10", "cv50": "P1|cv50"}}, standard={})
extra, _ = F.make_runs(sub, range(301, 321), het=0.07, streets=A7["kinds"]["N-i"])
r7 = s.stage2(None, A7, None, nboot=1000, runs=s.Runs({**runs2, **extra}))
cv = r7["secondary"]["connected_vehicles"]["P1"]
got = {f: {w: round((cv[f][w]["40-70"] or {}).get("share") or float("nan"), 3) for w in cv[f]} for f in cv}
check("connected-vehicle shares by arm (40-70%, true cv25 0.7/1.6 = 0.44 on corridors and N-i; cv10 0.19 and cv50 0.63 on N-i, none on corridors)",
      near(cv["cv25"]["corridors"]["40-70"]["share"], 0.4375, 0.1) and near(cv["cv25"]["N-i"]["40-70"]["share"], 0.4375, 0.15)
      and near(cv["cv10"]["N-i"]["40-70"]["share"], 0.1875, 0.15) and near(cv["cv50"]["N-i"]["40-70"]["share"], 0.625, 0.15)
      and cv["cv10"]["N-i"]["40-70"]["share"] < cv["cv25"]["N-i"]["40-70"]["share"] < cv["cv50"]["N-i"]["40-70"]["share"]
      and cv["cv10"]["corridors"]["40-70"] is None and cv["cv50"]["corridors"]["40-70"] is None, got)
A8 = dict(A6, isolated={"cv10": "P0|cv10", "cv50": "P0|cv50"})
r8 = s.stage2(None, A8, None, nboot=1000, runs=s.Runs(runs2))
iso = {q["band"]: q for q in r8["secondary"]["isolated"]["minus_none"]["cv10"] if "band" in q}
check("isolated signals: each N-i arm minus P1 none (P0 cv10 stands in: -0.3 s at 40-70%, +4.0 s at 85-100%) and the table by level",
      near(iso["40-70"]["sec"], -0.3, 0.3) and near(iso["85-100"]["sec"], 4.0, 1.2) and "x40" in r8["secondary"]["isolated"]["table"],
      {k: round(v["sec"], 3) for k, v in iso.items()})
ped_runs = {("P1|none", "n06", "x55", 301): {"after": {"all": {"delay": 30.0}}, "persons": {"persons": 40, "delay": 12.0},
                                             "pedestrians": {"calls": 5, "served": 5, "violations": 0}},
            ("P1|none", "n06", "x55", 302): {"after": {"all": {"delay": 31.0}}, "persons": {"persons": 38, "delay": 14.0},
                                             "pedestrians": {"calls": 7, "served": 6, "violations": 1}},
            ("std|tod_coord", "n06", "x55", 301): {"after": {"all": {"delay": 29.0}}, "persons": {"persons": 40, "delay": 20.0},
                                                   "pedestrian_check": {"calls": 9, "served": 9, "violations": 0}}}
pd = s.pedestrians(s.Runs(ped_runs), A6, ["n06"], ["x55"])
check("pedestrians by arm: person delay mean and the pedestrian check summed (CallBook or Supervisor record)",
      pd["P1|none"]["x55"] == {"arm": "P1|none", "runs": 2, "person_delay": 13.0, "calls": 12, "served": 11, "violations": 1, "runs_without_check": 0}
      and pd["tod_coord"]["x55"]["calls"] == 9, pd)
check("read: a pilot row (seconds only) is refused as analysis input", refused_pilot(), "ValueError")
A9 = dict(A6, policies=dict(A6["policies"], P1=dict(A6["policies"]["P1"], oracle="P1|no_runs")))
A10 = dict(A5, policies=dict(A5["policies"], P0=dict(A5["policies"]["P0"], oracle="P0|no_runs")))
check("Stage 2 refuses a primary arm without runs (H2's oracle; the reversed H3's P0 oracle) instead of dropping the hypothesis; power too",
      raises(lambda: s.stage2(None, A9, None, nboot=200, runs=s.Runs(runs2))) and raises(lambda: s.stage2(None, A10, None, nboot=200, runs=s.Runs(runs2)))
      and raises(lambda: s.power(None, A10, None, runs=s.Runs(runs2))), "ValueError x3")
A11 = dict(A6, signals={**{n: 4 for n in NETS}, "n05": 8, "n12": 6, **{i: 1 for i in A6["kinds"]["N-i"]}})
runs11, _ = F.make_runs(A11, range(301, 304))
tb = s.table(s.Runs(runs11), A11, ["P1"], ["none"], NETS, ["x40"])["x40"]["P1|none"]["cycle"]
ti = s.table(s.Runs(runs11), dict(A11, policies={"N-i": {"none": "P1|none"}}), ["N-i"], ["none"], A11["kinds"]["N-i"], ["x40"])["x40"]["N-i|none"]["cycle"]
check("table: the cycle uses the layout's signal count per network (8, 6, 4 and 1 signals; true cycle 52 s at 40%)", near(tb, 52.0, 0.5) and near(ti, 52.0, 0.5),
      (round(tb, 2), round(ti, 2)))

# ======================================================================================================== Part B: Monte Carlo
print(f"\nPart B: Monte Carlo ({'quick' if QUICK else 'full'})")
TR = 300 if QUICK else 1000
NB = 1000
out = {}


def cellmap(true_cells, seed_sd, k, rng, noise="normal"):
    m = {}
    for c, mu in true_cells.items():
        if noise == "normal":
            e = rng.normal(0, seed_sd, k)
        else:   # skewed: centred lognormal scaled to the same SD
            z = np.exp(rng.normal(0, 0.8, k)); e = (z - math.exp(0.32)) / math.sqrt((math.exp(0.64) - 1) * math.exp(0.64)) * seed_sd
        m[c] = np.column_stack([mu + e, np.full(k, np.nan)])
    return m


def mc_coverage(label, cells, k, theta, het, seed_sd, noise="normal", calibrate=True, trials=TR):
    rng = np.random.default_rng(zlib.crc32(label.encode()))
    c90 = c95 = rej = 0
    for _ in range(trials):
        mu = rng.normal(0, het, cells); mu = mu - mu.mean() + theta      # the estimand is the mean of the true cell means
        cm = cellmap({(f"n{j % 7}", j): mu[j] for j in range(cells)}, seed_sd, k, rng, noise)
        q = s.summary(cm, rng, NB, calibrate)
        c90 += q["sec_ci90"][0] < theta < q["sec_ci90"][1]; c95 += q["sec_ci95"][0] < theta < q["sec_ci95"][1]; rej += q["p"] < 0.05
    res = {"coverage90": 100 * c90 / trials, "coverage95": 100 * c95 / trials, "p<0.05": 100 * rej / trials, "trials": trials}
    out[label] = res
    print(f"  {label}: 90% interval holds the true value in {res['coverage90']:.1f}%, 95% in {res['coverage95']:.1f}%" + (f"; p < 0.05 in {res['p<0.05']:.1f}% (no effect)" if theta == 0 else ""))
    return res


mcse = lambda p: 100 * math.sqrt(p * (1 - p) / TR)
r_ = mc_coverage("35 cells x 10 seeds, no effect, cell effects SD 0.5 s, normal noise SD 0.5 s", 35, 10, 0.0, 0.5, 0.5)
assert abs(r_["coverage95"] - 95) < 4 * mcse(0.05) and abs(r_["p<0.05"] - 5) < 4 * mcse(0.05)
r_ = mc_coverage("35 cells x 10 seeds, effect -0.4 s, skewed noise SD 0.5 s", 35, 10, -0.4, 0.5, 0.5, noise="skew")
assert abs(r_["coverage95"] - 95) < 4 * mcse(0.05)
r_ = mc_coverage("36 cells x 20 seeds (Stage-2 H1 design), no effect", 36, 20, 0.0, 0.3, 0.5)
assert abs(r_["coverage95"] - 95) < 4 * mcse(0.05) and abs(r_["p<0.05"] - 5) < 4 * mcse(0.05)
r1 = mc_coverage("1 cell x 10 seeds, no effect, with the t calibration", 1, 10, 0.0, 0.0, 0.5, trials=4 * TR)
r2_ = mc_coverage("1 cell x 10 seeds, no effect, without it (stats_b rule)", 1, 10, 0.0, 0.0, 0.5, calibrate=False, trials=4 * TR)
assert r1["coverage90"] > r2_["coverage90"]


def mc_rate(label, fn, trials=TR, expect=None):
    rng = np.random.default_rng(zlib.crc32(label.encode()))
    hits = sum(bool(fn(rng)) for _ in range(trials))
    out[label] = 100 * hits / trials
    print(f"  {label}: {out[label]:.1f}% of {trials} trials" + (f" (should be at most about {expect}%)" if expect else ""))
    return out[label]


def h1_design(rng, theta, net_sd, seed_sd=0.5, networks=12, levels=3, k=20):
    u = rng.normal(0, net_sd, networks)
    return {(f"n{n}", l): np.column_stack([theta + u[n] + rng.normal(0, seed_sd, k), np.full(k, np.nan)]) for n in range(networks) for l in range(levels)}


x = mc_rate("equivalence (both intervals), true difference = margin 0.25 s, networks alike: falsely equivalent", lambda g: s.equivalence(s.summary(h1_design(g, 0.25, 0.0), g, NB), 0.25)["equivalent"], expect=5)
assert x < 5 + 4 * mcse(0.05)
x = mc_rate("equivalence, true difference = margin, network SD 0.15 s: falsely equivalent", lambda g: s.equivalence(s.summary(h1_design(g, 0.25, 0.15), g, NB), 0.25)["equivalent"], expect=5)
assert x < 5 + 4 * mcse(0.05)
x = mc_rate("equivalence, seed bootstrap alone, true = margin, network SD 0.15 s: falsely equivalent", lambda g: s.equivalence(s.summary(h1_design(g, 0.25, 0.15), g, NB), 0.25, t_coprimary=False)["equivalent"])
mc_rate("equivalence, true difference 0, network SD 0.15 s: equivalent (power)", lambda g: s.equivalence(s.summary(h1_design(g, 0.0, 0.15), g, NB), 0.25)["equivalent"])
mc_rate("equivalence, true difference 0.1 s, network SD 0.15 s: equivalent (power)", lambda g: s.equivalence(s.summary(h1_design(g, 0.1, 0.15), g, NB), 0.25)["equivalent"])
x = mc_rate("non-inferiority (H2), true = -B = -0.5 s: falsely holds", lambda g: s.at_least(s.summary(h1_design(g, -0.5, 0.0), g, NB), -0.5)["holds"], expect=5)
assert x < 5 + 4 * mcse(0.05)
x = mc_rate("superiority (H3), true 0, 28 cells x 20 seeds, SD 2 s: falsely holds", lambda g: s.below(s.summary(h1_design(g, 0.0, 0.0, 2.0, 14, 2), g, NB))["holds"], expect=5)
assert x < 5 + 4 * mcse(0.05)


def net_cover(g, which):
    theta = 0.0; m = h1_design(g, theta, 0.15)
    q = s.summary(m, g, NB)
    ci = q["sec_ci95"] if which == "boot" else q["networks"]["ci95"]
    return ci[0] < theta < ci[1]


x = mc_rate("t interval over 12 networks (network SD 0.15 s) holds the mean over networks (95%)", lambda g: net_cover(g, "t"))
assert abs(x - 95) < 4 * mcse(0.05)
mc_rate("seed bootstrap (conditional on the networks) holds the mean over networks (95%)", lambda g: net_cover(g, "boot"))


def three_nulls(g):
    p = [s.summary(cellmap({(f"n{j}", j): 0.0 for j in range(10)}, 0.5, 10, g), g, NB)["p"] for _ in range(3)]
    return min(s.holm(p)) < 0.05


x = mc_rate("Holm over three true null hypotheses: any rejected", three_nulls, expect=5)
assert x < 5 + 4 * mcse(0.05)


def dom_cell(g, d_arms, sd=0.3, k=10):
    """one street, one level; runs of the oracle and the forecast arms with given true (oracle - F) differences"""
    R = {}
    common = g.normal(0, 2, k)
    o = 20 + common + g.normal(0, sd, k)
    lay = {"policies": {"P": {"oracle": "o"}}, "reference": None}
    for j, dd in enumerate(d_arms):
        fa = 20 - dd + common + g.normal(0, sd, k)
        lay["policies"]["P"][f"f{j}"] = f"f{j}"
        for i in range(k):
            R[(f"f{j}", "c", "x40", i)] = {"after": {"all": {"delay": fa[i]}}}
    for i in range(k):
        R[("o", "c", "x40", i)] = {"after": {"all": {"delay": o[i]}}}
    res = s.dominance(s.Runs(R), lay, "P", [f"f{j}" for j in range(len(d_arms))], ["c"], ["x40"], rng=g, nboot=NB)
    return res["cells"]["c|x40"]["status"]


x = mc_rate("dominance, one cell of 10 seeds: oracle worse than one arm by exactly DELTA (0.25 s), run SD 0.3 s: falsely 'ceiling'", lambda g: dom_cell(g, [0.25, -1.0, -1.0]) == "ceiling", expect=5)
assert x < 5 + 4 * mcse(0.05)
x = mc_rate("dominance: oracle equal to three arms: falsely 'beaten'", lambda g: dom_cell(g, [0.0, 0.0, 0.0]) == "beaten", expect=5)
assert x < 5 + 4 * mcse(0.05)
mc_rate("dominance: oracle 0.1 s better than every arm, run SD 0.3 s: 'ceiling' (power)", lambda g: dom_cell(g, [-0.1, -0.1, -0.1]) == "ceiling")
mc_rate("dominance: oracle 0.1 s better than every arm, run SD 0.5 s: 'ceiling' (power)", lambda g: dom_cell(g, [-0.1, -0.1, -0.1], 0.5) == "ceiling")


def share_cover(g):
    R = {}
    for j in range(21):
        c, l = f"c{j % 7}", f"x{j}"
        for i in range(10):
            common = g.normal(0, 2)
            R[("none", c, l, i)] = {"after": {"all": {"delay": 20 + common + g.normal(0, 0.4)}}}
            R[("f", c, l, i)] = {"after": {"all": {"delay": 20 - 0.6 + common + g.normal(0, 0.4)}}}
            R[("o", c, l, i)] = {"after": {"all": {"delay": 20 - 1.0 + common + g.normal(0, 0.4)}}}
    levels = sorted({k[2] for k in R}); streets = sorted({k[1] for k in R})
    q = s.share_of_gap(s.Runs(R), "f", "none", "o", streets, levels, g, NB)
    return q["share_ci95"] and q["share_ci95"][0] < 0.6 < q["share_ci95"][1]


x = mc_rate("share of the gap (true 0.6; gap 1.0 s; 21 cells x 10 seeds): 95% interval holds it", share_cover)
assert abs(x - 95) < 4 * mcse(0.05)

print("\nH1 power and expected share of networks outside the margin in the Stage-2 design (12 networks x 3 levels x 20 seeds),")
print("with variance parts close to campaign B's transformer minus shared plans at 40-70% (see power_note in the notes):")
for net_sd in (0.10, 0.15, 0.20):
    p = s.simulate_h1(0.45, net_sd, 0.10, trials=100 if QUICK else 300, nboot=1000)
    out[f"h1 power network_sd {net_sd}"] = p
    print(f"  seed SD 0.45, network SD {net_sd:.2f}, cell SD 0.10 s, true 0: H1 passes in {100 * p['power']:.0f}%, networks outside the margin {100 * p['networks_outside_margin']:.0f}%")

json.dump(out, open(os.path.join(tempfile.gettempdir(), "test_stats_c_mc.json"), "w"), indent=1)

# ======================================================================================================== Part C: jobs_stage1.py
print("\nPart C: jobs_stage1.py (job lists, the tuning rule, the layout for stats_c.py), stats_c.read and relabel")
import re
import jobs_stage1 as J
try:
    CC = J._code([])          # campaign_c.py of cloud_integration: every arm is checked by its grammar (campaign_c.check_jobs)
except SystemExit:
    CC = None
    print("  (cloud_integration/campaign_c.py not found: arm names checked by the local rules only)")


def valid_jobs(jobs, seeds, streets):
    for a, c, l, k in jobs:
        assert not a.startswith(("TODO:", "TUNE:", "oracle")), a
        assert c in streets and re.fullmatch(r"x\d+e", l) and k in seeds, (a, c, l, k)
        g = [q for q in a.split("/") if q[0] == "g" and q[1:].isdigit()]
        assert not g or g == [f"g{J.P1_GREEN}"], a
    if CC is not None:
        CC.check_jobs(jobs, 1)
    return True


def fake_tuning(jobs, good, shift=None):
    shift = shift or {}
    rows = []
    for a, c, l, k in jobs:
        x = F.run(a, c, l[:-1], k, shift.get(a, -0.4 if a in good else 0.0), noise={q: 0.05 for q in s.LEVELS})
        rows.append(dict(x, scenario=l))
    return rows


with tempfile.TemporaryDirectory() as tmp:
    jobs, arms, pending = J.tune_jobs({})
    check("tuning round 1: valid names (campaign_c), x<p>e scenarios, seeds 101-103, 60 runs per arm; 1 + 45 + 33 + 33 arms",
          valid_jobs(jobs, J.TUNE_SEEDS, J.TUNE_STREETS) and len(jobs) == 60 * len(arms) and len(arms) == 112, (len(arms), len(jobs)))
    check("round 1: the oracle is tuned under the name rollout (3 candidates), nolink on model 0 (9), P2 waits for round 2 (68 settings)",
          sum(a.startswith("rollout/") for a in arms) == 3 and sum(a.startswith("nolink_s0/") for a in arms) == 9
          and sum(p["settings"] for p in pending) == 68 and not any(a.startswith("oracle") for a in arms), [a for a in arms if a.startswith("rollout")])
    best = {"P1|none": "none/h40/w1/aydt3/g70", "P1|shared": "shared/h40/w0.7/aydt3/g70", "P1|compact": "compact/h60/w1/aydt4/g70",
            "P1|projection1s": "projection1s/h25/w0.5/aydt2/g70", "P1|truth": "truth/h60/w1/aydt4/g70", "P1|nolink": "nolink_s0/h40/w0.7/aydt3/g70",
            "P1|oracle": "rollout/h60/w1/aydt4/g70", "P4|none": "none/h25/w1/aydQ/g70", "P4|shared": "shared/h60/w0.5/aydQ/g70",
            "P4|compact": "compact/h40/w1/aydQ/g70", "P4|projection1s": "projection1s/h40/w0.5/aydQ/g70", "P4|truth": "truth/h40/w1/aydQ/g70",
            "P3|none": "none/h60/w1/aydX90/g70", "P3|shared": "shared/h60/w0.7/aydX120/g70", "P3|projection1s": "projection1s/h60/w0.5/aydX60/g70",
            "P3|compact": "compact/h60/w1/aydX90/g70", "P3|truth": "truth/h60/w1/aydX60/g70"}
    assert all(v in arms for v in best.values()), [v for v in best.values() if v not in arms]
    r1 = fake_tuning(jobs, set(best.values()))
    open(os.path.join(tmp, "tune1.jsonl"), "w").write("\n".join(json.dumps(x) for x in r1))
    J.pick([os.path.join(tmp, "tune1.jsonl")], os.path.join(tmp, "settings.json"))
    st = json.load(open(os.path.join(tmp, "settings.json")))
    check("tuning rule picks the setting built to be best in every group (runs on x<p>e count as their level)", all(st[k]["arm"] == v for k, v in best.items()),
          {k: st[k]["arm"] for k in best if st.get(k, {}).get("arm") != best[k]})
    j2, a2, _ = J.tune_jobs(st)
    by = {i: [a for a in a2 if a.split("/")[0] == i] for i in J.P2_ARMS}
    check("tuning round 2 (P2): each arm's P1 setting plus the terms; 11 + 23 + 11 + 23 new settings; B only for shared and truth",
          valid_jobs(j2, J.TUNE_SEEDS, J.TUNE_STREETS) and [len(by[i]) for i in J.P2_ARMS] == [11, 23, 11, 23]
          and not any("B" in a for i in ("none", "compact") for a in by[i]) and "shared/h40/w0.7/aydt3K0.5E20B/g70" in by["shared"]
          and all(a.startswith(st[f"P1|{a.split('/')[0]}"]["arm"].rsplit("/", 1)[0]) for a in a2), [len(v) for v in by.values()])
    best2 = {"P2|none": "none/h40/w1/aydt3K1E60/g70", "P2|compact": "compact/h60/w1/aydt4E20/g70"}
    shift = {a: -2.5 for a in best2.values()}     # well beyond the tie band against the P1 arm (-0.4 in round 1)
    shift.update({"truth/h60/w1/aydt4L3/g70": -2.50, "truth/h60/w1/aydt4L3E20B/g70": -2.51})   # tied within 1 point: fewer terms wins
    r2 = fake_tuning(j2, set(), shift)
    open(os.path.join(tmp, "tune2.jsonl"), "w").write("\n".join(json.dumps(x) for x in r2))
    J.pick([os.path.join(tmp, "tune1.jsonl"), os.path.join(tmp, "tune2.jsonl")], os.path.join(tmp, "settings.json"))
    st2 = json.load(open(os.path.join(tmp, "settings.json")))
    check("P2 pick: built best settings; all-off (the P1 arm) kept when nothing helps; a tie within 1 point goes to fewer terms",
          st2["P2|none"]["arm"] == best2["P2|none"] and st2["P2|compact"]["arm"] == best2["P2|compact"] and st2["P2|shared"]["arm"] == best["P1|shared"]
          and st2["P2|truth"]["arm"] == "truth/h60/w1/aydt4L3/g70", {k: st2[k]["arm"] for k in ("P2|none", "P2|shared", "P2|compact", "P2|truth")})
    parts, pend = J.test_jobs(st2)
    look = [j for v in parts.values() for j in v]
    n = {k: len(v) for k, v in parts.items()}
    check("test jobs: valid names, seeds 401-410, 350 runs per arm; oracle parts apart; P2 shared (= P1 shared) not run twice",
          valid_jobs(look, J.TEST_SEEDS, J.STREETS) and not pend and n["p0"] == 10 * 350 and n["p0_oracle"] == 350 and n["p1"] == 7 * 350
          and n["p1_oracle"] == 350 and n["p2"] == 3 * 350 and n["p2_oracle"] == 350 and n["p3"] == n["p4"] == 5 * 350 and n["p0_common_setting"] == 1050
          and len({tuple(j) for j in look}) == len(look) and all(j[0].startswith("rollout") for k, v in parts.items() if "oracle" in k for j in v), n)
    rot = {(j[3], j[0].split("/")[0]) for j in parts["p0"] if j[0].startswith(("nolink", "general"))}
    check("no-link and with-link models rotated over the seeds: k = (seed - 401) mod 5, the same k for both",
          rot == {(sd, f"{m}_s{(sd - 401) % 5}") for sd in J.TEST_SEEDS for m in ("nolink", "general")}, sorted(rot)[:4])
    L1 = J.layout(st2)
    check("layout: labels without the model seed; oracle as rollout (P0 without /g70; P2 with truth's terms, B dropped); scenario suffix",
          L1["policies"]["P1"]["nolink"] == "nolink/h40/w0.7/aydt3/g70" and L1["policies"]["P0"]["oracle"] == "rollout/h60/w1/aydt4"
          and L1["policies"]["P2"]["oracle"] == "rollout/h60/w1/aydt4L3/g70" and L1["policies"]["P0"]["general"] == "general/h40/w1/aydt3"
          and L1["scenario_suffix"] == "e" and L1["levels"] == s.LEVELS,
          {k: L1["policies"][p][k] for p, k in (("P1", "nolink"), ("P0", "oracle"), ("P2", "oracle"))})
    c = J.count({})
    check("run counts: test 37 arms x 350 = 12,950 (oracle 1,050); tuning 10,800 (oracle 180); hours from the measured speeds",
          c["test_runs"] == 12950 and c["oracle_test"] == 1050 and c["tuning_runs"] == 10800 and c["oracle_tuning"] == 180,
          (c["test_runs"], c["tuning_runs"], round(c["estimate"]["low"]["usd"], 2), round(c["estimate"]["high"]["usd"], 2)))
    sm, so = J.smoke_jobs(st2)
    check("smoke: every distinct ready arm once on base x100e 104 (all five models of the rotated arms), oracle apart",
          valid_jobs(sm + so, [J.SMOKE_SEED], ["base"]) and {f"nolink_s{k}" for k in range(5)} <= {j[0].split("/")[0] for j in sm}
          and all(j[0].startswith("rollout") for j in so) and len(so) >= 3, (len(sm), len(so)))
    # the layout written for stats_c.py works with invented runs
    runs_l, B_l = F.make_runs(L1, range(401, 404), streets=["base", "six"], levels=["x55", "x100"])
    r_l = s.stage1(None, B_l, None, nboot=300, runs=s.Runs(runs_l))
    check("stats_c.stage1 runs on the real layout", "decomposition" in r_l and r_l["dominance"]["P1"] is not None
          and any("general minus nolink" in q["name"] for q in r_l["equal_information"]["P0"]), len(runs_l))
    # stats_c.read: scenario names normalised to levels (review finding 1); flows and explicit vehicles never pooled
    one = F.run("P1|none", "base", "x55", 401, 0.0)
    open(os.path.join(tmp, "e.jsonl"), "w").write(json.dumps(dict(one, scenario="x55e")) + "\n" + json.dumps(dict(one, scenario="x85ed", seed=402)))
    got = s.read(os.path.join(tmp, "e.jsonl"))
    ok_norm = set(got) == {("P1|none", "base", "x55", 401), ("P1|none", "base", "x85", 402)} and got[("P1|none", "base", "x55", 401)]["scenario_name"] == "x55e"
    folder = os.path.join(tmp, "mixed"); os.makedirs(folder)
    open(os.path.join(folder, "a.jsonl"), "w").write(json.dumps(dict(one, scenario="x55e")))
    open(os.path.join(folder, "b.jsonl"), "w").write(json.dumps(dict(one, scenario="x55")))
    try:
        s.read_folder(folder); refused = False
    except ValueError:
        refused = True
    check("stats_c.read: x55e and x85ed become levels x55 and x85; the same run on flows and on explicit vehicles is refused", ok_norm and refused,
          sorted(got))
    if CC is not None:      # stats_c keeps a copy of c_routes.parse_scenario's pattern: both must agree
        import c_routes
        names = ["x55", "w55", "x55e", "w55e", "x55ed", "w100ed", "x55d", "c55", "heavy", "x5e5", "xe", "x100e", "x40ed"]
        agree = all((s.parse_scenario(x) is None) == (c_routes.parse_scenario(x) is None)
                    and (s.parse_scenario(x) is None or (s.parse_scenario(x)["level"] == c_routes.parse_scenario(x)["base"]
                                                         and s.parse_scenario(x)["explicit"] == c_routes.parse_scenario(x)["explicit"]))
                    for x in names)
        check("stats_c.parse_scenario agrees with c_routes.parse_scenario", agree, names)
    rr = {("nolink_s1/h40/w1/aydt3", "base", "x55", 402): one, ("general_s1/h40/w1/aydt3", "base", "x55", 402): one}
    rl_ = s.relabel(rr)
    try:
        s.relabel({("nolink_s1/h40/w1/aydt3", "base", "x55", 402): one, ("nolink_s2/h40/w1/aydt3", "base", "x55", 402): one}); two = False
    except ValueError:
        two = True
    check("relabel: rotated models under one label; two models on one run refused",
          ("nolink/h40/w1/aydt3", "base", "x55", 402) in rl_ and ("general/h40/w1/aydt3", "base", "x55", 402) in rl_ and two, len(rl_))

    # checker 24, finding 0: a (street, level, seed) cell whose runs differ in route kind or route file is refused (arms paired on one set of vehicles)
    def refused_read(rows, one_file=False):
        f = tempfile.mkdtemp(dir=tmp)
        if one_file:
            open(os.path.join(f, "all.jsonl"), "w").write("\n".join(json.dumps(x) for x in rows) + "\n")
        for k, x in enumerate([] if one_file else rows):
            open(os.path.join(f, f"{k}.jsonl"), "w").write(json.dumps(x) + "\n")
        try:
            s.read_folder(f)
        except ValueError:
            return True
        return False
    other = F.run("P1|shared", "base", "x55", 401, -1.0)
    sha1, sha2 = "1" * 64, "2" * 64
    same = [dict(one, scenario="x55e", routes=sha1), dict(other, scenario="x55e", routes=sha1), dict(other, scenario="x55e", seed=402, routes=sha2)]
    check("stats_c.check_cells: arms of one cell on the same route file pass; flows beside explicit vehicles, two route files, or x55e beside "
          "x55ed in one cell are refused (also within one file)",
          refused_read(same) is False and refused_read([dict(one, scenario="x55e", routes=sha1), dict(other, scenario="x55", routes=None)])
          and refused_read([dict(one, scenario="x55e", routes=sha1), dict(other, scenario="x55e", routes=sha2)])
          and refused_read([dict(one, scenario="x55e", routes=sha1), dict(other, scenario="x55e", routes=sha2)], one_file=True)
          and refused_read([dict(one, scenario="x55e", routes=sha1), dict(other, scenario="x55ed", routes=sha2)])
          and refused_read([dict(one, scenario="x55e", routes=sha1), dict(other, scenario="x55e")]), "5 cases")
    if CC is not None:      # checker 24, finding 5: jobs_stage2 confirm refuses a values block that disagrees with the code's constants
        import c_networks as cn
        import c_routes
        import jobs_stage2 as J2
        values = {"levels": ["x55ed"], "primary_seeds": [301, 320], "secondary_seeds": [301, 310], "pilot_seeds": [101, 102], "pilot_levels": ["x55ed"],
                  "settings_sha256": "0" * 64, "B": 0.5, "h3": {"x": ["P2", "none"], "y": ["P1", "oracle"]}, "delta": 0.25,
                  "standard": {"act": "act:50-1.5", "mp": "dropped"}, "day_factor_scope": c_routes.DAY_FACTOR_SCOPE,
                  "pedestrian_capacity": CC.PEDESTRIAN_CAPACITY, "clair_arm": "clair/h120/w1/aydt6/g70", "np_subset": list(cn.N_P)}
        settings_file, outcome = os.path.join(tmp, "settings_s2.json"), {}
        json.dump({}, open(settings_file, "w"))
        real_cf, cn.check_frozen = cn.check_frozen, lambda path=None: None     # as if frozen: only the values are under test
        try:
            for label, v in (("agree", values), ("scope", dict(values, day_factor_scope="seed")),
                             ("capacity", dict(values, pedestrian_capacity=not CC.PEDESTRIAN_CAPACITY))):
                proto = os.path.join(tmp, f"CAMPAIGN_C_{label}.md")
                open(proto, "w", encoding="utf-8").write("# test protocol\n\n```json campaign_c_values\n" + json.dumps(v, indent=1) + "\n```\n")
                try:
                    J2.main(["confirm", os.path.join(tmp, f"s2_{label}"), "--settings", settings_file, "--campaign-c", proto]); outcome[label] = "ran"
                except PermissionError:
                    outcome[label] = "refused (values)"
                except SystemExit as e:
                    outcome[label] = "settings" if "settings.json" in str(e) else str(e)[:80]
        finally:
            cn.check_frozen = real_cf
        check("jobs_stage2 confirm: day_factor_scope and pedestrian_capacity must equal the code's constants (agreeing values reach the next "
              "check, the settings SHA-256)", outcome == {"agree": "settings", "scope": "refused (values)", "capacity": "refused (values)"}, outcome)
        # review wf_93c91f3e-7f8: the job builder's changes before the freeze, with Stage 1's settings (arms only, settings.json SHA-256 cb416ad2...)
        S1 = {"P1|none": "none/h60/w1/aydt4/g70", "P1|projection1s": "projection1s/h40/w0.5/aydt3/g70", "P1|shared": "shared/h40/w0.5/aydt3/g70",
              "P1|compact": "compact/h40/w1/aydt3/g70", "P1|nolink": "nolink_s0/h60/w1/aydt4/g70", "P1|truth": "truth/h40/w1/aydt3/g70",
              "P1|oracle": "rollout/h60/w1/aydt4/g70", "P2|none": "none/h60/w1/aydt4/g70", "P2|shared": "shared/h40/w0.5/aydt3/g70",
              "P2|compact": "compact/h40/w1/aydt3/g70", "P2|truth": "truth/h40/w1/aydt3/g70", "P3|none": "none/h60/w1/aydX90/g70",
              "P3|projection1s": "projection1s/h60/w0.7/aydX90/g70", "P3|shared": "shared/h60/w0.7/aydX90/g70", "P3|compact": "compact/h60/w0.7/aydX90/g70",
              "P3|truth": "truth/h60/w1/aydX90/g70", "P4|none": "none/h25/w1/aydQ/g70", "P4|projection1s": "projection1s/h25/w0.5/aydQ/g70",
              "P4|shared": "shared/h60/w0.5/aydQ/g70", "P4|compact": "compact/h40/w0.7/aydQ/g70", "P4|truth": "truth/h25/w1/aydQ/g70"}
        S1 = {k: {"arm": a} for k, a in S1.items()}
        v_rev = dict(values, levels=["x40ed", "x55ed", "x70ed", "x85ed", "x100ed"], pilot_levels=["x55ed", "x100ed"], h3={"x": ["P0", "oracle"], "y": ["P1", "none"]})
        parts, lay = J2.build(S1, v_rev)
        jobs = [tuple(j) for v in parts.values() for j in v]
        n_or = sum(len(v) for k, v in parts.items() if k.endswith("_oracle"))
        check("jobs_stage2.build (Stage 1's settings, H3 reversed): 21,600 runs, 3,200 oracle, none repeated; P2 an alias of P1; P0's oracle primary",
              len(jobs) == 21600 and n_or == 3200 and len(set(jobs)) == len(jobs) and lay["aliases"] == {"P2": "P1"} and "P2" not in lay["policies"]
              and any(j[0] == lay["policies"]["P0"]["oracle"] for j in parts["primary_oracle"]), (len(jobs), n_or, lay["aliases"]))
        want = {n: 8 if n == "na_eight" else 6 if n == "np_six" else 1 if n in cn.N_I else 4 for n in lay["streets"]}
        check("jobs_stage2.build: the layout's signal counts (na_eight 8, np_six 6, isolated 1, the others 4) for the cycle column",
              lay.get("signals") == want, {k: v for k, v in (lay.get("signals") or {}).items() if v != 4})
        pparts, _ = J2.build(S1, v_rev, pilot=True)
        pj = [j for v in pparts.values() for j in v]
        check("jobs_stage2.build pilot: 1,408 runs, 128 oracle, seeds 101-102 only", len(pj) == 1408 and sum(len(v) for k, v in pparts.items() if k.endswith("_oracle")) == 128
              and {j[3] for j in pj} == {101, 102}, len(pj))
        S2 = dict(S1, **{"P2|none": {"arm": "none/h40/w1/aydt3/g70"}})
        parts2, lay2 = J2.build(S2, dict(v_rev, h3={"x": ["P2", "none"], "y": ["P1", "oracle"]}))
        check("jobs_stage2.build: a P2 that differs from P1 stays (no alias) and, with H3 as planned, P2 without a forecast is primary",
              "P2" in lay2["policies"] and lay2["aliases"] == {} and any(j[0] == "none/h40/w1/aydt3/g70" for j in parts2["primary"]), lay2["aliases"])
        check("jobs_stage2.h3_restated: restated and reversed forms yes, the planned form no",
              J2.h3_restated({"h3": {"x": ["P1", "none"], "y": ["P0", "oracle"]}}) and J2.h3_restated({"h3": {"x": ["P0", "oracle"], "y": ["P1", "none"]}})
              and not J2.h3_restated({"h3": {"x": ["P2", "none"], "y": ["P1", "oracle"]}}), "3 cases")
        bad = [x for x in (["base"], [], ["np_base", "np_base"], "np_base") if not raises(lambda x=x: J2.networks(dict(values, np_subset=x)), SystemExit)]
        check("jobs_stage2.networks: np_subset with Study-1 names, empty, repeated or not a list is refused; a list keeps its N-p networks; null is open",
              not bad and J2.networks(dict(values, np_subset=["np_short", "np_base"]))["N-p"] == ["np_base", "np_short"]
              and "np_subset" in J2.open_values(dict(values, np_subset=None)) and "np_subset" not in J2.open_values(values), bad)

# relabel() and the cross-level analysis on a hand case: the plan for x40 run at x55 is 2 s worse than the plan for x55
best = {f"{c}|{l}": {"fixed": {"arm": f"fixed:{40 if l == 'x40' else 60}-0.69-0.5"}, "coord": {"arm": "coord:50-0.69-0.5-2"}} for c in ("base", "long") for l in ("x40", "x55")}
hand = {}
for c in ("base", "long"):
    for l in ("x40", "x55"):
        for k in range(8):
            g = np.random.default_rng(k)
            common = 30 + g.normal(0, 2)
            hand[("fixed:40-0.69-0.5", c, l, k)] = {"after": {"all": {"delay": common + (2.0 if l == "x55" else 0.0) + g.normal(0, 0.1)}}}
            hand[("fixed:60-0.69-0.5", c, l, k)] = {"after": {"all": {"delay": common + (1.0 if l == "x40" else 0.0) + g.normal(0, 0.1)}}}
            hand[("coord:50-0.69-0.5-2", c, l, k)] = {"after": {"all": {"delay": common}}}
            hand[("tod-fixed:40-0.69-0.5+60-0.69-0.5", c, l, k)] = {"after": {"all": {"delay": common + 0.5}}}
rl = s.relabel(hand, best)
check("relabel: known-demand plan of each cell under 'fixed', time-of-day plans under 'tod-fixed'",
      rl[("fixed", "base", "x55", 3)] is hand[("fixed:60-0.69-0.5", "base", "x55", 3)] and rl[("fixed", "base", "x40", 3)] is hand[("fixed:40-0.69-0.5", "base", "x40", 3)]
      and ("tod-fixed", "long", "x40", 0) in rl, len(rl) - len(hand))
cl = {q["name"]: q for q in s.cross_level(s.Runs(rl), best, ["base", "long"], ["x40", "x55"], nboot=500)}
check("cross-level: plan for x40 at x55 +2 s, plan for x55 at x40 +1 s, coordinated plan chosen at both levels exactly 0",
      near(cl["fixed: plan for x40 run at x55 minus plan for x55"]["sec"], 2.0, 0.1) and near(cl["fixed: plan for x55 run at x40 minus plan for x40"]["sec"], 1.0, 0.1)
      and cl["coord: plan for x40 run at x55 minus plan for x55"]["sec"] == 0.0,
      {k: round(v["sec"], 3) for k, v in cl.items()})

print(f"\nall checks passed ({len(checks)} known-answer checks), {time.time() - T0:.0f} s")

"""Checks stats.py on made-up runs whose true effects are known (no campaign result is read)."""
import json, os, sys, tempfile
import numpy as np
from scipy import stats as st
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(ROOT, "cloud_integration"), ROOT]
import stats as s
import campaign as c
rng = np.random.default_rng(5)
effect = {"none/h25": -2, "compact/h25/w0.5": -12, "compact/h20/w0.5": -8, "projection/h25/w0.5": -11, "ridge/h25/w0.5": -9}
done, lines = {}, []
def add(jobs):
    for arm, cond, sc, seed in jobs:
        k = c.job_key((arm, cond, sc, seed))
        if k in done: continue
        base = {"moderate": 2.5, "heavy": 3.0, "rush": 2.8}[sc] + 0.1 * (seed % 10)
        eff = effect.get(arm, -5.0 if "/" in arm else 20.0) + (0 if arm == "none/h20" else rng.normal(0, 2.5))
        e20 = {"oracle-exact": .5, "oracle-noise20": 2.6, "compact": .9}.get(arm.split("/")[0], 1.2) + rng.normal(0, .02)
        if arm.startswith(("oracle", "replay")):
            e20 = {"exact": .5, "swap50": 2.0, "noise20": 2.6}.get(c.parse_arm(arm)["kind"].split("-")[1], 1.2) + rng.normal(0, .02) + {"moderate": 0, "heavy": .6, "rush": .3}[sc]
            eff = -14 + 4 * e20 - {"moderate": 0, "heavy": 9, "rush": 4}[sc] + rng.normal(0, 1)  # demand moves both
        done[k] = r = {"arm": arm, "condition": cond, "scenario": sc, "seed": seed, "wait": base * (1 + (0 if arm == "none/h20" else eff) / 100), "check_off": None,
                       "trips": {"all": {"stops": 1.0, "time_loss": 20.0}}, "statistics": {}, "saturation": None, "forecast_error": {"next_20s": e20, "bias_20s": 0.0}}
        lines.append(json.dumps(r))
for stage in c.STAGES: add(c.stage_jobs(stage, done))
d = tempfile.mkdtemp(); p = os.path.join(d, "runs.jsonl"); open(p, "w").write("\n".join(lines) + "\n")
s.main(p, os.path.join(d, "out.json")); r = json.load(open(os.path.join(d, "out.json")))
rows = r["families"]["primary_projection_vs_compact"]["rows"]
assert len(rows) == 9 and r["families"]["primary_projection_vs_compact"]["missing"] == 0
assert all(abs(x["d"] - 1) < 2.6 for x in rows), [x["d"] for x in rows]
assert all(x["ci95"][0] < x["d"] < x["ci95"][1] for x in rows)
h = r["families"]["horizon_none"]["rows"]; g = r["families"]["horizon_matched_compact"]["rows"]; assert len(h) == len(g) == 7 and np.mean([x["d"] for x in h]) < 0 and np.mean([x["d"] for x in g]) < -7
assert r["families"]["horizon_none"]["tests"] == 7 and len(r["families"]["positions/h25/w1 vs none/h20"]["rows"]) == 12
assert all(f.get("missing", 0) == 0 for f in r["families"].values()), {k: f["missing"] for k, f in r["families"].items() if f.get("missing")}
o = r["accuracy_against_waiting"][0]; assert o["oracle"] == "replay" and abs(o["slope_points_per_car"] - 4) < .4 and abs(o["slope_pooled"] - 4) > 1, (o["slope_points_per_car"], o["slope_pooled"])
assert np.allclose(s.holm([0.01, 0.04, 0.03, None]), [0.03, 0.06, 0.06, np.nan], equal_nan=True) if False else s.holm([0.01, 0.04, 0.03, None]) == [0.03, 0.06, 0.06, None]
x = np.array([1., -2, 3, 4, 5, -6, 7, 8, 9, 10, 11, 12, 13, 14, 15]); assert abs(s.wilcoxon(x) - st.wilcoxon(x, method="exact").pvalue) < 1e-12
from itertools import product
y = np.array([1., 1, -2, 3, 4, 4, -5, 6]); rk = st.rankdata(abs(y)); w = rk[y > 0].sum(); every = np.array([sum(a for a, b in zip(rk, z) if b) for z in product((0, 1), repeat=8)])
assert abs(s.wilcoxon(y) - min(1, 2 * min((every <= w + 1e-9).mean(), (every >= w - 1e-9).mean()))) < 1e-12
cover = np.mean([(lambda v: (lambda q: q[0] <= 0 <= q[1])(np.percentile(s.boot(v), [2.5, 97.5])))(rng.normal(0, 1, (3, 5))) for _ in range(400)]); assert .90 < cover < .97, cover
z = np.full((3, 5), -.5) + rng.normal(0, .05, (3, 5)); z[0, 0] = 40; assert s.signed_ranks(z.ravel()) < 0 < z.mean()  # one outlier: the rank test decides the direction
print("coverage of the 95 per cent interval with 15 pairs:", round(float(cover), 3)); print("primary:", r["primary_counts"], "|", r["primary_rule"], "| families", {k: f["tests"] for k, f in r["families"].items()}); print("ALL CHECKS PASSED")

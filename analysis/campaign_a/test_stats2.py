"""Checks of stats_seeds.py, stats_fm.py and stats_heldout.py on made-up data with known effects"""
import json, os, sys, tempfile
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(ROOT, "cloud_integration"), ROOT]
import campaign as c, stats_seeds, stats_fm, stats_heldout
from stats import ALL
rng = np.random.default_rng(3); d = tempfile.mkdtemp(); lines, seen = [], set()
shift = {f"{k}_s{s}": m + rng.normal(0, .5) for k, m in (("general", -12), ("single", -6), ("notime", -12), ("turns", -10), ("turnsnoside", -10)) for s in range(5)}
fm = {"timestral-123M": -10.5, "timestral-28M": -9.5, "timestral-5M": -7, "timestral-123M-median": -5, "compact": -12, "cityft": -12, "cityscratch": -12}
for job in c.stage_jobs("core", {}) + [j for s in c.SEED_STAGES + c.FM_STAGES for j in c.stage_jobs(s, {})]:
    if job in seen: continue
    seen.add(job); arm, cond, sc, seed = job; kind = c.parse_arm(arm)["kind"]
    base = {"moderate": 2.5, "heavy": 3.0, "rush": 2.8}[sc] + .02 * seed
    e = 0 if arm == "none/h20" else shift.get(kind, fm.get(kind, -5)) + rng.normal(0, 2)
    lines.append(json.dumps({"arm": arm, "condition": cond, "scenario": sc, "seed": seed, "wait": base * (1 + e / 100), "check_off": 0.0, "forecast_error": {"next_20s": 1.0}, "trips": {}, "statistics": {}, "saturation": None}))
p = os.path.join(d, "runs.jsonl"); open(p, "w").write("\n".join(lines) + "\n")
stats_seeds.main(p, d + "/s.json"); r = json.load(open(d + "/s.json"))
x = r["between"]["many_layouts_minus_one_street"]; assert len(x) == 9 and all(v["holm"] < .05 and abs(v["difference"] + 6) < 2 for v in x), x[0]
assert all(v["holm"] > .05 for v in r["between"]["with_minus_without_travel_time"]); assert [len(v) for v in r["levels"].values()] == [9, 14, 9, 9, 7, 14, 4]
stats_fm.main(p, d + "/f.json"); f = json.load(open(d + "/f.json"))
assert len(f["primary"]) == 4 and [v["n"] for v in f["primary"]] == [60, 60, 30, 30] and all(abs(v["d"] - 1.5) < 1.2 for v in f["primary"]); assert len(f["secondary"]) == 21, len(f["secondary"])
assert not any(f["missing_comparisons"].values()) and len(f["city_adapted_vs_compact"]) == 2 and len(f["check_on_compact"]) == 4
for name in ["general"] + ALL:
    H = 36 if name == "general" else 15; W = H * 16 * 58; truth = rng.poisson(.5, (W, 12)).astype(np.float16); hour = np.repeat(np.arange(H), 16 * 58); s = {}
    for key, sd in (("compact", .8), ("timestral-123M-far-mean", 1.0)):
        t20 = truth[:, :4].astype(float).sum(1); s[key] = np.stack([truth[:, :2].astype(float).sum(1), t20 + rng.normal(0, sd, W), truth[:, :6].astype(float).sum(1), np.full(W, .5)], 1).astype(np.float32)
    np.savez(os.path.join(d, name + ".npz"), truth=truth, hour=hour, pooled_lag=3, ends=np.stack([np.zeros(W, int), np.tile(24 + 12 * np.arange(58), H * 16)], 1), **s)
stats_heldout.main(d, d + "/h.json"); h = json.load(open(d + "/h.json"))
expect = (.8 - 1.0) * np.sqrt(2 / np.pi); assert abs(h["primary"]["difference"] - expect) < .02 and h["primary"]["ci95"][1] < 0; assert abs(h["primary"]["warm"]["difference"] - expect) < .03; assert len(h["secondary"]) == 14 and all(v["holm"] < .05 for v in h["secondary"])
print("ALL CHECKS PASSED")

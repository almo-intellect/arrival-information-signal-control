"""
Local data budget (RQ3): the stored runs of the site models, with the statistics of campaign A, so that the paper uses one
definition of a difference throughout. Stored runs are compared with stored runs only. The reference arms (no forecast,
multi-layout model) of these three streets were repeated in campaign A and gave identical waits (stored_vs_new.py).

    python rq3_stats.py   ->  results/rq3.json
"""
import json
import os

import numpy as np

import stats as s

HERE = os.path.dirname(os.path.abspath(__file__))
STORED = os.environ.get("STORED_RUNS", "generalization_runs.json")  # runs stored by the earlier version of the code
MODELS = {"compact": "visu_arterial_general.pth", "single": "visu_arterial.pth", "ft6": "visu_arterial_long_ft6.pth", "ft24": "visu_arterial_long_ft24.pth",
          "scratch6": "visu_arterial_long_scratch6.pth", "scratch24": "visu_arterial_long_scratch24.pth", "slow_ft6": "visu_arterial_slow_ft6.pth"}


class Stored(s.Runs):
    def __init__(self):
        self.by = {}
        for k, v in json.load(open(STORED, encoding="utf-8")).items():
            kind, name, controller, sc, seed, *tag = k.split("|")
            if kind == "network" and controller == "optimizer":
                arm = s.REF
            elif kind == "condition" and controller == "visu" and "+check" not in tag[0]:
                arm = next((m for m, f in MODELS.items() if tag[0].split("@")[0] == f), None)
            else:
                continue
            if arm:
                self.by[(arm, name, sc, int(seed))] = {"wait": v["wait"]}


runs = Stored()
FT, SC = ["ft6", "ft24"], ["scratch6", "scratch24"]
out = {
    "against_none_target": s.family(runs, [(m, s.REF) for m in FT + SC + ["single", "compact"]], ["long"]),
    "against_none_slow": s.family(runs, [(m, s.REF) for m in ("slow_ft6", "single", "compact")], ["slow"]),
    "against_none_reference": s.family(runs, [(m, s.REF) for m in FT + SC + ["single", "compact"]], ["base"]),
    # one Holm family: the five site models against the multi-layout model on their own street
    "site_minus_multilayout_target": None,
    "site_minus_multilayout_reference": s.family(runs, [(m, "compact") for m in FT + SC], ["base"]),
    "site_minus_single_reference": s.family(runs, [(m, "single") for m in FT + SC], ["base"]),
    "finetuned_minus_scratch": None, "budget_24_minus_6": s.family(runs, [("ft24", "ft6"), ("scratch24", "scratch6")], ["long"]),
}


def mixed(pairs):
    rows = [s.compare(runs, x, y, c) for x, y, c in pairs]
    for r, p, e in zip(rows, s.holm([r["p"] for r in rows]), s.holm([r["p_equivalence"] for r in rows])):
        r["holm"], r["holm_equivalence"] = p, e
        z = s.stats.t.ppf(1 - 0.05 / len(rows) / 2, 14) + s.stats.t.ppf(0.8, 14)
        r["minimum_detectable"] = float(z * r["sd"] / np.sqrt(15))
    return {"tests": len(rows), "rows": rows}


out["site_minus_multilayout_target"] = mixed([(m, "compact", "long") for m in FT + SC] + [("slow_ft6", "compact", "slow")])
out["site_minus_single_target"] = mixed([(m, "single", "long") for m in FT + SC] + [("slow_ft6", "single", "slow")])
out["single_minus_multilayout"] = mixed([("single", "compact", "long"), ("single", "compact", "base"), ("single", "compact", "slow")])
out["finetuned_minus_scratch"] = mixed([("ft6", "scratch6", "long"), ("ft24", "scratch24", "long"), ("ft6", "scratch6", "base"), ("ft24", "scratch24", "base")])
json.dump(out, open(os.path.join(HERE, "results", "rq3.json"), "w"), indent=1)
for name, f in out.items():
    print(name, f"({f['tests']} tests)")
    for r in f["rows"]:
        print(f"   {r['x']:10} - {r['y']:9} {r['condition']:5} d {r['d']:+6.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] wins {r['wins']}/{r['ties']}/{r['losses']} p {r['p']:.4f} Holm {r['holm']:.4f} equivalence Holm {r['holm_equivalence']:.4f} "
              f"change {r['change_of_means_pct']:+.2f} [{r['change_ci95'][0]:+.2f}, {r['change_ci95'][1]:+.2f}] detectable {r['minimum_detectable']:.1f}")

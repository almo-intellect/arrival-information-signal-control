"""
Deviation 1, earlier stages (2026-12-20): the tuning check written in STAGE1.md section 13 and CAMPAIGN_B.md section 11. Simulation.

    python dev1_tuning_check.py <swapped tuning folder from dev1_earlier.py swap-tune> <out.json>

Stage 1: jobs_stage1.py's pick on the swapped tune_stage1_r1/r2 copies plus the stored tune_stage1_r1_oracle.jsonl, into a new file
(<out folder>/settings_dev1_check.json); arms compared with settings.json, which must keep SHA-256 cb416ad2... P2 truth is also scored on
the frozen base truth/h40/w1/aydt3/g70 with its 23 term settings and the 1-point tie rule, whatever P1's check pick is. Study 1: the rule of
tune_read.py (lowest mean over cells of 100 x (delay / delay of none/h20/w1/- - 1)) over the three truth settings.
For every truth group, stored and repeated: each candidate's score, and for the pick against every other candidate the paired difference
over the common cells with its standard error (SD of the per-cell differences / sqrt(n)); a ranking within 2 SE is "within noise".
"""
import collections
import hashlib
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
E = os.environ.get("RUN_RESULTS", "vast_results")   # release copy: the authors' per-run results (not in this repository); was a workstation path
S1_OUT = f"{E}/stage1/final/out"
SETTINGS = f"{S1_OUT}/settings.json"
SETTINGS_SHA = "cb416ad2a4a11875eb33ce292abf4c812d21d18d7c26a1205fd70ee713d4294e"
B_TUNE = f"{E}/campaign_b/tune.jsonl"
REF_S1, REF_B = "none/h25/w1/aydt2", "none/h20/w1/-"


def rows(paths):
    out = []
    for p in paths:
        out += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return out


def cells_of(rs, ref):
    """{cell: {arm: delay}} and the reference delay per cell"""
    c = collections.defaultdict(dict)
    for r in rs:
        c[(r["condition"], r["scenario"], r["seed"])][r["arm"]] = r["after"]["all"]["delay"]
    return c


def scores(c, arms, ref, pct=False):
    """per arm: mean of delay/ref (Stage 1) or 100 x (delay/ref - 1) (Study 1) over the cells that every arm and the reference have (as
    jobs_stage1.pick does)"""
    common = [d for d in c.values() if ref in d and all(a in d for a in arms)]
    out = {}
    for a in arms:
        v = [(100 * (d[a] / d[ref] - 1) if pct else d[a] / d[ref]) for d in common]
        out[a] = (sum(v) / len(v), len(v)) if v else (None, 0)
    return out


def paired(c, a, b, ref, pct=False):
    diffs = []
    for d in c.values():
        if a in d and b in d and ref in d:
            x = (100 * (d[a] / d[ref] - 1) if pct else d[a] / d[ref]) - (100 * (d[b] / d[ref] - 1) if pct else d[b] / d[ref])
            diffs.append(x)
    n = len(diffs)
    if n < 2:
        return None
    m = sum(diffs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / (n - 1))
    return {"mean_diff": m, "se": sd / math.sqrt(n), "n": n}


def group(c, cands, ref, pct=False, pick=None):
    sc = scores(c, cands, ref, pct)
    best = pick or min((a for a in cands if sc[a][0] is not None), key=lambda a: sc[a][0])
    comps = {}
    for a in cands:
        if a != best and sc[a][0] is not None:
            p = paired(c, best, a, ref, pct)
            if p:
                p["within_noise"] = abs(p["mean_diff"]) <= 2 * p["se"]
                comps[a] = p
    return {"pick": best, "scores": {a: s for a, (s, n) in sc.items()}, "cells": {a: n for a, (s, n) in sc.items()}, "pick_vs": comps}


def main(swapped, out_json):
    if os.path.exists(out_json):
        raise SystemExit(f"{out_json} exists")
    out_dir = os.path.dirname(os.path.abspath(out_json))
    new_settings = os.path.join(out_dir, "settings_dev1_check.json")
    if os.path.exists(new_settings):
        raise SystemExit(f"{new_settings} exists (pick merges into an existing file)")
    res = {"note": "deviation 1, earlier stages: tuning check (simulation); scores are mean delay / reference (Stage 1) or mean % change "
                   "against none/h20/w1/- (Study 1); lower is better", "stage1": {}, "study1": {}}
    # Stage 1: jobs_stage1.py's own pick, into a new file
    tune_new = [os.path.join(swapped, "tune_stage1_r1.jsonl"), f"{S1_OUT}/tune_stage1_r1_oracle.jsonl", os.path.join(swapped, "tune_stage1_r2.jsonl")]
    env = dict(os.environ, PYTHONPYCACHEPREFIX=os.environ.get("PYTHONPYCACHEPREFIX", os.path.join(out_dir, "pycache")))
    log = subprocess.run([sys.executable, os.path.join(HERE, "jobs_stage1.py"), "pick", new_settings] + tune_new, capture_output=True, text=True, env=env)
    res["stage1"]["pick_log"] = log.stdout.splitlines()
    if log.returncode != 0:
        raise SystemExit(log.stderr)
    stored, new = json.load(open(SETTINGS)), json.load(open(new_settings))
    arm = lambda v: v.get("arm") if isinstance(v, dict) else v
    res["stage1"]["settings_json_unchanged"] = hashlib.sha256(open(SETTINGS, "rb").read()).hexdigest() == SETTINGS_SHA
    res["stage1"]["arms_differing"] = {k: [arm(stored.get(k)), arm(new.get(k))] for k in sorted(set(stored) | set(new)) if arm(stored.get(k)) != arm(new.get(k))}
    res["stage1"]["non_truth_groups_reproduced"] = all(arm(stored[k]) == arm(new.get(k)) for k in stored if not k.endswith("|truth"))
    # per truth group, stored and repeated, with paired SEs
    old_rows = rows([f"{S1_OUT}/tune_stage1_r1.jsonl", f"{S1_OUT}/tune_stage1_r2.jsonl"])
    new_rows = rows([tune_new[0], tune_new[2]])
    for label, rs in (("stored", old_rows), ("repeated", new_rows)):
        c = cells_of(rs, REF_S1)
        arms_all = sorted({r["arm"] for r in rs if r["arm"].split("/")[0] == "truth"})
        p1 = [a for a in arms_all if a.endswith("/g70") and "aydt" in a and not any(t in a.split("/")[3][4:] for t in "KLEB")]
        p3 = [a for a in arms_all if "aydX" in a]
        p4 = [a for a in arms_all if "aydQ" in a]
        base = "truth/h40/w1/aydt3/g70"                      # the frozen P1 truth setting: P2's base whatever P1's check gives
        p2 = [base] + [a for a in arms_all if a.startswith("truth/h40/w1/aydt3") and a != base and a.endswith("/g70")]
        g = {"P1|truth": group(c, p1, REF_S1), "P3|truth": group(c, p3, REF_S1), "P4|truth": group(c, p4, REF_S1)}
        sc2 = scores(c, p2, REF_S1)
        best = min((a for a in p2 if sc2[a][0] is not None), key=lambda a: sc2[a][0])
        import jobs_stage1 as js                             # the tie rule of pick(): within P2_TIE_POINTS of the best, fewer terms wins
        tied = [a for a in p2 if sc2[a][0] is not None and 100 * (sc2[a][0] - sc2[best][0]) <= js.P2_TIE_POINTS]
        pick2 = min(tied, key=lambda a: (js.term_count(js.terms_of(a, base) or ""), sc2[a][0]))
        g["P2|truth on the frozen base"] = group(c, p2, REF_S1, pick=pick2)
        res["stage1"][label] = g
    # Study 1 (campaign B), rule of tune_read.py
    for label, path in (("stored", B_TUNE), ("repeated", os.path.join(swapped, "campaign_b_tune.jsonl"))):
        rs = rows([path])
        c = cells_of(rs, REF_B)
        cands = ["truth/h25/w1/aydt2", "truth/h40/w1/aydt3", "truth/h60/w1/aydt4"]
        res["study1"][label] = {"truth": group(c, cands, REF_B, pct=True)}
    json.dump(res, open(out_json, "w"), indent=1)
    for st in ("stage1", "study1"):
        for label in ("stored", "repeated"):
            for gname, g in res[st][label].items():
                comps = ", ".join(f"{a.split('/')[1] + '/' + a.split('/')[3]}: {p['mean_diff']:+.4f} (SE {p['se']:.4f}{', within noise' if p['within_noise'] else ''})"
                                  for a, p in g["pick_vs"].items())
                print(f"{st} {label:8} {gname}: pick {g['pick']}  score {g['scores'][g['pick']]:.5f}; pick minus others: {comps[:400]}")
    print("Stage-1 arms differing from settings.json:", res["stage1"]["arms_differing"], "| non-truth reproduced:", res["stage1"]["non_truth_groups_reproduced"],
          "| settings.json unchanged:", res["stage1"]["settings_json_unchanged"])


if __name__ == "__main__":
    main(*sys.argv[1:3])

"""
Deviation 1, earlier stages (2026-12-20): the analysis inputs with the repeated true-position and connected-vehicle runs of Stage 1, Stage 0
and Study 1 in place of the stored ones, and the checks written in STAGE1.md section 13, STAGE0.md and CAMPAIGN_B.md section 11.
Simulation results; descriptive tooling only. Every output goes to a new path (refused if it exists); stored files are only read.

    python dev1_earlier.py swap-s1  <rerun2 out> <dest folder>     Stage-1 analysis_input with test_p0/p1/p3/p4's 2,800 rows replaced
    python dev1_earlier.py swap-b   <rerun2 out> <dest folder>     campaign B's test_extended with main/cases' 820 truth rows replaced
    python dev1_earlier.py swap-tune <rerun2 out> <dest folder>    copies of tune_stage1_r1/r2.jsonl and campaign B's tune.jsonl
    python dev1_earlier.py checks   <rerun2 out> <out.json>        same vehicles (routes, vehicles_loaded); the untouched trajectory runs
    python dev1_earlier.py stage0   <rerun2 out> <out.json>        Stage 0's truth table, points and never-entered counts, old and new
    python dev1_earlier.py identity <old.json> <new.json> <s1|b>   the blocks that must not change; exit 1 if any differs

A replacement must match one stored row (arm, condition, scenario, seed), with the same route file where the row has one and the same
statistics.vehicles_loaded; campaign-B rows keep the stored rows' fields (the repeated rows' green_max and green_mean are dropped).
"""
import collections
import hashlib
import json
import math
import os
import shutil
import sys

E = os.environ.get("RUN_RESULTS", "vast_results")   # release copy: the authors' per-run results (not in this repository); was a workstation path
S1_IN = f"{E}/stage1/final/analysis_input"
S1_OUT = f"{E}/stage1/final/out"
B_DIR = f"{E}/campaign_b/test_extended"
B_TUNE = f"{E}/campaign_b/tune.jsonl"
S0_DIR = f"{E}/stage0"
RUN_TIME = {"seconds", "finished"}
S1_PARTS = {"test_p0.jsonl": "s1_test_p0", "test_p1.jsonl": "s1_test_p1", "test_p3.jsonl": "s1_test_p3", "test_p4.jsonl": "s1_test_p4"}
S1_TUNE = {"tune_stage1_r1.jsonl": "s1_tune_r1", "tune_stage1_r2.jsonl": "s1_tune_r2"}
B_PARTS = {"main.jsonl": "b_test_main", "cases.jsonl": "b_test_cases"}
STAGE1_SAME = ["common_setting", "against_standard", "cross_level", "preview_of_hypotheses", "B_rule", "H3_form", "variance_h1"]
B_SAME = ["primary", "by_load", "by_street", "re_trained", "cases", "foundation", "standard", "standard_best", "original", "schedule"]
B_LEVELS_TOL = ["foundation_levels", "standard_levels"]


def key(r):
    return (r["arm"], r["condition"], r["scenario"], r["seed"])


def affected(arm):
    i = arm.split("/")[0]
    return i == "truth" or (i.startswith("cv") and i[2:].isdigit())


def read_rows(path):
    out = collections.OrderedDict()
    for n, line in enumerate(open(path, encoding="utf-8"), 1):
        if line.strip():
            r = json.loads(line)
            if key(r) in out:
                raise SystemExit(f"{path}:{n}: {key(r)} twice")
            out[key(r)] = r
    return out


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def same_vehicles(old, new):
    if old.get("routes") != new.get("routes"):
        return False
    return (old.get("statistics") or {}).get("vehicles_loaded") == (new.get("statistics") or {}).get("vehicles_loaded")


def swap_file(src, dst, new_rows, used, keep_fields=False):
    """copy src to dst, replacing each row whose key is in new_rows; returns (replaced, kept)"""
    rep = kept = 0
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        for n, line in enumerate(open(src, encoding="utf-8"), 1):
            if not line.strip():
                continue
            r = json.loads(line)
            k = key(r)
            if k in new_rows:
                if k in used:
                    raise SystemExit(f"{src}:{n}: {k} twice in the stored files")
                nr = new_rows[k]
                if not same_vehicles(r, nr) or nr["scenario"] != r["scenario"]:
                    raise SystemExit(f"{k}: the repeated run did not drive the stored run's vehicles")
                if keep_fields:
                    nr = {f_: nr[f_] for f_ in r if f_ in nr}
                    if set(nr) != set(r):
                        raise SystemExit(f"{k}: the repeated row lacks fields {sorted(set(r) - set(nr))}")
                f.write(json.dumps(nr) + "\n")
                used.add(k); rep += 1
            else:
                if affected(r["arm"]):
                    raise SystemExit(f"{src}:{n}: {k} is an affected arm without a repeated row")
                f.write(line if line.endswith("\n") else line + "\n")
                kept += 1
    return rep, kept


def manifest(dst):
    with open(os.path.join(dst, "MANIFEST.sha256"), "w", encoding="utf-8", newline="\n") as f:
        for name in sorted(os.listdir(dst)):
            if name != "MANIFEST.sha256" and os.path.isfile(os.path.join(dst, name)):
                f.write(f"{sha(os.path.join(dst, name))}  {name}\n")


def load_new(out_dir, names):
    rows = {}
    for n in names:
        for k, r in read_rows(os.path.join(out_dir, n + ".jsonl")).items():
            if k in rows:
                raise SystemExit(f"{k} twice in the repeated files")
            rows[k] = r
    return rows


def swap_s1(out_dir, dst):
    if os.path.exists(dst):
        raise SystemExit(f"{dst} exists")
    new = load_new(out_dir, S1_PARTS.values())
    assert len(new) == 2800, len(new)
    os.makedirs(dst)
    used, report = set(), {}
    for name in sorted(os.listdir(S1_IN)):
        src = os.path.join(S1_IN, name)
        if name in S1_PARTS:
            report[name] = swap_file(src, os.path.join(dst, name), new, used)
        else:
            shutil.copy2(src, os.path.join(dst, name))
            if name.endswith(".jsonl") and any(affected(k[0]) for k in read_rows(src)):
                raise SystemExit(f"{name}: holds affected rows but is not swapped")
            report[name] = "copied"
    if used != set(new):
        raise SystemExit(f"{len(set(new) - used)} repeated rows have no stored row")
    manifest(dst)
    print(json.dumps(report))


def swap_b(out_dir, dst):
    if os.path.exists(dst):
        raise SystemExit(f"{dst} exists")
    new = load_new(out_dir, B_PARTS.values())
    assert len(new) == 820, len(new)
    os.makedirs(dst)
    used, report = set(), {}
    for name in sorted(os.listdir(B_DIR)):
        src = os.path.join(B_DIR, name)
        if name in B_PARTS:
            report[name] = swap_file(src, os.path.join(dst, name), new, used, keep_fields=True)
        else:
            shutil.copy2(src, os.path.join(dst, name))
            if name.endswith(".jsonl") and any(affected(k[0]) for k in read_rows(src)):
                raise SystemExit(f"{name}: holds affected rows but is not swapped")
            report[name] = "copied"
    if used != set(new):
        raise SystemExit(f"{len(set(new) - used)} repeated rows have no stored row")
    manifest(dst)
    print(json.dumps(report))


def swap_tune(out_dir, dst):
    if os.path.exists(dst):
        raise SystemExit(f"{dst} exists")
    os.makedirs(dst)
    report = {}
    for name, part in S1_TUNE.items():
        new = load_new(out_dir, [part]); used = set()
        report[name] = swap_file(os.path.join(S1_OUT, name), os.path.join(dst, name), new, used)
        assert used == set(new), name
    new = load_new(out_dir, ["b_tune"]); used = set()
    report["campaign_b_tune.jsonl"] = swap_file(B_TUNE, os.path.join(dst, "campaign_b_tune.jsonl"), new, used, keep_fields=True)
    assert used == set(new) and len(new) == 180
    manifest(dst)
    print(json.dumps(report))


def stored(paths):
    rows = {}
    for p in paths:
        rows.update(read_rows(p))
    return rows


def checks(out_dir, out_json):
    if os.path.exists(out_json):
        raise SystemExit(f"{out_json} exists")
    res = {}
    groups = {"stage1": ([os.path.join(S1_IN, n) for n in S1_PARTS] + [os.path.join(S1_OUT, n) for n in S1_TUNE],
                         list(S1_PARTS.values()) + list(S1_TUNE.values())),
              "stage0": ([f"{S0_DIR}/s0_grid.jsonl"], ["s0_truth"]),
              "study1": ([f"{B_DIR}/main.jsonl", f"{B_DIR}/cases.jsonl", B_TUNE], ["b_test_main", "b_test_cases", "b_tune"])}
    for g, (paths, names) in groups.items():
        old, new = stored(paths), load_new(out_dir, names)
        bad = [k for k, r in new.items() if k not in old or not same_vehicles(old[k], r)]
        changed = sum(1 for k, r in new.items() if k in old and old[k]["after"] != r["after"])
        res[g] = {"repeated": len(new), "same_vehicles": len(new) - len(bad), "not_matching": [list(k) for k in bad[:5]],
                  "results_changed": changed}
    tr_new = [json.loads(l) for l in open(os.path.join(out_dir, "trajectories", "runs.jsonl"), encoding="utf-8") if l.strip()] \
        if os.path.exists(os.path.join(out_dir, "trajectories", "runs.jsonl")) else []
    tr_old = {json.dumps(json.loads(l)["job"]): json.loads(l) for l in open(f"{S1_OUT}/trajectories/runs.jsonl", encoding="utf-8") if l.strip()}
    traj = []
    for r in tr_new:
        o = tr_old.get(json.dumps(r["job"]))
        traj.append({"label": r["label"], "affected": affected(r["job"][0]), "check_same": (r.get("check") or {}).get("same_measures"),
                     "after_equal_to_stored": bool(o) and o["result"]["after"] == r["result"]["after"],
                     "delay_old": o["result"]["after"]["all"]["delay"] if o else None, "delay_new": r["result"]["after"]["all"]["delay"]})
    res["trajectories"] = traj
    json.dump(res, open(out_json, "w"), indent=1)
    print(json.dumps(res, indent=1))


def stage0(out_dir, out_json):
    if os.path.exists(out_json):
        raise SystemExit(f"{out_json} exists")
    old = read_rows(f"{S0_DIR}/s0_grid.jsonl")
    new = load_new(out_dir, ["s0_truth"])
    cur = dict(old)
    cur.update({k: v for k, v in new.items()})
    def table(rows):
        cells = collections.defaultdict(list)
        for (arm, street, level, seed), r in rows.items():
            cells[(arm, level)].append(((street, seed), r["after"]["all"]["delay"], r["after"]["all"].get("entered"), r["after"]["all"].get("vehicles")))
        return cells
    res = {"note": "Stage 0, development seeds 101-103, 4 streets: mean delay (s per vehicle) over 12 runs, points against the controller "
                   "without a forecast at the same cap (100 x (X - none) / none, seed by seed, averaged), vehicles never entered (mean)", "rows": []}
    for label, rows in (("stored", old), ("repeated", cur)):
        cells = table(rows)
        for g in (50, 70, 90, 120):
            for lv in ("x85", "x100", "x110", "x120"):
                t, n = f"truth/h40/w1/aydt3/g{g}", f"none/h25/w1/aydt2/g{g}"
                tv, nv = dict((k, (d, en, ve)) for k, d, en, ve in cells.get((t, lv), [])), dict((k, (d, en, ve)) for k, d, en, ve in cells.get((n, lv), []))
                common = sorted(set(tv) & set(nv))
                if not common:
                    continue
                pts = [100 * (tv[k][0] - nv[k][0]) / nv[k][0] for k in common]
                never = [tv[k][2] - tv[k][1] for k in common if tv[k][1] is not None and tv[k][2] is not None]
                res["rows"].append({"set": label, "cap_s": g, "level": lv, "runs": len(common), "truth_delay": round(sum(tv[k][0] for k in common) / len(common), 2),
                                    "none_delay": round(sum(nv[k][0] for k in common) / len(common), 2), "truth_points": round(sum(pts) / len(pts), 2),
                                    "truth_never_entered": round(sum(never) / len(never), 1) if never else None})
    json.dump(res, open(out_json, "w"), indent=1)
    for row in res["rows"]:
        print(row)


def identity(old_json, new_json, kind):
    A, B = json.load(open(old_json)), json.load(open(new_json))
    names = STAGE1_SAME if kind == "s1" else B_SAME
    bad = [n for n in names if A.get(n) != B.get(n)]
    tol_bad = []
    if kind == "b":
        def close(a, b):
            if isinstance(a, dict) and isinstance(b, dict):
                return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
            if isinstance(a, list) and isinstance(b, list):
                return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
            if isinstance(a, float) and isinstance(b, float):
                return abs(a - b) <= 1e-12 * max(1.0, abs(a), abs(b)) or (math.isnan(a) and math.isnan(b))
            return a == b
        tol_bad = [n for n in B_LEVELS_TOL if not close(A.get(n), B.get(n))]
    changed = sorted(k for k in set(A) | set(B) if A.get(k) != B.get(k))
    print(json.dumps({"must_equal": names, "differ": bad, "levels_beyond_1e-12": tol_bad, "blocks_changed": changed}, indent=1))
    return 1 if bad or tol_bad else 0


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    fn = {"swap-s1": swap_s1, "swap-b": swap_b, "swap-tune": swap_tune, "checks": checks, "stage0": stage0}.get(cmd)
    if fn:
        fn(*args)
    elif cmd == "identity":
        sys.exit(identity(*args))
    else:
        raise SystemExit(__doc__)

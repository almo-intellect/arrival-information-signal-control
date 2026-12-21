"""
Addendum MH1 (experiments/CAMPAIGN_C_DEVIATIONS.md, 2026-12-20; exploratory): the analysis of the matched-horizon runs, written before
they ran. It uses the frozen analysis code (stats_c.py, imported, not changed) for reading, pairing and the seed bootstrap.

    python mh1_analysis.py <folder with mh1_truth.jsonl and mh1_oracle.jsonl> <out.json>
    python mh1_analysis.py --selftest <scratch folder>     stand-ins from stored rows (see selftest); writes nothing else

The 2 x 2 under P1 (70-s maximum green), on the 12 corridor networks at 40, 55 and 70% of capacity, seeds 301-310:

                          setting 60 s / 4 changes        setting 40 s / 3 changes
    oracle (rollout)      Stage 2 (stored)                MH1 (new): rollout/h40/w1/aydt3/g70
    true positions        MH1 (new): truth/h60/w1/aydt4/g70   deviation 1's repeat (stored): truth/h40/w1/aydt3/g70

Contrasts (seconds per vehicle; points against P1 without a forecast, none/h60/w1/aydt4/g70, the Stage-2 reference):
  a  oracle - true positions at the oracle's setting (60/4)          matched
  b  oracle - true positions at true positions' setting (40/3)       matched
  c  true positions 60/4 - true positions 40/3                       the setting, within true positions
  e  oracle 40/3 - oracle 60/4                                       the setting, within the oracle
  d  oracle 60/4 - true positions 40/3                               as run in Stage 2 (its estimate must equal stage2_stats_dev1.json's
                                                                     dominance P1 by_band 40-70 truth value, read at run time)
  i  a - b                                                           interaction
Each: the mean of the 36 cell means (or of the cells of one kind or one level), the 90% and 95% seed-bootstrap intervals (stats_c.summary:
B = 10,000 within cells, its small-sample factor, seed 20261218), the t interval over the network means, two-sided bootstrap p; pooled,
by kind (N-a, N-p) and by level. No Holm: exploratory. Every cell must hold all four arms on all ten seeds, paired on the same vehicles
(stats_c.check_cells).

Reading rule (written before the runs; CAMPAIGN_C_DEVIATIONS.md, Addendum MH1, with its clarification of how the outcomes are worded,
also appended before any run): pooled over the 12 networks, with "above 0" = the unrounded lower end of the 90% seed-bootstrap interval
greater than 0 and "below 0" = its unrounded upper end less than 0,
  - a and b both above 0: true positions beat the oracle at both settings tried ("information");
  - neither above 0: the gap is not shown once the settings are matched ("not shown when matched"); flags say whether a and b lie below 0
    (then the oracle beat true positions at both settings);
  - one above 0, the other not: true positions beat the oracle at one setting only ("shown at one setting only"); the gap is said to depend
    on the setting only if the 90% interval of the interaction i excludes 0 (flag i_excludes_0).
The t interval over networks is reported beside, as in Stage 2. Nothing here changes H1-H3 or any frozen reading.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stats_c as sc  # noqa: E402

S2 = os.path.join(os.environ.get("RUN_RESULTS", "vast_results"), "stage2")   # release copy: the authors' per-run results (not in this repository); was a workstation path
LAYOUT = f"{S2}/final/analysis_input/layout_stage2.json"
STORED = {"oracle60": f"{S2}/final/analysis_input/stage2_primary_oracle.jsonl",
          "truth40": f"{S2}/rerun1/analysis_input_dev1/stage2_secondary.jsonl",
          "none": f"{S2}/final/analysis_input/stage2_primary.jsonl"}
ARM = {"oracle60": "rollout/h60/w1/aydt4/g70", "truth40": "truth/h40/w1/aydt3/g70",
       "oracle40": "rollout/h40/w1/aydt3/g70", "truth60": "truth/h60/w1/aydt4/g70", "none": "none/h60/w1/aydt4/g70"}
SEEDS = set(range(301, 311))
# release copy: the Stage-2 reference of contrast d is read from the analysis of deviation 1 (not in this repository), not written here
STATS_DEV1 = os.path.join(HERE, "results", "stage2_stats_dev1.json")


def d_stage2():
    """stage2_stats_dev1.json secondary.dominance.P1.by_band["40-70"].arms.truth.sec (oracle minus truth)"""
    with open(STATS_DEV1, encoding="utf-8") as f:
        return json.load(f)["secondary"]["dominance"]["P1"]["by_band"]["40-70"]["arms"]["truth"]["sec"]


def load(new_folder, A):
    nets = A["primary"]
    files = [STORED["oracle60"], STORED["truth40"], STORED["none"],
             os.path.join(new_folder, "mh1_truth.jsonl"), os.path.join(new_folder, "mh1_oracle.jsonl")]
    want = set(ARM.values())
    runs = {}
    for path in files:
        for k, r in sc.read(path).items():
            a, c, l, s = k
            if a in want and c in nets and l in sc.BELOW and s in SEEDS:
                sc._add(runs, r, path)
    sc.check_cells(runs, "MH1")
    missing = [(name, c, l) for name, a in ARM.items() for c in nets for l in sc.BELOW
               if {s for (x, cc, ll, s) in runs if x == a and cc == c and ll == l} != SEEDS]
    if missing:
        raise SystemExit(f"cells without all ten seeds: {len(missing)}, e.g. {missing[:5]}")
    return sc.Runs(runs), nets


def contrasts():
    w = lambda x, y: sc.diff(ARM[x], ARM[y])
    a, b = w("oracle60", "truth60"), w("oracle40", "truth40")
    return [("a", "oracle - true positions at 60 s / 4 changes (matched)", a),
            ("b", "oracle - true positions at 40 s / 3 changes (matched)", b),
            ("c", "true positions 60/4 - true positions 40/3 (setting)", w("truth60", "truth40")),
            ("e", "oracle 40/3 - oracle 60/4 (setting)", w("oracle40", "oracle60")),
            ("d", "oracle 60/4 - true positions 40/3 (as run in Stage 2)", w("oracle60", "truth40")),
            ("i", "interaction: a - b", sc.combine((1.0, a), (-1.0, b)))]


def above0(s):
    return s is not None and s["sec_ci90"][0] > 0


def below0(s):
    return s is not None and s["sec_ci90"][1] < 0


def analyse(R, nets, A):
    rng = sc.np.random.default_rng(sc.SEED); ref = A["reference"]
    groups = [("pooled", nets, sc.BELOW)] + [(k, [n for n in A["kinds"][k] if n in nets], sc.BELOW) for k in ("N-a", "N-p")] \
        + [(l, nets, [l]) for l in sc.BELOW]
    out = {"note": "Addendum MH1 (exploratory): matched-horizon runs; seconds per vehicle, points against P1 without a forecast",
           "arms": ARM, "networks": nets, "levels": sc.BELOW, "seeds": [301, 310], "contrasts": {}}
    for key, name, wts in contrasts():
        out["contrasts"][key] = {"name": name, **{g: sc.strip(sc.compare(R, wts, on, lv, ref, rng, name=name, group_name=g))
                                                  for g, on, lv in groups}}
    pooled = {k: out["contrasts"][k]["pooled"] for k in out["contrasts"]}
    d_ref = d_stage2()
    if abs(pooled["d"]["sec"] - d_ref) > 1e-9:
        raise SystemExit(f"contrast d {pooled['d']['sec']!r} does not reproduce Stage 2's {d_ref!r}: the inputs are not the Stage-2 runs")
    a, b = above0(pooled["a"]), above0(pooled["b"])
    out["reading"] = {"a_above_0": a, "b_above_0": b, "a_below_0": below0(pooled["a"]), "b_below_0": below0(pooled["b"]),
                      "i_excludes_0": above0(pooled["i"]) or below0(pooled["i"]),
                      "outcome": "information" if a and b else ("not shown when matched" if not a and not b else "shown at one setting only"),
                      "rule": "CAMPAIGN_C_DEVIATIONS.md, Addendum MH1 and its clarification (both written before the runs)"}
    return out


def stand_ins(folder, x=0.0, y=0.0, drop=False, reroute=False):
    """Stand-in MH1 files from stored rows: truth 40/3 relabelled as truth 60/4 with x seconds added to every run's delay, oracle 60/4
    relabelled as oracle 40/3 with y added; optionally one row dropped or one row's route file changed. Refuses a folder that already
    holds MH1 result files (review wf_b915cbcc-2a2: never overwrite the collected rows)."""
    os.makedirs(folder, exist_ok=True)
    for name in ("mh1_truth.jsonl", "mh1_oracle.jsonl"):
        if os.path.exists(os.path.join(folder, name)):
            raise SystemExit(f"{folder} already holds {name}: the self-test writes stand-ins only into a new folder")
    for src, old, new, name, add in ((STORED["truth40"], ARM["truth40"], ARM["truth60"], "mh1_truth.jsonl", x),
                                     (STORED["oracle60"], ARM["oracle60"], ARM["oracle40"], "mh1_oracle.jsonl", y)):
        first = True
        with open(os.path.join(folder, name), "w", encoding="utf-8", newline="\n") as f:
            for line in open(src, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    if r["arm"] != old:
                        continue
                    r = json.loads(json.dumps(r)); r["arm"] = new; r["after"]["all"]["delay"] += add
                    if first and r["condition"] in ("na_short",) and r["scenario"] == "x55ed" and r["seed"] == 305:
                        if drop and name == "mh1_truth.jsonl":
                            first = False
                            continue
                        if reroute and name == "mh1_oracle.jsonl":
                            r["routes"] = "0" * 64
                            first = False
                    f.write(json.dumps(r) + "\n")


def selftest(folder):
    """(1) Plain stand-ins (x = y = 0): a = b = d, c = e = i = 0, d reproduces Stage 2's value, reading 'information'.
    (2) Shifted stand-ins: with x added to true positions 60/4 and y to the oracle 40/3, a = d - x, b = d + y, c = x, e = y, i = -(x + y)
    exactly, and the three outcomes of the reading rule are each reached. (3) A missing run and a changed route file are refused."""
    if os.path.exists(folder):
        raise SystemExit(f"{folder} exists: give a new folder for the self-test")
    A = json.load(open(LAYOUT))
    stand_ins(folder)
    R, nets = load(folder, A)
    out = analyse(R, nets, A)
    p = {k: v["pooled"] for k, v in out["contrasts"].items()}
    d = p["d"]["sec"]
    assert abs(p["a"]["sec"] - d) < 1e-12 and abs(p["b"]["sec"] - d) < 1e-12, (p["a"]["sec"], p["b"]["sec"])
    assert abs(p["c"]["sec"]) < 1e-12 and abs(p["e"]["sec"]) < 1e-12 and abs(p["i"]["sec"]) < 1e-12
    assert out["reading"]["outcome"] == "information", out["reading"]
    assert p["d"]["cells"] == 36 and p["d"]["runs"] == 360, (p["d"]["cells"], p["d"]["runs"])
    print(f"selftest (1) passed: d = {d:.6f} s, 90% [{p['d']['sec_ci90'][0]:.3f}, {p['d']['sec_ci90'][1]:.3f}], "
          f"t over {p['d']['networks']['n']} networks [{p['d']['networks']['ci90'][0]:.3f}, {p['d']['networks']['ci90'][1]:.3f}]; "
          f"N-a {out['contrasts']['d']['N-a']['sec']:.3f}, N-p {out['contrasts']['d']['N-p']['sec']:.3f}; reading {out['reading']['outcome']}")
    for x, y, want in ((0.3, 1.0, "information"), (1.5, -1.5, "not shown when matched"), (1.5, 0.0, "shown at one setting only")):
        sub = os.path.join(folder, f"shift_{x}_{y}")
        stand_ins(sub, x, y)
        o = analyse(*load(sub, A), A)
        q = {k: v["pooled"]["sec"] for k, v in o["contrasts"].items()}
        for k, v in {"a": d - x, "b": d + y, "c": x, "e": y, "d": d, "i": -(x + y)}.items():
            assert abs(q[k] - v) < 1e-9, (x, y, k, q[k], v)
        assert o["reading"]["outcome"] == want, (x, y, o["reading"])
        print(f"selftest (2) passed for x = {x}, y = {y}: a {q['a']:+.3f}, b {q['b']:+.3f}, i {q['i']:+.3f}; reading {o['reading']}")
    for kw, err in (({"drop": True}, SystemExit), ({"reroute": True}, ValueError)):
        sub = os.path.join(folder, "bad_" + "_".join(kw))
        stand_ins(sub, **kw)
        try:
            load(sub, A)
        except err as e:
            print(f"selftest (3) passed: {list(kw)[0]} refused ({type(e).__name__}: {str(e)[:100]})")
        else:
            raise AssertionError(f"{kw} was not refused")


def main(argv):
    if argv[:1] == ["--selftest"]:
        return selftest(argv[1])
    new_folder, out_path = argv[0], argv[1]
    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists: not overwritten")
    A = json.load(open(LAYOUT))
    R, nets = load(new_folder, A)
    out = analyse(R, nets, A)
    sc.dump(out, out_path)
    for k, v in out["contrasts"].items():
        p = v["pooled"]
        print(f"{k}  {v['name']:58} {p['sec']:+.3f} s  90% [{p['sec_ci90'][0]:+.3f}, {p['sec_ci90'][1]:+.3f}]  "
              f"t [{p['networks']['ci90'][0]:+.3f}, {p['networks']['ci90'][1]:+.3f}]  N-a {v['N-a']['sec']:+.3f}  N-p {v['N-p']['sec']:+.3f}")
    print("reading:", out["reading"]["outcome"])


if __name__ == "__main__":
    main(sys.argv[1:])

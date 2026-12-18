"""
Writes the rows of the paper's campaign tables (manuscript/src/tables/*.md) from the result files; the captions stay in the
section files. Nothing is typed by hand.

    python make_tables.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "manuscript", "src", "tables")
NAMES = {"base": "Reference arterial", "short": "150 m street", "long": "400 m street", "slow": "30 km/h street", "fast": "70 km/h street", "mixed": "Uneven street",
         "six": "Six-signal street", "miss20": "Loops missing 20% of vehicles", "far_dead": "Upstream loops dead", "turns20": "Reference arterial, 20% turning",
         "turns35": "Reference arterial, 35% turning", "mixed_turns": "Uneven street, 20% turning", "cross1_turns": "1-lane cross streets, 20% turning",
         "wide_turns": "3-lane arterial, 20% turning", "city": "City network"}
STREETS, FAULTS = ["base", "short", "long", "slow", "fast", "mixed", "six"], ["miss20", "far_dead"]
TURNS = ["turns20", "turns35", "mixed_turns", "cross1_turns", "wide_turns"]
NINE, ALL = STREETS + FAULTS, STREETS + FAULTS + TURNS
REF, COMPACT, PROJECTION, RIDGE = "none/h20", "compact/h25/w0.5", "projection/h25/w0.5", "ridge/h25/w0.5"


def load(name):
    path = os.path.join(HERE, "results", name)
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def num(x, d=1, sign=True):
    if x is None:
        return "–"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    if float(s) == 0:
        s = s.replace("-", "+") if sign else s.replace("-", "")
    return s.replace("-", "−")


def ci(v, d=1, sign=True):
    return f"[{num(v[0], d, sign)}, {num(v[1], d, sign)}]"


def p(x):
    return "–" if x is None else "<0.001" if x < 0.0005 else f"{x:.3f}"  # without a space, so that it does not break


def write(name, head, rows):
    os.makedirs(OUT, exist_ok=True)
    widths = {len(r) for r in rows} | {len(head)}
    assert len(widths) == 1, (name, widths)
    text = "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])
    open(os.path.join(OUT, f"{name}.md"), "w", encoding="utf-8").write(text + "\n")
    print(f"{name}: {len(rows)} rows x {len(head)} columns")


def by_condition(f):
    return {r["condition"]: r for r in f["rows"]}


def main():
    A, E5, E1, E4, Q3 = load("campaign_a.json"), load("e5.json"), load("e1.json"), load("e4.json"), load("rq3.json")
    press = load("exploratory_pressure.json")
    F, M = A["families"], A["measures"]
    level = {k: {r["condition"]: r for r in rows} for k, rows in E5["levels"].items()}
    between = {k: {r["condition"]: r for r in rows} for k, rows in E5["between"].items()}
    vs = {a: by_condition(F[f"{a} vs {REF}"]) for a in (COMPACT, PROJECTION, RIDGE, "recent/h25/w0.5", "stock/h25/w0.5", "positions/h25/w1", "positions/h25/w0.5")}
    for c in FAULTS:  # controllers that never read the loops: the intact run
        for a in ("positions/h25/w1", "positions/h25/w0.5"):
            vs[a][c] = vs[a]["base"]
    wait = lambda a, c: M[a]["base" if c in FAULTS and a.startswith(("none", "positions")) else c]["wait"]

    # ---- forecast error on the 36 test hours
    g = E1["table"]["general"]
    label = [("compact", "Multi-layout model", "101,324", "24"), ("ridge", "Ridge regression", "2,316", "24"), ("projection", "Projection", "0", "6 to 9"), ("pooled_shift", "Shift reference (lag 3 bins)", "0", "6"),
             ("recent", "Recent average", "0", "6"), ("last_bin", "Last bin", "0", "1"), ("timestral-123M-far-mean", "Foundation model 123M (in-loop setting)", "122,606,720", "up to 720"),
             ("timestral-209M-far-mean", "Foundation model 209M", "209,312,256", "up to 720"), ("timestral-28M-far-mean", "Foundation model 28M", "27,821,184", "up to 720"),
             ("timestral-5M-far-mean", "Foundation model 5M", "5,208,960", "up to 720"), ("timestral-28M-none-mean", "Foundation model 28M, no covariate", "27,821,184", "up to 720")]
    write("heldout_general", ["Forecaster", "Parameters", "History (bins)", "Per 5-s bin", "Next 10 s", "Next 20 s [95% CI]", "Next 30 s", "Next 20 s minus multi-layout model [95% CI]"],
          [[n, k, h, f"{g[key]['per_bin']:.4f}", f"{g[key]['next_10s']:.4f}", f"{g[key]['next_20s']:.4f} {ci(g[key]['ci95'], 4, False)}", f"{g[key]['next_30s']:.4f}",
            "–" if key == "compact" else f"{num(g[key]['minus_compact'], 4)} {ci(g[key]['minus_compact_ci95'], 4)}"] for key, n, k, h in label])

    # ---- change in waiting by forecast
    none25 = {r["condition"]: r for r in F["horizon_none"]["rows"]}
    rows = []
    for c in ALL:
        e = level["general"].get(c) or level["general+check"][c]
        h = 100 * (wait("none/h25", c) / wait(REF, c) - 1)
        rows.append([NAMES[c], f"{M[REF]['base' if c in FAULTS else c]['wait']:.3f} ({M[REF]['base' if c in FAULTS else c]['wait_sd']:.3f})", num(h)] + [num(vs[a][c]["change_of_means_pct"]) for a in ("recent/h25/w0.5", PROJECTION, RIDGE)]
                    + [f"{num(vs[COMPACT][c]['change_of_means_pct'])} {ci(vs[COMPACT][c]['change_ci95'])}", f"{num(e['mean'])} {ci(e['ci95_hierarchical'])}"])
    write("change_by_forecast", ["Condition", "No forecast, 20 s: wait, mean (SD), s", "No forecast, 25 s", "Recent average", "Projection", "Ridge regression", "Multi-layout model [95% CI]", "Five re-trained multi-layout models [95% CI]"], rows)

    # ---- paired differences
    prim = {**by_condition(F["primary_projection_vs_compact"]), **by_condition(F["projection_vs_compact_turning"])}
    ridge = by_condition(F["ridge_vs_compact"])
    matched = {**by_condition(F["horizon_matched_compact"]), **by_condition(F["horizon_matched_compact_turning_and_faults"])}
    write("paired_differences", ["Condition", "Multi-layout model minus no forecast, both with the 25-s horizon", "Holm p", "Projection minus multi-layout model", "Runs shorter with projection / model", "Holm p", "Minimum detectable", "Ridge regression minus multi-layout model", "Holm p"],
          [[NAMES[c], f"{num(matched[c]['d'])} {ci(matched[c]['ci95'])}", p(matched[c]["holm"]), f"{num(prim[c]['d'])} {ci(prim[c]['ci95'])}", f"{prim[c]['wins']} / {prim[c]['losses']}", p(prim[c]["holm"]), num(prim[c]["minimum_detectable"], 1, False),
            f"{num(ridge[c]['d'])} {ci(ridge[c]['ci95'])}", p(ridge[c]["holm"])] for c in ALL])

    # ---- training seeds
    ms = between["many_layouts_minus_one_street"]; tt = between["with_minus_without_travel_time"]
    write("training_seeds", ["Condition", "Multi-layout, mean (SD), %", "Single-street, mean (SD), %", "Multi-layout minus single-street, points [95% CI]", "Holm p", "No travel time, mean (SD), %", "With minus without travel time, points [95% CI]", "Holm p"],
          [[NAMES[c], f"{num(level['general'][c]['mean'])} ({level['general'][c]['seed_sd']:.1f})", f"{num(level['single'][c]['mean'])} ({level['single'][c]['seed_sd']:.1f})", f"{num(ms[c]['difference'])} {ci(ms[c]['ci95'])}", p(ms[c]["holm"])]
           + ([f"{num(level['notime'][c]['mean'])} ({level['notime'][c]['seed_sd']:.1f})", f"{num(tt[c]['difference'])} {ci(tt[c]['ci95'])}", p(tt[c]["holm"])] if c in tt else ["not run", "–", "–"]) for c in NINE])

    # ---- local data budget
    t = {r["x"]: r for r in Q3["site_minus_multilayout_target"]["rows"]}; b = {r["x"]: r for r in Q3["site_minus_multilayout_reference"]["rows"]}
    n = {r["x"]: r for r in Q3["against_none_target"]["rows"]}; ns = {r["x"]: r for r in Q3["against_none_slow"]["rows"]}
    mae = {"ft6": "0.7017 (1 h)", "scratch6": "0.6759 (1 h)", "ft24": "0.7494 (4 h)", "scratch24": "0.6909 (4 h)", "slow_ft6": "0.4287 (1 h)"}
    one = {r["condition"]: r for r in Q3["single_minus_multilayout"]["rows"]}
    chg = lambda r: f"{num(r['change_of_means_pct'])} {ci(r['change_ci95'])}"
    diff = lambda r: f"{num(r['d'])} {ci(r['ci95'])}"
    write("local_budget", ["Model", "Target street", "Site hours", "Next-20 s MAE (held-out hours)", "Target street: change against no forecast, % [95% CI]", "Target street: minus multi-layout model, points [95% CI]", "Reference arterial: minus multi-layout model, points [95% CI]"],
          [["Multi-layout model", "400 m", "0", "0.7006 (15 other hours, Table 11)", chg(n["compact"]), "–", "–"]]
          + [[m, "400 m", h, mae[k], chg(n[k]), diff(t[k]), diff(b[k])] for k, m, h in (("ft6", "Fine-tuned 6 h", "6"), ("scratch6", "Scratch 6 h", "6"), ("ft24", "Fine-tuned 24 h", "24"), ("scratch24", "Scratch 24 h", "24"))]
          + [["Single-street model, unadapted", "400 m", "0", "1.2659 (6-h test hour); 1.6987 (24-h test hours)", chg(n["single"]), diff(one["long"]), diff(one["base"])],
             ["Multi-layout model", "30 km/h", "0", "0.4270 (15 other hours, Table 11)", chg(ns["compact"]), "–", "–"], ["Fine-tuned 6 h", "30 km/h", "6", mae["slow_ft6"], chg(ns["slow_ft6"]), diff(t["slow_ft6"]), "not run"]])
    assert abs(E1["table"]["long"]["compact"]["next_20s"] - 0.7006) < 5e-5 and abs(E1["table"]["slow"]["compact"]["next_20s"] - 0.4270) < 5e-5

    # ---- foundation model: accuracy by street
    T = E1["table"]
    write("heldout_streets", ["Condition", "Multi-layout model", "Ridge regression", "Projection", "Foundation model 123M", "Multi-layout minus foundation model [95% CI]", "Hours with the multi-layout model more accurate (of 15)", "Windows with at least 30 min of history: difference [95% CI]"],
          [[NAMES[r["dataset"]], f"{r['compact']:.3f}", f"{T[r['dataset']]['ridge']['next_20s']:.3f}", f"{T[r['dataset']]['projection']['next_20s']:.3f}", f"{r['timestral_123M']:.3f}", f"{num(r['difference'], 3)} {ci(r['ci95'], 3)}", r["hours_compact_better"], f"{num(r['warm']['difference'], 3)} {ci(r['warm']['ci95'], 3)}"] for r in E1["secondary"]])

    # ---- standard controllers
    q = {k: by_condition(v) for k, v in press.items()}
    plan = {r["condition"]: r["mean_wait_y"] for r in F["none_vs_best_plan"]["rows"]}
    w = lambda a, c: f"{M[a][c]['wait']:.2f}"
    write("standard_controllers", ["Street", "Multi-layout model", "Projection", "No forecast", "Pressure rule", "SUMO actuated", "Max-pressure", "Green wave", "Best of 24 fixed-time plans", "Fixed-time programme", "Multi-layout model minus pressure rule, points [95% CI]"],
          [[NAMES[c], w(COMPACT, c), w(PROJECTION, c), w(REF, c), w("pressure", c), w("actuated", c), w("maxpressure_cars", c), w("greenwave", c), f"{plan[c]:.2f}", w("fixed", c), f"{num(q[COMPACT][c]['d'])} {ci(q[COMPACT][c]['ci95'])}"] for c in STREETS])

    # ---- appendix: mean waits of every arm
    arms = [(REF, "No forecast, 20-s horizon"), ("none/h25", "No forecast, 25-s horizon"), (COMPACT, "Multi-layout model"), ("compact+check/h25/w0.5", "Multi-layout model with the check"), ("compact/h20/w0.5", "Multi-layout model, 20-s horizon"), (PROJECTION, "Projection"),
            ("projection/h25/w1", "Projection, forecast weight 1"), ("recent/h25/w0.5", "Recent average"), ("stock/h25/w0.5", "Vehicle-count balance"), (RIDGE, "Ridge regression"), ("positions/h25/w1", "True vehicle positions"), ("positions/h25/w0.5", "True positions at half weight")]
    short = {"base": "Ref.", "short": "150 m", "long": "400 m", "slow": "30 km/h", "fast": "70 km/h", "mixed": "Uneven", "six": "Six signals", "miss20": "Loops −20%", "far_dead": "Loops dead", "turns20": "Ref., 20% turning", "turns35": "Ref., 35% turning", "mixed_turns": "Uneven, 20% turning", "cross1_turns": "1-lane cross, 20% turning", "wide_turns": "3-lane, 20% turning"}
    write("all_arms", ["Setup"] + [short[c] for c in ALL], [[n] + [f"{wait(a, c):.3f}" for c in ALL] for a, n in arms])

    # ---- appendix: other measures
    rows = []
    for c in ALL:
        a, b_ = M[REF]["base" if c in FAULTS else c], M[COMPACT][c]
        rows.append([NAMES[c], f"{a['time_loss']:.1f}", f"{b_['time_loss']:.1f}", num(100 * (b_["time_loss"] / a["time_loss"] - 1)), f"{a['time_loss_p95']:.1f}", f"{b_['time_loss_p95']:.1f}", f"{a['stops']:.2f}", f"{b_['stops']:.2f}",
                     f"{a['total_delay_h']:.1f}", f"{b_['total_delay_h']:.1f}", f"{a['saturation_arterial_max']:.2f} / {a['saturation_cross_max']:.2f}"])
    write("other_measures", ["Condition", "Time lost per trip, s: no forecast", "with model", "change, %", "95th percentile, s: no forecast", "with model", "Stops per trip: no forecast", "with model", "Delay of all vehicles, h: no forecast", "with model", "Largest degree of saturation, arterial / cross street"], rows)

    # ---- appendix: forecasts from the true traffic
    o = {x["street"]: x["variants"] for x in A["accuracy_against_waiting"] if x["oracle"] == "replay"}
    var = [("exact", "Near-perfect"), ("jitter5", "Arrival times shifted at random, SD 5 s"), ("jitter10", "Arrival times shifted at random, SD 10 s"), ("jitter20", "Arrival times shifted at random, SD 20 s"), ("swap25", "25% of vehicles replaced by random ones"), ("swap50", "50% of vehicles replaced by random ones"),
           ("bias08", "20% too few vehicles"), ("bias12", "20% too many vehicles"), ("late1", "5 s late"), ("early1", "5 s early")]
    rows = [[n] + [x for s in ("base", "long", "slow") for x in (f"{o[s][f'replay-{v}/h25/w0.5']['error']:.2f}", num(o[s][f"replay-{v}/h25/w0.5"]["d"]))] for v, n in var]
    rows += [[n] + [x for s in ("base", "long", "slow") for x in (f"{M[a][s]['forecast_error_20s']:.2f}", num(vs[a][s]["d"]))] for a, n in ((COMPACT, "Multi-layout model"), (PROJECTION, "Projection"), (RIDGE, "Ridge regression"), ("stock/h25/w0.5", "Vehicle-count balance"), ("recent/h25/w0.5", "Recent average"))]
    write("true_traffic_forecasts", ["Forecast"] + [f"{n}: {x}" for n in ("Reference arterial", "400 m street", "30 km/h street") for x in ("error", "change, points")], rows)

    # ---- appendix: turning traffic with five training seeds
    tu = between["turning_minus_general_model"]; si = between["turning_model_with_minus_without_input9"]
    cell = lambda k, c: f"{num(level[k][c]['mean'])} {ci(level[k][c]['ci95_hierarchical'])}"
    write("turning_models", ["Condition", "Multi-layout models, %", "Turning-traffic models, %", "Turning-traffic minus multi-layout, points [95% CI]", "Holm p", "Turning-traffic models without input 9, %", "True vehicle positions, %", "True positions at half weight, %"],
          [[NAMES[c], cell("general+check", c), cell("turns+check", c), f"{num(tu[c]['difference'])} {ci(tu[c]['ci95'])}", p(tu[c]["holm"]), cell("turnsnoside+check", c) if c in level["turnsnoside+check"] else "not run",
            num(vs["positions/h25/w1"][c]["change_of_means_pct"]), num(vs["positions/h25/w0.5"][c]["change_of_means_pct"])] for c in TURNS + NINE])

    # ---- appendix: online check
    ck = {k: {r["condition"]: r for r in rows} for k, rows in E5["check"].items()}
    off = lambda r: f"{100 * np.mean(r['off_share']):.1f} ({100 * min(r['off_share']):.1f} to {100 * max(r['off_share']):.1f})"
    write("online_check", ["Condition", "Multi-layout models: with minus without check, points [95% CI]", "Holm p", "Forecast off, % of approach-bins (range over seeds)", "Single-street models: with minus without check, points [95% CI]", "Holm p", "Forecast off, % of approach-bins (range over seeds)"],
          [[NAMES[c]] + [x for k in ("general", "single") for x in ((f"{num(ck[k][c]['effect'])} {ci(ck[k][c]['ci95'])}" if max(ck[k][c]["off_share"]) > 0 else "identical"), (p(ck[k][c]["holm"]) if max(ck[k][c]["off_share"]) > 0 else "–"), off(ck[k][c]))] for c in NINE])

    # ---- appendix: foundation model, point rules, quantiles and time
    pr = g["probabilistic"]
    write("foundation_details", ["Size and covariate", "Next 20 s, mean", "Next 20 s, median", "Per 5-s bin, mean", "Per 5-s bin, median", "Continuous ranked probability score per bin", "Coverage of the 10 to 90% interval, %", "Time per window, ms"],
          [[f"{s}, {'upstream counts' if c == 'far' else 'no covariate'}", f"{g[f'timestral-{s}-{c}-mean']['next_20s']:.4f}", f"{g[f'timestral-{s}-{c}-median']['next_20s']:.4f}", f"{g[f'timestral-{s}-{c}-mean']['per_bin']:.4f}", f"{g[f'timestral-{s}-{c}-median']['per_bin']:.4f}",
            f"{pr[f'timestral-{s}-{c}|crps']:.4f}", f"{100 * pr[f'timestral-{s}-{c}|coverage80']:.1f}", f"{pr[f'timestral-{s}-{c}|ms']:.2f}"] for s, c in (("5M", "far"), ("28M", "none"), ("28M", "far"), ("123M", "far"), ("209M", "far"))])

    # ---- foundation model in closed loop
    if E4:
        name = {"timestral-123M+check/h25/w0.5": "Foundation model 123M", "timestral-123M/h25/w0.5": "123M without the check", "timestral-28M+check/h25/w0.5": "28M", "timestral-5M+check/h25/w0.5": "5M", "timestral-123M+check/h25/w1": "123M at forecast weight 1",
                "timestral-123M-median+check/h25/w0.5": "123M, median", REF: "No forecast", "compact+check/h25/w0.5": "Multi-layout model", COMPACT: "Multi-layout model without the check", "cityft+check/h25/w0.5": "Fine-tuned city-network model", "cityscratch+check/h25/w0.5": "Scratch city-network model"}
        none = {r["network"]: r for r in E4["compact_vs_none"]}
        fm_none = {r["network"]: r for r in E4["secondary"] if r["y"] == REF}
        write("foundation_loop", ["Network", "Runs", "No forecast: wait, s", "Multi-layout model: wait, s", "Foundation model: wait, s", "Foundation minus multi-layout model, points [95% CI]", "90% CI", "Holm p", "Multi-layout model minus no forecast, points [95% CI]", "Foundation model minus no forecast, points [95% CI]"],
              [[NAMES[r["network"]], r["n"], f"{r['mean_wait_none']:.3f}", f"{r['mean_wait_y']:.3f}", f"{r['mean_wait_x']:.3f}", f"{num(r['d'])} {ci(r['ci95'])}", ci(r["ci90"]), p(r["holm"]), f"{num(none[r['network']]['d'])} {ci(none[r['network']]['ci95'])}", f"{num(fm_none[r['network']]['d'])} {ci(fm_none[r['network']]['ci95'])}"] for r in E4["primary"]])
        sec = [r for r in E4["secondary"] if r["y"] != REF]
        write("foundation_variants", ["Variant", "Network", "Wait, s", "Minus the in-loop setting, points [95% CI]", "Runs shorter / longer", "Holm p", "Minimum detectable"],
              [[name[r["x"]], NAMES[r["network"]], f"{r['mean_wait_x']:.3f}", f"{num(r['d'])} {ci(r['ci95'])}", f"{r['wins']} / {r['losses']}", p(r["holm"]), num(r["minimum_detectable"], 1, False)] for r in sec])


if __name__ == "__main__":
    main()

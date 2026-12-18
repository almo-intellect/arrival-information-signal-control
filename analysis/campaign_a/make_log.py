"""
Writes raw_materials/experimental_log_F_vast_campaign.md from the result files of the 2026-12-17 campaign.
Every number in the log comes from a JSON file written by the analysis scripts; nothing is typed by hand.

    python analysis/campaign_a/make_log.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
NAMES = {"base": "Reference arterial", "short": "150 m street", "long": "400 m street", "slow": "30 km/h street", "fast": "70 km/h street", "mixed": "Uneven street",
         "six": "Six-signal street", "miss20": "Loops missing 20% of vehicles", "far_dead": "Upstream loops dead", "turns20": "Reference arterial, 20% turning",
         "turns35": "Reference arterial, 35% turning", "mixed_turns": "Uneven street, 20% turning", "cross1_turns": "1-lane cross streets, 20% turning",
         "wide_turns": "3-lane arterial, 20% turning", "city": "City network (actuated base)", "general": "Test hours of the 48 training layouts"}
ARMS = {"none/h20": "No forecast, 20 s horizon", "none/h25": "No forecast, 25 s horizon", "compact/h25/w0.5": "Multi-layout model", "compact/h20/w0.5": "Multi-layout model, 20 s horizon",
        "compact+check/h25/w0.5": "Multi-layout model with check", "projection/h25/w0.5": "Projection", "projection/h25/w1": "Projection, weight 1", "recent/h25/w0.5": "Recent average",
        "stock/h25/w0.5": "Vehicle-count balance", "ridge/h25/w0.5": "Ridge regression", "positions/h25/w1": "True vehicle positions", "positions/h25/w0.5": "True positions at half weight",
        "pressure": "Pressure rule", "maxpressure_cars": "Max-pressure", "actuated": "SUMO actuated", "greenwave": "Green wave", "fixed": "Fixed-time programme"}
ORDER = list(NAMES)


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
    return "–" if x is None else "< 0.001" if x < 0.0005 else f"{x:.3f}"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def family(f, what):
    rows = [[NAMES[r["condition"]], f"{num(r['mean_wait_x'], 3, False)}", f"{num(r['mean_wait_y'], 3, False)}", f"{num(r['d'])} {ci(r['ci95'])}", f"{r['wins']}/{r['ties']}/{r['losses']}",
             p(r["p"]), p(r["holm"]), num(r.get("minimum_detectable"), 1, False), f"{num(r['change_of_means_pct'])} {ci(r['change_ci95'])}"] for r in f["rows"]]
    return f"{what} ({f['tests']} tests in the Holm family).\n\n" + table(
        ["Condition", "Wait X, s", "Wait Y, s", "d(X − Y), points [95% CI]", "X shorter/equal/longer", "Wilcoxon p", "Holm p", "Minimum detectable, points", "Change of the mean wait, % [95% CI]"], rows)


def campaign_a(r):
    F, out = r["families"], ["# Part 1. Experiment A: what the closed-loop benefit is due to\n"]
    out.append(f"{r['runs']} stored runs of 60 simulated min (all arms, one code version, one machine). d(X − Y) = 100 × (wait X − wait Y) / wait of the controller without a forecast at 20 s, per run; "
               "negative = X waits less. 15 paired runs per condition; exact Wilcoxon signed-rank; 95% intervals from 10,000 resamples of the seeds within demand scenarios, widened for the five seeds. "
               f"Rows with loop faults compare with the run on intact loops for controllers that never read the loops.\n\nVehicles that could not enter the network by the end of a run: {r['cars_never_inserted']['runs_with_any']} of {r['runs']} runs had any, at most {r['cars_never_inserted']['most_in_one_run']}.\n")
    out.append("## F1. Primary question: projection (X) against the multi-layout model (Y), both without the online check\n")
    out.append(family(F["primary_projection_vs_compact"], "Projection minus multi-layout model; positive = the learned model waits less"))
    c = r["primary_counts"]
    out.append(f"Counts after Holm: multi-layout model better on {c['compact_better']} of {c['of']}, projection better on {c['projection_better']}, equivalent within ±3 points on {c['equivalent']}. Rule reached: {r['primary_rule']}.\n")
    out.append(family(F["projection_vs_compact_turning"], "The same on the five conditions with turning traffic"))
    out.append("## F2. Planning horizon\n")
    out += [family(F["horizon_none"], "No forecast: 25 s minus 20 s"), family(F["horizon_matched_compact"], "Multi-layout model minus no forecast, both at 25 s"),
            family(F["horizon_matched_compact_turning_and_faults"], "The same with loop faults and turning traffic"), family(F["equal_horizon_20"], "Multi-layout model at 20 s minus no forecast at 20 s"),
            family(F["horizon_matched_projection"], "Projection minus no forecast, both at 25 s")]
    out.append("Share of the multi-layout model's gain that the 25 s horizon alone gives: " + "; ".join(f"{NAMES[k]} {100 * v:.0f}%" for k, v in r["horizon_share"].items()) + ".\n")
    out.append("## F3. Every forecast against no forecast at 20 s\n")
    for a in ("compact/h25/w0.5", "projection/h25/w0.5", "recent/h25/w0.5", "stock/h25/w0.5", "ridge/h25/w0.5", "positions/h25/w1", "positions/h25/w0.5"):
        out.append(family(F[f"{a} vs none/h20"], f"{ARMS[a]} minus no forecast (20 s)"))
    out.append("## F4. Simple forecasts against the multi-layout model\n")
    for k, a in (("recent", "Recent average"), ("stock", "Vehicle-count balance"), ("ridge", "Ridge regression")):
        out.append(family(F[f"{k}_vs_compact"], f"{a} minus multi-layout model"))
    out.append("## F5. Online check (threshold 2.0) and forecast weight\n")
    out += [family(F["check"], "Multi-layout model with check minus without"), family(F["projection_weight"], "Projection at weight 1 minus weight 0.5")]
    out.append("## F6. Tuning of every arm on seeds 101 to 103 (moderate and heavy demand, reference arterial)\n")
    out.append(table(["Arm", "Best setting", "Mean waits of the settings, s"], [[k, v["best"], "; ".join(f"{a.split('/', 1)[1]}: {w:.3f}" for a, w in v["mean_waits"].items())] for k, v in r["tuning"].items()]))
    out.append("Every best setting equals the one used above, so the tuned comparisons on the seven streets are those of F1 and F3.\n" if [v["best"] for v in r["tuning"].values()] == ["none/h20", "compact/h25/w0.5", "projection/h25/w0.5", "positions/h25/w0.5"] else "")
    out.append("## F7. The controller without a forecast (20 s) against standard controllers\n")
    for a in ("pressure", "actuated", "maxpressure_cars", "greenwave", "fixed"):
        out.append(family(F[f"none_vs_{a}"], f"No forecast (X) minus {ARMS[a].lower() if a != 'actuated' else ARMS[a]} (Y)"))
    out.append(family({"tests": F["none_vs_best_plan"]["tests"], "rows": F["none_vs_best_plan"]["rows"]}, "No forecast (X) minus the best of 24 fixed-time plans tuned on each street (Y)"))
    out.append("Best plans (cycle-arterial share-offsets): " + "; ".join(f"{NAMES[k]} {v['best'][5:]}" for k, v in r["plans"].items()) + ".\n")
    x = load("exploratory_pressure.json")
    if x:
        out.append("**Not in the protocol** (added because the pressure rule turned out to beat the look-ahead controller without a forecast on several streets):\n")
        for name, f in x.items():
            out.append(family(f, f"{ARMS[name]} minus pressure rule"))
    out.append("## F8. Forecast accuracy against waiting (forecasts built from the true traffic, with known errors)\n")
    out.append(table(["Street", "Slope, points per vehicle of error over 20 s [95% CI]", "Multi-layout model's error", "Range of errors", "Reaches 0.3 vehicles below and above the model"],
                     [[NAMES[o["street"]], f"{num(o['slope_points_per_car'], 2)} {ci(o['ci95'], 2)}", num(o["compact_error"], 2, False), f"{o['span'][0]:.2f} to {o['span'][1]:.2f}", "yes" if o["informative"] else "no"]
                      for o in r["accuracy_against_waiting"] if o["oracle"] == "replay"]))
    label = {"exact": "Near-perfect", "jitter5": "Arrival times shifted at random, SD 5 s", "jitter10": "SD 10 s", "jitter20": "SD 20 s", "swap25": "25% of vehicles replaced", "swap50": "50% replaced",
             "bias08": "20% too few", "bias12": "20% too many", "late1": "5 s late", "early1": "5 s early"}
    o = {x["street"]: x["variants"] for x in r["accuracy_against_waiting"] if x["oracle"] == "replay"}
    out.append(table(["Forecast from the true traffic"] + [f"{NAMES[s]}: error; d against no forecast" for s in o],
                     [[label[v]] + [f"{o[s][f'replay-{v}/h25/w0.5']['error']:.2f}; {num(o[s][f'replay-{v}/h25/w0.5']['d'])}" for s in o] for v in label]))
    if x and "near_perfect" in (load("exploratory_replay.json") or {}):
        e = load("exploratory_replay.json")
        out.append("Near-perfect forecast minus multi-layout model (not in the protocol): " + "; ".join(f"{NAMES[c]} {num(v['d'])} {ci(v['ci95'])}, p {p(v['p'])}" for c, v in e["near_perfect"].items()) + ".\n")
        out.append("By forecast weight on the reference arterial, d against no forecast: " + "; ".join(f"{label[k].lower()} " + ", ".join(f"{w}: {num(v)}" for w, v in d.items()) for k, d in e["weights"].items()) + ".\n")
    out.append("## F9. Other measures (means over the 15 runs; per-trip values cover finished trips)\n")
    M = r["measures"]
    for a in ("none/h20", "compact/h25/w0.5", "projection/h25/w0.5"):
        out.append(f"{ARMS[a]}:\n\n" + table(["Condition", "Wait (SD), s", "Time lost per trip, s", "95th percentile, s", "Stops per trip", "Delay of all vehicles, h", "Unfinished trips", "Never entered", "Forecast error 20 s", "Bias", "Degree of saturation, arterial / cross street (max)"],
            [[NAMES[c], f"{m['wait']:.3f} ({m['wait_sd']:.3f})", num(m["time_loss"], 1, False), num(m["time_loss_p95"], 1, False), num(m["stops"], 2, False), num(m["total_delay_h"], 2, False), num(m["unfinished"], 1, False),
              num(m["never_inserted"], 1, False), num(m["forecast_error_20s"], 3, False), num(m["forecast_bias_20s"], 2), f"{num(m['saturation_arterial_max'], 2, False)} / {num(m['saturation_cross_max'], 2, False)}"] for c, m in M[a].items()]))
    return out


def seeds(r):
    out = ["# Part 2. Experiment E5: five training seeds per model type\n",
           "Change = 100 × (mean wait / mean wait of no forecast at 20 s − 1) over the 15 paired runs, for each training seed. Differences between types: Welch's t-test, 5 against 5 seeds, Holm within each table. Positive difference = the first type waits longer.\n"]
    title = {"general": "Multi-layout, no check", "general+check": "Multi-layout, with check", "single": "Single-street, no check", "single+check": "Single-street, with check", "notime": "Without the travel-time input, no check",
             "turns+check": "Turning-traffic model, with check", "turnsnoside+check": "Turning-traffic model without input 9, with check"}
    for k, rows in r["levels"].items():
        out.append(f"## {title[k]}\n\n" + table(["Condition", "Mean change over seeds, %", "SD between seeds", "95% CI over seeds", "95% CI, seeds and runs resampled", "p", "Holm p", "The five seeds"],
                   [[NAMES[x["condition"]], num(x["mean"]), num(x["seed_sd"], 2, False), ci(x["ci95_seeds"]), ci(x["ci95_hierarchical"]), p(x["p"]), p(x["holm"]), ", ".join(num(v) for v in x["by_seed"])] for x in rows]))
    names = {"many_layouts_minus_one_street": "Multi-layout minus single-street (no check)", "with_minus_without_travel_time": "With minus without the travel-time input (no check)",
             "turning_minus_general_model": "Turning-traffic model minus multi-layout model (both with check)", "turning_model_with_minus_without_input9": "Turning-traffic model with minus without input 9 (with check)"}
    for k, rows in r["between"].items():
        out.append(f"## {names[k]}\n\n" + table(["Condition", "Difference, points", "95% CI", "90% CI", "p", "Holm p", "Within ±3 points", "Minimum detectable"],
                   [[NAMES[x["condition"]], num(x["difference"]), ci(x["ci95"]), ci(x["ci90"]), p(x["p"]), p(x["holm"]), "yes" if x["equivalent_within_3"] else "no", num(x["minimum_detectable"], 1, False)] for x in rows]))
    for k, rows in r["check"].items():
        out.append(f"## Effect of the online check on the {'multi-layout' if k == 'general' else 'single-street'} models (with minus without, same model)\n\n" + table(
            ["Condition", "Effect, points", "95% CI over seeds", "p", "Holm p", "Share of time the forecast was off, by seed, %"],
            [[NAMES[x["condition"]], num(x["effect"]), ci(x["ci95"]), p(x["p"]), p(x["holm"]), ", ".join(f"{100 * v:.1f}" for v in x["off_share"])] for x in rows]))
    out.append("## Stored model beside the new seeds (no check), change in %\n\n" + "; ".join(f"{NAMES[c]} {num(v)}" for c, v in r["stored_model"].items()) + ".\n")
    out.append("## Forecast error over 20 s inside the loop, by training seed\n\n" + "\n".join(f"- {k}: " + "; ".join(f"{NAMES[c]} " + ", ".join(f"{v:.3f}" for v in vs) for c, vs in d.items()) for k, d in r["forecast_error_in_the_loop"].items()) + "\n")
    return out


def heldout(r):
    label = {"compact": "Multi-layout model", "ridge": "Ridge regression", "projection": "Projection (travel time of each approach)", "pooled_shift": "Shift reference (one lag)", "stock": "Vehicle-count balance", "recent": "Recent average", "last_bin": "Last bin",
             "stored_single": "Single-street model", "stored_notime": "No-travel-time variant", "stored_turns": "Turning-traffic model", "stored_turnsnoside": "Turning-traffic model without input 9"}
    for s in ("123M", "209M", "28M", "5M"):
        for v in ("mean", "median"):
            label[f"timestral-{s}-far-{v}"] = f"Timestral {s}, upstream counts, {v}"
    for v in ("mean", "median"):
        label[f"timestral-28M-none-{v}"] = f"Timestral 28M, no covariate, {v}"
    q, out = r["primary"], ["# Part 3. Experiment E1: accuracy on hours and streets that steered neither model\n"]
    out.append("Mean absolute error in vehicles per approach; one window per approach and minute. Hours are the resampling unit. Streets: hours of the controller without a forecast, recorded in this campaign.\n")
    out.append(f"**Primary (36 test hours, one test):** multi-layout model {q['compact']:.4f}, Timestral 123M {q['timestral_123M']:.4f}, difference {num(q['difference'], 4)} {ci(q['ci95'], 4)}; the multi-layout model was more accurate in {q['hours_compact_better']} of {q['hours']} hours. "
               f"Windows with at least 30 min of history: {q['warm']['compact']:.4f} against {q['warm']['timestral_123M']:.4f}, difference {num(q['warm']['difference'], 4)} {ci(q['warm']['ci95'], 4)}.\n")
    if "compact_minus_ridge" in r:
        out.append(f"Multi-layout model minus ridge regression on the same hours: {num(r['compact_minus_ridge']['difference'], 4)} {ci(r['compact_minus_ridge']['ci95'], 4)}.\n")
    out.append("## Streets and faults: multi-layout model minus Timestral 123M, next 20 s\n\n" + table(["Condition", "Multi-layout model", "Timestral 123M", "Difference [95% CI]", "Hours with the multi-layout model better (of 15)", "Holm p", "Windows with 30 min of history: difference [95% CI]"],
               [[NAMES[x["dataset"]], f"{x['compact']:.4f}", f"{x['timestral_123M']:.4f}", f"{num(x['difference'], 4)} {ci(x['ci95'], 4)}", x["hours_compact_better"], p(x["holm"]), f"{num(x['warm']['difference'], 4)} {ci(x['warm']['ci95'], 4)}"] for x in r["secondary"]]))
    g = r["table"]["general"]
    out.append(f"## All forecasters on the 36 test hours ({g['windows']:,} windows; pooled lag {g['pooled_lag']} bins)\n\n" + table(["Forecaster", "Per 5-s bin", "Next 10 s", "Next 20 s [95% CI]", "Next 30 s", "Next 20 s minus multi-layout model [95% CI]"],
               [[label[k], f"{v['per_bin']:.4f}", f"{v['next_10s']:.4f}", f"{v['next_20s']:.4f} {ci(v['ci95'], 4, False)}", f"{v['next_30s']:.4f}", "–" if k == "compact" else f"{num(v['minus_compact'], 4)} {ci(v['minus_compact_ci95'], 4)}"]
                for k in label for v in [g.get(k)] if v]))
    streets = [c for c in ORDER if c in r["table"] and c != "general"]
    out.append("## Next 20 s on every street and fault condition\n\n" + table(["Forecaster"] + [NAMES[c] for c in streets], [[label[k]] + [f"{r['table'][c][k]['next_20s']:.3f}" if k in r["table"][c] else "–" for c in streets] for k in label if any(k in r["table"][c] for c in streets)]))
    if "e5_models_test_hours" in r:
        out.append("## Models of E5 on the 36 test hours, next 20 s\n\n" + "\n".join(f"- {k}: " + (f"mean {v['mean']:.4f}, SD {v['sd']:.4f} over seeds ({', '.join(f'{x:.4f}' for x in v['next_20s'])})" if "mean" in v else f"{num(v['difference'], 4)} {ci(v['ci95'], 4)}, p {p(v['p'])}") for k, v in r["e5_models_test_hours"].items()) + "\n")
    out.append("## Timestral's quantiles and speed (graphics card, shared with other work, so the times are upper bounds)\n\n" + table(["Setting", "CRPS per bin", "Coverage of the 10-90% interval", "ms per window"],
               [[k[:-5], f"{g['probabilistic'][k]:.4f}", f"{100 * g['probabilistic'][k[:-5] + '|coverage80']:.1f}%", f"{g['probabilistic'][k[:-5] + '|ms']:.2f}"] for k in g.get("probabilistic", {}) if k.endswith("|crps")]))
    return out


def loop(r):
    name = {"timestral-123M+check/h25/w0.5": "Timestral 123M with check", "timestral-123M/h25/w0.5": "Timestral 123M without check", "timestral-28M+check/h25/w0.5": "Timestral 28M with check", "timestral-5M+check/h25/w0.5": "Timestral 5M with check",
            "timestral-123M+check/h25/w1": "Timestral 123M with check, weight 1", "timestral-123M-median+check/h25/w0.5": "Timestral 123M with check, median", "cityft+check/h25/w0.5": "City-network model, fine-tuned", "cityscratch+check/h25/w0.5": "City-network model, from scratch", **ARMS}
    def rows(fam):
        return table(["X", "Y", "Network", "Runs", "Wait X, s", "Wait Y, s", "d(X − Y), points [95% CI]", "90% CI", "Within ±3 points", "X shorter/longer", "p", "Holm p", "Minimum detectable"],
                     [[name[x["x"]], name[x["y"]], NAMES[x["network"]], x["n"], f"{x['mean_wait_x']:.3f}", f"{x['mean_wait_y']:.3f}", f"{num(x['d'])} {ci(x['ci95'])}", ci(x["ci90"]), "yes" if x["equivalent_within_3"] else "no", f"{x['wins']}/{x['losses']}", p(x["p"]), p(x["holm"]), num(x["minimum_detectable"], 1, False)] for x in fam])
    out = ["# Part 4. Experiment E4: Timestral inside the controller\n", "Paired runs; d = 100 × (wait X − wait Y) / wait of no forecast at 20 s. Street networks on the static base programme, the city network on the actuated one. Timestral: upstream counts as covariate, up to 720 bins of history, fixed model versions, graphics card.\n"]
    out.append("## Link to the October 2026 runs (reference arterial, actuated base, seeds 1 to 5)\n\n" + table(["Arm", "New means (moderate, heavy, rush), s", "Stored means, s", "Within 3 × SD / √5"], [[name[k], ", ".join(f"{x:.3f}" for x in v["new"]), ", ".join(f"{x:.2f}" for x in v["stored"]), "yes" if v["within_rule"] else "no"] for k, v in r["anchor"].items()]))
    for k, title in (("primary", "Primary: Timestral 123M against the multi-layout model, both with check (4 tests)"), ("secondary", "Secondary family (21 tests)"), ("compact_vs_none", "Multi-layout model with check against no forecast"),
                     ("check_on_compact", "Multi-layout model with against without check"), ("city_adapted_vs_compact", "City-network models against the multi-layout model")):
        out.append(f"## {title}\n\n" + rows(r[k]))
    out.append("Comparisons that could not be made: " + ", ".join(f"{k} {v}" for k, v in r["missing_comparisons"].items()) + ".\n")
    M = r["measures"]
    out.append("## Forecast error inside the loop (next 20 s), share of time the check switched the forecast off, and forecasting time per simulated hour\n\n" + table(["Arm", "Network", "Error", "Off, %", "Forecasting, s"],
               [[name.get(a, a), NAMES[n], num(v, 3, False), num(None if M.get(a + "|check_off", {}).get(n) is None else 100 * M[a + "|check_off"][n], 1, False), num(M.get(a + "|forecast_seconds", {}).get(n), 1, False)] for a, d in M.items() if "|" not in a for n, v in d.items()]))
    return out


def main():
    out = ["# Experimental log F: the Vast.ai campaign of 2026-12-17\n", "Generated by `analysis/campaign_a/make_log.py`; do not edit by hand. Protocol, code review and deviations: `experiments/CAMPAIGN_A.md`. All closed-loop runs, baselines included, were made with one code version on one rented machine "
           "(64 threads of an AMD EPYC 7V13, RTX 5070 Ti; SUMO 1.24.0 through libsumo, Python 3.12.3, PyTorch 2.11.0). Six runs through both SUMO interfaces gave identical waits, and runs without turning traffic or missed counts reproduce the values stored on the workstation to the last digit.\n"]
    for name, part in (("campaign_a.json", campaign_a), ("e5.json", seeds), ("e1.json", heldout), ("e4.json", loop)):
        r = load(name)
        out += part(r) if r else [f"*{name} does not exist yet.*\n"]
    path = os.path.join(ROOT, "raw_materials", "experimental_log_F_vast_campaign.md")
    open(path, "w", encoding="utf-8").write("\n".join(out))
    print(path, len("\n".join(out)), "characters")


if __name__ == "__main__":
    main()

"""
Rows of the short paper's tables (manuscript_short/src/tables/*.md) and the log of every number used in its text
(raw_materials/experimental_log_H_campaign_b.md), from the result files. Nothing is typed by hand.

    python make_tables_b.py <folder with the runs and arms.json> <campaign_b.json> [<tune.jsonl> <tune_fm.jsonl> <cityartery.json> <extra.json>]
    TRIAL_OUT=<folder>: write tables, log and by_demand.json there instead (trials on invented runs)

Numbers marked "descriptive" are computed here with the method of stats_b.py but are not among the comparisons fixed beforehand.
"""
import collections
import json
import os
import sys

import numpy as np

import stats_b as s

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TRIAL = os.environ.get("TRIAL_OUT")
OUT = os.path.join(TRIAL, "tables") if TRIAL else os.path.join(ROOT, "manuscript_short", "src", "tables")
LOG = os.path.join(TRIAL, "log.md") if TRIAL else os.path.join(ROOT, "raw_materials", "experimental_log_H_campaign_b.md")
SIDE = TRIAL or os.path.join(HERE, "results")
STREET = {"base": "Reference", "short": "150 m", "long": "400 m", "slow": "30 km/h", "fast": "70 km/h", "mixed": "Uneven", "six": "Six signals", "miss20": "Loops miss 20% of vehicles", "far_dead": "Upstream loops dead",
          "turns20": "Reference, 20% turning", "mixed_turns": "Uneven, 20% turning", "cross1_turns": "One-lane cross streets, 20% turning", "wide_turns": "Three-lane main street, 20% turning"}
ARM = {"none": "None", "recent": "Recent average", "projection": "Projection", "dispersed": "Dispersed projection", "shared": "Shared plans", "ridge": "Linear model", "compact": "Transformer", "truth": "True positions", "foundation": "Timestral", "chronos2": "Chronos-2"}
M = "−"
LABEL = {"original controller, none, minus corrected without a forecast": "Earlier controller without a forecast, minus the corrected one without a forecast",
         "original controller, projection, minus corrected without a forecast": "Earlier controller with the projection, minus the corrected one without a forecast",
         "original controller, compact, minus corrected without a forecast": "Earlier controller with the transformer, minus the corrected one without a forecast",
         "original controller, positions, minus corrected without a forecast": "Earlier controller with true positions at half weight, minus the corrected one without a forecast",
         "original controller: trained model minus projection": "Earlier controller: transformer minus projection",
         "schedule-driven: projection minus none": "Schedule-driven control: projection minus no forecast", "schedule-driven: shared minus none": "Schedule-driven control: shared plans minus no forecast",
         "schedule-driven: compact minus none": "Schedule-driven control: transformer minus no forecast",
         "schedule-driven minus look-ahead, both without a forecast": "Schedule-driven control minus look-ahead controller, both without a forecast"}


def num(x, d=1, sign=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    t = f"{abs(x):.{d}f}"
    if float(t) == 0:
        return t
    return (M if x < 0 else "+" if sign else "") + t


def ci(v, d=1):
    return f"[{num(v[0], d)}, {num(v[1], d)}]"


def pval(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def write(name, head, rows):
    os.makedirs(OUT, exist_ok=True)
    text = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)
    open(os.path.join(OUT, f"{name}.md"), "w", encoding="utf-8").write(text + "\n")
    print(f"{name}: {len(rows)} rows x {len(head)} columns")


def main(folder, result, tune=None, tune_fm=None, real=None, extra=None):
    A, R = json.load(open(os.path.join(folder, "arms.json"))), json.load(open(result, encoding="utf-8"))
    F = lambda n: s.read(os.path.join(folder, n + ".jsonl"))
    runs, none, S, L, log = F("main"), A["none"], A["streets"], s.LOADS, []
    say = lambda *x: log.append(" ".join(map(str, x)))
    by = lambda rows, key: {r[key]: r for r in rows}
    lv = R["levels"]

    def stand(arm, ref=None, loads=L, data=None):
        """the same comparison with the time standing still per trip instead of the delay (descriptive)"""
        data, ref = data or runs, ref or none
        return s.summary(s.cells(data, arm, ref, none, S, loads, value=lambda r: s.delay(r, what="stopped")))

    # ---- Table: every forecast against none, overall and by demand level (the by-demand values of all arms are descriptive)
    AG, rows, desc = by(R["against_none"], "name"), [], {}
    for k in ("none", "recent", "dispersed", "projection", "shared", "ridge", "compact", "truth"):
        arm = A[k]; d = {l: s.summary(s.cells(runs, arm, none, none, S, [l])) for l in L} if k != "none" else {}
        desc[k] = d; n = sum(1 for q in runs if q[0] == arm)
        delay = lv[arm]["delay"]; err = [r["forecast_error"]["next_20s"] for q, r in runs.items() if q[0] == arm and r.get("forecast_error")]
        if k == "none":
            rows.append([ARM[k], f"{delay:.1f}", "reference", "", *[f"{lv[arm]['by_load'][l]:.1f} s" for l in L], "reference", "–"])
        else:
            a = AG[k]; st = stand(arm); rows.append([ARM[k], f"{delay:.1f}", f"{num(a['d'])} {ci(a['ci95'])}", pval(a["holm"]), *[num(d[l]["d"]) for l in L], f"{num(st['d'])} {ci(st['ci95'])}", f"{np.mean(err):.2f}" if err else "–"])
            say(f"- {ARM[k]} minus none: {a['d']:+.2f} {np.round(a['ci95'], 2).tolist()} Holm {a['holm']:.4f}, {a['runs']} runs, better in {a['better']}, worse in {a['worse']}; by demand", {l: [round(d[l]['d'], 2), np.round(d[l]['ci95'], 2).tolist()] for l in L}, "; error next 20 s", round(float(np.mean(err)), 3) if err else None)
    write("forecasts", ["Forecast", "Delay (s)", "Against none, points [95% CI]", "Holm p", "40%", "55%", "70%", "85%", "100%", "Standing still, points [95% CI]", "Error, next 20 s"], rows)
    json.dump({k: {l: {"d": v["d"], "ci95": v["ci95"]} for l, v in d.items()} for k, d in desc.items()}, open(os.path.join(SIDE, "by_demand.json"), "w"), indent=1)
    say("- delay without a forecast by demand (s):", {l: round(float(np.mean([s.delay(r) for q, r in runs.items() if q[0] == none and q[2] == l])), 2) for l in L}, "; main-street and cross-street delay:", {k: (round(v["main"], 1), round(v["cross"], 1)) for k, v in lv.items() if isinstance(v, dict)})
    say("- other measures (runs that all eight arms have):", {k: {m: round(v[m], 3) for m in ("delay", "p95", "stops", "stopped", "not_entered")} for k, v in lv.items() if isinstance(v, dict)})

    # ---- Table: what training adds
    rows, P, BL = [], R["primary"], R["by_load"]
    for r in P + R["others"]:
        name = r["name"].replace("trained model minus projection", "Transformer minus projection").replace("trained model minus shared", "Transformer minus shared plans").replace("shared minus projection", "Shared plans minus projection").replace("ridge minus compact", "Linear model minus transformer").replace("truth minus compact", "True positions minus transformer").replace("dispersed minus projection", "Dispersed minus plain projection")
        k = r["name"].split()[-1] if r in P else None
        byload = [next(q for q in BL if q["name"] == k and q["load"] == l) for l in L] if k else [s.summary(s.cells(runs, r["x"], r["y"], none, S, [l])) for l in L]
        rows.append([name, f"{num(r['d'])} {ci(r['ci95'])}", ci(r["ci95_over_streets"]), pval(r["holm"]), "yes" if r["equivalent"] else "no",
                     *[num(q["d"]) for q in byload]])
        if k:
            say(f"- by demand, Holm p < 0.05 among the ten tests: {name}:", [q["load"] for q in byload if q["holm"] < 0.05])
        say(f"- {name}: {r['d']:+.2f} {np.round(r['ci95'], 2).tolist()}, 90% {np.round(r['ci90'], 2).tolist()}, over streets {np.round(r['ci95_over_streets'], 2).tolist()}, Holm {r['holm']:.4f}, better {r['better']} worse {r['worse']} of {r['runs']}, equivalent {r['equivalent']}; by demand",
            [(q.get("load", l), round(q["d"], 2), np.round(q["ci95"], 2).tolist(), round(q.get("holm", float('nan')), 4)) for q, l in zip(byload, L)], "; by street", {STREET[c]: round(v, 2) for c, v in r["street_means"].items()})
    write("training", ["Comparison", "All, points [95% CI]", "95% CI over streets", "Holm p", "Within ±2", "40%", "55%", "70%", "85%", "100%"], rows)
    say("- by street (Holm over 14):", [(q["name"], STREET[q["street"]], round(q["d"], 2), np.round(q["ci95"], 2).tolist(), round(q["holm"], 4)) for q in R["by_street"]])
    say("- benefit against none by demand (Holm over 20):", [(q["name"], q["load"], round(q["d"], 2), np.round(q["ci95"], 2).tolist(), round(q["holm"], 4)) for q in R["none_by_load"]])
    say("- re-trained models:", [(q["y"], round(q["d"], 2), round(q["sd"], 2), np.round(q["ci95"], 2).tolist(), {m.split("/")[0]: round(v, 2) for m, v in q["models"].items()}) for q in R["re_trained"] if q])

    # ---- Table: foundation models. Timestral: planned test at 55 and 85% (R["foundation"]), the same arms at 70 and 100% added afterwards (fm_more).
    #      Chronos-2: planned in CAMPAIGN_B.md section 10, all four levels, Holm over its five comparisons (computed here with the functions of stats_b)
    if R.get("foundation"):
        fm = F("fm"); FS = A["fm_streets"]; more = {**fm, **F("fm_more")}; c2 = F("fm_c2"); allr = {**more, **c2}
        FL = [l for l in ("w55", "w70", "w85", "w100") if any(q[2] == l and q[0] == A["foundation"] for q in more)]
        name = {"none": "none", "projection": "projection", "shared": "shared plans", "compact": "transformer", "foundation": "Timestral"}
        rows, R["chronos2"] = [], None
        for k in ("none", "projection", "shared", "compact"):
            r = next(q for q in R["foundation"] if q["name"].endswith(" " + k)); y = A[k] if k != "none" else none
            per = [num(s.summary(s.cells(more, A["foundation"], y, none, FS, [l]))["d"]) + ("†" if l in ("w70", "w100") else "") for l in FL]
            rows.append([f"Timestral minus {name[k]}", "55, 85%", f"{num(r['d'])} {ci(r['ci95'])}", pval(r["holm"]), "yes" if r["equivalent"] else "no", *per])
            say(f"- foundation model (Timestral) minus {k}, planned (55, 85%): {r['d']:+.2f} {np.round(r['ci95'], 2).tolist()} 90% {np.round(r['ci90'], 2).tolist()} Holm {r['holm']:.4f} equivalent {r['equivalent']} runs {r['runs']}; by level incl. added", dict(zip(FL, per)))
            if len(FL) > 2:
                q = s.summary(s.cells(more, A["foundation"], y, none, FS, FL)); say(f"- (added, not planned) Timestral minus {k} over all four levels: {q['d']:+.2f} {np.round(q['ci95'], 2).tolist()} 90% {np.round(q['ci90'], 2).tolist()} equivalent {q['equivalent']}")
        if c2 and A.get("chronos2"):
            fam = s.family([s.compare(allr, A["chronos2"], A[k] if k != "none" else none, none, FS, FL, name=f"Chronos-2 minus {name[k]}") for k in ("none", "projection", "shared", "compact", "foundation")])
            R["chronos2"] = fam
            for r in fam:
                per = [num(s.summary(s.cells(allr, A["chronos2"], r["y"], none, FS, [l]))["d"]) for l in FL]
                rows.append([r["name"], "all four", f"{num(r['d'])} {ci(r['ci95'])}", pval(r["holm"]), "yes" if r["equivalent"] else "no", *per])
                say(f"- {r['name']} (planned, section 10): {r['d']:+.2f} {np.round(r['ci95'], 2).tolist()} 90% {np.round(r['ci90'], 2).tolist()} Holm {r['holm']:.4f} equivalent {r['equivalent']} runs {r['runs']} better {r['better']} worse {r['worse']}; by level", dict(zip(FL, per)), "; by street", {c: round(v, 2) for c, v in r["street_means"].items()})
            json.dump(fam, open(os.path.join(SIDE, "chronos2.json"), "w"), indent=1)
        write("foundation", ["Comparison", "Levels tested", "Points [95% CI]", "Holm p", "Within ±2"] + [l[1:] + "%" for l in FL], rows)
        err = {k: {l: round(float(np.mean([r["forecast_error"]["next_20s"] for q, r in allr.items() if q[0] == a and q[2] == l and r.get("forecast_error")])), 2) for l in FL if any(q[0] == a and q[2] == l for q in allr)}
               for k, a in (("projection", A["projection"]), ("shared", A["shared"]), ("compact", A["compact"]), ("Timestral", A["foundation"]), ("Chronos-2", A.get("chronos2")))}
        say("- errors over the next 20 s inside the loop in the two-hour runs, by level:", err)
        for k in ("projection", "shared", "compact", "foundation") + (("chronos2",) if c2 and A.get("chronos2") else ()):
            q = s.summary(s.cells(allr, A[k], none, none, FS, FL)); say(f"- (descriptive) two-hour runs, {k} minus none over {FL}: {q['d']:+.2f} {np.round(q['ci95'], 2).tolist()}; by level", {l: round(s.summary(s.cells(allr, A[k], none, none, FS, [l]))["d"], 2) for l in FL})
        if c2 and A.get("chronos2"):
            for k in ("foundation", "chronos2"):
                q = s.summary(s.cells(allr, A[k], A["shared"], none, FS, FL, value=lambda r: s.delay(r, what="stopped"))); say(f"- (descriptive) standing time: {k} minus shared plans {q['d']:+.2f} {np.round(q['ci95'], 2).tolist()}")
            secs = [r.get("seconds", 0) for q, r in c2.items() if q[0] == A["chronos2"]]; say(f"- Chronos-2 runs: {len(secs)}, median {np.median(secs):.0f} s of computing per two-hour run")
        say("- vehicles that never entered in the two-hour runs, by level:", {l: int(sum(r["after"]["all"]["vehicles"] - r["after"]["all"]["entered"] for q, r in allr.items() if q[2] == l)) for l in FL})

    # ---- Table: special cases
    cases, rows, C = F("cases"), [], R["cases"]
    for c, loads in A["cases"].items():
        g = lambda fam: next(q for q in C[fam] if q["case"] == c)
        lvl = R["cases_levels"][c]
        cell = lambda q, star=True: f"{num(q['d'])} {ci(q['ci95'])}" + ("*" if star and q["holm"] < 0.05 else "")
        rows.append([STREET[c], " and ".join(l[1:] + "%" for l in loads), f"{lvl[none]['delay']:.1f}", cell(g("projection - none")), cell(g("shared - none")), cell(g("compact - none")), cell(g("compact - projection")), cell(g("compact - shared"))])
        say(f"- {STREET[c]}:", {fam: (round(g(fam)["d"], 2), np.round(g(fam)["ci95"], 2).tolist(), round(g(fam)["holm"], 4), g(fam)["runs"]) for fam in C}, "levels", {k: round(v["delay"], 1) for k, v in lvl.items() if isinstance(v, dict)}, "errors", {k: v.get("error_20s") for k, v in lvl.items() if isinstance(v, dict)})
    write("cases", ["Case", "Demand", "Delay without a forecast (s)", "Projection minus none", "Shared plans minus none", "Transformer minus none", "Transformer minus projection", "Transformer minus shared plans"], rows)

    # ---- Table: standard control, delay by demand level
    st, both = F("standard_test"), {}
    for (a, c, l, k), r in st.items():
        both[(a.split(":")[0], c, l, k)] = r
    both.update(runs); SN = by(R["standard"], "name"); rows = []
    names = [("fixed", "Fixed-time, tuned"), ("coord", "Coordinated actuated, tuned"), ("act", "Actuated, tuned"), ("mp", "Max-pressure, tuned"), (none, "Look-ahead, no forecast"), (A["projection"], "Look-ahead, projection"), (A["shared"], "Look-ahead, shared plans"), (A["compact"], "Look-ahead, transformer")]
    keys = set.intersection(*[{q[1:] for q in both if q[0] == a} for a, _ in names])
    for a, label in names:
        d = [np.mean([s.delay(both[(a, *q)]) for q in keys if q[1] == l]) for l in L]
        r = SN.get(f"{a} minus look-ahead without a forecast") or (s.summary(s.cells({k: v for k, v in both.items() if k[1:] in keys}, a, none, none, S, L)) if a != none else None)
        rows.append([label, *[f"{x:.1f}" for x in d], f"{num(r['d'])} {ci(r['ci95'])}" if r else "reference", *[num(100 * (x / y - 1)) for x, y in zip(d, [np.mean([s.delay(both[(none, *q)]) for q in keys if q[1] == l]) for l in L])]])
        say(f"- {label}: delay by demand {[round(float(x), 1) for x in d]}" + (f"; against none {r['d']:+.2f} {np.round(r['ci95'], 2).tolist()} Holm {r.get('holm', float('nan')):.4f}" if r else ""))
    write("standard", ["Controller", "40%", "55%", "70%", "85%", "100%", "Against look-ahead without forecast, points [95% CI]", "40% ", "55% ", "70% ", "85% ", "100% "], rows)
    base = [np.mean([s.delay(both[(none, *q)]) for q in keys if q[1] == l]) for l in L]
    json.dump({k: {l: float(100 * (np.mean([s.delay(both[(a, *q)]) for q in keys if q[1] == l]) / b - 1)) for l, b in zip(L, base)} for k, a in (("fixed", "fixed"), ("coord", "coord"), ("act", "act"), ("mp", "mp"), ("model", A["compact"]), ("shared", A["shared"]), ("projection", A["projection"]))},
              open(os.path.join(SIDE, "standard_by_demand.json"), "w"), indent=1)
    say(f"- standard control: {len(keys)} runs per controller; best standard controller per cell:", collections.Counter(v[1] for v in R["standard_best"].values() if v))
    cell_best = {}
    for c in S:
        for l in L:
            ks = [q for q in keys if q[0] == c and q[1] == l]
            b = min(("fixed", "coord", "act", "mp"), key=lambda a: np.mean([s.delay(both[(a, *q)]) for q in ks])); cell_best[(c, l)] = b
    bestrun = {("best", c, l, k): both[(cell_best[(c, l)], c, l, k)] for (c, l, k) in keys}; bb = {**both, **bestrun}
    for a, label in ((none, "none"), (A["projection"], "projection"), (A["shared"], "shared"), (A["compact"], "transformer")):
        q = s.summary(s.cells(bb, a, "best", none, S, L)); say(f"- (descriptive) look-ahead with {label} minus the best standard controller of each cell (chosen on the test runs): {q['d']:+.2f} {np.round(q['ci95'], 2).tolist()}; by demand", {l: round(s.summary(s.cells(bb, a, 'best', none, S, [l]))['d'], 2) for l in L})

    # ---- Table: other controllers
    rows = []
    for r in R["original"] + R["schedule"]:
        rows.append([LABEL.get(r["name"], r["name"]), r["runs"], f"{num(r['d'])} {ci(r['ci95'])}", pval(r["holm"]), f"{r['better']} / {r['worse']}"])
        say(f"- {r['name']}: {r['d']:+.2f} {np.round(r['ci95'], 2).tolist()} Holm {r['holm']:.4f} runs {r['runs']}")
    write("controllers", ["Comparison", "Runs", "Points [95% CI]", "Holm p", "Runs better / worse"], rows)
    old, sch = {**runs, **F("original")}, {**runs, **F("schedule")}
    for label, data, arms in (("original controller", old, A["original"]), ("schedule-driven", sch, A["schedule"])):
        for k, a in arms.items():
            if k != "none":
                q = s.summary(s.cells(data, a, arms["none"], none, S, L)); say(f"- (descriptive) {label}: {k} minus its own none: {q['d']:+.2f} {np.round(q['ci95'], 2).tolist()}; by demand", {l: round(s.summary(s.cells(data, a, arms['none'], none, S, [l]))['d'], 2) for l in L})

    q = s.summary(s.cells(old, A["original"]["positions"], A["original"]["compact"], none, S, L)); say(f"- (descriptive) earlier controller: true positions minus transformer {q['d']:+.2f} {np.round(q['ci95'], 2).tolist()}")
    ten = {k: v for k, v in old.items() if k[3] <= 210}
    for k in ("projection", "compact"):
        q = s.summary(s.cells(ten, A[k], A["original"][k], none, S, L)); say(f"- (descriptive) corrected controller with {k} minus earlier controller with {k}: {q['d']:+.2f} {np.round(q['ci95'], 2).tolist()}")
    q = s.summary(s.cells(sch, A["schedule"]["compact"], A["schedule"]["shared"], none, S, L)); say(f"- (descriptive) schedule-driven: transformer minus shared plans {q['d']:+.2f} {np.round(q['ci95'], 2).tolist()}")
    for k in ("projection", "shared", "compact"):
        q = s.summary(s.cells({kk: v for kk, v in sch.items() if kk[3] <= 210}, A["schedule"][k], A[k], none, S, L)); say(f"- (descriptive) schedule-driven with {k} minus look-ahead with {k}: {q['d']:+.2f} {np.round(q['ci95'], 2).tolist()}")
    for a, label in ((A["compact"], "transformer"), (A["shared"], "shared plans"), (none, "no forecast")):
        say(f"- (descriptive) look-ahead with {label} against tuned fixed-time and coordinated plans, mean delay by demand in %:", {k: [round(float(100 * (np.mean([s.delay(both[(a, *q)]) for q in keys if q[1] == l]) / np.mean([s.delay(both[(k, *q)]) for q in keys if q[1] == l]) - 1)), 1) for l in L] for k in ("fixed", "coord")})
    say("- cycles of the fixed-time plans used, by demand:", {l: sorted(int(a.split(":")[1].split("-")[0]) for (a, c, ll, k) in st if ll == l and a.startswith("fixed") and k == 201) for l in L})

    # ---- Appendix: tuning
    if tune:
        cells = collections.defaultdict(dict)
        for line in open(tune, encoding="utf-8"):
            r = json.loads(line); cells[(r["condition"], r["scenario"], r["seed"])][r["arm"]] = r["after"]["all"]["delay"]
        ref, rows = "none/h20/w1/-", []
        val = lambda a: np.mean([100 * (c[a] / c[ref] - 1) for c in cells.values() if a in c and ref in c]) if any(a in c for c in cells.values()) else None
        heads = [f"{h} s, {w}" for h in (25, 40, 60) for w in ("0.5", "0.7", "1")]
        for k in ("none", "recent", "dispersed", "projection", "shared", "ridge", "compact", "truth"):
            row = [ARM[k]]
            for h, o in ((25, "aydt2"), (40, "aydt3"), (60, "aydt4")):
                for w in ("0.5", "0.7", "1"):
                    a = f"{k}/h{h}/w{w}/{o}"; v = val(a)
                    row.append("–" if v is None else (f"**{num(v)}**" if a == A[k] else num(v)))
            rows.append(row)
        write("tuning", ["Forecast"] + heads, rows); say(f"- tuning: {len(cells)} cells")
    if tune_fm and os.path.exists(tune_fm):
        cells = collections.defaultdict(dict)
        for line in open(tune_fm, encoding="utf-8"):
            r = json.loads(line); cells[(r["condition"], r["scenario"], r["seed"])][r["arm"]] = r["after"]["all"]["delay"]
        ref = "none/h40/w1/aydt3"; arms = sorted({a for c in cells.values() for a in c if a.startswith("timestral")})
        done = [k for k, c in cells.items() if all(a in c for a in arms)]
        say(f"- foundation model tuning: {len(done)} complete cells (seeds {sorted({k[2] for k in done})});", {a: round(float(np.mean([100 * (cells[k][a] / cells[k][ref] - 1) for k in done])), 2) for a in arms})

    # ---- Table: filmed traffic
    if real and os.path.exists(real):
        C = json.load(open(real, encoding="utf-8")); f = C["groups"]["primary_EW"]["forecasters"]; rows = []
        E = json.load(open(extra, encoding="utf-8"))["groups"]["primary_EW"] if extra and os.path.exists(extra) else None
        line = lambda label, v, n, planned="yes": [label, n, f"{v['next_20s_mae']:.2f} [{v['interval_95'][0]:.2f}, {v['interval_95'][1]:.2f}]", "reference" if label == "Projection" else f"{num(v['minus_projection'], 2)} [{num(v['minus_projection_interval_95'][0], 2)}, {num(v['minus_projection_interval_95'][1], 2)}]", planned]
        n = C["groups"]["primary_EW"]["windows"]
        for k, label in (("recent", "Recent average"), ("projection", "Projection"), ("ridge", "Linear model"), ("compact", "Transformer"), ("general_mean", "Five re-trained transformers, mean error"), ("timestral-123M-far-mean", "Timestral, all history (up to 13.5 min)")):
            v = dict(f[k]); v.setdefault("minus_projection", 0.0); v.setdefault("minus_projection_interval_95", [0.0, 0.0]); rows.append(line(label, v, n))
            say(f"- filmed traffic, {label}: {v['next_20s_mae']:.3f} {np.round(v['interval_95'], 3).tolist()}, minus projection {v['minus_projection']:+.3f} {np.round(v['minus_projection_interval_95'], 3).tolist()}; better than the projection in {v.get('share_windows_better_than_projection')}")
        if E:
            rows.append(line("Timestral, last 2 min only", E["all_origins"]["timestral-123M-far-ctx24-mean"], n, "no"))
            g = E["origins_t_ge_32"]; rows.append(line("Arrivals one cycle (160 s) earlier", g["seasonal_naive_32"], g["windows"], "no"))
            say("- filmed traffic, added afterwards:", {k: (round(v["next_20s_mae"], 3), np.round(v["interval_95"], 3).tolist()) for k, v in E["all_origins"].items() if isinstance(v, dict) and "ctx" in k}, "; on the", g["windows"], "windows with a cycle of history:",
                {k: round(v["next_20s_mae"], 3) for k, v in g.items() if isinstance(v, dict)}, "; by history bins:", {k: {a: round(b, 2) for a, b in v.items()} for k, v in E["by_history_bins"].items()})
        write("real", ["Forecast", "Windows", "Error, next 20 s [95% CI]", "Minus projection [95% CI]", "Planned"], rows)
        G = C["groups"]; say("- filmed traffic: arrivals in the next 20 s mean", round(G["primary_EW"]["truth_next_20s_mean"], 2), "sd", round(G["primary_EW"]["truth_next_20s_sd"], 2), "; blocks", G["primary_EW"]["blocks_160s"], "; per approach compact minus projection:",
            {a: (round(G[a]["forecasters"]["compact"]["minus_projection"], 3), np.round(G[a]["forecasters"]["compact"]["minus_projection_interval_95"], 3).tolist()) for a in ("E", "W", "S_exploratory")}, "; approaches", C["approaches"])
    open(LOG, "w", encoding="utf-8").write("# Experimental log H: campaign B, numbers behind the short paper\n\nGenerated by analysis/campaign_b/make_tables_b.py; do not edit by hand.\n\n" + "\n".join(log) + "\n")
    print(f"log: {len(log)} lines")


if __name__ == "__main__":
    main(*sys.argv[1:7])

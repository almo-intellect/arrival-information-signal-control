"""Figure 4. Information against policy by demand level on the 12 corridor networks (simulation, SUMO 1.24; Stage 2; seeds 301-310).

(a) Mean delay by demand level with P0 (no forecast, transformer, oracle) and P1 (no forecast, transformer, oracle, true positions):
    colour = information (style.C), line style = policy (style.LINESTYLE: P0 dashed, P1 solid).
(b) Shapley split of J(I, P1) - J(none, P0) into an information part and a policy part, for the transformer and the oracle, with
    seed-bootstrap 90% intervals.

Numbers: the repeated analysis (deviation 1), analysis/campaign_c/results/stage2_stats_dev1.json, which Table 4 also uses:
    (a) secondary.table['x40'..'x100']['P0|none' ...]['delay'] (mean over the runs that every arm of the table has in that level: the
        P0 arms without a forecast and with the transformer ran seeds 301-310 only, so every mean is over 12 networks x seeds 301-310 = 120 runs)
    (b) secondary.decomposition['x40'..'x100'].shapley[policy P1, info compact|oracle].information / .policy_part: .sec, .sec_ci90
        (each part mixes P0 and P1 arms, so it uses the seeds all four arms have: 301-310)
Checks printed and stored in figures/fig_c_info_policy.data.json:
    - the band values of the Shapley rows of manuscript_c/src/tables/s2_decomposition.md equal decomposition['40-70'|'85-100'] (3 decimals);
    - every plotted value equals its entry in manuscript_c/NUMBERS.md (S2.T.<level>.<policy>.<arm>, S2.D.<level>.shap.P1x<arm>);
    - J(I, P1) - J(none, P0) from panel (a) equals the Shapley total at every level (same runs).

    cd manuscript_c/figures/scripts && PYTHONDONTWRITEBYTECODE=1 python fig_c_info_policy.py
"""
import json
import re
from pathlib import Path

from style import apply, C, LINESTYLE, WIDTH, OUT_DIR, save

apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

FIG_ID = "fig_c_info_policy"
ROOT = Path(__file__).resolve().parents[3]          # paper-orchestra-run
SRC = "analysis/campaign_c/results/stage2_stats_dev1.json"
R = json.loads((ROOT / SRC).read_text(encoding="utf-8"))
TABLE4 = ROOT / "manuscript_c" / "src" / "tables" / "s2_decomposition.md"
LEDGER = ROOT / "manuscript_c" / "NUMBERS.md"

LEVELS = [40, 55, 70, 85, 100]
INFO = {"none": ("No forecast", C["none"]), "compact": ("Transformer", C["compact"]), "oracle": ("Rollout oracle", C["oracle"]),
        "truth": ("True positions", C["truth"])}
ARMS = [("P0", "none"), ("P0", "compact"), ("P0", "oracle"), ("P1", "none"), ("P1", "compact"), ("P1", "oracle"), ("P1", "truth")]
INK = "#333333"

T = R["secondary"]["table"]
D = R["secondary"]["decomposition"]
data = {"figure_id": FIG_ID,
        "what": "Information against policy by demand level, 12 corridor networks (simulation, SUMO 1.24; Stage 2; seeds 301-310); seconds per vehicle",
        "source": SRC,
        "seeds": "301-310 in both panels. P1 none/shared/compact/oracle and P0 oracle ran 301-320; P0 none, P0 compact and P1 truth ran 301-310 "
                 "(manuscript_c/tools/s2_seeds_by_arm.out). (a): secondary.table averages over the runs every arm of the table has (120 per level = "
                 "12 networks x 301-310). (b): each Shapley part combines P0 none, P0 I, P1 none and P1 I, so it uses their common seeds 301-310 "
                 "(120 runs per level).",
        "fields": {"a": "secondary.table[level][policy|info].delay (mean delay over the runs every arm of the table has: 12 networks x seeds 301-310)",
                   "b": "secondary.decomposition[level].shapley[P1 x info].information|policy_part .sec and .sec_ci90 (seed bootstrap within cells, 90%)"},
        "a": {}, "b": {}}

fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH["double"], 3.05), gridspec_kw={"wspace": 0.30})
fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.15)

# ------------------------------------------------------------------ (a) mean delay
for P, I in ARMS:
    key = f"{P}|{I}"
    ys = [T[f"x{l}"][key]["delay"] for l in LEVELS]
    runs = [T[f"x{l}"][key]["runs"] for l in LEVELS]
    ax.plot(LEVELS, ys, color=INFO[I][1], ls=LINESTYLE[P], lw=1.3, marker="o", ms=2.6, mec=INFO[I][1], zorder=3 if P == "P1" else 2)
    data["a"][key] = {"arm": T["x40"][key]["arm"], "delay": dict(zip(map(str, LEVELS), ys)), "runs": dict(zip(map(str, LEVELS), runs))}
# direct labels at the 100% end (ink text, thin leaders), spread apart where lines meet
NAME = {"none": "no forecast", "compact": "transformer", "oracle": "oracle", "truth": "true positions"}
ends = sorted(((T["x100"][f"{P}|{I}"]["delay"], P, I) for P, I in ARMS))
GAP = 6.6
pos = []
for y, _, _ in ends:
    pos.append(max(y, pos[-1] + GAP) if pos else y)
shift = sum(p - y for p, (y, _, _) in zip(pos, ends)) / len(ends)
pos = [p - shift for p in pos]
for p, (y, P, I) in zip(pos, ends):
    ax.plot([100.8, 104.2], [y, p], color="#9A9A9A", lw=0.5, zorder=1)
    ax.text(104.8, p, f"{P}, {NAME[I]}", ha="left", va="center", fontsize=7, color=INK)
data["a_labels"] = {f"{P}|{I}": round(p, 2) for p, (y, P, I) in zip(pos, ends)}
ax.set_xlim(35, 127)
ax.spines["bottom"].set_bounds(35, 103)
ax.set_ylim(15, 145)
ax.set_yticks([20, 40, 60, 80, 100, 120, 140])
ax.set_ylabel("Mean delay (s per vehicle)")
ax.set_title("(a) Mean delay", loc="left", fontweight="bold")
h_pol = [Line2D([0], [0], color=INK, ls=LINESTYLE["P0"], lw=1.3), Line2D([0], [0], color=INK, ls=LINESTYLE["P1"], lw=1.3)]
l_pol = ["P0: dashed (50-s maximum green)", "P1: solid (70-s maximum green)"]
ax.legend(h_pol, l_pol, loc="upper left", ncol=1, handlelength=2.4, borderaxespad=0.2, labelspacing=0.35)

# ------------------------------------------------------------------ (b) Shapley split
SERIES = [("compact", "information", "o", -3.4), ("compact", "policy_part", "s", -1.4), ("oracle", "information", "o", 1.4),
          ("oracle", "policy_part", "s", 3.4)]
bx.axhline(0, color="#7F7F7F", lw=0.7, zorder=1)
h_b = []
for I, part, mk, dx in SERIES:
    pts = []
    for l in LEVELS:
        s = next(r for r in D[f"x{l}"]["shapley"] if r["policy"] == "P1" and r["info"] == I)
        q = s[part]
        pts.append({"level": l, "sec": q["sec"], "sec_ci90": q["sec_ci90"], "cells": q["cells"], "runs": q["runs"],
                    "total_sec": s["total"]["sec"], "check_sum": s["check_sum"]})
    xs = [r["level"] + dx for r in pts]
    ys = [r["sec"] for r in pts]
    err = [[r["sec"] - r["sec_ci90"][0] for r in pts], [r["sec_ci90"][1] - r["sec"] for r in pts]]
    h_b.append(bx.errorbar(xs, ys, yerr=err, fmt=mk, ms=4.2 if mk == "o" else 3.8, mfc=INFO[I][1], mec="white", mew=0.5,
                           ecolor=INFO[I][1], elinewidth=1.1, capsize=0, zorder=3))
    data["b"][f"P1x{I}.{part}"] = pts
bx.set_xlim(34, 106)
bx.set_ylim(-16.5, 1.0)
bx.set_yticks([-15, -10, -5, 0])
bx.set_yticklabels(["\u221215", "\u221210", "\u22125", "0"])
bx.set_ylabel("Part of J(I, P1) \u2212 J(none, P0) (s per vehicle)")
bx.set_title("(b) Shapley split: information part and policy part", loc="left", fontweight="bold")
l_b = ["Transformer: information part", "Transformer: policy part", "Oracle: information part", "Oracle: policy part"]
bx.legend(h_b, l_b, loc="lower left", handlelength=1.2, borderaxespad=0.2, labelspacing=0.6, title="Bars: seed-bootstrap 90% intervals",
          title_fontsize=7.5, alignment="left")

for a in (ax, bx):
    a.set_xticks(LEVELS)
    a.set_xticklabels([str(l) for l in LEVELS])
    a.set_xlabel("Demand (% of capacity)")
    a.set_axisbelow(True)
bx.grid(axis="y", zorder=0)
ax.hlines(ax.get_yticks(), 35, 103, color="#D9D9D9", lw=0.4, zorder=0)   # grid of (a) stops where the end labels begin

# ------------------------------------------------------------------ checks
NUM = r"[\u2212+\-]?\d+\.\d+"


def num(s):
    return float(s.replace("\u2212", "-"))


diffs, checks = [], []
# 1. Table 4 Shapley rows (bands) against the same analysis
rowmap = {"Transformer: total": ("compact", "total"), "Transformer: information part": ("compact", "information"),
          "Transformer: policy part": ("compact", "policy_part"), "Oracle: total": ("oracle", "total"),
          "Oracle: information part": ("oracle", "information"), "Oracle: policy part": ("oracle", "policy_part")}
for line in TABLE4.read_text(encoding="utf-8").splitlines():
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if cells and cells[0] in rowmap:
        I, part = rowmap[cells[0]]
        for band, col in (("40-70", 1), ("85-100", 4)):
            vals = [num(v) for v in re.findall(NUM, cells[col])]
            s = next(r for r in D[band]["shapley"] if r["policy"] == "P1" and r["info"] == I)[part]
            mine = [s["sec"], *s["sec_ci90"]]
            for m, t, what in zip(mine, vals, ("est", "lo", "hi")):
                ok = abs(round(m, 3) - t) < 0.0005 + 1e-9
                checks.append({"check": "Table 4", "row": f"{cells[0]} {band} {what}", "analysis": round(m, 4), "table": t, "agree": ok})
                if not ok:
                    diffs.append(f"Table 4 {cells[0]} {band} {what}: analysis {m:.4f}, table {t}")
# 2. the ledger (NUMBERS.md) for every plotted value
led = {}
for line in LEDGER.read_text(encoding="utf-8").splitlines():
    m = re.match(r"\|\s*(S2\.(?:T|D)\.x\d+\.[^|]+?)\s*\|\s*([^|]+)\|", line)
    if m:
        led[m.group(1)] = m.group(2)
for P, I in ARMS:
    for l in LEVELS:
        k = f"S2.T.x{l}.{P}.{I}"
        v = T[f"x{l}"][f"{P}|{I}"]["delay"]
        got = re.search(r"delay (" + NUM + ")", led.get(k, ""))
        ok = bool(got) and abs(round(v, 2) - num(got.group(1))) < 0.005 + 1e-9
        checks.append({"check": "NUMBERS.md", "row": k, "analysis": round(v, 3), "ledger": num(got.group(1)) if got else None, "agree": ok})
        if not ok:
            diffs.append(f"ledger {k}: analysis {v:.3f}, ledger {got.group(1) if got else 'missing'}")
for I in ("compact", "oracle"):
    for l in LEVELS:
        k = f"S2.D.x{l}.shap.P1x{I}"
        s = next(r for r in D[f"x{l}"]["shapley"] if r["policy"] == "P1" and r["info"] == I)
        lv = led.get(k, "")
        for part, word in (("information", "information"), ("policy_part", "policy")):
            got = re.search(word + r" (" + NUM + r") \[(" + NUM + r"), (" + NUM + r")\]", lv)
            mine = [s[part]["sec"], *s[part]["sec_ci90"]]
            ok = bool(got) and all(abs(round(m, 3) - num(g)) < 0.0005 + 1e-9 for m, g in zip(mine, got.groups()))
            checks.append({"check": "NUMBERS.md", "row": f"{k} {word}", "analysis": [round(m, 4) for m in mine],
                           "ledger": [num(g) for g in got.groups()] if got else None, "agree": ok})
            if not ok:
                diffs.append(f"ledger {k} {word}: analysis {mine}, ledger {lv}")
# 3. panel (a) against panel (b): J(I, P1) - J(none, P0) from the means equals the Shapley total (same runs)
for I in ("compact", "oracle"):
    for l in LEVELS:
        s = next(r for r in D[f"x{l}"]["shapley"] if r["policy"] == "P1" and r["info"] == I)
        a_diff = T[f"x{l}"][f"P1|{I}"]["delay"] - T[f"x{l}"]["P0|none"]["delay"]
        ok = abs(a_diff - s["total"]["sec"]) < 1e-6
        checks.append({"check": "panel a vs b", "row": f"x{l} P1x{I} total", "from_means": round(a_diff, 4), "shapley_total": round(s["total"]["sec"], 4),
                       "agree": ok})
        if not ok:
            diffs.append(f"x{l} {I}: J(I,P1)-J(none,P0) from the means {a_diff:.4f} against the Shapley total {s['total']['sec']:.4f}")
data["checks"] = {"compared": len(checks), "differences": diffs, "rows": checks}
# derived from panel (a), for the caption: the H3 arms on these runs (seeds 301-310) are not the H3 estimate (seeds 301-320)
g = {l: T[f"x{l}"]["P0|oracle"]["delay"] - T[f"x{l}"]["P1|none"]["delay"] for l in (85, 100)}
data["a_derived"] = {"P0 oracle minus P1 none, from the means (seeds 301-310)": {**{str(l): v for l, v in g.items()}, "mean 85-100": sum(g.values()) / 2},
                     "P1 none minus P0 none, from the means (seeds 301-310)": {str(l): T[f"x{l}"]["P1|none"]["delay"] - T[f"x{l}"]["P0|none"]["delay"]
                                                                                for l in (85, 100)}}
(OUT_DIR / f"{FIG_ID}.data.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
print(save(fig, FIG_ID))
print(f"checks: {len(checks)} values, {len(diffs)} differences")
for d in diffs:
    print("  DIFF", d)

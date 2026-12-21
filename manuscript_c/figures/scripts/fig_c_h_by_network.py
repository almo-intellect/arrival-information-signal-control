"""Figure 3. H1-H3 by network (simulation, SUMO 1.24; Stage 2, seeds 301-320).

One panel per hypothesis. One row per network (16, grouped N-a, N-p, N-i): estimate with its seed-bootstrap 90% interval. Below each group the
by-kind estimate, and at the foot the pooled estimate on the 12 corridor networks: seed-bootstrap 90% interval (thick) and t interval over the
network means, 90% (thin, with end ticks). Vertical lines: the frozen decision limits (H1 +-0.25 s; H2 -B = -0.5 s; H3 0).

Numbers: the FROZEN analysis, analysis/campaign_c/results/stage2_stats.json (H1-H3 are final and unchanged by deviation 1):
    by_network[*].delay.sec / .sec_ci90; by_kind[*].delay.sec / .sec_ci90 / .networks.ci90; primary[*].delay.sec / .sec_ci90 / .networks.ci90
The script also checks every pooled and by-kind value against manuscript_c/src/tables/s2_confirmatory.md (3 decimals) and that the by-network
values are the same in stage2_stats_dev1.json, and writes figures/fig_c_h_by_network.data.json.

    cd manuscript_c/figures/scripts && PYTHONDONTWRITEBYTECODE=1 python fig_c_h_by_network.py
"""
import json
import re
from pathlib import Path

from style import apply, C, WIDTH, OUT_DIR, save

apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

FIG_ID = "fig_c_h_by_network"
ROOT = Path(__file__).resolve().parents[3]          # paper-orchestra-run
RES = ROOT / "analysis" / "campaign_c" / "results"
SRC = "analysis/campaign_c/results/stage2_stats.json"
R = json.loads((RES / "stage2_stats.json").read_text(encoding="utf-8"))
R1 = json.loads((RES / "stage2_stats_dev1.json").read_text(encoding="utf-8"))
TABLE = ROOT / "manuscript_c" / "src" / "tables" / "s2_confirmatory.md"

KINDS = R["layout"]["kinds"]                         # N-a, N-p, N-i -> networks, in the layout's order
HYP = [  # key, panel title, colour of the arm under test (style.C), decision limits
    ("H1", "(a) H1: transformer \u2212 shared plans\nP1, 40\u201370% of capacity", C["compact"], [-0.25, 0.25]),
    ("H2", "(b) H2: oracle \u2212 shared plans\nP1, 40\u201370% of capacity", C["oracle"], [-0.5]),
    ("H3", "(c) H3: P0 oracle \u2212 P1 no forecast\n85\u2013100% of capacity", C["oracle"], [0.0]),
]
LIMIT_LABEL = {"H1": ("\u22120.25", "+0.25"), "H2": ("\u2212B = \u22120.5",), "H3": ("0",)}
XLIM = {"H1": (-2.45, 0.85), "H2": (-2.95, 0.55), "H3": (-21.0, 25.0)}
XTICKS = {"H1": [-2, -1.5, -1, -0.5, 0, 0.5], "H2": [-2.5, -2, -1.5, -1, -0.5, 0, 0.5], "H3": [-20, -10, 0, 10, 20]}
INK, LIMIT, ZERO = "#333333", "#4D4D4D", "#BDBDBD"
KIND_LABEL = {"N-a": "N-a: 5 new arterials", "N-p": "N-p: 7 pedestrian streets", "N-i": "N-i: 4 isolated signals"}
POOLED_LABEL = "Pooled: 12 corridor networks"


def hyp_key(name):
    return name.split(":")[0]


net = {(hyp_key(h["name"]), h["network"]): h for h in R["by_network"]}
kind = {(hyp_key(h["name"]), h["kind"]): h for h in R["by_kind"]}
pooled = {hyp_key(h["name"]): h for h in R["primary"]}

# the by-network values do not depend on deviation 1 (no true positions or connected vehicles in H1-H3): check against the repeat
net1 = {(hyp_key(h["name"]), h["network"]): h for h in R1["by_network"]}
same_dev1 = all(net[k]["delay"]["sec"] == net1[k]["delay"]["sec"] and net[k]["delay"]["sec_ci90"] == net1[k]["delay"]["sec_ci90"] for k in net)

# rows from top to bottom: networks of a kind, then the kind; a gap; ...; then the pooled row
rows, y = [], 0.0
for k, members in KINDS.items():
    for n in members:
        rows.append(("network", k, n, y)); y -= 1.0
    rows.append(("kind", k, KIND_LABEL[k], y)); y -= 1.55
rows.append(("pooled", None, POOLED_LABEL, y + 0.25))
y_bottom = rows[-1][3]

fig, axes = plt.subplots(1, 3, figsize=(WIDTH["double"], 4.75), sharey=True, gridspec_kw={"wspace": 0.10})
fig.subplots_adjust(left=0.205, right=0.985, top=0.875, bottom=0.175)
data = {"figure_id": FIG_ID, "what": "H1-H3 by network, by kind and pooled (simulation, SUMO 1.24; Stage 2, seeds 301-320); seconds per vehicle",
        "source": SRC, "fields": {"network": "by_network[*].delay.sec, .sec_ci90 (seed bootstrap, 90%)",
                                  "kind": "by_kind[*].delay.sec, .sec_ci90; .delay.networks.ci90 (t over network means, 90%)",
                                  "pooled": "primary[*].delay.sec, .sec_ci90; .delay.networks.ci90 (t over network means, 90%)"},
        "seeds": "301-320 on every row: every arm of H1-H3 (P1 none, shared, compact, oracle; P0 oracle) ran 301-320 "
                 "(manuscript_c/tools/s2_seeds_by_arm.out); 20 seeds x 3 levels (H1, H2) or x 2 levels (H3) per network",
        "by_network_identical_in_stage2_stats_dev1": same_dev1, "decision_limits": {"H1": [-0.25, 0.25], "H2": [-0.5], "H3": [0.0]},
        "panels": {}}

for ax, (h, title, col, limits) in zip(axes, HYP):
    lo, hi = XLIM[h]
    ax.axvline(0, color=ZERO, lw=0.6, zorder=1)
    for v in limits:
        ax.axvline(v, color=LIMIT, lw=0.9, zorder=1.5)
    for v, lab in zip(limits, LIMIT_LABEL[h]):
        ha = "center" if h != "H1" else ("right" if v < 0 else "left")
        ax.text(v + (0 if h != "H1" else (-0.03 if v < 0 else 0.03)), 1.0, lab, transform=ax.get_xaxis_transform(), ha=ha, va="bottom",
                fontsize=7, color=LIMIT)
    panel = {"networks": {}, "kinds": {}, "pooled": None}
    for typ, k, label, yy in rows:
        if typ == "network":
            d = net[(h, label)]["delay"]
            ax.plot(d["sec_ci90"], [yy, yy], color=col, lw=1.1, solid_capstyle="butt", zorder=2)
            ax.plot(d["sec"], yy, "o", ms=3.8, mfc=col, mec="white", mew=0.5, zorder=3)
            panel["networks"][label] = {"kind": k, "sec": d["sec"], "sec_ci90": d["sec_ci90"], "cells": d["cells"], "runs": d["runs"]}
            if h == "H1" and label == "ni_fast70":   # its equivalence label sits at the Monte Carlo boundary (release copy: the note reads the value from the data)
                ax.text(d["sec_ci90"][1] + 0.06, yy, "\u2020", ha="left", va="center", fontsize=7.5, color=INK)
                panel["networks"][label]["note"] = f"dagger: equivalence label at the Monte Carlo boundary (lower 90% end {d['sec_ci90'][0]:.4f} s against -0.25 s)"
        else:
            src = kind[(h, k)] if typ == "kind" else pooled[h]
            d = src["delay"]
            t90 = d["networks"]["ci90"]
            ax.plot(t90, [yy, yy], color=col, lw=0.7, solid_capstyle="butt", zorder=2)
            ax.plot(t90, [yy, yy], "|", color=col, ms=5, mew=0.7, zorder=2)
            lo90, hi90 = d["sec_ci90"]          # diamond: its ends are the seed-bootstrap 90% interval, its peak the estimate
            ax.add_patch(Polygon([(lo90, yy), (d["sec"], yy + 0.30), (hi90, yy), (d["sec"], yy - 0.30)], closed=True, facecolor=col,
                                 edgecolor=col, lw=0.4, zorder=3))
            for end in t90:                       # a t end beyond the axis is marked by a small arrow at the edge
                if end < lo or end > hi:
                    raise SystemExit(f"{h} {label}: t end {end} outside the axis")
            entry = {"sec": d["sec"], "sec_ci90": d["sec_ci90"], "t_ci90_over_networks": t90, "networks": d["networks"]["n"],
                     "cells": d["cells"], "runs": d["runs"], "holm": src.get("holm")}
            if typ == "kind":
                panel["kinds"][k] = entry
            else:
                panel["pooled"] = entry
    for typ, k, label, yy in rows:                # thin separators between groups
        if typ == "kind":
            ax.axhline(yy - 0.78, color="#D9D9D9", lw=0.5, zorder=0)
    ax.set_xlim(lo, hi)
    ax.set_xticks(XTICKS[h])
    ax.set_xticklabels([("\u2212" if t < 0 else "") + (f"{abs(t):g}") for t in XTICKS[h]])
    ax.grid(axis="x", zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontweight="bold", pad=11)
    ax.set_xlabel("Difference in delay (s per vehicle)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    data["panels"][h] = panel

ys = [r[3] for r in rows]
axes[0].set_yticks(ys)
axes[0].set_yticklabels([r[2] for r in rows])
for t, r in zip(axes[0].get_yticklabels(), rows):
    if r[0] != "network":
        t.set_fontweight("bold")
axes[0].set_ylim(y_bottom - 0.75, 0.75)

# key to the marks (neutral ink: the colour of each panel is the arm under test, from style.C)
handles = [Line2D([0], [0], color=INK, lw=1.1, marker="o", ms=3.8, mfc=INK, mec="white", mew=0.5),
           Line2D([0], [0], color=INK, lw=0, marker="d", ms=7.0, mfc=INK, mec=INK, mew=0.4),
           Line2D([0], [0], color=INK, lw=0.7, marker="|", ms=5, mew=0.7),
           Line2D([0], [0], color=LIMIT, lw=0.9)]
labels = ["Network: estimate, seed-bootstrap 90% interval", "By kind or pooled: estimate (peak), seed-bootstrap 90% interval (ends)",
          "By kind or pooled: t interval over network means, 90%", "Decision limit (frozen)"]
fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.005), handlelength=2.6, columnspacing=1.6, frameon=False)

# ------------------------------------------------------------------ cross-check against Table 3 (src/tables/s2_confirmatory.md)
NUM = r"([\u2212+\-]?\d+\.\d+)"


def num(s):
    return float(s.replace("\u2212", "-"))


checks, diffs = [], []
text = TABLE.read_text(encoding="utf-8").splitlines()
for line in text:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if len(cells) < 7 or not re.match(r"^H[123]", cells[0]):
        continue
    hk = cells[0][:2]
    where = cells[1]
    if "standing" in cells[0]:
        continue
    est = re.match(NUM, cells[2]); boot = re.findall(NUM, cells[3]); tt = re.findall(NUM, cells[4])
    if where.startswith("12 corridors"):
        e = data["panels"][hk]["pooled"]; tag = f"{hk} pooled"
    else:
        kk = where.split(" ")[0]
        e = data["panels"][hk]["kinds"][kk]; tag = f"{hk} {kk}"
    mine = [e["sec"], *e["sec_ci90"], *e["t_ci90_over_networks"]]
    theirs = [num(est.group(1)), *map(num, boot), *map(num, tt)]
    for m, t, part in zip(mine, theirs, ("est", "boot lo", "boot hi", "t lo", "t hi")):
        ok = round(m, 3) == t or abs(round(m, 3) - t) < 0.0005 + 1e-9
        checks.append({"row": tag, "part": part, "figure": round(m, 4), "table": t, "agree": ok})
        if not ok:
            diffs.append(f"{tag} {part}: figure {m:.4f}, table {t}")
data["cross_check_table3"] = {"table": "manuscript_c/src/tables/s2_confirmatory.md", "compared": len(checks),
                              "differences": diffs, "rows": checks}
(OUT_DIR / f"{FIG_ID}.data.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
print(save(fig, FIG_ID))
print(f"by-network values identical in dev1: {same_dev1}; Table 3 cross-check: {len(checks)} values, {len(diffs)} differences")
for d in diffs:
    print("  DIFF", d)

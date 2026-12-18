"""Delay against the look-ahead controller without a forecast, by demand level: (a) with each forecast, (b) standard control and the trained model.

Numbers: analysis/campaign_b/results/by_demand.json (forecasts; points of Eq. (3), bootstrap intervals) and standard_by_demand.json.
    python fig_delay_by_demand.py
"""
import json

import numpy as np

from style import apply, C, WIDTH, OUT_DIR, RESULTS, save

apply()
import matplotlib.pyplot as plt  # noqa: E402

FIG_ID = "fig_delay_by_demand"
D = json.loads((RESULTS / "by_demand.json").read_text(encoding="utf-8"))
S = json.loads((RESULTS / "standard_by_demand.json").read_text(encoding="utf-8"))
L, X = ["x40", "x55", "x70", "x85", "x100"], np.arange(5)
A = [("recent", "Recent average", C["reference"], "^", (0, (1, 1))), ("projection", "Projection", C["projection"], "o", "-"), ("shared", "Shared plans", C["shared"], "s", "-"),
     ("compact", "Transformer", C["compact"], "o", "-"), ("truth", "True positions", C["truth"], "D", (0, (4, 2)))]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH["double"], 3.45), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.30, "bottom": 0.30, "top": 0.93})
for n, (k, label, col, mark, style) in enumerate(A):
    d, lo, hi = (np.array([D[k][l][q] if q == "d" else D[k][l]["ci95"][q] for l in L]) for q in ("d", 0, 1)); off = (n - 2) * 0.07
    ax.errorbar(X + off, d, yerr=[d - lo, hi - d], color=col, marker=mark, ms=4.2, ls=style, lw=1.2, elinewidth=0.8, capsize=0, mfc="white" if k == "truth" else col, label=label, zorder=3)
ax.axhline(0, color="#7F7F7F", lw=0.8)
ax.set_ylabel("Delay against the controller\nwithout a forecast (points)"); ax.set_title("(a) With each forecast", loc="left", fontweight="bold")
B = [("fixed", "Fixed-time", C["standard"], "s", "-"), ("coord", "Coordinated actuated", C["standard"], "o", (0, (4, 2))), ("act", "Actuated", C["reference"], "^", "-"), ("model", "Look-ahead, transformer", C["compact"], "o", "-")]
for k, label, col, mark, style in B:
    bx.plot(X, [S[k][l] for l in L], color=col, marker=mark, ms=4.2, ls=style, lw=1.2, mfc="white" if k == "coord" else col, label=label, zorder=3)
bx.axhline(0, color="#7F7F7F", lw=0.8); bx.set_ylabel("Mean delay against the look-ahead\ncontroller without a forecast (%)"); bx.set_title("(b) Standard control, tuned per street and demand", loc="left", fontweight="bold")
for a in (ax, bx):
    a.set_xticks(X); a.set_xticklabels(["40", "55", "70", "85", "100"]); a.set_xlabel("Demand (% of capacity)"); a.grid(axis="y", zorder=0); a.set_axisbelow(True); a.set_xlim(-0.35, 4.35)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, handlelength=1.8, columnspacing=1.0); bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, handlelength=1.8, columnspacing=1.0)
(OUT_DIR / f"{FIG_ID}.data.json").write_text(json.dumps({"figure_id": FIG_ID, "forecasts": D, "standard": S}, indent=1), encoding="utf-8")
print(save(fig, FIG_ID))

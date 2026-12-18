"""What each forecast knows: (a) one block with its detectors; (b) which part of the next 60 s each arm fills from which source.

A drawing, no data: reference street, 250 m blocks at 50 km/h (zone travel time 5.8 s, upstream loop to zone 11.2 s).   python fig_information.py
"""
from style import apply, C, WIDTH, save

apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

fig = plt.figure(figsize=(WIDTH["double"], 3.35))
ax = fig.add_axes((0.02, 0.60, 0.96, 0.38)); ax.set_xlim(-45, 300); ax.set_ylim(-2.0, 3.4); ax.axis("off")
ax.add_patch(Rectangle((-30, 0), 310, 1.2, fc="#E3E3E3", ec="none")); ax.plot([-30, 280], [0.6, 0.6], color="white", lw=0.8, ls=(0, (6, 6)))
for x, name in ((-15, "upstream signal"), (265, "signal")):
    ax.add_patch(Rectangle((x - 15, -0.9), 30, 3.0, fc="#CFCFCF", ec="none", zorder=0)); ax.text(x, -1.05, name, ha="center", va="top", fontsize=7.5)
ax.add_patch(Rectangle((170, 0), 80, 1.2, fc=C["compact"], alpha=0.22, ec="none")); ax.plot([250, 250], [0, 1.2], color="black", lw=1.6)
for x, label, dy in ((30, "upstream loop", -0.25), (170, "advance loop", -0.25)):
    ax.plot([x - 15 * (x == 30), x - 15 * (x == 30)], [0, 1.2], color="#333333", lw=1.4); ax.text(x, dy, label, ha="center", va="top", fontsize=7)
ax.text(210, 1.35, "detector zone, 80 m", ha="center", va="bottom", fontsize=7); ax.text(250, -0.25, "stop line", ha="center", va="top", fontsize=7)
ax.annotate("", xy=(168, 1.9), xytext=(17, 1.9), arrowprops=dict(arrowstyle="->", color=C["projection"], lw=1.1)); ax.text(92, 2.0, "counts move forward by the travel time (projection)", ha="center", va="bottom", fontsize=7, color=C["projection"])
ax.annotate("", xy=(13, 2.95), xytext=(-30, 2.95), arrowprops=dict(arrowstyle="->", color=C["shared"], lw=1.1)); ax.text(18, 2.95, "departures the upstream signal plans (shared plans)", ha="left", va="center", fontsize=7, color=C["shared"])
ax.annotate("", xy=(150, 0.6), xytext=(60, 0.6), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=0.9)); ax.text(-45, -1.6, "(a)", fontweight="bold", fontsize=8.5)

bx = fig.add_axes((0.215, 0.085, 0.765, 0.44)); bx.text(-0.275, 1.04, "(b)", transform=bx.transAxes, fontweight="bold", fontsize=8.5)
ROWS = [("None", [(0, 5.8, "zone")]), ("Recent average", [(0, 5.8, "zone"), (5.8, 60, "average")]), ("Projection", [(0, 5.8, "zone"), (5.8, 16, "loop"), (16, 60, "average")]),
        ("Shared plans", [(0, 5.8, "zone"), (5.8, 16, "loop"), (16, 60, "plan")]), ("Transformer, linear model", [(0, 5.8, "zone"), (5.8, 60, "model")]),
        ("Foundation model", [(0, 5.8, "zone"), (5.8, 60, "fm")]), ("True positions", [(0, 16, "true"), (16, 60, "plan")])]
COL = {"zone": ("#9BBBD6", "vehicles seen in the zone"), "loop": (C["projection"], "upstream loop counts"), "average": ("#C9C9C9", "recent average"), "plan": (C["shared"], "upstream signal's plan"),
       "model": (C["compact"], "trained on simulated streets"), "fm": (C["foundation"], "pretrained, no training here"), "true": ("#4D4D4D", "true positions on the block")}
for y, (name, parts) in enumerate(ROWS):
    for a, b, kind in parts:
        bx.add_patch(Rectangle((a, -y - 0.36), b - a, 0.72, fc=COL[kind][0], ec="white", lw=0.8))
    bx.text(-1.2, -y, name, ha="right", va="center", fontsize=7.5)
bx.set_xlim(0, 60); bx.set_ylim(-len(ROWS) + 0.4, 0.6); bx.set_yticks([]); bx.set_xlabel("Seconds ahead (reference street)"); bx.spines["left"].set_visible(False)
handles = [Rectangle((0, 0), 1, 1, fc=c, ec="none") for c, _ in COL.values()]
bx.legend(handles, [l for _, l in COL.values()], loc="lower center", bbox_to_anchor=(0.36, 1.0), ncol=4, handlelength=1.1, columnspacing=1.0, fontsize=7)
print(save(fig, "fig_information"))

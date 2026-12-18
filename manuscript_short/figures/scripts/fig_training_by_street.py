"""What training adds, street by street: the trained model against the projection and against the shared plans (points of Eq. (3), 95% intervals).

Numbers: analysis/campaign_b/results/campaign_b.json (primary and by_street).    python fig_training_by_street.py
"""
import json

from style import apply, C, WIDTH, OUT_DIR, RESULTS, save

apply()
import matplotlib.pyplot as plt  # noqa: E402

FIG_ID = "fig_training_by_street"
R = json.loads((RESULTS / "campaign_b.json").read_text(encoding="utf-8"))
NAMES = [("base", "Reference (250 m, 50 km/h)"), ("short", "150 m"), ("long", "400 m"), ("slow", "30 km/h"), ("fast", "70 km/h"), ("mixed", "Uneven, 40 km/h"), ("six", "Six signals")]
fig, axes = plt.subplots(1, 2, figsize=(WIDTH["double"], 2.75), sharey=True, gridspec_kw={"wspace": 0.06})
data = {}
for ax, k, title, col in zip(axes, ("projection", "shared"), ("(a) Transformer minus projection", "(b) Transformer minus shared plans"), (C["projection"], C["shared"])):
    rows = {r["street"]: r for r in R["by_street"] if r["name"] == k}; P = next(r for r in R["primary"] if r["name"].endswith(k))
    ax.axvspan(-2, 2, color="#EFEFEF", zorder=0); ax.axvline(0, color="#7F7F7F", lw=0.8, zorder=1)
    for y, (c, label) in enumerate(NAMES):
        r = rows[c]; sure = r["holm"] < 0.05
        ax.plot(r["ci95"], [-y, -y], color=col, lw=1.3, solid_capstyle="butt", zorder=2); ax.plot(r["d"], -y, "o", ms=4.6, mfc=col if sure else "white", mec=col, mew=1.1, zorder=3)
    y = -len(NAMES) - 0.6
    ax.plot(P["ci95_over_streets"], [y, y], color="#9A9A9A", lw=3.2, solid_capstyle="butt", zorder=2); ax.plot(P["ci95"], [y, y], color="black", lw=1.3, solid_capstyle="butt", zorder=3); ax.plot(P["d"], y, "D", ms=4.8, color="black", zorder=4)
    ax.axhline(-len(NAMES) + 0.2, color="#BFBFBF", lw=0.5); ax.set_title(title, loc="left", fontweight="bold"); ax.set_xlabel("Difference in delay (points)"); ax.grid(axis="x", zorder=0); ax.set_axisbelow(True)
    data[k] = {"streets": {c: {"d": rows[c]["d"], "ci95": rows[c]["ci95"], "holm": rows[c]["holm"]} for c, _ in NAMES}, "all": {q: P[q] for q in ("d", "ci95", "ci95_over_streets", "holm")}}
axes[0].set_yticks([-y for y in range(len(NAMES))] + [-len(NAMES) - 0.6]); axes[0].set_yticklabels([n for _, n in NAMES] + ["All streets"]); axes[0].set_ylim(-len(NAMES) - 1.2, 0.6)
lo = min(min(v["ci95"][0] for v in d["streets"].values()) for d in data.values()); hi = max(max(v["ci95"][1] for v in d["streets"].values()) for d in data.values())
for ax in axes:
    ax.set_xlim(min(lo, -2.4) - 0.4, max(hi, 2.4) + 0.4)
(OUT_DIR / f"{FIG_ID}.data.json").write_text(json.dumps({"figure_id": FIG_ID, **data}, indent=1), encoding="utf-8")
print(save(fig, FIG_ID))

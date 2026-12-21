"""Figure 5: isolated signals (N-i, 4 networks, seeds 301-310; simulation, SUMO 1.24; Stage 2), each arm minus P1 without a
forecast, in seconds per vehicle with 90% seed-bootstrap intervals; one panel per band (40-70%, 85-100% of capacity).

Left part of each panel: the detection-range arms (true positions within 40, 80, 150, 300, 600 m, P1, true positions' setting)
against detection range (log scale). Horizontal lines: true positions, connected vehicles at 10 and 50%, and the clairvoyant
reference; each line ends, in the narrow strip on the right, in its point estimate with its 90% interval.

Source: analysis/campaign_c/results/stage2_stats_dev1.json, secondary.isolated.minus_none[<arm>], entries with band
'40-70' and '85-100' (fields sec, sec_ci90). Cross-checked against manuscript_c/src/tables/s2_isolated.md (3 decimals).

    set PYTHONDONTWRITEBYTECODE=1 && python fig_c_isolated_range.py
Writes figures/fig_c_isolated_range.png/.pdf and figures/fig_c_isolated_range.data.json.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import apply, C, LINESTYLE, WIDTH, save, FIG_DIR, MM  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

STATS = str(Path(__file__).resolve().parents[3] / "analysis/campaign_c/results/stage2_stats_dev1.json")   # release copy: repository-relative
TABLE = str(Path(__file__).resolve().parents[3] / "manuscript_c/src/tables/s2_isolated.md")   # release copy: repository-relative
BANDS = [("40-70", "(a) 40–70% of capacity"), ("85-100", "(b) 85–100% of capacity")]
RANGES = [40, 80, 150, 300, 600]
# reference arms: key, label in the strip, colour key, marker, marker face ('full' or 'none'), table row label
REFS = [
    ("truth", "True positions", "truth", "s", "full", "True positions"),
    ("cv10", "Connected vehicles 10%", "cv", "o", "none", "Connected vehicles, 10%"),
    ("cv50", "Connected vehicles 50%", "cv", "o", "full", "Connected vehicles, 50%"),
    ("clair", "Clairvoyant reference", "clairvoyant", "D", "full", "Clairvoyant reference"),
]
TABLE_ROW = {f"range{m}": f"Detection range {m} m" for m in RANGES}
TABLE_ROW.update({k: row for k, _, _, _, _, row in REFS})


def entry(iso, arm, band):
    hits = [e for e in iso["minus_none"][arm] if e["band"] == band]
    assert len(hits) == 1, (arm, band)
    return hits[0]


def table_rows():
    """Parse s2_isolated.md: {row label: {band: (sec, lo, hi)}}."""
    num = r"([+\u2212-]\d+\.\d+)"
    cell = num + r" \[" + num + r", " + num + r"\]"
    out = {}
    for line in open(TABLE, encoding="utf-8"):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 7:
            continue
        a, b = re.fullmatch(cell, cells[1]), re.fullmatch(cell, cells[4])
        if a and b:
            f = lambda m: tuple(float(m.group(i).replace("\u2212", "-")) for i in (1, 2, 3))
            out[cells[0]] = {"40-70": f(a), "85-100": f(b)}
    return out


def main():
    S = json.load(open(STATS, encoding="utf-8"))
    iso = S["secondary"]["isolated"]
    assert iso["networks"] == ["ni_random50", "ni_platoon50", "ni_slow30", "ni_fast70"]
    arms = [f"range{m}" for m in RANGES] + [r[0] for r in REFS]

    data, checks = {}, {}
    tab = table_rows()
    for band, _ in BANDS:
        data[band] = {}
        for arm in arms:
            e = entry(iso, arm, band)
            assert e["runs"] == (120 if band == "40-70" else 80), (arm, band, e["runs"])  # 4 networks x levels x 10 seeds
            data[band][arm] = {"sec": e["sec"], "ci90": e["sec_ci90"], "pts": e["pts"], "holm": e["holm"],
                               "runs": e["runs"], "cells": e["cells"], "name": e["name"]}
            t = tab[TABLE_ROW[arm]][band]
            got = (round(e["sec"], 3), round(e["sec_ci90"][0], 3), round(e["sec_ci90"][1], 3))
            ok = all(abs(g - x) < 0.00051 for g, x in zip(got, t))
            checks[f"{arm} {band}"] = {"json_3dp": got, "table": t, "match": ok}
            assert ok, (arm, band, got, t)

    # deviation 1 changed only true positions and connected vehicles: range arms and clairvoyant equal the stored analysis
    stored = json.load(open(STATS.replace("_dev1", ""), encoding="utf-8"))["secondary"]["isolated"]
    unchanged = {}
    for band, _ in BANDS:
        for arm in arms:
            e0 = entry(stored, arm, band)
            unchanged[f"{arm} {band}"] = abs(e0["sec"] - data[band][arm]["sec"]) < 1e-12
    assert all(v for k, v in unchanged.items() if k.startswith(("range", "clair")))
    assert not any(v for k, v in unchanged.items() if k.startswith(("truth", "cv")))

    # ------------------------------------------------------------------ plot
    apply()
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(WIDTH["double"], 66 * MM))
    # columns: range part, gap, reference strip, spacer, range part, gap, reference strip
    gs = fig.add_gridspec(1, 7, width_ratios=[3.3, 0.10, 0.95, 0.42, 3.3, 0.10, 0.95], wspace=0.0,
                          left=0.075, right=0.972, bottom=0.17, top=0.80)
    ylims = {"40-70": (-1.05, 0.35), "85-100": (-2.4, 0.6)}
    yticks = {"40-70": [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25], "85-100": [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5]}
    xslot = list(range(len(REFS)))
    for i, (band, title) in enumerate(BANDS):
        ax = fig.add_subplot(gs[0, 4 * i])
        sx = fig.add_subplot(gs[0, 4 * i + 2], sharey=ax)
        d = data[band]
        for a in (ax, sx):
            a.axhline(0, color=C["none"], lw=0.8, zorder=1)
            a.grid(axis="y", zorder=0)
            a.set_axisbelow(True)
        # reference lines across the range part and on into the strip, each ending at its arm's slot
        for j, (key, label, ck, mk, face, _) in enumerate(REFS):
            y = d[key]["sec"]
            ax.axhline(y, color=C[ck], lw=0.9, ls=LINESTYLE["P1"], zorder=2)
            sx.plot([-0.6, j], [y, y], color=C[ck], lw=0.9, ls=LINESTYLE["P1"], zorder=2)
            lo, hi = d[key]["ci90"]
            sx.plot([j, j], [lo, hi], color=C[ck], lw=1.1, zorder=3, solid_capstyle="butt")
            sx.plot([j], [y], marker=mk, ms=4.5, color=C[ck], mfc=(C[ck] if face == "full" else "white"),
                    mec=C[ck], mew=1.0, zorder=4, ls="none")
        # detection-range arms: true positions within the range (black = true positions), P1 (solid)
        ys = [d[f"range{m}"]["sec"] for m in RANGES]
        lo = [d[f"range{m}"]["ci90"][0] for m in RANGES]
        hi = [d[f"range{m}"]["ci90"][1] for m in RANGES]
        ax.vlines(RANGES, lo, hi, color=C["truth"], lw=1.1, zorder=4)
        ax.plot(RANGES, ys, color=C["truth"], ls=LINESTYLE["P1"], lw=1.4, marker="o", ms=4.5, mfc=C["truth"],
                mec="white", mew=0.6, zorder=5)
        ax.set_xscale("log")
        ax.set_xlim(32, 760)
        ax.xaxis.set_major_locator(FixedLocator(RANGES))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(m) for m in RANGES])
        # x labels drawn as axes text at one height, so both count in the saved bounding box and line up
        ax.text(0.5, -0.15, "Detection range (m)", transform=ax.transAxes, ha="center", va="top", fontsize=8)
        ax.set_ylim(*ylims[band])
        ax.set_yticks(yticks[band])
        ax.set_yticklabels(["0" if t == 0 else f"{t:+.2f}".replace("-", "\u2212") for t in yticks[band]])
        if i == 0:
            ax.set_ylabel("Arm minus P1 without a forecast (s/veh)")
        ax.set_title(title, loc="left", pad=4)
        # strip: one slot per reference arm (identified by the legend)
        sx.set_xlim(-0.6, len(REFS) - 0.4)
        sx.set_xticks(xslot)
        sx.set_xticklabels([])
        sx.tick_params(axis="y", left=False, labelleft=False)
        sx.tick_params(axis="x", length=0)
        sx.spines["left"].set_visible(False)
        sx.text(0.5, -0.15, "Reference arms", transform=sx.transAxes, ha="center", va="top", fontsize=8)
        # direct label on the zero line, at its right end where no data line passes
        ax.text(740, 0.015 * (ylims[band][1] - ylims[band][0]), "P1 without a forecast", fontsize=7, color="#404040",
                ha="right", va="bottom")
    handles = [Line2D([], [], color=C["truth"], lw=1.4, marker="o", ms=4.5, mec="white", mew=0.6)]
    labels = ["True positions within range"]
    for key, label, ck, mk, face, _ in REFS:
        handles.append(Line2D([], [], color=C[ck], lw=0.9, marker=mk, ms=4.5,
                              mfc=(C[ck] if face == "full" else "white"), mec=C[ck], mew=1.0))
        labels.append(label)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5, handlelength=2.0,
               columnspacing=1.1, handletextpad=0.4, borderaxespad=0.2)
    out = save(fig, "fig_c_isolated_range")

    rec = {
        "figure": "Figure 5 (fig_c_isolated_range)",
        "what": "Isolated signals (N-i: ni_random50, ni_platoon50, ni_slow30, ni_fast70; simulation, SUMO 1.24; Stage 2; "
                "seeds 301-310): each arm minus P1 without a forecast (none/h60/w1/aydt4/g70), seconds per vehicle, "
                "seed-bootstrap 90% intervals, by band. Range arms and connected vehicles use true positions' setting.",
        "bands": {b: t for b, t in BANDS},
        "arms": {a: iso["arms"][a] for a in arms},
        "plotted": {band: {a: {"sec": round(v["sec"], 4), "ci90": [round(x, 4) for x in v["ci90"]],
                               "pts": round(v["pts"], 3), "holm": round(v["holm"], 4), "runs": v["runs"]}
                           for a, v in data[band].items()} for band in data},
        "encoding": "range arms: black (style.C truth) solid line with filled circles and 90% intervals, x = detection range "
                    "(log scale); reference arms: solid horizontal lines (P1) in style.C truth / cv / clairvoyant, ending in the "
                    "strip in point + 90% interval; connected vehicles 10% open circle, 50% filled circle; grey zero line = P1 "
                    "without a forecast (style.C none).",
        "source": STATS + " : secondary.isolated.minus_none[arm], band '40-70' / '85-100', fields sec, sec_ci90 "
                  "(analysis after deviation 1: true positions and connected vehicles are repeated runs; the range arms and the "
                  "clairvoyant reference are identical to stage2_stats.json, checked by this script)",
        "same_as_stored_stage2_stats_json": unchanged,
        "cross_check": {"table": TABLE, "all_match_3dp": all(v["match"] for v in checks.values()), "entries": checks},
        "seeds_confirmed_from_per_run_file": "vast_results/stage2/rerun1/analysis_input_dev1/"
                                             "stage2_isolated.jsonl: every plotted arm has seeds 301-310 at every level",
        "script": "manuscript_c/figures/scripts/fig_c_isolated_range.py",
    }
    (FIG_DIR / "fig_c_isolated_range.data.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, "checks ok:", rec["cross_check"]["all_match_3dp"])


if __name__ == "__main__":
    main()

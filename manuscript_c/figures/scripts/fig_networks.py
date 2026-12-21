"""Figure 2: (a) one block between two signals with its detectors at their true distances; (b) the 16 Stage-2 networks
drawn from their frozen geometry (simulation networks, SUMO 1.24).

Every distance is read here from the network files, not typed in:
  (a) the Study-1 reference street (cloud_integration/arterial: 250-m blocks, 50 km/h), block J0 -> J1, from its
      arterial.net.xml (lane shape and length) and arterial.det.xml (loop and zone positions). np_base, the same street
      with crossings in Stage 2, has the same lane and detector positions (checked below).
  (b) the built Stage-2 networks as frozen on 2026-12-18 22:10:05 UTC (the copy kept from the Stage-2 machine,
      vast_results/stage2/machine_rest/.../stage2_networks; every file read is checked against its FINGERPRINTS.txt row,
      whose own SHA-256 is in FROZEN.txt): stage2.json (signals, positions or blocks, speed), arterial.nod.xml (entry and
      feeder nodes), arterial.con.xml (pedestrian crossings).

Run:  PYTHONDONTWRITEBYTECODE=1 python fig_networks.py   (from this folder)
Writes fig_networks.png/.pdf and fig_networks.data.json into manuscript_c/figures.
"""
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle

from style import FIG_DIR, WIDTH, apply, save

EXP = Path(__file__).resolve().parents[3]   # release copy: the repository root (was the workstation's experiment folder)
NETS = EXP / "cloud_integration/stage2_networks"
FROZEN = NETS / "FROZEN.txt"   # the same freeze record as the workstation's copy
STUDY1_BASE = EXP / "cloud_integration/arterial"

ORDER = [("N-a", ["na_rand2", "na_rand3", "na_short", "na_fast", "na_eight"]),
         ("N-p", ["np_base", "np_short", "np_long", "np_slow", "np_fast", "np_mixed", "np_six"]),
         ("N-i", ["ni_random50", "ni_platoon50", "ni_slow30", "ni_fast70"])]
KIND_TITLE = {"N-a": "N-a, new arterials (5)",
              "N-p": "N-p, discovery streets with pedestrian crossings (7)",
              "N-i": "N-i, isolated signals (4)"}

INK = "#1A1A1A"      # text and outlines
MID = "#6E6E6E"      # secondary text, dimension lines
LIGHT = "#BDBDBD"    # entry links, cross streets
ROAD = "#E9E9E9"     # carriageway fill
ZONE = "#CFCFCF"     # lane-area detector fill


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fingerprints():
    rows = {}
    for line in (NETS / "FINGERPRINTS.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        rows[parts[2]] = parts[0]
    return rows


def checked(name, fname, fp, used):
    p = NETS / name / fname
    h = sha256(p)
    if fp.get(f"{name}/{fname}") != h:
        raise SystemExit(f"{name}/{fname}: SHA-256 differs from the frozen FINGERPRINTS.txt")
    used[f"{name}/{fname}"] = h
    return p


# ----------------------------------------------------------------------------- panel (a) geometry
def block_geometry(netdir, lane_prefix="J0_J1_"):
    """Lane start and end along x (relative to J0's centre), and the detectors of the block J0 -> J1."""
    net = ET.parse(netdir / "arterial.net.xml").getroot()
    junc = {j.get("id"): float(j.get("x")) for j in net.findall("junction") if j.get("id") in ("J0", "J1")}
    lanes = {}
    for e in net.findall("edge"):
        if e.get("id") != "J0_J1":
            continue
        for ln in e.findall("lane"):
            if ln.get("allow") == "pedestrian":
                continue
            xs = [float(pt.split(",")[0]) for pt in ln.get("shape").split()]
            lanes[ln.get("id")] = {"start": xs[0] - junc["J0"], "end": xs[-1] - junc["J0"], "length": float(ln.get("length"))}
    det = ET.parse(netdir / "arterial.det.xml").getroot()
    dets = {}
    for el in det:
        lane = el.get("lane")
        if lane not in lanes:
            continue
        kind = el.get("id").split("_")[0]
        if kind == "zone":
            dets.setdefault(kind, set()).add((float(el.get("pos")), float(el.get("endPos"))))
        else:
            dets.setdefault(kind, set()).add(float(el.get("pos")))
    starts = {round(v["start"], 2) for v in lanes.values()}
    ends = {round(v["end"], 2) for v in lanes.values()}
    lengths = {v["length"] for v in lanes.values()}
    assert len(starts) == len(ends) == len(lengths) == 1 and all(len(v) == 1 for v in dets.values()), (lanes, dets)
    g = {"signal_up_x": 0.0, "signal_down_x": junc["J1"] - junc["J0"], "lane_start_x": starts.pop(),
         "lane_end_x": ends.pop(), "lane_length_m": lengths.pop(), "car_lanes": len(lanes),
         "far_pos_on_lane_m": dets["far"].pop(), "adv_pos_on_lane_m": dets["adv"].pop()}
    zs, ze = dets["zone"].pop()
    g["zone_on_lane_m"] = [zs, ze]
    g["far_from_stop_line_m"] = round(g["lane_length_m"] - g["far_pos_on_lane_m"], 2)
    g["adv_from_stop_line_m"] = round(g["lane_length_m"] - g["adv_pos_on_lane_m"], 2)
    g["zone_from_stop_line_m"] = [round(g["lane_length_m"] - zs, 2), round(g["lane_length_m"] - ze, 2)]
    return g


# ----------------------------------------------------------------------------- panel (b) geometry
def network_geometry(name, fp, used):
    s2 = json.loads(checked(name, "stage2.json", fp, used).read_text(encoding="utf-8"))
    nod = ET.parse(checked(name, "arterial.nod.xml", fp, used)).getroot()
    nodes = {n.get("id"): (float(n.get("x")), float(n.get("y")), n.get("type")) for n in nod.findall("node")}
    signals = sorted(x for k, (x, y, t) in nodes.items() if t == "traffic_light" and k.startswith("J"))
    feeders = sorted(x for k, (x, y, t) in nodes.items() if t == "traffic_light" and k.startswith("F"))
    main_y = [(k, x) for k, (x, y, t) in nodes.items() if y == 0.0 and t == "priority"]
    ends = sorted(x for k, x in main_y)
    crossings = {}
    con = NETS / name / "arterial.con.xml"
    if con.exists():
        checked(name, "arterial.con.xml", fp, used)
        for c in ET.parse(con).getroot().findall("crossing"):
            crossings[c.get("node")] = crossings.get(c.get("node"), 0) + 1
    assert len(signals) == s2["signals"], name
    blocks = [round(b - a, 1) for a, b in zip(signals, signals[1:])]
    if "blocks_m" in s2:
        assert blocks == [round(b, 1) for b in s2["blocks_m"]], (name, blocks, s2["blocks_m"])
    if "xs" in s2:
        assert signals == [float(x) for x in s2["xs"]], name
    return {"name": name, "family": s2["family"], "design": s2["design"], "signals": len(signals),
            "signal_x_m": signals, "blocks_m": blocks, "kmh": float(s2["kmh"]),
            "main_street_ends_x_m": [ends[0], ends[-1]], "feeder_x_m": feeders,
            "crossings_per_signal": [crossings.get(f"J{k}", 0) for k in range(len(signals))]}


# ----------------------------------------------------------------------------- drawing helpers
def dim_line(ax, x0, x1, y, text, above=True, color=MID, fs=6.5, tick=0.9):
    ax.annotate("", xy=(x0, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle="<->", color=color, lw=0.6, shrinkA=0, shrinkB=0, mutation_scale=5))
    for x in (x0, x1):
        ax.plot([x, x], [y - tick, y + tick], color=color, lw=0.6, solid_capstyle="butt")
    ax.text((x0 + x1) / 2, y + (0.9 if above else -0.9), text, ha="center", va="bottom" if above else "top",
            fontsize=fs, color=INK)


def signal_head(ax, x, y, w=4.2, h=3.4):
    """A small three-lamp signal head centred on (x, y) (x in metres, y in panel units)."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.6",
                                fc=INK, ec=INK, lw=0.5, zorder=5))
    for k, dx in enumerate((-1.25, 0, 1.25)):
        ax.add_patch(Circle((x + dx * w / 3.6, y), 0.42, fc="white", ec="none", zorder=6,
                            transform=ax.transData))


def box(ax, x0, x1, y0, y1, text, fs=7):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2",
                                fc="white", ec=INK, lw=0.6, zorder=5))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=fs, color=INK, zorder=6)


def arrow(ax, xy_from, xy_to, rad=0.0):
    ax.annotate("", xy=xy_to, xytext=xy_from, zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6, mutation_scale=6, shrinkA=0.5, shrinkB=0.5,
                                connectionstyle=f"arc3,rad={rad}"))


def draw_panel_a(ax, g):
    lane_h = 2.0
    y0 = 0.0
    n = g["car_lanes"]
    top = y0 + n * lane_h
    xs, xe = g["lane_start_x"], g["lane_end_x"]
    xu, xd = g["signal_up_x"], g["signal_down_x"]
    jw = xs - xu  # half the junction along the street (m)
    # cross streets (not to scale vertically) and junction areas
    for xc in (xu, xd):
        ax.add_patch(Rectangle((xc - jw, y0 - 3.0), 2 * jw, n * lane_h + 6.0, fc=ROAD, ec="none", zorder=0))
    # carriageway of the approach, lanes and lane line
    ax.add_patch(Rectangle((xu - 40, y0), (xd + 40) - (xu - 40), n * lane_h, fc=ROAD, ec="none", zorder=0))
    for yy in (y0, top):
        ax.plot([xu - 40, xu - jw], [yy, yy], color=MID, lw=0.6, zorder=1)
        ax.plot([xs, xe], [yy, yy], color=MID, lw=0.6, zorder=1)
        ax.plot([xd + jw, xd + 40], [yy, yy], color=MID, lw=0.6, zorder=1)
    for k in range(1, n):
        ax.plot([xs, xe], [y0 + k * lane_h] * 2, color=MID, lw=0.5, ls=(0, (3, 3)), zorder=1)
    # stop lines
    ax.plot([xe, xe], [y0, top], color=INK, lw=1.6, solid_capstyle="butt", zorder=4)
    ax.plot([xu - jw, xu - jw], [y0, top], color=INK, lw=1.6, solid_capstyle="butt", zorder=4)
    # direction of travel
    ax.annotate("", xy=(97, y0 + lane_h * 0.5), xytext=(75, y0 + lane_h * 0.5),
                arrowprops=dict(arrowstyle="-|>", color=MID, lw=0.7, mutation_scale=6), zorder=2)
    # detectors (one per car lane)
    zs, ze = g["zone_on_lane_m"]
    for k in range(n):
        yl = y0 + k * lane_h
        ax.add_patch(Rectangle((xs + zs, yl + 0.3), ze - zs, lane_h - 0.6, fc=ZONE, ec=INK, lw=0.5, zorder=3))
        for pos in (g["far_pos_on_lane_m"], g["adv_pos_on_lane_m"]):
            ax.add_patch(Rectangle((xs + pos - 1.0, yl + 0.25), 2.0, lane_h - 0.5, fc=INK, ec="none", zorder=4))
    far_x = xs + g["far_pos_on_lane_m"]
    adv_x = xs + g["adv_pos_on_lane_m"]
    # signals and their labels
    head_y = top + 2.4
    signal_head(ax, xu, head_y)
    signal_head(ax, xd, head_y)
    ax.text(xu - 3.6, head_y, "upstream\nsignal", ha="right", va="center", fontsize=7, color=INK)
    ax.text(xd + 3.6, head_y, "downstream\nsignal", ha="left", va="center", fontsize=7, color=INK)

    # information flow (above the road)
    by0, by1 = top + 6.2, top + 9.6
    fx0, fx1 = 92.0, 178.0
    cx0, cx1 = 212.0, 288.0
    box(ax, fx0, fx1, by0, by1, "forecasts: arrivals at the zone,\nevery 5 s for the next 60 s", fs=6.5)
    box(ax, cx0, cx1, by0, by1, "look-ahead controller of the\ndownstream signal, every 1 s", fs=6.5)
    arrow(ax, (far_x, top + 0.1), (fx0, by0 + 0.9))
    ax.text(far_x + 30, top + 1.7, "counts", ha="left", va="center", fontsize=6.5, color=MID)
    arrow(ax, (xu + 2.4, head_y + 1.7), (fx0, by1 - 0.9), rad=-0.15)
    ax.text(xu + 12.0, head_y + 0.4, "its plan", ha="left", va="center", fontsize=6.5, color=MID)
    arrow(ax, (fx1, (by0 + by1) / 2), (cx0, (by0 + by1) / 2))
    arrow(ax, (222.0, top + 0.1), (222.0, by0))
    ax.text(220.0, top + 2.6, "queue, moving\nvehicles", ha="right", va="center", fontsize=6.5, color=MID,
            linespacing=1.0)
    arrow(ax, (xd, by0), (xd, head_y + 1.75))

    # dimension lines and detector labels below the road (true distances)
    dim_line(ax, xs, far_x, -1.9, "", above=False, tick=0.7)
    ax.text(xs, -3.2, f"upstream loop, {g['far_pos_on_lane_m']:.0f} m into the block;\ncounted in 5-s bins",
            ha="left", va="top", fontsize=6.5, color=INK)
    dim_line(ax, adv_x, xe, -1.9, "", above=False, tick=0.7)
    ax.text(xe, -3.2, f"zone detector over the last {g['zone_from_stop_line_m'][0]:.0f} m, read every second;\n"
                      "advance loop at its start", ha="right", va="top", fontsize=6.5, color=INK)
    dim_line(ax, xu, xd, -8.6, f"{xd - xu:.0f} m between the signals (Study-1 reference street, 50 km/h; "
                               f"lane {g['lane_length_m']:.1f} m)", above=False)
    ax.set_xlim(xu - 32, xd + 40)
    ax.set_ylim(-11.2, by1 + 0.4)
    ax.axis("off")


def draw_panel_b(ax, nets):
    rows = []  # (y, kind or net)
    y = 0.0
    step, gap = 1.0, 0.75
    for kind, names in ORDER:
        rows.append((y, ("head", kind)))
        y -= step * 0.95
        for nm in names:
            rows.append((y, ("net", nm)))
            y -= step
        y -= gap - step + 1.0 - 0.25
    by_name = {n["name"]: n for n in nets}
    x_lo, x_hi = -700.0, max(n["main_street_ends_x_m"][1] for n in nets)
    for yy, (what, key) in rows:
        if what == "head":
            ax.text(x_lo - 2050, yy, KIND_TITLE[key], ha="left", va="center", fontsize=7, fontweight="bold", color=INK)
            continue
        n = by_name[key]
        e0, e1 = n["main_street_ends_x_m"]
        s0, s1 = n["signal_x_m"][0], n["signal_x_m"][-1]
        # entry links (to the first signal and from the last; on ni_platoon50 through the feeders)
        ax.plot([e0, s0], [yy, yy], color=LIGHT, lw=1.0, solid_capstyle="butt", zorder=1)
        ax.plot([s1, e1], [yy, yy], color=LIGHT, lw=1.0, solid_capstyle="butt", zorder=1)
        if s1 > s0:
            ax.plot([s0, s1], [yy, yy], color=INK, lw=1.0, solid_capstyle="butt", zorder=2)
        ped = any(c > 0 for c in n["crossings_per_signal"])
        ax.plot(n["signal_x_m"], [yy] * n["signals"], ls="none", marker="o", ms=3.0, mfc=INK, mec=INK, zorder=4)
        if ped:
            ax.plot(n["signal_x_m"], [yy] * n["signals"], ls="none", marker="s", ms=6.0, mfc="none", mec=INK,
                    mew=0.6, zorder=3)
        if n["feeder_x_m"]:
            ax.plot(n["feeder_x_m"], [yy] * len(n["feeder_x_m"]), ls="none", marker="D", ms=3.4, mfc="white",
                    mec=INK, mew=0.7, zorder=4)
        # the row's label columns: name, blocks, speed
        if n["family"] == "N-i":
            fd = sorted({abs(x - n["signal_x_m"][0]) for x in n["feeder_x_m"]})
            reach = n["signal_x_m"][0] - n["main_street_ends_x_m"][0]
            blocks = (f"feeders {fd[0]:.0f} m upstream" if fd else f"approaches of {reach:.0f} m")
        elif len(set(n["blocks_m"])) == 1:
            blocks = f"{len(n['blocks_m'])} × {n['blocks_m'][0]:.0f} m"
        else:
            blocks = ", ".join(f"{b:.0f}" for b in n["blocks_m"]) + " m"
        ax.text(x_lo - 2050, yy, key, ha="left", va="center", fontsize=7, color=INK)
        ax.text(x_lo - 1330, yy, blocks, ha="left", va="center", fontsize=7, color=INK)
        ax.text(x_lo - 200, yy, f"{n['kmh']:.0f}", ha="right", va="center", fontsize=7, color=INK)
    top = rows[0][0]
    ax.text(x_lo - 2050, top + 1.0, "network", ha="left", va="center", fontsize=7, color=MID)
    ax.text(x_lo - 1330, top + 1.0, "blocks", ha="left", va="center", fontsize=7, color=MID)
    ax.text(x_lo - 200, top + 1.0, "km/h", ha="right", va="center", fontsize=7, color=MID)
    ymin = rows[-1][0] - 0.8
    ax.set_ylim(ymin, top + 1.5)
    ax.set_xlim(x_lo - 2080, x_hi + 40)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.set_yticks([])
    ticks = list(range(-500, int(x_hi) + 1, 500))
    ax.set_xticks(ticks)
    ax.spines["bottom"].set_bounds(x_lo, x_hi)
    ax.set_xlabel("Distance along the main street from the first signal (m); horizontal distances to scale")
    xmin, xmax = x_lo - 2080, x_hi + 40
    ax.xaxis.set_label_coords(((x_lo + x_hi) / 2 - xmin) / (xmax - xmin), -0.075)
    for t in ticks:
        ax.axvline(t, color="#E3E3E3", lw=0.4, zorder=0)
    # legend
    handles = [Line2D([], [], ls="none", marker="o", ms=3.0, mfc=INK, mec=INK),
               (Line2D([], [], ls="none", marker="s", ms=6.0, mfc="none", mec=INK, mew=0.6),
                Line2D([], [], ls="none", marker="o", ms=3.0, mfc=INK, mec=INK)),
               Line2D([], [], ls="none", marker="D", ms=3.4, mfc="white", mec=INK, mew=0.7),
               Line2D([], [], color=INK, lw=1.0),
               Line2D([], [], color=LIGHT, lw=1.0)]
    labels = ["signal under test", "with pedestrian crossings on all four arms", "fixed-time feeder signal",
              "main street between signals", "entry link"]
    return handles, labels


def main():
    apply()
    fp = fingerprints()
    frozen_ok = sha256(NETS / "FINGERPRINTS.txt") in FROZEN.read_text(encoding="utf-8")
    if not frozen_ok:
        raise SystemExit("FINGERPRINTS.txt is not the frozen one")
    used = {"FINGERPRINTS.txt": sha256(NETS / "FINGERPRINTS.txt")}
    g = block_geometry(STUDY1_BASE)
    g_np = block_geometry(NETS / "np_base")
    for f in ("arterial.net.xml", "arterial.det.xml"):
        checked("np_base", f, fp, used)
    same = {k: g[k] == g_np[k] for k in g}
    assert all(same.values()), same
    nets = [network_geometry(nm, fp, used) for _, names in ORDER for nm in names]

    fig = plt.figure(figsize=(WIDTH["double"], 152 / 25.4))
    ax_a = fig.add_axes([0.0, 0.70, 1.0, 0.28])
    ax_b = fig.add_axes([0.0, 0.07, 1.0, 0.555])
    draw_panel_a(ax_a, g)
    handles, labels = draw_panel_b(ax_b, nets)
    fig.text(0.0, 0.99, "(a)", fontsize=8, fontweight="bold", va="top")
    fig.text(0.0, 0.655, "(b)", fontsize=8, fontweight="bold", va="top")
    from matplotlib.legend_handler import HandlerTuple
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.035, 0.665), ncol=5, frameon=False,
               fontsize=6.5, handlelength=1.6, columnspacing=1.4, handletextpad=0.5,
               handler_map={tuple: HandlerTuple(ndivide=1)})
    out = save(fig, "fig_networks")

    data = {
        "figure": "fig_networks (Figure 2); simulation networks (SUMO 1.24); schematic, horizontal distances to scale",
        "panel_a": {
            "what": "Study-1 reference street (Study 1, Stage 0, Stage 1), block J0 -> J1, one direction, both car lanes; "
                    "x measured from the centre of the upstream signal J0",
            "geometry_m": g,
            "same_in_np_base": True,
            "sources": {
                "Study-1 reference street": {str(STUDY1_BASE / f): sha256(STUDY1_BASE / f)
                                             for f in ("arterial.net.xml", "arterial.det.xml", "network.json")},
                "np_base (Stage 2, frozen)": {f"np_base/{f}": used[f"np_base/{f}"]
                                              for f in ("arterial.net.xml", "arterial.det.xml")},
            },
            "drawn": "lane 10.4-239.6 m; upstream loop at 15.0 m on the lane (25.4 m from J0, 214.2 m before the stop "
                     "line); advance loop and start of the zone 80.0 m before the stop line; zone 149.2-229.1 m on the "
                     "lane (ends 0.1 m before the stop line); signals 250 m apart. Vertical sizes are not to scale.",
        },
        "panel_b": {
            "what": "the 16 Stage-2 networks: signal positions along the main street, entry links, feeders and pedestrian "
                    "crossings; x from the first signal (N-i: from the signal)",
            "networks": nets,
            "frozen_record": {"FROZEN.txt": str(FROZEN), "FINGERPRINTS.txt sha256": used["FINGERPRINTS.txt"],
                              "freeze_time_utc": "2026-12-18 22:10:05"},
            "folder": str(NETS),
            "files_sha256_checked_against_FINGERPRINTS": used,
            "notes": [
                "N-p: 4 crossings per signal (arterial.con.xml), 12.8 m each, minimum green on a call 19 s (network.json crossing_info).",
                "ni_platoon50: fixed-time feeder signals FW at -350 m and FE at +350 m, one on each main-street approach "
                "(arterial.nod.xml; c_isolated.py: cycle 90 s, 74 s green towards J0, offsets 0 and 37 s).",
                "N-i approaches: 700 m from the network edge to the signal (lanes 689.6 m); the upstream loop lies 324 m "
                "before the stop line (365.6 m into the 689.6-m lane; 15 m after the feeder on ni_platoon50's main "
                "approaches), not 15 m into the approach (c_isolated.FAR_FROM_STOP; arterial.det.xml).",
                "Corridor entry links: 300 m from the network edge to the first or last signal (lanes 289.6 m), upstream "
                "loop 15 m into the lane as on every block.",
                "The working copy cloud_integration/stage2_networks is a pre-build snapshot of 2026-12-18 03:07 UTC "
                "(no N-a folders, no built .net/.det files); its N-p and N-i .nod/.edg/.con files equal the frozen ones "
                "byte for byte. The frozen copy is the one read here.",
            ],
        },
        "script": str(Path(__file__).resolve()),
        "output": str(out),
    }
    (FIG_DIR / "fig_networks.data.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()

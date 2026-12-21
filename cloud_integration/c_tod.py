"""
Stage 1, item 1d of PLAN_GOOD_PAPER.md: standard signal control designed without knowing the day's demand, the cross-level test of
campaign B's known-demand plans, and a re-check of max-pressure. Uses standard.py and campaign_b.py by import and changes neither.

Arms (jobs as in campaign B: [arm, street, scenario, seed])

    tod-fixed:<off>+<peak>     time-of-day fixed-time plan; <off> and <peak> are fixed-time plans in standard.py's notation without the
                               kind, <cycle>-<share>-<step>, e.g. tod-fixed:40-0.69-0.5+60-0.75-0.125
    tod-coord:<off>+<peak>     time-of-day coordinated actuated plan; <cycle>-<share>-<step>-<gap> for each period
    mpx:<interval>-<count>[-<flags>][/g<max green>]
                               max-pressure, re-checked (max_pressure_decision). Without flags and without /g it repeats campaign B's
                               mp:<interval>-<count> exactly. Flags: l the lost time of a switch, n pressures normalised by the storage of each
                               link (Kouvelas et al. 2014), u no downstream term (a diagnostic only: that is not max-pressure).
    fixed:, coord:, act:       standard.py's plans; on the design scenarios c<percent> they run here, on all others in standard.run_plain.

Scenarios: as in campaign B (x<percent>, w<percent>: run-time flows, kept for identity checks), the explicit-vehicle versions of Stage 1 and 2
(x<percent>e, w<percent>e, x<percent>ed, w<percent>ed: c_routes.py, seeded by the run's seed; every Stage-1 arm runs on them), plus c<percent>:
the demand of x<percent> during its peak, constant for the whole hour. These are the design demands of the time-of-day plans. Delay counts trips
that should start after minute 10, as in campaign B. Any other scenario name raises (review findings 2 and 16).

Pedestrian streets (Stage 2, N-p; c_pedestrians.py): the time-of-day programmes carry the all-red phases and greens of at least the pedestrian
minima (c_pedestrians.pedestrian_greens, as c_pedestrians.programme), the phase groups come from network.json, the offsets from
c_pedestrians.offsets (valid for one signal), the persons are added to the routes, and coordinated and actuated plans run with
c_pedestrians.Supervisor; max-pressure (mpx:) runs inside c_pedestrians.make_run_class (review finding 5). On the Study-1 streets nothing changes.
The time-of-day schedule switches exactly at the demand's step times (600 and 2700 s), which favours the time-of-day plans (review minor 19).

Time-of-day schedule (tod_periods): in every hour the off-peak plan before minute 10 and from minute 45, the peak plan from minute 10 to 45,
the shape of campaign_b.capacity_plan. The schedule's times are known to the designer; the day's demand level is not. The off-peak plan is the
best plan at a constant 55% of capacity (c55), the peak plan the best at a constant 85% (c85), each found on development seeds 101-105 by
successive halving as in standard.tune, over the cycles TOD_CYCLES (26 to 150 s, fixed 2026-12-18 and never widened).

Change of plan at a period boundary T, the same rule for both kinds (fixed_timeline, run_tod):
    the old plan runs on until the light shows the main-street green at or after T (at T itself if its main street is green then);
    from that moment the main-street green lasts until the new plan's next end of main-street green, and at least the minimum green of 10 s;
    the new plan then runs from its own cycle position. Two equal plans make no change.
The fixed-time programme is written as one static SUMO programme per light that holds the whole run, so plain SUMO runs it. The coordinated
programme needs SUMO's coordinated actuated logic: both programmes are loaded and TraCI switches them at the rule's moment (SUMO's WAUT switching
does not document which phase a program starts in when it is switched to).

    python c_tod.py tune --workers 56            design plans: writes results/campaign/tod_design.jsonl and tod_design_best.json
    python c_tod.py jobs --best <tod_design_best.json> --plans <standard_plans.json> --out <folder>
    python c_tod.py run --file <name> --jobs <jobs.json> --workers 56     SUPERSEDED: run job files with campaign_c.py (STAGE1.md section 9)
    python c_tod.py counts [--plans <standard_plans.json>]     run counts, without SUMO
    python c_tod.py selftest                     checks without SUMO

`c_tod.py run` is superseded by campaign_c.py (checker 24, finding 6): campaign_c checks every job before the pool starts (check_jobs),
applies the Stage-2 guards and gives every arm the same route function (routes_c). It is kept only for old job files; in it, arms other than
tod-, mpx:, fixed:, coord: and act: go to campaign_c.run_job (never to campaign_b.run_job), and it prints a notice.
"""
import argparse
import itertools
import json
import multiprocessing
import os
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import standard  # noqa: E402  (pure Python at import; it imports the simulator inside its functions)

TOD_CYCLES = (26, 28, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 120, 150)   # s; fixed 2026-12-18, never widened
DESIGN = {"off": "c55", "peak": "c85"}     # design demand of each period's plan
GAPS = (1.5, 2, 4)                          # coordinated plans: gaps tried for the five best plans, as in standard.tune
STREETS = ("base", "short", "long", "slow", "fast", "mixed", "six")
TUNING_STREETS = ("base", "long", "slow", "fast")
LEVELS = ("x40", "x55", "x70", "x85", "x100")      # demand levels: the keys of campaign B's standard_plans.json ("street|x55")
LOAD_SUFFIX = "e"                                  # Stage 1: explicit vehicles (c_routes.py); every arm of a seed gets the same vehicles
LOADS = tuple(f"{l}{LOAD_SUFFIX}" for l in LEVELS)  # the scenarios of the Stage-1 job lists (x40e ... x100e)
DEV_SEEDS = (101, 102, 103, 104, 105)
TEST_SEEDS = tuple(range(401, 411))
P1_MAX_GREEN = 70                           # Stage 0, rule 1
VEHICLE_SPACE = 7.5                         # m per standing car: length 5 m + minGap 2.5 m (scenarios.car_type)
MP_INTERVALS, MP_COUNTS, MP_FLAGS = (5, 9, 15), ("zone", "link", "queue"), ("", "l", "n", "ln", "u")


# ---------------------------------------------------------------- streets and demand (pure Python)

def street_folder(street):
    """Folder of a street: the seven Study-1 streets, or a Stage-2 network (c_networks.folder)"""
    if street == "base":
        return os.path.join(HERE, "arterial")
    if street in STREETS:
        return os.path.join(HERE, "arterial_variants", street)
    import c_networks
    if street in c_networks.stage2_names():
        return c_networks.folder(street)
    return os.path.join(HERE, "arterial_variants", street)


def network_json(street):
    """network.json of a street, read without the simulator"""
    folder = street_folder(street)
    with open(os.path.join(folder, "network.json")) as f:
        network = json.load(f)
    network["folder"] = folder
    return network


def yellow_sum(network):
    """Seconds of yellow per cycle, the largest over the lights (the lost time standard.greens subtracts)"""
    return max(sum(int(d) for d, s in inter["phases"] if "y" in s.lower()) for inter in network["intersections"])


def is_design(scenario):
    return scenario[0] == "c" and scenario[1:].isdigit()


def level_of(scenario):
    """'x55e' -> 'x55' (the key of campaign B's standard_plans.json); raises for a name that is not a demand scenario"""
    import c_routes
    sc = c_routes.parse_scenario(scenario)
    if not sc:
        raise ValueError(f"not a demand scenario of campaign_b.capacity_plan: {scenario!r}")
    return sc["base"]


def all_red(network):
    """Seconds of all-red after every yellow (2 s on the pedestrian streets N-p, 0 elsewhere)"""
    import c_pedestrians as cp
    return cp.all_red(network)


def groups_of(network):
    """Phase groups per light: from network.json where every light has them (Stage-2 networks), else network_sim.phase_groups"""
    if all(inter.get("phase_groups") for inter in network["intersections"]):
        return {inter["tl"]: list(inter["phase_groups"]) for inter in network["intersections"]}
    import network_sim as ns
    return ns.phase_groups(network)


def design_plan(network, percent, hours=1):
    """Constant demand: campaign_b.capacity_plan's peak rate of every stream over the whole run"""
    import campaign_b as b
    plan = b.capacity_plan(network, float(percent), hours)
    return {k: [(0, 3600 * hours, max(r for _, _, r in steps))] for k, steps in plan.items()}


def routes(condition, scenario, network, folder, seed=None):
    """The vehicle route file of a run: c<p> run-time flows of the design demand; x<p>e, w<p>e, x<p>ed, w<p>ed explicit vehicles
    (c_routes.routes_for, with the run's seed); x<p>, w<p> campaign B's run-time flows (identity checks only). Anything else raises (review
    finding 16: no silent fallback to the stored 'heavy' routes). campaign_c.py passes its own route function (routes_fn), which adds the
    Stage-2 manifest check."""
    import c_routes
    if is_design(scenario):
        import scenarios
        path = os.path.join(folder, f"{scenario}.rou.xml")
        scenarios.write_arterial_routes(path, dict(design_plan(network, float(scenario[1:])), turn=condition["turn"]), len(network["intersections"]),
                                        max_speed=network["speed"])
        return path
    sc = c_routes.parse_scenario(scenario)
    if sc is None:
        raise ValueError(f"unknown scenario {scenario!r}: c<p>, x<p>e, w<p>e, x<p>ed, w<p>ed or x<p>, w<p>")
    if sc["explicit"]:
        return c_routes.routes_for(condition, scenario, network, folder, seed)
    import campaign_b as b
    return b.routes_for(condition, scenario, network, folder)


def tod_periods(network, scenario):
    """[(start s, 'off' or 'peak')]: the peak plan where campaign_b.capacity_plan is at its full level, the off-peak plan elsewhere.
    Scenarios x<p>, w<p> and their explicit versions (x<p>e, w<p>e, x<p>ed, w<p>ed; read through c_routes.parse_scenario)"""
    import campaign_b as b
    import c_routes
    sc = c_routes.parse_scenario(scenario)
    if sc is None:
        raise ValueError(f"time-of-day plans need a scenario of campaign_b.capacity_plan, not {scenario}")
    steps = sorted(b.capacity_plan(network, 100.0, sc["hours"])["cross"])
    peak, out = max(r for _, _, r in steps), []
    for begin, _, r in steps:
        name = "peak" if r >= peak * (1 - 1e-9) else "off"
        if not out or out[-1][1] != name:
            out.append((int(begin), name))
    return out


# ---------------------------------------------------------------- design settings and tuning

def design_settings(kind, network):
    """standard.settings over TOD_CYCLES. Skipped: plans whose main-street green would be under the minimum green with the street's yellows,
    and plans whose greens repeat an earlier setting (standard.greens keeps the cross street at 10 s at least, so several shares of a short
    cycle give one programme)"""
    lost, out, seen = yellow_sum(network) + 2 * int(round(all_red(network))), [], set()
    shares = standard.SHARES if kind == "fixed" else standard.SHARES[:3]
    for c, s, o in itertools.product(TOD_CYCLES, shares, standard.STEPS):
        main, _ = standard.greens(c, s, lost)
        if main < standard.MIN_GREEN or (c, main, o) in seen:
            continue
        seen.add((c, main, o))
        out.append(f"fixed:{c}-{s}-{o}" if kind == "fixed" else f"coord:{c}-{s}-{o}-3")
    return out


def halving_runs(kind, n):
    """New runs of standard.tune's successive halving for one cell: n settings on 1 seed, the best 20 on 3 seeds, the best 5 on 5 seeds;
    coordinated plans add the gaps GAPS for the 5 best, on 5 seeds"""
    a, b5 = min(n, 20), min(n, 5)
    return n + 2 * a + 2 * b5 + (5 * len(GAPS) * b5 if kind == "coord" else 0)


def tod_arm(kind, off, peak):
    """tod-<kind>:<off plan>+<peak plan> from two arms of standard.py"""
    return f"tod-{kind}:{off.split(':', 1)[1]}+{peak.split(':', 1)[1]}"


def parse_tod(arm):
    kind, rest = arm[len("tod-"):].split(":", 1)
    off, peak = rest.split("+")
    if kind not in ("fixed", "coord") or len(off.split("-")) != (3 if kind == "fixed" else 4) or len(peak.split("-")) != len(off.split("-")):
        raise ValueError(f"not a time-of-day arm: {arm}")
    return kind, {"off": f"{kind}:{off}", "peak": f"{kind}:{peak}"}


def tune(streets, seeds, workers, path, kinds=("fixed", "coord"), initializer=None, initargs=()):
    """standard.tune for the design plans: cells are (street, design scenario); same halving, same choice of the gap; writes <path> (jsonl)
    and <path without .jsonl>_best.json: {"street|c55": {"fixed": {"arm", "delay"}, "coord": {...}}, ...}. initializer: the workers'
    initializer (default _quiet); campaign_c.py passes its own for Stage-2 networks (the fixed design procedure after the freeze)"""
    done = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line); done[(r["arm"], r["condition"], r["scenario"], r["seed"])] = r["delay"]

    def run(jobs):
        jobs = [j for j in dict.fromkeys(jobs) if j not in done]; begun = time.time()
        if not jobs:
            return
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=initializer or _quiet, initargs=initargs) as pool, \
                open(path, "a") as f:
            for n, r in enumerate(pool.map(_numbered, list(enumerate(jobs)), chunksize=4), 1):
                d = r["after"]["all"]["delay"]; done[(r["arm"], r["condition"], r["scenario"], r["seed"])] = d
                f.write(json.dumps({"arm": r["arm"], "condition": r["condition"], "scenario": r["scenario"], "seed": r["seed"], "delay": round(d, 4), "finished": r["finished"]}) + "\n")
                if n % 500 == 0 or n == len(jobs):
                    f.flush(); print(f"  {n}/{len(jobs)} runs, {time.time() - begun:.0f} s", flush=True)

    def best(candidates, cell, used, keep):
        score = lambda a: sum(done[(a, *cell, s)] for s in used) / len(used)
        return sorted(candidates, key=score)[:keep]

    cells, result = [(s, DESIGN[p]) for s in streets for p in ("off", "peak")], {}
    for kind in kinds:
        left = {cell: design_settings(kind, network_json(cell[0])) for cell in cells}
        for used, keep in ((seeds[:1], 20), (seeds[:3], 5), (seeds[:5], 1)):
            print(f"{kind}: {sum(len(v) for v in left.values())} settings on seeds {used}", flush=True)
            run([(a, *c, s) for c in cells for a in left[c] for s in used])
            left = {c: best(left[c], c, used, keep) for c in cells}
            if kind == "coord" and keep == 5:
                left = {c: list(dict.fromkeys(v + [a.rsplit("-", 1)[0] + f"-{g}" for a in v for g in GAPS])) for c, v in left.items()}
        for c in cells:
            a = left[c][0]; result.setdefault("|".join(c), {})[kind] = {"arm": a, "delay": round(sum(done[(a, *c, s)] for s in seeds[:5]) / len(seeds[:5]), 3)}
        json.dump(result, open(path.replace(".jsonl", "_best.json"), "w"), indent=1)
    print("DONE", flush=True)


def tod_arms(best, streets=STREETS, kinds=("fixed", "coord")):
    """{street: {kind: tod arm}} from tune's _best.json"""
    return {s: {k: tod_arm(k, best[f"{s}|{DESIGN['off']}"][k]["arm"], best[f"{s}|{DESIGN['peak']}"][k]["arm"]) for k in kinds} for s in streets}


# ---------------------------------------------------------------- programmes (pure Python)

def light_timings(network, arm, groups):
    """Per light, a fixed-time or coordinated plan as standard.programme writes it: cycle, offset, greens, yellows and the four states
    (E main-street green, Ey its yellow, N cross-street green, Ny its yellow); phase 0 of every programme is the main-street green.
    On the pedestrian streets (N-p) as c_pedestrians.programme writes it: an all-red of r0/r1 s after each yellow (state Er/Nr), the all-red
    counted as lost time, each green at least the pedestrian minimum of the crossings it serves (c_pedestrians.pedestrian_greens, which may
    lengthen the cycle), offsets from c_pedestrians.offsets (equal to standard.offsets for two or more lights, 0 for one light)."""
    import c_pedestrians as cp
    kind, rest = arm.split(":"); v = rest.split("-")
    if kind not in ("fixed", "coord"):
        raise ValueError(arm)
    cycle0, share, step = int(v[0]), float(v[1]), float(v[2])
    red = cp.all_red(network)
    if abs(red - round(red)) > 1e-9:
        raise ValueError(f"all-red of {red} s: whole seconds only")
    red = int(round(red))
    out = []
    for k, inter in enumerate(network["intersections"]):
        phases, g = inter["phases"], groups[inter["tl"]]
        e, n = g.index("EW"), g.index("NS")
        y = [int(phases[(x + 1) % len(phases)][0]) for x in (e, n)]
        ew, cross = standard.greens(cycle0, share, sum(y) + 2 * red)
        cycle, ped = cycle0, inter.get("ped_min_green") or {}
        if ped:
            cycle, ew, cross = cp.pedestrian_greens(cycle0, ew, cross, ped["EW"], ped["NS"])
            cycle, ew, cross = int(round(cycle)), int(round(ew)), int(round(cross))
        allred = "r" * len(phases[e][1])
        out.append({"cycle": cycle, "offset": cp.offsets(network, cycle, step)[k], "main": ew, "y0": y[0], "r0": red, "cross": cross, "y1": y[1],
                    "r1": red, "E": phases[e][1], "Ey": phases[(e + 1) % len(phases)][1], "Er": allred, "N": phases[n][1],
                    "Ny": phases[(n + 1) % len(phases)][1], "Nr": allred})
    return out


def _cycle_parts(p):
    """The phases of one cycle; the all-red parts (0 s on streets without crossings) are skipped where they are written"""
    return ((p["main"], "E"), (p["y0"], "Ey"), (p.get("r0", 0), "Er"), (p["cross"], "N"), (p["y1"], "Ny"), (p.get("r1", 0), "Nr"))


def fixed_timeline(timings, periods, end, min_green=standard.MIN_GREEN):
    """One light's phases over [0, end] under a time-of-day schedule: [(start s, duration s, 'E'|'Ey'|'N'|'Ny')].
    timings: {period name: light_timings entry of this light}; periods: [(start s, period name)], the first at 0.
    At time t a plan with cycle C and offset o is at position (t - o) mod C, as SUMO places a static programme with that offset."""
    segs = []

    def emit(t, d, key):
        if d <= 0:
            return
        if segs and segs[-1][2] == key and segs[-1][0] + segs[-1][1] == t:
            segs[-1] = (segs[-1][0], segs[-1][1] + d, key)
        else:
            segs.append((t, d, key))

    def full_cycle(t, p):
        for d, key in _cycle_parts(p):
            emit(t, d, key); t += d
        return t

    if periods[0][0] != 0:
        raise ValueError("the first period must start at 0")
    p = timings[periods[0][1]]
    pos, t, acc = (-p["offset"]) % p["cycle"], 0, 0
    for d, key in _cycle_parts(p):          # the part of the cycle that is left at time 0
        if acc + d > pos:
            start = max(acc, pos); emit(t, acc + d - start, key); t += acc + d - start
        acc += d
    for boundary, name in periods[1:]:
        q = timings[name]
        if q == p:
            continue
        if t > boundary:
            raise ValueError("periods too short for the change of plan")
        while t + p["cycle"] <= boundary:
            t = full_cycle(t, p)
        if boundary < t + p["main"]:        # the main street is green at the boundary: change now
            began, switch = t, boundary
        else:                               # finish the cycle; change when the main-street green begins
            t = full_cycle(t, p); began = switch = t
        first = switch + min_green
        ends = first + (q["offset"] + q["main"] - first) % q["cycle"]   # the new plan's next end of main-street green
        emit(began, ends - began, "E")
        t = ends
        for d, key in _cycle_parts(q)[1:]:
            emit(t, d, key); t += d
        p = q
    while t <= end:
        t = full_cycle(t, p)
    return segs


def write_fixed_tod(network, plans, periods, end, path, groups=None):
    """One static programme per light (programID tod, offset 0) holding the whole run, so plain SUMO switches the plans itself"""
    if groups is None:
        groups = groups_of(network)
    timings = {name: light_timings(network, plans[name], groups) for name in {n for _, n in periods}}
    lines, greens = ["<additional>"], 0
    for k, inter in enumerate(network["intersections"]):
        ped = inter.get("ped_min_green") or {}   # N-p: the main-street green at a change of plan also holds its pedestrian minimum
        segs = fixed_timeline({name: t[k] for name, t in timings.items()}, periods, end, min_green=max(standard.MIN_GREEN, int(round(ped.get("EW", 0)))))
        state = timings[periods[0][1]][k]
        lines.append(f'<tlLogic id="{inter["tl"]}" type="static" programID="tod" offset="0">')
        lines += [f'<phase duration="{d}" state="{state[key]}"/>' for _, d, key in segs]
        lines.append("</tlLogic>")
        greens += sum(1 for s, _, key in segs if key in ("E", "N") and s < end)
    with open(path, "w") as f:
        f.write("\n".join(lines + ["</additional>"]))
    return greens


def write_coord_tod(network, plans, periods, path):
    """standard.programme's coordinated programme of each period, programID tod_<period>; the first period's programme is written last, so
    SUMO starts with it. Returns the programme names in the order of the switches"""
    names = list(dict.fromkeys(n for _, n in periods))
    if len({plans[n] for n in names}) == 1:
        names = names[:1]                       # one plan: no switch
    import c_pedestrians as cp
    writer = cp.programme if (cp.rules_of(network) or len(network["intersections"]) == 1) else standard.programme   # all-red, minima, one light
    blocks = {}
    for name in names:
        tmp = path + f".{name}.xml"
        writer(network, plans[name], tmp)
        text = open(tmp).read(); os.remove(tmp)
        blocks[name] = text.replace("<additional>", "").replace("</additional>", "").replace('programID="std"', f'programID="tod_{name}"').strip()
    with open(path, "w") as f:
        f.write("\n".join(["<additional>"] + [blocks[n] for n in reversed(names)] + ["</additional>"]))
    return names


# ---------------------------------------------------------------- max-pressure (pure Python)

def parse_mpx(arm):
    base, *rest = arm.split("/")
    parts = base[len("mpx:"):].split("-")
    spec = {"interval": int(parts[0]), "count": parts[1], "flags": parts[2] if len(parts) > 2 else "", "max_green": None}
    for p in rest:
        if p[:1] == "g" and p[1:].isdigit():
            spec["max_green"] = int(p[1:])
        else:
            raise ValueError(f"unknown part {p} in {arm}")
    if spec["count"] not in MP_COUNTS or set(spec["flags"]) - set("lnu") or len(parts) > 3:
        raise ValueError(f"not a max-pressure arm: {arm}")
    return spec


def lost_time_factor(yellow, loss, clear, min_green):
    """Share of the time a switch commits to (yellow and minimum green) that serves traffic: 1 - (yellow + start-up loss - yellow still used)
    / (yellow + minimum green). Our form of the lost-time adjustment of the switched-to phase that Liu and Gayah (2022) describe; their exact
    formula was not read (it is garbled in the text extraction, literature/verified_refs.json)"""
    return max(0.0, 1.0 - (yellow + loss - clear) / (yellow + min_green))


def group_pressure(members, x, sat, down=None, storage=None, flags=""):
    """Pressure of one phase group (Varaiya 2013, as restated by Pumir et al. 2015 and Kouvelas et al. 2014): the sum over its approaches of
    saturation flow x (vehicles counted on the approach - share x vehicles counted on the link it feeds). down[a]: None for a link that leaves
    the street, else (vehicles downstream, share that continues, storage of the downstream link). Flag n: counts divided by the storage of
    their link and the group's pressure at least 0 (Kouvelas et al. 2014); u: no downstream term. Without flags the arithmetic is that of
    campaign_b's RunB.max_pressure, term for term."""
    total = 0.0
    for a in members:
        up = x[a] / storage[a] if "n" in flags else x[a]
        d = (down or {}).get(a)
        if d is not None and "u" not in flags:
            up -= d[1] * (d[0] / d[2] if "n" in flags else d[0])
        total += sat[a] * up
    return max(total, 0.0) if "n" in flags else total


def max_pressure_decision(green, spent, pressure, other, interval, min_green, max_green, flags="", phi=1.0):
    """(action, reason). Same order of rules as campaign_b's RunB.max_pressure: no decision during yellow; switch at the maximum green; no
    decision before the minimum green, then one every `interval` s; switch when the other group's pressure is higher. Flag l: the other group's
    pressure, when positive, counts only phi of its value (lost_time_factor), so a switch must gain more than it loses."""
    if green is None:
        return "MAINTAIN", "yellow clearance in progress"
    if spent >= max_green:
        return "FORCE_SWITCH", "max green reached"
    if spent < min_green or int(round(spent - min_green)) % interval:
        return "EXTEND", "between decisions"
    here, there = pressure(green), pressure(other)
    if "l" in flags and there > 0:
        there *= phi
    if there > here:
        return "SWITCH", "higher pressure on the other group"
    return "EXTEND", "pressure favours the running group"


def make_mpx_class():
    """campaign_b's run class with max_pressure replaced by max_pressure_decision"""
    import campaign_b as b
    import network_sim as ns
    from pressure_controller import Decision
    RunB = b.make_run_class()

    class RunMPX(RunB):
        mpx = None

        def setup(self):
            super().setup()
            if self.mpx["count"] != "zone" and self.vehicles is None:
                self.vehicles = ns.VehicleTable()
            yellow = float(self.network["intersections"][0]["phases"][1][0])
            _, loss, clear = b.discharge(self.network["speed"])
            self.mpx_phi = lost_time_factor(yellow, loss, clear, self.rules.min_green)
            length = (lambda l, a: l.zone_lengths[a]) if self.mpx["count"] == "zone" else (lambda l, a: l.lengths[a])
            self.storage = {(l.tl, a): l.lane_counts[a] * length(l, a) / VEHICLE_SPACE for l in self.lights for a in l.approaches}

        def max_pressure(self, light, green, spent):
            spec, tl = self.mpx, light.tl

            def count(t, a):
                if spec["count"] == "zone":
                    return self.zones[t][a]["cars"]
                on_link = self.vehicles.by_edge.get(self.by_tl[t].edges[a], ())
                return len(on_link) if spec["count"] == "link" else sum(v < 1.39 for _, v in on_link)

            def pressure(group):
                members, share = light.groups[group], 1 - self.turn_share / len(self.lights)
                down = {}
                for a in members:
                    after = self.downstream.get((tl, a))
                    down[a] = (count(*after), share, self.storage[after]) if after else None
                return group_pressure(members, {a: count(tl, a) for a in members}, self.saturations[tl], down,
                                      {a: self.storage[(tl, a)] for a in members}, spec["flags"])

            action, reason = max_pressure_decision(green, spent, pressure, light.other_group(green) if green else None, spec["interval"],
                                                   self.rules.min_green, self.rules.max_green, spec["flags"], self.mpx_phi)
            return Decision(action, reason, {"SWITCH": "switch", "FORCE_SWITCH": "safety"}.get(action, "none"))

    return RunMPX


# ---------------------------------------------------------------- runs (need SUMO)

def _quiet():
    if "LIBSUMO_AS_TRACI" in os.environ:   # in-process SUMO prints its messages itself (as campaign._start_worker)
        os.dup2(os.open(os.devnull, os.O_WRONLY), 1)


def _numbered(numbered):
    number, job = numbered
    return run_job(job, 20000 + number % 9000)


def _sumo_command(network, route_file, additional, seed, end, trips):
    """standard.run_plain's command, with the end of the run as a parameter"""
    import sumolib
    return [sumolib.checkBinary("sumo"), "-n", os.path.join(network["folder"], network["net_file"]), "-r", route_file, "--additional-files", additional,
            "--seed", str(seed), "--begin", "0", "--end", str(int(end)), "--step-length", "1.0", "--no-step-log", "true", "--no-warnings", "true",
            "--tripinfo-output", trips, "--tripinfo-output.write-unfinished", "true", "--tripinfo-output.write-undeparted", "true"]


def _street(name):
    import generalization_arterial as ga
    import network_sim as ns
    condition = ga.CONDITIONS[name]
    return condition, ns.load_network(ga.network_folder(condition["network"]))


def _span(scenario):
    """(end of the run, start of the measured trips) as in campaign B; two-hour scenarios w<p>, w<p>e, w<p>ed measure the second hour"""
    import campaign_b as b
    import c_routes
    sc = c_routes.parse_scenario(scenario)
    return (7200.0, 3600.0) if sc and sc["warm"] else (3600.0, b.WARM)


def run_job(job, port=None):
    """One run; returns the measures of campaign_b.run_job / standard.run_plain. Plain plans (fixed:, coord:, act:) on explicit-vehicle
    scenarios run through c_pedestrians.run_plain, which takes the route file (standard.run_plain cannot: it calls campaign_b.routes_for
    without the seed); on campaign B's flow scenarios x<p> they run in standard.run_plain as before. Every other arm (look-ahead, mp:)
    goes to campaign_c.run_job, with campaign_c's guards and route function (checker 24, finding 6: no second runner without them)"""
    arm, scenario = job[0], job[2]
    if arm.startswith("tod-"):
        return run_tod(job, port)
    if arm.startswith("mpx:"):
        return run_mpx(job, port or 30000)
    if arm.startswith(("fixed:", "coord:", "act:")):
        import c_routes
        if is_design(scenario):
            return run_design(job)
        if c_routes.is_explicit(scenario):
            return run_plain_routes(job)
        return standard.run_plain(job)
    import campaign_c
    return campaign_c.run_job(job, port or 30000)


def run_plain_routes(job, routes_fn=None):
    """A plan of standard.py (fixed:, coord:, act:) on the route file of `routes_fn` (default routes()), through c_pedestrians.run_plain:
    the programme of standard.programme (with all-red and pedestrian minima on N-p), persons and the Supervisor on N-p"""
    import c_pedestrians as cp
    import c_routes
    arm, name, scenario, seed = job
    condition, network = _street(name)
    end, warm = _span(scenario)
    with tempfile.TemporaryDirectory(prefix="c_tod_plain_", ignore_cleanup_errors=True) as tmp:
        vehicles = (routes_fn or routes)(condition, scenario, network, tmp, seed)
        out = cp.run_plain(job, network, vehicles, warm=warm, end=end)
        out["routes"] = c_routes.fingerprint(vehicles) if c_routes.is_explicit(scenario) else None
    return out


def run_design(job):
    """A plan of standard.py on a design scenario c<percent> (run-time flows of the design demand). On N-p and single-signal networks
    through c_pedestrians.run_plain (all-red, pedestrian minima, persons; standard.offsets divides by zero for one light)"""
    import campaign_b as b
    import c_pedestrians as cp
    arm, name, scenario, seed = job
    started, (condition, network) = time.time(), _street(name)
    end, warm = _span(scenario)
    if cp.rules_of(network) or len(network["intersections"]) == 1:
        with tempfile.TemporaryDirectory(prefix="c_tod_", ignore_cleanup_errors=True) as tmp:
            return cp.run_plain(job, network, routes(condition, scenario, network, tmp, seed), warm=warm, end=end)
    with tempfile.TemporaryDirectory(prefix="c_tod_", ignore_cleanup_errors=True) as tmp:
        route_file, trips = routes(condition, scenario, network, tmp), os.path.join(tmp, "trips.xml")
        additional = standard.programme(network, arm, os.path.join(tmp, "p.add.xml"))
        subprocess.run(_sumo_command(network, route_file, additional, seed, end, trips), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        after = b.trips_after(trips, warm)
    return {"arm": arm, "condition": name, "scenario": scenario, "seed": seed, "after": after, "seconds": round(time.time() - started, 1), "finished": round(time.time())}


def run_tod(job, port=None, routes_fn=None):
    """A time-of-day plan. Fixed-time: plain SUMO with write_fixed_tod's programme. Coordinated: TraCI switches the programmes (_switch,
    _CoordChange: the main-street green held until the new plan's coordination ends it, as write_fixed_tod does for fixed plans, then the
    new programme from its main-street yellow).
    routes_fn(condition, scenario, network, folder, seed) gives the vehicle route file (default routes(); campaign_c passes its own).
    On the pedestrian streets (N-p): persons added, every second under TraCI with c_pedestrians.Supervisor (extending called greens of the
    coordinated plans to their minimum; recording only for the fixed plans, whose greens hold the minima by construction)."""
    import campaign_b as b
    import c_pedestrians as cp
    import c_routes
    arm, name, scenario, seed = job
    kind, plans = parse_tod(arm)
    started, (condition, network) = time.time(), _street(name)
    end, warm = _span(scenario)
    periods = tod_periods(network, scenario)
    peds = cp.rules_of(network) is not None
    out = {}
    with tempfile.TemporaryDirectory(prefix="c_tod_", ignore_cleanup_errors=True) as tmp:
        vehicles = (routes_fn or routes)(condition, scenario, network, tmp, seed)
        if vehicles is None:
            raise ValueError(f"no route file for {scenario!r}")
        route_file = cp.route_files(vehicles, network, seed) if peds else vehicles
        trips, additional = os.path.join(tmp, "trips.xml"), os.path.join(tmp, "tod.add.xml")
        cmd = lambda: _sumo_command(network, route_file, additional, seed, end, trips)
        tls = [inter["tl"] for inter in network["intersections"]]
        guard = None
        if kind == "fixed":
            out["greens"] = write_fixed_tod(network, plans, periods, end, additional)
            if not peds:
                subprocess.run(cmd(), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            else:
                import traci
                from ports import free_port
                devnull = open(os.devnull, "w")
                traci.start(cmd(), port=free_port(port or 30000), stdout=devnull)
                try:
                    for tl in tls:
                        if traci.trafficlight.getProgram(tl) != "tod":
                            traci.trafficlight.setProgram(tl, "tod")
                    guard = cp.Supervisor(network, extend=False)
                    while traci.simulation.getTime() < end:
                        traci.simulationStep()
                        guard.step()
                finally:
                    traci.close(); devnull.close()
        else:
            import traci
            from ports import free_port
            names = write_coord_tod(network, plans, periods, additional)
            groups = groups_of(network)
            new = {n: light_timings(network, plans[n], groups) for n in names} if len(names) > 1 else {}
            # the held green at a change of plan: the minimum green, on N-p also the pedestrian minimum of the main-street crossings
            hold = [max(standard.MIN_GREEN, int(round((inter.get("ped_min_green") or {}).get("EW", 0)))) for inter in network["intersections"]]
            devnull = open(os.devnull, "w")
            traci.start(cmd(), port=free_port(port or 30000), stdout=devnull)
            transitions = []
            try:
                if not peds:
                    if len(names) > 1:
                        for boundary, period in periods[1:]:
                            traci.simulationStep(float(boundary))
                            transitions += _switch(tls, f"tod_{period}", boundary, end, new[period], hold)
                    traci.simulationStep(end)
                else:
                    guard = cp.Supervisor(network, extend=True)
                    transitions = _coord_stepwise(tls, names, periods, end, guard, new, hold)
            finally:
                traci.close(); devnull.close()
            out["transitions"] = transitions
        after = b.trips_after(trips, warm)
        if peds:
            out["persons"] = cp.person_delay(trips, warm)
            out["pedestrian_check"] = guard.summary() if guard is not None else None
        if c_routes.is_explicit(scenario):
            out["routes"] = c_routes.fingerprint(vehicles)
    return dict({"arm": arm, "condition": name, "scenario": scenario, "seed": seed, "after": after, "seconds": round(time.time() - started, 1),
                 "finished": round(time.time())}, **out)


def coord_change_end(now, p, min_green):
    """The end of the main-street green that follows a change to the coordinated plan p (a light_timings entry) at second `now`: the first
    second t >= now + min_green with (t - offset - main) mod cycle = 0, where the new plan ends its main-street green; fixed_timeline's rule"""
    first = now + min_green
    return first + (p["offset"] + p["main"] - first) % p["cycle"]


class _CoordChange:
    """One change of coordinated programme at a boundary, light by light (_switch, _coord_stepwise), by fixed_timeline's rule: the change is
    at the first second at or after the boundary in which the light shows its main-street green (phase 0); that green is held
    (setRedYellowGreenState, SUMO's one-phase 'online' programme) until coord_change_end, the new plan's first end of main-street green at
    least min_green after the change; then the light takes the new programme at its main-street yellow (setProgram, setPhase(1)) with the
    yellow's own length (setPhaseDuration(y0)) and runs on under SUMO.
    SUMO 1.24 (review of 2026-12-18, from its source): every loaded programme keeps running in the background, and setPhase on an actuated
    programme changes the phase but keeps that programme's pending switch time; only setPhaseDuration re-times it (network_sim's
    _keep_transition meets the same effect). Without it the yellow after the hold usually lasted 0 s, because the background programme's
    switch fell on that very second; in the first version (setProgram and setPhase(0) at the change) the same effect cut the green to 1-5 s
    in 5 of 8 changes on the machine.
    TraCI reports at time T the state of second T - 1 (a light switches at the start of a step; tests_c_tod check 4): reads are used from
    boundary + 1 on, a green first seen at T began at second T - 1 or earlier, a command sent at T applies from second T, and a phase first
    seen at T began at second T - 1. Recorded per light: switch, planned_end, green_end (the held green's end as seen), held_wrong (reads
    during the hold that did not show the main-street green), program_after, after (each phase shown after the hand-over and the second it
    began, up to the next main-street green) and next_green_end (one cycle later unless the cross street's green gaps out early)."""

    def __init__(self, tls, program, boundary, plan, min_green):
        self.program, self.boundary = program, boundary
        self.plan, self.min_green = dict(zip(tls, plan)), dict(zip(tls, min_green))
        self.state, self.rows = dict.fromkeys(tls, "wait"), {}

    def step(self, now):
        import traci
        for tl, state in self.state.items():
            if state == "done":
                continue
            p, row = self.plan[tl], self.rows.get(tl)
            if state == "wait":
                if now >= self.boundary + 1 and traci.trafficlight.getPhase(tl) == 0:
                    switch = now - 1                        # second switch >= boundary shows the main-street green
                    end = coord_change_end(switch, p, self.min_green[tl])
                    traci.trafficlight.setRedYellowGreenState(tl, p["E"])
                    self.state[tl] = "hold"
                    self.rows[tl] = {"tl": tl, "boundary": self.boundary, "switch": switch, "program": self.program, "planned_end": end,
                                     "held_wrong": 0}
            elif state == "hold":
                row["held_wrong"] += traci.trafficlight.getRedYellowGreenState(tl) != p["E"]
                if now >= row["planned_end"]:
                    traci.trafficlight.setProgram(tl, self.program)
                    traci.trafficlight.setPhase(tl, 1)
                    traci.trafficlight.setPhaseDuration(tl, p["y0"])
                    self.state[tl] = "handed"
            else:
                phase = traci.trafficlight.getPhase(tl)
                if state == "handed":
                    row["green_end"], row["program_after"], row["after"] = now - 1, traci.trafficlight.getProgram(tl), [[phase, now - 1]]
                    self.state[tl] = "next" if phase == 0 else "after"
                elif phase != row["after"][-1][0]:
                    if state == "after":
                        row["after"].append([phase, now - 1])
                        if phase == 0:
                            self.state[tl] = "next"
                    else:
                        self.state[tl], row["next_green_end"] = "done", now - 1

    def done(self):
        return all(s == "done" for s in self.state.values())


def _coord_stepwise(tls, names, periods, end, guard, plans, min_green):
    """The coordinated time-of-day run on a pedestrian street: one step per second (the Supervisor acts every second); each change of
    programme as in _switch (_CoordChange, from the first second at or after the boundary). plans: {period: light_timings of its plan}"""
    import traci
    pending = list(periods[1:]) if len(names) > 1 else []
    transitions, change = [], None
    while traci.simulation.getTime() < end:
        traci.simulationStep()
        now = traci.simulation.getTime()
        guard.step()
        if change is None and pending and now >= pending[0][0]:
            boundary, period = pending.pop(0)
            change = _CoordChange(tls, f"tod_{period}", boundary, plans[period], min_green)
        if change is not None:
            change.step(now)
            if change.done():
                transitions += list(change.rows.values()); change = None
    if change is not None:
        transitions += list(change.rows.values())
    return transitions


def _switch(tls, program, boundary, end, plan, min_green):
    """From the boundary on, step 1 s at a time until every light has changed to the new programme (_CoordChange) and run the next
    main-street green under it, or until the end of the run. plan: the new plan's light_timings, one entry per light of tls"""
    import traci
    change = _CoordChange(tls, program, boundary, plan, min_green)
    while True:
        now = traci.simulation.getTime()
        change.step(now)
        if change.done() or now >= end - 1:
            return list(change.rows.values())
        traci.simulationStep()


def run_mpx(job, port, routes_fn=None):
    """campaign_b.run_job's max-pressure path with RunMPX; on the pedestrian streets inside c_pedestrians.make_run_class (all-red in the
    change interval, minimum green on call), with the persons added to the routes. routes_fn as in run_tod"""
    from dataclasses import replace
    import c_pedestrians as cp
    import c_routes
    arm, name, scenario, seed = job
    spec, started = parse_mpx(arm), time.time()
    condition, network = _street(name)
    sc = c_routes.parse_scenario(scenario)
    if sc is None:
        raise ValueError(f"max-pressure runs need a demand scenario (x<p>e, x<p>ed, ...), not {scenario!r}")
    peds = cp.rules_of(network) is not None
    cls = cp.make_run_class(make_mpx_class()) if peds else make_mpx_class()
    with tempfile.TemporaryDirectory(prefix="c_tod_mpx_", ignore_cleanup_errors=True) as tmp:
        warm = sc["warm"]
        vehicles = (routes_fn or routes)(condition, scenario, network, tmp, seed)
        run = cls("optimizer", "heavy", seed, end=7200.0 if warm else 3600.0, network=network, forecaster=None, with_baselines=False,
                  port=port, sensors=condition["sensors"], check=False, route_file=cp.route_files(vehicles, network, seed) if peds else vehicles,
                  base_program="0")
        run.turn_share = condition["turn"]
        if spec["max_green"]:
            run.rules = replace(run.rules, max_green=float(spec["max_green"]))
            for attr in ("look", "fallback_look", "teacher_look"):
                if hasattr(run, attr):
                    setattr(run, attr, replace(getattr(run, attr), max_green=float(spec["max_green"])))
        if warm:
            run.warm = run.start_forecast = 3600.0
        run.pressure_rule, run.mpx = (spec["interval"], spec["count"]), spec
        run.options, run.horizon, run.weight = "", 25, 1.0
        result = run.run()
        routes_sha = c_routes.fingerprint(vehicles) if sc["explicit"] else None
    out = {"arm": arm, "condition": name, "scenario": scenario, "seed": seed, "wait": result["wait"], "wait_after": run.wait_after, "after": run.after,
           "statistics": run.statistics, "forecast_error": run.forecast_error(), "saturation": run.saturation_degree(), "check_off": result["check_off"],
           "greens": len(run.green_durations), "green_max": max(run.green_durations, default=None),
           "green_mean": round(sum(run.green_durations) / len(run.green_durations), 2) if run.green_durations else None,
           "seconds": round(time.time() - started, 1), "finished": round(time.time()), "routes": routes_sha}
    if peds:
        out.update(pedestrians=run.ped_summary(), persons=getattr(run, "persons_after", None))
    return out


def key(job):
    return "|".join(map(str, job))


def run_queue(jobs, workers, path):
    """Runs the jobs not yet in `path` (jsonl, one result per line, as campaign_b.run_queue writes them). A failed run is reported and left
    out; running the same command again retries it"""
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line); done.add(key((r["arm"], r["condition"], r["scenario"], r["seed"])))
            except json.JSONDecodeError:
                pass
    todo = list(dict.fromkeys(tuple(j) for j in jobs if key(j) not in done))
    print(f"{len(todo)} of {len(jobs)} runs to do on {workers} workers", flush=True)
    begun, n, failed = time.time(), 0, 0
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_quiet, max_tasks_per_child=25) as pool:
        futures = {pool.submit(run_job, j, 30000 + i % 19000): j for i, j in enumerate(todo)}
        for f in as_completed(futures):
            try:
                r = f.result()
            except Exception as error:   # noqa: BLE001
                failed += 1; print(f"  failed {key(futures[f])}: {type(error).__name__}: {error}", flush=True); continue
            with open(path, "a", encoding="utf-8") as out:
                out.write(json.dumps(r) + "\n")
            n += 1
            if n % 100 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} runs, {time.time() - begun:.0f} s", flush=True)
    print(f"DONE {n} runs, {failed} failed, {time.time() - begun:.0f} s", flush=True)


# ---------------------------------------------------------------- job lists (pure Python)

def grid(arms, streets, loads, seeds):
    return [(a, s, l, k) for k in seeds for a in arms for s in streets for l in loads]


def tod_jobs(best, streets=STREETS, loads=LOADS, seeds=TEST_SEEDS, kinds=("fixed", "coord")):
    arms = tod_arms(best, streets, kinds)
    return [(arms[s][k], s, l, seed) for seed in seeds for s in streets for l in loads for k in kinds]


def cross_level_jobs(plans, streets=STREETS, loads=LOADS, seeds=TEST_SEEDS, kinds=("fixed", "coord")):
    """Each known-demand plan of campaign B (config/standard_plans.json) at the other demand levels of its street. Returns (jobs, table);
    jobs holds every simulation once (one arm can be the chosen plan at several levels); table names, for each plan and level it is run at,
    the arm, so the analysis can attribute every run: [{street, kind, tuned_at, run_at, arm}]"""
    table = [{"street": s, "kind": k, "tuned_at": level_of(t), "run_at": level_of(r), "scenario": r, "arm": plans[f"{s}|{level_of(t)}"][k]["arm"]}
             for s in streets for k in kinds for t in loads for r in loads if r != t]
    jobs = list(dict.fromkeys((row["arm"], row["street"], row["scenario"], seed) for seed in seeds for row in table))
    return jobs, table


def known_jobs(plans, streets=STREETS, loads=LOADS, seeds=TEST_SEEDS, kinds=("fixed", "coord")):
    """The known-demand plans at their own level: the upper reference"""
    return list(dict.fromkeys((plans[f"{s}|{level_of(l)}"][k]["arm"], s, l, seed) for seed in seeds for s in streets for l in loads for k in kinds))


def mp_arms(max_green=P1_MAX_GREEN):
    """The re-check grid: every interval and count with each flag set; u (no downstream term) is a diagnostic"""
    return [f"mpx:{i}-{c}" + (f"-{f}" if f else "") + f"/g{max_green}" for i in MP_INTERVALS for c in MP_COUNTS for f in MP_FLAGS]


def mp_recheck_jobs(plans, streets=TUNING_STREETS, loads=LOADS, seeds=DEV_SEEDS[:3], max_green=P1_MAX_GREEN):
    """Development seeds only. References in the same cells: campaign B's chosen max-pressure (as it was, and with P1's maximum green),
    the look-ahead controller without a forecast with P1's maximum green, and the known-demand fixed-time and coordinated plans"""
    jobs = grid(mp_arms(max_green), streets, loads, seeds)
    for s in streets:
        for l in loads:
            cell = plans[f"{s}|{level_of(l)}"]
            for arm in (cell["mp"]["arm"], cell["mp"]["arm"] + f"/g{max_green}", f"none/h25/w1/aydt2/g{max_green}", cell["fixed"]["arm"], cell["coord"]["arm"]):
                jobs += [(arm, s, l, seed) for seed in seeds]
    return list(dict.fromkeys(jobs))


def counts(plans=None):
    """Run counts of every part, computed from the code"""
    out = {"design_settings": {}, "tuning_runs": {}}
    for s in STREETS:
        n = network_json(s)
        for kind in ("fixed", "coord"):
            m = len(design_settings(kind, n))
            out["design_settings"][f"{s}|{kind}"] = m
            out["tuning_runs"][f"{s}|{kind}"] = len(DESIGN) * halving_runs(kind, m)
    out["tuning_total"] = sum(out["tuning_runs"].values())
    out["tod_test"] = len(STREETS) * len(LOADS) * len(TEST_SEEDS) * 2
    out["tod_dev"] = len(STREETS) * len(LOADS) * 3 * 2
    if plans:
        jobs, table = cross_level_jobs(plans)
        out["cross_level"] = {"plan_level_pairs": len(table), "rows_with_seeds": len(table) * len(TEST_SEEDS), "distinct_runs": len(jobs)}
        out["known"] = len(known_jobs(plans))
        out["mp_recheck"] = len(mp_recheck_jobs(plans))
    return out


# ---------------------------------------------------------------- checks without SUMO

def selftest():
    """Checks of the pure-Python parts; raises AssertionError on the first failure"""
    import campaign_b as b
    checks = 0

    # 1. the schedule follows capacity_plan
    base = network_json("base")
    assert tod_periods(base, "x85") == [(0, "off"), (600, "peak"), (2700, "off")], tod_periods(base, "x85")
    assert tod_periods(base, "w55") == [(0, "off"), (600, "peak"), (2700, "off"), (4200, "peak"), (6300, "off")]
    for bad in ("c55", "heavy", "x55f", "e55"):
        try:
            tod_periods(base, bad); raise AssertionError(bad)
        except ValueError:
            pass
    # the explicit-vehicle scenarios of Stage 1 and 2 have the schedule of their flow scenario (review blocker 2)
    for name, flows in (("x85e", "x85"), ("x40ed", "x40"), ("w55e", "w55"), ("w70ed", "w70")):
        assert tod_periods(base, name) == tod_periods(base, flows), name
        assert _span(name) == _span(flows), name
    assert _span("w55e") == (7200.0, 3600.0) and _span("x55e") == (3600.0, b.WARM)
    assert LOADS == ("x40e", "x55e", "x70e", "x85e", "x100e") and [level_of(l) for l in LOADS] == list(LEVELS)
    checks += 5

    # 1b. route files: explicit scenarios through c_routes with the run's seed; unknown names raise (review blocker 2, finding 16)
    import c_routes
    with tempfile.TemporaryDirectory() as tmp:
        cond = {"network": "base", "turn": 0.0}
        mine = routes(cond, "x55e", base, tmp, 101)
        first = c_routes.fingerprint(mine)
        with tempfile.TemporaryDirectory() as tmp2:
            assert c_routes.fingerprint(c_routes.routes_for(cond, "x55e", base, tmp2, 101)) == first
        assert c_routes.fingerprint(routes(cond, "x55e", base, tmp, 102)) != first
        for bad in ("heavy", "moderate", "x55q", "y55"):
            try:
                routes(cond, bad, base, tmp, 101); raise AssertionError(bad)
            except ValueError:
                pass
        try:
            routes(cond, "x55e", base, tmp, None); raise AssertionError("explicit routes without a seed")
        except ValueError:
            pass
    checks += 1

    # 2. design demand: the peak rate of capacity_plan, constant
    for street in STREETS:
        n = network_json(street)
        for pct in (55, 85):
            d, p = design_plan(n, pct), b.capacity_plan(n, pct)
            for k in ("eb", "wb", "cross"):
                assert d[k] == [(0, 3600, p[k][1][2])] and p[k][1][:2] == (600, 2700), (street, k)
    checks += 1

    # 3. settings: the grid, the minimum-green rule, no repeated programme
    for street in STREETS:
        n, lost = network_json(street), yellow_sum(network_json(street))
        for kind in ("fixed", "coord"):
            arms = design_settings(kind, n)
            seen = set()
            for a in arms:
                c, s, o = a.split(":")[1].split("-")[:3]
                main, cross = standard.greens(int(c), float(s), lost)
                assert int(c) in TOD_CYCLES and main >= standard.MIN_GREEN and cross >= standard.MIN_GREEN and main + cross + lost == int(c)
                assert (c, main, o) not in seen; seen.add((c, main, o))
            assert {int(a.split(":")[1].split("-")[0]) for a in arms} == ({c for c in TOD_CYCLES if c >= 30} if lost == 10 else set(TOD_CYCLES)), street
    assert yellow_sum(network_json("fast")) == 10 and yellow_sum(base) == 6
    checks += 1

    # 4. arm names
    assert tod_arm("fixed", "fixed:40-0.69-0.5", "fixed:60-0.75-0.125") == "tod-fixed:40-0.69-0.5+60-0.75-0.125"
    assert parse_tod("tod-coord:40-0.75-0.5-3+60-0.75-0.125-2") == ("coord", {"off": "coord:40-0.75-0.5-3", "peak": "coord:60-0.75-0.125-2"})
    for bad in ("tod-fixed:40-0.69+60-0.75-0.125", "tod-act:30-1.5+50-1.5", "tod-coord:40-0.75-0.5+60-0.75-0.125"):
        try:
            parse_tod(bad); raise AssertionError(bad)
        except ValueError:
            pass
    assert parse_mpx("mpx:9-queue-ln/g70") == {"interval": 9, "count": "queue", "flags": "ln", "max_green": 70}
    assert parse_mpx("mpx:15-link") == {"interval": 15, "count": "link", "flags": "", "max_green": None}
    for bad in ("mpx:9-lane", "mpx:9-zone-x", "mpx:9-zone-l/h25", "mpx:9-zone-l-n"):
        try:
            parse_mpx(bad); raise AssertionError(bad)
        except ValueError:
            pass
    checks += 4

    # 5. timeline: hand case. Cycle 40 (main 20, yellow 3, cross 14, yellow 3), offset 10; peak cycle 60 (main 33, 3, 21, 3), offset 50
    off = {"cycle": 40, "offset": 10, "main": 20, "y0": 3, "cross": 14, "y1": 3}
    peak = {"cycle": 60, "offset": 50, "main": 33, "y0": 3, "cross": 21, "y1": 3}
    segs = fixed_timeline({"off": off, "peak": peak}, [(0, "off"), (100, "peak")], 300)
    # positions in the off-peak cycle: E 0-20, Ey 20-23, N 23-37, Ny 37-40. Time 0 is position (0 - 10) mod 40 = 30: N for 7 s, Ny for 3 s,
    # then cycles begin at 10, 50, 90. The boundary 100 falls in the main green begun at 90: change at 100. The peak plan's main green ends at
    # 50 + 33 + 60 m = 83 + 60 m; the first such end at or after 100 + 10 is 143
    assert segs[:2] == [(0, 7, "N"), (7, 3, "Ny")], segs[:3]
    assert (90, 53, "E") in segs and (143, 3, "Ey") in segs and (146, 21, "N") in segs and (167, 3, "Ny") in segs and (170, 33, "E") in segs, segs[:12]
    # boundary 125 is position 35 of the cycle begun at 90: finish it (to 130), change at 130, main green until 143 (13 s)
    segs = fixed_timeline({"off": off, "peak": peak}, [(0, "off"), (125, "peak")], 300)
    assert (130, 13, "E") in segs and (143, 3, "Ey") in segs, segs[:12]
    # boundary 136 is position 6 of the cycle begun at 130 (main green): change at 136; 143 is less than 10 s later, so the green runs to 203
    segs = fixed_timeline({"off": off, "peak": peak}, [(0, "off"), (136, "peak")], 300)
    assert (130, 73, "E") in segs, segs[:12]
    checks += 3

    # 6. timeline: properties on random plans and schedules
    rng = random.Random(7)
    for _ in range(3000):
        lost = rng.choice((6, 10)); y = lost // 2
        plans = {}
        for name in ("off", "peak"):
            c = rng.choice([c for c in TOD_CYCLES if c - lost >= 2 * standard.MIN_GREEN])
            main, cross = standard.greens(c, rng.choice(standard.SHARES), lost)
            plans[name] = {"cycle": c, "offset": rng.randrange(c), "main": main, "y0": y, "cross": cross, "y1": y}
        periods = rng.choice(([(0, "off"), (600, "peak"), (2700, "off")], [(0, "off"), (600, "peak"), (2700, "off"), (4200, "peak"), (6300, "off")]))
        end = 7200 if len(periods) == 5 else 3600
        segs = fixed_timeline(plans, periods, end)
        t = 0
        for i, (s, d, k) in enumerate(segs):
            assert s == t and d > 0 and isinstance(d, int); t += d
            if i and k != "E":
                assert d == {"Ey": y, "Ny": y}.get(k, d)
            if i and k in ("E", "N") and s + d <= end:
                assert d >= standard.MIN_GREEN, (s, d, k)
            if i:
                assert (segs[i - 1][2], k) in (("E", "Ey"), ("Ey", "N"), ("N", "Ny"), ("Ny", "E")), (segs[i - 1], segs[i])
        assert t > end
        # in each period, once the change is over, every main-street green ends where its plan says
        bounds = [p[0] for p in periods] + [10 ** 9]
        for j, (start, name) in enumerate(periods):
            p = plans[name]
            mains = [s + d for s, d, k in segs if k == "E" and s >= start + 2 * 160 and s + d < bounds[j + 1]]
            assert all((e - p["offset"] - p["main"]) % p["cycle"] == 0 for e in mains), (name, p, mains[:3])
        # equal plans: no change, the plan's own cycle throughout
        same = fixed_timeline({"off": plans["off"], "peak": dict(plans["off"])}, periods, end)
        assert same == fixed_timeline({"off": plans["off"]}, [(0, "off")], end)
    checks += 1

    # 7. light_timings repeats standard.programme (needs network_sim and sumolib to read the net; skipped if they cannot be imported)
    try:
        import network_sim as ns
        read_groups = ns.phase_groups
    except Exception as error:   # noqa: BLE001
        print(f"  skipped the comparison with standard.programme: {type(error).__name__}: {error}")
        read_groups = None
    if read_groups is not None:
        import xml.etree.ElementTree as ET
        with tempfile.TemporaryDirectory() as tmp:
            for street in STREETS:
                n = network_json(street); n.setdefault("net_file", "arterial.net.xml")
                groups = read_groups(n)
                for arm in ("fixed:40-0.69-0.5", "fixed:150-0.8-0.875", "coord:26-0.62-0.125-3", "fixed:35-0.69-0.75"):
                    if street == "fast" and arm.startswith("coord:26"):
                        continue
                    path = standard.programme(n, arm, os.path.join(tmp, "p.xml"))
                    logics = ET.parse(path).getroot().findall("tlLogic")
                    for timing, logic in zip(light_timings(n, arm, groups), logics):
                        ph = [(int(float(p.get("duration"))), p.get("state")) for p in logic.findall("phase")]
                        assert int(logic.get("offset")) == timing["offset"]
                        assert ph == [(timing["main"], timing["E"]), (timing["y0"], timing["Ey"]), (timing["cross"], timing["N"]), (timing["y1"], timing["Ny"])], (street, arm)
                # the written time-of-day programme holds the timeline's phases
                plans = {"off": "fixed:40-0.69-0.5", "peak": "fixed:60-0.75-0.125"}
                periods = tod_periods(n, "x85")
                write_fixed_tod(n, plans, periods, 3600, os.path.join(tmp, "tod.xml"), groups)
                timings = {k: light_timings(n, a, groups) for k, a in plans.items()}
                for k, logic in enumerate(ET.parse(os.path.join(tmp, "tod.xml")).getroot().findall("tlLogic")):
                    segs = fixed_timeline({name: t[k] for name, t in timings.items()}, periods, 3600)
                    assert [(int(p.get("duration")), p.get("state")) for p in logic.findall("phase")] == [(d, timings["off"][k][key]) for _, d, key in segs]
                    assert logic.get("offset") == "0" and sum(d for _, d, _ in segs) > 3600
                # the coordinated pair: both programmes, the first period's last
                names = write_coord_tod(n, {"off": "coord:40-0.75-0.5-3", "peak": "coord:60-0.75-0.125-2"}, periods, os.path.join(tmp, "c.xml"))
                logics = ET.parse(os.path.join(tmp, "c.xml")).getroot().findall("tlLogic")
                assert names == ["off", "peak"] and [l.get("programID") for l in logics][-1] == "tod_off"
                assert len(logics) == 2 * len(n["intersections"])
                one = write_coord_tod(n, {"off": "coord:40-0.75-0.5-3", "peak": "coord:40-0.75-0.5-3"}, periods, os.path.join(tmp, "c1.xml"))
                assert one == ["off"] and len(ET.parse(os.path.join(tmp, "c1.xml")).getroot().findall("tlLogic")) == len(n["intersections"])
        checks += 1

    # 7b. pedestrian streets (review blocker 5): all-red phases, pedestrian minima, phase groups from network.json, one-signal offsets.
    #     A fake N-p street from the reference street's network.json: phases [EW, yellow, all-red, NS, yellow, all-red], minima 18 s.
    import copy
    import xml.etree.ElementTree as ET
    import c_pedestrians as cp
    fake = copy.deepcopy(base)
    fake["pedestrian_rules"] = {"all_red": 2.0}
    for inter in fake["intersections"]:
        (ge, se), (ye, sye), (gn, sn), (yn, syn) = inter["phases"]
        red = "r" * len(se)
        inter["phases"] = [[ge, se], [ye, sye], [2, red], [gn, sn], [yn, syn], [2, red]]
        inter["phase_groups"] = ["EW", None, None, "NS", None, None]
        inter["ped_min_green"] = {"EW": 18.0, "NS": 18.0}
    groups = groups_of(fake)
    t60 = light_timings(fake, "fixed:60-0.69-0.5", groups)
    assert [(p["main"], p["y0"], p["r0"], p["cross"], p["y1"], p["r1"], p["cycle"]) for p in t60][0] == (32, 3, 2, 18, 3, 2, 60), t60[0]
    t30 = light_timings(fake, "fixed:30-0.69-0.5", groups)
    assert (t30[0]["main"], t30[0]["cross"], t30[0]["cycle"]) == (18, 18, 46), t30[0]   # the cycle is lengthened to hold both minima
    with tempfile.TemporaryDirectory() as tmp:
        for arm in ("fixed:60-0.69-0.5", "fixed:30-0.69-0.25", "fixed:90-0.8-0.625"):
            path = cp.programme(fake, arm, os.path.join(tmp, "p.xml"))
            for timing, logic in zip(light_timings(fake, arm, groups), ET.parse(path).getroot().findall("tlLogic")):
                ph = [(int(float(q.get("duration"))), q.get("state")) for q in logic.findall("phase")]
                assert float(logic.get("offset")) == timing["offset"], arm     # c_pedestrians writes "0.0" when the cycle was lengthened
                assert ph == [(timing[d], timing[k]) for d, k in (("main", "E"), ("y0", "Ey"), ("r0", "Er"), ("cross", "N"), ("y1", "Ny"), ("r1", "Nr"))], (arm, ph)
        periods = tod_periods(fake, "x85e")
        write_fixed_tod(fake, {"off": "fixed:40-0.69-0.5", "peak": "fixed:60-0.75-0.125"}, periods, 3600, os.path.join(tmp, "tod.xml"))
        for logic in ET.parse(os.path.join(tmp, "tod.xml")).getroot().findall("tlLogic"):
            ph = [(int(q.get("duration")), q.get("state")) for q in logic.findall("phase")]
            reds = [i for i, (d, st) in enumerate(ph) if set(st) == {"r"}]
            assert reds and all(ph[i][0] == 2 and "y" in ph[i - 1][1] for i in reds), ph[:8]          # an all-red after every yellow
            assert all(d >= 18 for i, (d, st) in enumerate(ph) if 0 < i < len(ph) - 1 and "G" in st), ph[:8]   # every whole green >= PED_MIN
            assert len(reds) == sum(1 for d, st in ph if "y" in st), "one all-red per yellow"
        one = copy.deepcopy(fake); one["intersections"] = one["intersections"][:1]; one.pop("spacings", None)
        assert light_timings(one, "fixed:60-0.69-0.5", groups_of(one))[0]["offset"] == 0              # standard.offsets divides by zero here
        names = write_coord_tod(fake, {"off": "coord:40-0.75-0.5-3", "peak": "coord:60-0.75-0.125-2"}, periods, os.path.join(tmp, "c.xml"))
        logics = ET.parse(os.path.join(tmp, "c.xml")).getroot().findall("tlLogic")
        assert names == ["off", "peak"] and all(sum(1 for q in l.findall("phase") if set(q.get("state")) == {"r"}) == 2 for l in logics)
    plain_base = light_timings(base, "fixed:60-0.69-0.5", {i["tl"]: ["EW", None, "NS", None] for i in base["intersections"]})
    assert all(p["r0"] == p["r1"] == 0 for p in plain_base)    # Study-1 streets: no all-red, nothing changes
    checks += 1

    # 8. max-pressure: hand cases and the identity with campaign B's arithmetic
    sat = {"e": 1.0, "w": 1.0, "n": 0.5, "s": 0.5}
    assert group_pressure(["e", "w"], {"e": 5, "w": 3}, sat, {"e": (2, 1.0, 20.0), "w": None}) == 6.0
    assert group_pressure(["e", "w"], {"e": 5, "w": 3}, sat, {"e": (2, 1.0, 20.0), "w": None}, flags="u") == 8.0
    v = group_pressure(["e", "w"], {"e": 5, "w": 3}, sat, {"e": (10, 1.0, 20.0), "w": None}, {"e": 10.0, "w": 30.0}, "n")
    assert abs(v - ((0.5 - 0.5) + 0.1)) < 1e-12, v
    assert group_pressure(["e"], {"e": 1}, sat, {"e": (10, 1.0, 20.0)}, {"e": 10.0}, "n") == 0.0     # Kouvelas: at least 0
    assert group_pressure(["e"], {"e": 1}, sat, {"e": (10, 1.0, 20.0)}) == -9.0
    p = {"EW": 4.0, "NS": 6.0}.get
    assert max_pressure_decision(None, 30, p, None, 5, 10, 50)[0] == "MAINTAIN"
    assert max_pressure_decision("EW", 50, p, "NS", 5, 10, 50)[0] == "FORCE_SWITCH"
    assert max_pressure_decision("EW", 9, p, "NS", 5, 10, 50)[0] == "EXTEND"
    assert max_pressure_decision("EW", 12, p, "NS", 5, 10, 50)[1] == "between decisions"
    assert max_pressure_decision("EW", 15, p, "NS", 5, 10, 70)[0] == "SWITCH"
    assert max_pressure_decision("NS", 15, p, "EW", 5, 10, 70)[0] == "EXTEND"
    assert max_pressure_decision("EW", 15, p, "NS", 5, 10, 70, "l", 0.7)[0] == "SWITCH"     # 6 x 0.7 = 4.2 > 4
    assert max_pressure_decision("EW", 15, {"EW": 4.0, "NS": 5.0}.get, "NS", 5, 10, 70, "l", 0.7)[0] == "EXTEND"   # 3.5 < 4
    assert max_pressure_decision("EW", 15, {"EW": -4.0, "NS": -3.0}.get, "NS", 5, 10, 70, "l", 0.5)[0] == "SWITCH"  # negative: not scaled
    assert max_pressure_decision("EW", 15, {"EW": -2.8, "NS": -3.0}.get, "NS", 5, 10, 70, "l", 0.5)[0] == "EXTEND"
    assert abs(lost_time_factor(3, 1.44, 0.75, 10) - (1 - 3.69 / 13)) < 1e-12
    for _ in range(20000):                       # campaign_b RunB.max_pressure's sum, copied, against group_pressure without flags
        members = rng.sample(["e", "w", "n", "s"], rng.randint(1, 2))
        x = {a: rng.randint(0, 40) for a in members}
        sat = {a: rng.choice((0.513, 1.026, 0.406 * 3)) for a in members}
        down = {a: ((rng.randint(0, 40), 1 - rng.choice((0.0, 0.2, 0.35)) / rng.choice((4, 6)), 50.0) if rng.random() < 0.6 else None) for a in members}
        total = 0.0
        for a in members:
            after, share = down[a], (down[a][1] if down[a] else 0.0)
            total += sat[a] * (x[a] - (share * after[0] if after else 0.0))
        assert group_pressure(members, x, sat, down) == total
        spent, interval = rng.randint(0, 80), rng.choice((5, 10, 15, 20, 30))
        ref = "EXTEND" if spent < 10 or int(round(spent - 10)) % interval else None
        got = max_pressure_decision("EW", spent, {"EW": total, "NS": float(rng.randint(-20, 40))}.get, "NS", interval, 10, 50)[0]
        if spent >= 50:
            assert got == "FORCE_SWITCH"
        elif ref:
            assert got == ref
    checks += 3

    # 9. job lists
    plans = {f"{s}|{l}": {"fixed": {"arm": f"fixed:{40 + 10 * i}-0.69-0.5"}, "coord": {"arm": f"coord:{40 + 10 * i}-0.69-0.5-3"},
                          "act": {"arm": "act:30-1.5"}, "mp": {"arm": "mp:15-link"}} for s in STREETS for i, l in enumerate(LEVELS)}
    plans["base|x55"]["fixed"]["arm"] = plans["base|x40"]["fixed"]["arm"]
    jobs, table = cross_level_jobs(plans)
    assert len(table) == 7 * 2 * 5 * 4 and all(r["tuned_at"] != r["run_at"] for r in table)
    # base, fixed: the x40 and x55 plans are one arm, so their runs at x70, x85 and x100 are the same simulations (3 per seed)
    assert len(jobs) == len(table) * 10 - 3 * 10 and len(set(jobs)) == len(jobs)
    assert {(r["arm"], r["street"], r["scenario"], s) for r in table for s in TEST_SEEDS} == set(jobs)
    assert all(j[2] in LOADS for j in jobs) and all(r["run_at"] in LEVELS and r["tuned_at"] in LEVELS for r in table)
    best = {f"{s}|{DESIGN[p]}": {"fixed": {"arm": "fixed:40-0.69-0.5" if p == "off" else "fixed:60-0.75-0.125"},
                                 "coord": {"arm": "coord:40-0.75-0.5-3" if p == "off" else "coord:60-0.75-0.125-2"}} for s in STREETS for p in DESIGN}
    tj = tod_jobs(best)
    assert len(tj) == 7 * 5 * 10 * 2 and tj[0][0] == "tod-fixed:40-0.69-0.5+60-0.75-0.125" and {j[2] for j in tj} == set(LOADS)
    assert all(j[2] in LOADS for j in known_jobs(plans))
    mj = mp_recheck_jobs(plans)
    assert len(mp_arms()) == 45 and all(parse_mpx(a)["max_green"] == 70 for a in mp_arms())
    assert len(mj) == 4 * 5 * 3 * 45 + len({(a, s, l) for s in TUNING_STREETS for l in LEVELS for a in
                                            (plans[f"{s}|{l}"]["mp"]["arm"], plans[f"{s}|{l}"]["mp"]["arm"] + "/g70", "none/h25/w1/aydt2/g70",
                                             plans[f"{s}|{l}"]["fixed"]["arm"], plans[f"{s}|{l}"]["coord"]["arm"])}) * 3
    assert all(j[2] in LOADS for j in mj)
    assert halving_runs("fixed", 448) == 448 + 40 + 10 and halving_runs("coord", 336) == 336 + 40 + 10 + 75
    checks += 1

    # 10. the change of coordinated plan: the held green ends at the new plan's coordination, at least the minimum green after the change
    rng = random.Random(7)
    for _ in range(20000):
        cycle = rng.randint(26, 150); main = rng.randint(10, cycle - 16)
        p, now, mg = {"cycle": cycle, "offset": rng.randrange(cycle), "main": main}, float(rng.randint(0, 7200)), rng.choice((10, 19))
        t = coord_change_end(now, p, mg)
        assert t >= now + mg and (t - p["offset"] - p["main"]) % cycle == 0 and t - cycle < now + mg, (p, now, mg, t)
    assert coord_change_end(600.0, {"cycle": 60, "offset": 22, "main": 40}, 10) == 662.0   # J3 at 600 s in tests_c_tod check 5
    assert coord_change_end(601.0, {"cycle": 60, "offset": 0, "main": 40}, 10) == 640.0
    checks += 1

    # 11. _CoordChange follows fixed_timeline's change rule, with a stand-in for traci whose reads at T show second T - 1: the change at the
    # first second >= boundary of main-street green, the hold from the next read, and at planned_end setProgram, setPhase(1), setPhaseDuration(y0)
    import types

    class _Lights:
        def __init__(self, old, q):
            self.old, self.q, self.now, self.mode, self.log = old, q, 0.0, "old", []

        def getPhase(self, tl):
            if self.mode == "old":
                return 0 if ((self.now - 1) - self.old["offset"]) % self.old["cycle"] < self.old["main"] else 2
            return 0 if self.mode == "held" else 1

        def getRedYellowGreenState(self, tl):
            return self.q["E"] if self.mode == "held" else "rrrr"

        def getProgram(self, tl):
            return "online" if self.mode == "held" else "tod_x"

        def setRedYellowGreenState(self, tl, state):
            self.mode = "held"; self.log.append(("hold", self.now, state))

        def setProgram(self, tl, program):
            self.mode = "new"; self.log.append(("program", self.now, program))

        def setPhase(self, tl, k):
            self.log.append(("phase", self.now, k))

        def setPhaseDuration(self, tl, d):
            self.log.append(("duration", self.now, d))

    real_traci, rng = sys.modules.get("traci"), random.Random(11)
    try:
        for _ in range(3000):
            c0 = rng.randint(26, 150); old = {"cycle": c0, "offset": rng.randrange(c0), "main": rng.randint(10, c0 - 16)}
            c1 = rng.randint(26, 150)
            q = {"cycle": c1, "offset": rng.randrange(c1), "main": rng.randint(10, c1 - 16), "E": "GGrr", "y0": rng.choice((3, 4))}
            boundary, mg = rng.randint(600, 7200), rng.choice((10, 19))
            lights = _Lights(old, q)
            sys.modules["traci"] = types.SimpleNamespace(trafficlight=lights)
            change = _CoordChange(["J"], "tod_x", boundary, [q], [mg])
            for now in range(boundary, boundary + 3 * (c0 + c1)):
                lights.now = float(now); change.step(float(now))
                if lights.mode == "new":
                    break
            pos = (boundary - old["offset"]) % c0
            switch = boundary if pos < old["main"] else boundary + c0 - pos        # fixed_timeline: green at the boundary, else next green
            end = coord_change_end(switch, q, mg)
            row = change.rows["J"]
            assert (row["switch"], row["planned_end"], row["held_wrong"]) == (switch, end, 0), (old, q, boundary, mg, row, switch, end)
            assert lights.log == [("hold", switch + 1, "GGrr"), ("program", end, "tod_x"), ("phase", end, 1), ("duration", end, q["y0"])], lights.log
    finally:
        if real_traci is None:
            sys.modules.pop("traci", None)
        else:
            sys.modules["traci"] = real_traci
    checks += 1

    # the superseded 'run' command: look-ahead and mp: arms go to campaign_c.run_job (its guards), never to campaign_b.run_job (checker 24, 6)
    import campaign_c
    sent, real_c, real_b = [], campaign_c.run_job, b.run_job
    campaign_c.run_job = lambda job, port=30000: sent.append(("campaign_c", tuple(job))) or "c"
    b.run_job = lambda job, port=30000: sent.append(("campaign_b", tuple(job))) or "b"
    try:
        for arm in ("none/h25/w1/aydt2/g70", "mp:15-link", "mp:15-link/g70", "shared/h40/w1/aydt3/g70"):
            assert run_job((arm, "base", "x55e", 101)) == "c", arm
        assert [s[0] for s in sent] == ["campaign_c"] * 4, sent
    finally:
        campaign_c.run_job, b.run_job = real_c, real_b
    checks += 1
    print(f"selftest: {checks} groups of checks passed")


# ---------------------------------------------------------------- command line

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("tune", "jobs", "run", "counts", "selftest"))
    p.add_argument("--workers", type=int, default=56); p.add_argument("--streets", nargs="+", default=list(STREETS))
    p.add_argument("--file", default="tod_design"); p.add_argument("--kinds", nargs="+", default=["fixed", "coord"])
    p.add_argument("--best"); p.add_argument("--plans"); p.add_argument("--out"); p.add_argument("--jobs")
    p.add_argument("--seeds", default="401-410", help="test seeds of the job lists, first-last")
    a = p.parse_args()
    if a.command == "selftest":
        selftest()
    elif a.command == "counts":
        print(json.dumps(counts(json.load(open(a.plans)) if a.plans else None), indent=1))
    elif a.command == "tune":
        import campaign as c
        os.makedirs(c.OUT_DIR, exist_ok=True)
        tune(a.streets, list(DEV_SEEDS), a.workers, os.path.join(c.OUT_DIR, f"{a.file}.jsonl"), tuple(a.kinds))
    elif a.command == "jobs":
        if not (a.plans and a.out):
            p.error("jobs needs --plans and --out")
        first, last = map(int, a.seeds.split("-")); seeds = tuple(range(first, last + 1))
        plans, parts = json.load(open(a.plans)), {}
        if a.best:
            best = json.load(open(a.best))
            parts["tod_test"] = tod_jobs(best, seeds=seeds)
            parts["tod_dev"] = tod_jobs(best, seeds=DEV_SEEDS[:3])
        parts["cross"], table = cross_level_jobs(plans, seeds=seeds)
        parts["known"] = known_jobs(plans, seeds=seeds)
        parts["mp_recheck"] = mp_recheck_jobs(plans)
        os.makedirs(a.out, exist_ok=True)
        json.dump(table, open(os.path.join(a.out, "cross_table.json"), "w"), indent=0)
        for name, jobs in parts.items():
            json.dump(jobs, open(os.path.join(a.out, f"stage1_{name}.json"), "w")); print(name, len(jobs))
    else:
        import campaign as c
        print("NOTE: 'c_tod.py run' is superseded by campaign_c.py --file <name> --jobs <file> (job checks, guards, routes_c); "
              "look-ahead and mp: arms here go to campaign_c.run_job", flush=True)
        os.makedirs(c.OUT_DIR, exist_ok=True)
        run_queue(json.load(open(a.jobs)), a.workers, os.path.join(c.OUT_DIR, f"{a.file}.jsonl"))

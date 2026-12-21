"""
Tests of the Stage-2 networks (c_networks.py, c_pedestrians.py, c_isolated.py).

    python cloud_integration/tests_stage2_networks.py --local      # pure Python, no SUMO, no netconvert: any computer
    python cloud_integration/tests_stage2_networks.py --machine    # rented machine (SUMO 1.24, gcc): after
                                                                   #   python cloud_integration/c_networks.py --build all
                                                                   #   python cloud_integration/c_networks.py --discharge
                                                                   #   python cloud_integration/c_networks.py --fingerprints

--machine only LOADS the Stage-2 networks (60 s each, structure checks, no measures kept). Every check that looks at traffic
runs on the calibration streets (stage2_networks/calibration/), with seeds 901-903 and 991 that no Stage-2 run uses.
Expected outcome: every line PASS; the report is written to stage2_networks/calibration/machine_test_report.json.
"""
import argparse
import json
import math
import os
import random
import sys
import tempfile
import time
import traceback
import xml.etree.ElementTree as ET
from collections import Counter
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import c_isolated as ci  # noqa: E402
import c_networks as cn  # noqa: E402
import c_pedestrians as cp  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append({"test": name, "ok": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    return ok


def run_test(fn):
    try:
        fn()
    except Exception as error:   # a crash is a failure of that test, the others still run
        check(fn.__name__, False, f"{type(error).__name__}: {error}")
        traceback.print_exc()


# ====================================================================== local tests (pure Python)

def _builder_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_network_copy", cn.BUILD_NETWORK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def t_constants():
    bn = _builder_module()
    import generalization_arterial as ga
    same = (bn.ENTRY, bn.CROSS, bn.CROSS_ENTRY, bn.ADVANCE, bn.FAR_POS, bn.LANES, bn.CROSS_LANES, bn.MIN_GREEN, bn.MAX_GREEN) == \
           (cn.ENTRY, cn.CROSS, cn.CROSS_ENTRY, cn.ZONE, cn.FAR_POS, cn.LANES, cn.CROSS_LANES, cn.MIN_GREEN, cn.MAX_GREEN)
    check("constants equal arterial/build_network.py", same)
    check("training ranges equal generalization_arterial.py", (tuple(ga.TRAIN_SPACING), tuple(ga.TRAIN_KMH)) == (cn.TRAIN_SPACING, cn.TRAIN_KMH))


def t_layout_equals_builder():
    bn = _builder_module()
    bad = []
    for street in cn.STUDY1:
        d = cn.design(f"np_{street}")
        opts = cn.options_design(cn.study1_options(street))
        bn.SPACINGS, bn.COUNT, bn.SPEED = opts["links"], len(opts["xs"]), round(opts["kmh"] / 3.6, 2)
        nodes, edges = bn.layout()
        mine_nodes, mine_edges = cn.layout(d)
        if {k: (float(v[0]), float(v[1]), v[2]) for k, v in nodes.items()} != {k: v for k, v in mine_nodes.items()}:
            bad.append(f"{street} nodes")
        if {k: tuple(v) for k, v in edges.items()} != {k: (v[0], v[1]) for k, v in mine_edges.items()}:
            bad.append(f"{street} edges")
        if any(mine_edges[e][2] != bn.edge_lanes(e) for e in edges):
            bad.append(f"{street} lanes")
        spec = bn.spec()
        for k, inter in enumerate(spec["intersections"]):
            arms = cn.approach_edges(d, k)
            if {a: inter["approaches"][a]["edge"] for a in "nsew"} != {a: arms[a][0] for a in "nsew"}:
                bad.append(f"{street} approaches J{k}")
    check("N-p layouts equal build_network.layout of the Study-1 streets", not bad, ", ".join(bad))


def t_na_designs():
    import generalization_arterial as ga
    ok = True
    for name in ("na_rand2", "na_rand3"):
        want = next(iter(ga.training_layouts(count=1, seed=cn.N_A[name]["seed"], prefix="x").values()))
        ok &= cn.na_options(name) == want
    check("random N-a layouts are the generator's draws with seeds 2 and 3", ok, f"{cn.na_options('na_rand2')} | {cn.na_options('na_rand3')}")
    m = {n: cn.metadata(n) for n in cn.N_A}
    check("na_short blocks below the training range, speed inside", not m["na_short"]["inside_training_ranges"]["spacing"] and m["na_short"]["inside_training_ranges"]["speed"])
    check("na_fast speed above the training range, blocks inside", m["na_fast"]["inside_training_ranges"]["spacing"] and not m["na_fast"]["inside_training_ranges"]["speed"])
    check("na_eight has eight signals inside the training ranges", m["na_eight"]["signals"] == 8 and all(m["na_eight"]["inside_training_ranges"].values()))
    tt = [m[n]["block_travel_s"][0] for n in ("na_short", "na_fast", "na_eight")]
    check("block travel times of the sweep increase", tt == sorted(tt), str(tt))
    # 120 m is the shortest block that keeps the 80-m zone and the 15-m loop (lane = block - 20.8 m on these streets)
    check("a 100-m block cannot hold the detector layout, 120 m can", 100 - 20.8 < cn.ZONE + cn.FAR_POS < 120 - 20.8)
    need = cn.speeds_needed()
    check("speed buckets to measure are 60 and 80 km/h", sorted(need) == [60, 80], json.dumps(need))


def t_compose_matches_study1_programmes():
    bad = []
    for street in ("base",) + tuple(s for s in cn.STUDY1 if s != "base"):
        folder = os.path.join(HERE, "arterial" if street == "base" else os.path.join("arterial_variants", street))
        net = cn.read_net(os.path.join(folder, "arterial.net.xml"))
        stored = json.load(open(os.path.join(folder, "network.json")))
        d = cn.design(f"np_{street}")
        for k, inter in enumerate(stored["intersections"]):
            tl = inter["tl"]
            arms = cn.approach_edges(dict(d, sidewalks=False), k)
            edge_arm = {inc: a for a, (inc, _) in arms.items()}
            ph = inter["phases"]
            phases = cp.compose_phases(net["links"][tl], edge_arm, {}, {"NS": ph[0][0], "EW": ph[2][0]}, ph[1][0], 0.0)
            if [list(p) for p in phases] != [[float(a), b] for a, b in ph]:
                bad.append(f"{street} {tl}")
    check("compose_phases reproduces the programmes of the 7 Study-1 nets", not bad, ", ".join(bad))


def _fake_links_with_crossings():
    """Link table of a 4-arm signal as netconvert numbers it: N, E, S, W (right, straight, straight, left), then 4 crossings"""
    links, edges = [], {"n": "N0_J0", "e": "J1_J0", "s": "S0_J0", "w": "W_J0"}
    for k, arm in enumerate("nesw"):
        for j, d in enumerate("rssl"):
            links.append({"index": 4 * k + j, "kind": "vehicle", "from": edges[arm], "dir": d})
    for j, arm in enumerate("nesw"):
        links.append({"index": 16 + j, "kind": "crossing", "crossing": f":J0_c{j}"})
    return links, {v: k for k, v in edges.items()}, {f":J0_c{j}": arm for j, arm in enumerate("nesw")}


def t_compose_with_crossings():
    links, edge_arm, crossing_arm = _fake_links_with_crossings()
    phases = cp.compose_phases(links, edge_arm, crossing_arm, {"NS": 42, "EW": 42}, 3, 2)
    want = [(42.0, "GGGg" + "rrrr" + "GGGg" + "rrrr" + "rGrG"), (3.0, "yyyy" + "rrrr" + "yyyy" + "rrrr" + "rrrr"), (2.0, "r" * 20),
            (42.0, "rrrr" + "GGGg" + "rrrr" + "GGGg" + "GrGr"), (3.0, "rrrr" + "yyyy" + "rrrr" + "yyyy" + "rrrr"), (2.0, "r" * 20)]
    check("programme with crossings and all-red (hand case)", phases == want, str(phases))
    check("phase groups of that programme", cp.phase_groups_of(phases, links, edge_arm) == ["NS", None, None, "EW", None, None])
    check("PED_MIN of a 12.8-m crossing is 19 s (7 + 12.8/1.0668 = 18.9985; MUTCD 3.5 ft/s)", cp.ped_min_green(12.8) == 19)


def _fake_np_network(n=2):
    inters = []
    for k in range(n):
        west = f"J{k - 1}" if k else "W"
        east = f"J{k + 1}" if k < n - 1 else "E"
        aps = {"n": {"edge": f"N{k}_J{k}", "out_edge": f"J{k}_N{k}"}, "s": {"edge": f"S{k}_J{k}", "out_edge": f"J{k}_S{k}"},
               "w": {"edge": f"{west}_J{k}", "out_edge": f"J{k}_{west}"}, "e": {"edge": f"{east}_J{k}", "out_edge": f"J{k}_{east}"}}
        links, edge_arm, crossing_arm = _fake_links_with_crossings()
        phases = cp.compose_phases(links, edge_arm, crossing_arm, {"NS": 42, "EW": 42}, 3, 2)
        inters.append({"tl": f"J{k}", "approaches": aps, "phases": [list(p) for p in phases],
                       "phase_groups": cp.phase_groups_of(phases, links, edge_arm),
                       "link_groups": [cp.GROUP_OF_ARM[edge_arm[l["from"]]] if l["kind"] == "vehicle" else None for l in links],
                       "crossings": {c: cp.CROSSING_GROUP[a] for c, a in crossing_arm.items()}, "ped_min_green": {"NS": 18, "EW": 18}})
    return {"name": "fake", "intersections": inters, "spacing": 250.0, "spacings": [250.0] * (n - 1), "speed": 13.89, "lanes": 2,
            "pedestrian_rules": {"all_red": 2.0}}


def t_persons():
    net = _fake_np_network(2)
    a, b = cp.persons(net, "np_x", 301), cp.persons(net, "np_x", 301)
    c = cp.persons(net, "np_x", 302)
    check("persons: same name and seed give the same persons, another seed others", a == b and a != c)
    rate = len(cp.persons(net, "np_x", 301, hours=20)) / 20 / 8
    check("persons: about 60 per crossing per hour", abs(rate - cp.PED_PER_HOUR) < 4, f"{rate:.1f}")
    check("persons sorted by departure", [r[0] for r in a] == sorted(r[0] for r in a))
    walks = cp.crossing_walks(net["intersections"][0])
    corners = {arm: {cp.CORNER_OF_OUT[x] for x in cp.CROSSING_CORNERS[arm]} for arm in "nesw"}
    want = {"n": {"NW", "NE"}, "w": {"NW", "SW"}, "s": {"SW", "SE"}, "e": {"SE", "NE"}}
    check("each walk joins the two corners on either side of its crossing", corners == want and walks["n"] == ("J0_W", "J0_N0"), str(walks))
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "p.rou.xml")
        n = cp.write_persons(p, net, "np_x", 301)
        root = ET.parse(p).getroot()
        check("person file is valid XML with every person", len(root.findall("person")) == n and n > 0)


def t_callbook():
    book = cp.CallBook({("J0", "NS"): 18.0, ("J0", "EW"): 18.0})
    seq = [  # (now, green, spent, waiting)
        (1, "EW", 5, {}), (2, "EW", 6, {"NS": 1}), (3, "EW", 7, {"NS": 2}), (4, None, 0, {"NS": 2}), (8, "NS", 0, {"NS": 2})]
    for now, g, s, w in seq:
        book.observe("J0", g, s, now, w)
    check("call registered while red, served at the next green", book.calls == 1 and book.served == 1 and book.need("J0", "NS") == 18.0)
    book.observe("J0", None, 0, 20, {})   # the green ran from second 8 to second 18 (11 s): violation
    check("a served green shorter than PED_MIN counts as a violation", book.violations == 1)
    book2 = cp.CallBook({("J0", "NS"): 18.0, ("J0", "EW"): 18.0})
    for now, g, s, w in [(1, "NS", 3, {"NS": 1}), (2, "NS", 4, {}), (3, None, 0, {}), (6, "EW", 0, {})]:
        book2.observe("J0", g, s, now, w)
    check("a person at a green crossing does not call", book2.calls == 0 and book2.need("J0", "EW") is None)
    book3 = cp.CallBook({("J0", "NS"): 18.0, ("J0", "EW"): 18.0})
    for now, g, s, w in [(1, "EW", 5, {"NS": 1}), (2, None, 0, {}), (6, "NS", 0, {}), (30, None, 0, {})]:
        book3.observe("J0", g, s, now, w)
    check("a served green of 23 s is no violation", book3.violations == 0 and book3.served == 1)
    # TraCI reads (a read at T shows second T - 1): a green first read at 10 with 1 s spent began at second 9; first read gone at 27
    # means it ran seconds 9-25 = 17 s, 1 s short of 18: a violation (measured as 18 s before the correction of 2026-12-18)
    book4 = cp.CallBook({("J0", "NS"): 18.0, ("J0", "EW"): 18.0})
    for now, g, s, w in [(1, "EW", 5, {"NS": 1}), (2, None, 0, {}), (10, "NS", 1, {}), (27, None, 0, {})]:
        book4.observe("J0", g, s, now, w)
    check("a served green 1 s short of PED_MIN is a violation (TraCI reads)", book4.violations == 1 and book4.short[0][3] == 17.0)
    book5 = cp.CallBook({("J0", "NS"): 18.0, ("J0", "EW"): 18.0})
    for now, g, s, w in [(1, "EW", 5, {"NS": 1}), (2, None, 0, {}), (10, "NS", 1, {}), (28, None, 0, {})]:
        book5.observe("J0", g, s, now, w)
    check("a served green of exactly PED_MIN is no violation (TraCI reads)", book5.violations == 0 and book5.served == 1)


def t_supervisor_online():
    """Supervisor.step with a stand-in traci (review wf_93c91f3e-7f8): a called green short of its minimum is extended under an ordinary
    programme, never while the light runs SUMO's one-phase 'online' programme (the held green of a change of time-of-day plan)"""
    out = {}
    for program in ("tod_peak", "online"):
        tl = SimpleNamespace(now=0.0, state="rrrr", spent=0.0, set=[])
        tl.getRedYellowGreenState = lambda t, tl=tl: tl.state
        tl.getSpentDuration = lambda t, tl=tl: tl.spent
        tl.getProgram = lambda t, program=program: program
        tl.getNextSwitch = lambda t, tl=tl: tl.now + 1.0
        tl.setPhaseDuration = lambda t, d, tl=tl: tl.set.append(d)
        fake = SimpleNamespace(simulation=SimpleNamespace(getTime=lambda tl=tl: tl.now), trafficlight=tl)
        sup = object.__new__(cp.Supervisor)
        sup.network, sup.extend, sup.extensions = {}, True, 0
        sup.book = cp.CallBook({("J0", "EW"): 19.0, ("J0", "NS"): 19.0})
        sup.watch = SimpleNamespace(update=lambda now: None, waiting={})
        sup.link_groups = {"J0": ["EW", "EW", "NS", "NS"]}
        real = sys.modules.get("traci")
        sys.modules["traci"] = fake
        try:
            # second 1: all red, a person waits to cross with EW (a call); second 2: EW green, 1 s spent, the programme would end it in 1 s
            for now, state, spent, waiting in ((1.0, "rrrr", 2.0, {"EW": 1}), (2.0, "GGrr", 1.0, {})):
                tl.now, tl.state, tl.spent = now, state, spent
                sup.watch.waiting = {"J0": waiting}
                sup.step()
        finally:
            if real is not None:
                sys.modules["traci"] = real
            else:
                sys.modules.pop("traci", None)
        out[program] = [sup.extensions, tl.set]
    check("Supervisor: a short called green is extended under an ordinary programme, never on the 'online' programme of a held green",
          out["tod_peak"] == [1, [18.0]] and out["online"] == [0, []], json.dumps(out))


def t_freeze():
    """c_networks.freeze on a temporary folder (verification wf_96c3ada9-f39): refused until ROUTES.txt is listed; the first freeze records
    the protocol, the deviations file with its length, the code and the models, and check_frozen passes; a second freeze is refused and
    changes nothing; --refreeze keeps the old record beside it (not fingerprinted) and writes a new one that check_frozen accepts"""
    keep = {k: getattr(cn, k) for k in ("STAGE2_DIR", "FINGERPRINTS", "FROZEN", "ROUTES")}
    out = {}

    def refused(fn):
        try:
            fn()
        except PermissionError:
            return True
        return False
    with tempfile.TemporaryDirectory() as tmp:
        sd, exp = os.path.join(tmp, "stage2_networks"), os.path.join(tmp, "experiments")
        os.makedirs(sd); os.makedirs(exp)
        proto = os.path.join(exp, "CAMPAIGN_C.md")
        open(proto, "w", newline="\n").write("# protocol\n")
        open(os.path.join(exp, "CAMPAIGN_C_DEVIATIONS.md"), "w", newline="\n").write("# deviations\n")     # 13 bytes on every system
        open(os.path.join(sd, "a.txt"), "w").write("x")
        try:
            cn.STAGE2_DIR, cn.FINGERPRINTS = sd, os.path.join(sd, "FINGERPRINTS.txt")
            cn.FROZEN, cn.ROUTES = os.path.join(sd, "FROZEN.txt"), os.path.join(sd, "ROUTES.txt")
            cn.write_fingerprints()
            out["refused_without_routes"] = refused(lambda: cn.freeze(proto))
            open(cn.ROUTES, "w").write("routes\n")
            cn.write_fingerprints()
            cn.freeze(proto)
            rec, text = cn.frozen_record(), open(cn.FROZEN).read()
            out["first"] = (rec.get("CAMPAIGN_C.md") == cn._sha(proto) and "CAMPAIGN_C_DEVIATIONS.md" in rec
                            and "# CAMPAIGN_C_DEVIATIONS.md bytes: 13" in text and sum(k.startswith("code/") for k in rec) > 50)
            cn.check_frozen(proto)
            out["second_refused"] = refused(lambda: cn.freeze(proto)) and open(cn.FROZEN).read() == text
            time.sleep(1.1)
            cn.freeze(proto, refreeze=True)
            olds = [n for n in os.listdir(sd) if cn.OLD_FROZEN.match(n)]
            cn.check_frozen(proto)
            out["refreeze"] = len(olds) == 1 and open(os.path.join(sd, olds[0])).read() == text and not cn.verify(quiet=True)
        finally:
            for k, v in keep.items():
                setattr(cn, k, v)
    check("freeze: refused until ROUTES.txt is listed; records protocol, deviations (with length), code; once only; --refreeze keeps the old record",
          out == {"refused_without_routes": True, "first": True, "second_refused": True, "refreeze": True}, json.dumps(out))


def t_pedestrian_greens_and_programme():
    check("greens unchanged when long enough", cp.pedestrian_greens(90, 55, 25, 18, 18) == (90, 55, 25))
    check("short cross green raised, time from the main green", cp.pedestrian_greens(60, 38, 12, 18, 18) == (60, 32, 18))
    check("cycle lengthened when both minima do not fit", cp.pedestrian_greens(40, 20, 10, 18, 18) == (46, 18, 18))
    import network_sim as ns
    import standard
    bad = []
    for street in ("base", "six", "fast"):
        folder = os.path.join(HERE, "arterial" if street == "base" else os.path.join("arterial_variants", street))
        net = ns.load_network(folder)
        for arm in ("fixed:60-0.69-0.25", "coord:90-0.75-0.5-3", "act:50-2.5", "fixed:40-0.62-0"):
            with tempfile.TemporaryDirectory() as tmp:
                a = open(standard.programme(net, arm, os.path.join(tmp, "a.xml"))).read()
                b = open(cp.programme(net, arm, os.path.join(tmp, "b.xml"))).read()
            if a != b:
                bad.append(f"{street} {arm}")
    check("programme() writes exactly standard.programme on streets without crossings", not bad, ", ".join(bad))
    net = _fake_np_network(2)
    with tempfile.TemporaryDirectory() as tmp:
        root = ET.parse(cp.programme(net, "fixed:40-0.62-0", os.path.join(tmp, "p.xml"))).getroot()
    logic = root.find("tlLogic")
    durs = [float(p.get("duration")) for p in logic.findall("phase")]
    states = [p.get("state") for p in logic.findall("phase")]
    check("fixed plan on a crossing street: all-red after each yellow, greens >= PED_MIN, cycle lengthened",
          len(durs) == 6 and states[2] == "r" * 20 and states[5] == "r" * 20 and durs[0] >= 18 and durs[3] >= 18 and sum(durs) == 46, str(durs))


def t_capacity():
    import campaign_b as b
    import network_sim as ns
    net = ns.load_network(os.path.join(HERE, "arterial"))
    same = cp.capacity_plan(net, 85) == b.capacity_plan(net, 85)
    net2 = dict(net, pedestrian_rules={"all_red": 2.0})
    lower = cp.capacity_plan(net2, 85)["eb"][1][2] < b.capacity_plan(net, 85)["eb"][1][2]
    check("capacity_plan equals campaign_b's without all-red and is lower with it", same and lower)


class _Light(SimpleNamespace):
    pass


def t_views():
    import planners as pl
    rng = random.Random(5)
    light = _Light(tl="J0", approaches=["w", "n"], zone_lengths={"w": 80.0, "n": 80.0}, edges={"w": "W_J0", "n": "N0_J0"},
                   lengths={"w": 689.6, "n": 689.6})
    by_edge = {e: [(rng.uniform(0, 689), rng.choice([0.0, rng.uniform(3, 14)])) for _ in range(25)] for e in ("W_J0", "N0_J0")}
    chains = {("J0", "w"): [{"edge": "W_J0", "length": 689.6, "to_stop": 0.0, "feeder": None}],
              ("J0", "n"): [{"edge": "N0_J0", "length": 689.6, "to_stop": 0.0, "feeder": None}]}
    vehicles = SimpleNamespace(by_edge=by_edge)
    q1, x1 = pl.arrivals_from_positions(light, vehicles, 40, 13.89, weight=0.7)
    q2, x2 = ci.approach_inputs(light, by_edge, chains, 13.89, 40, 0.7, None, [], 0.0, {}, 0.96, {}, {})
    check("range view without a limit equals planners.arrivals_from_positions", q1 == q2 and all(np.array_equal(x1[a], x2[a]) for a in x1))
    q3, x3 = ci.approach_inputs(light, by_edge, chains, 13.89, 40, 1.0, 150.0, [], 0.0, {}, 0.96, {}, {})
    inside = {a: sum(1 for pos, v in by_edge[light.edges[a]] if 689.6 - pos <= 150 and v < 0.1) for a in "wn"}
    check("range view counts only the queue within range", q3 == inside, f"{q3} {inside}")
    check("green windows (hand case)", ci.green_windows([(74, "G"), (3, "y"), (13, "r")], 0, 2, 5.0, 100, 0.75)
          == [(5.0, 79.75), (95.0, 169.75)], str(ci.green_windows([(74, "G"), (3, "y"), (13, "r")], 0, 2, 5.0, 100, 0.75)))
    rel = ci.release_times([0.0, 0.0, 2.0, 50.0], [(5.0, 20.0), (40.0, 60.0)], 1.0, 1.5)
    check("feeder point queue (hand case)", rel == [6.5, 7.5, 8.5, 50.0], str(rel))
    rel2 = ci.release_times([0.0] * 5, [(0.0, 2.5), (10.0, 30.0)], 1.0, 1.5)
    check("queue not cleared in one green waits for the next", rel2 == [0.0, 1.0, 2.0, 11.5, 12.5], str(rel2))
    # feeder path: a vehicle standing at the feeder, released at green start + startup, then 339 m from standstill
    chains_f = {("J0", "w"): [{"edge": "FW_J0", "length": 339.0, "to_stop": 0.0, "feeder": None},
                              {"edge": "W_J0", "length": 340.0, "to_stop": 341.0, "feeder": "FW"}]}
    light_f = _Light(tl="J0", approaches=["w"], zone_lengths={"w": 80.0})
    _, xf = ci.approach_inputs(light_f, {"W_J0": [(339.0, 0.0)]}, chains_f, 13.89, 120, 1.0, None, [], 0.0, {}, 0.96,
                               {"FW": {"headway": 1.0, "startup": 1.5, "clear": 0.0}}, {"FW": [(10.0, 80.0)]})
    t = 11.5 + ci.time_to_stop(341.0, 0.0, 13.89)
    check("vehicle at the feeder arrives after its release", xf["w"][int(t)] == 1.0 and xf["w"].sum() == 1.0, f"{t:.1f}")
    _, xr = ci.approach_inputs(light_f, {"W_J0": [(339.0, 0.0)]}, chains_f, 13.89, 120, 1.0, 300.0, [], 0.0, {}, 0.96,
                               {"FW": {"headway": 1.0, "startup": 1.5, "clear": 0.0}}, {"FW": [(10.0, 80.0)]})
    check("range 300 m does not see the vehicle 342 m away", xr["w"].sum() == 0)
    up = [(30.0, "eb_0.1", "W_J0", 5.0)]
    _, xu = ci.approach_inputs(light_f, {}, chains_f, 13.89, 200, 1.0, None, up, 0.0, {}, 0.96,
                               {"FW": {"headway": 1.0, "startup": 1.5, "clear": 0.0}}, {"FW": [(0.0, 400.0)]})
    t_free = 30.0 + 335.0 / (13.89 * 0.96) + 341.0 / 13.89
    check("future vehicle through a green feeder", xu["w"].sum() == 1 and xu["w"][int(t_free)] == 1, f"{t_free:.1f}")
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "r.rou.xml")
        open(p, "w").write('<routes><route id="r1" edges="W_J0 FW_J0 J0_FE J0_E"/>'
                           '<vehicle id="a" depart="3.5" route="r1"/><trip id="b" depart="1" from="N0_J0" to="J0_S0" departPos="12"/>'
                           '<vehicle id="c" depart="9"><route edges="E_J0 FE_J0"/></vehicle></routes>')
        rows = ci.scheduled_vehicles(p)
    check("route file of explicit vehicles read", rows == [(1.0, "b", "N0_J0", 12.0), (3.5, "a", "W_J0", 5.0), (9.0, "c", "E_J0", 5.0)], str(rows))
    view = ci.ArrivalView(None, rows)
    view.departed = {"a"}
    check("upcoming leaves out vehicles that entered", [v[1] for v in view.upcoming(0.0, 10)] == ["b", "c"])


def t_run_classes():
    import campaign_b as b
    from pressure_controller import Decision, PressureRules
    import planners as pl
    base = b.make_run_class()
    composed = ci.make_run_class(cp.make_run_class(base))
    check("run classes compose (RunB -> pedestrians -> isolated)", issubclass(composed, base))

    class FakeBase:
        def __init__(self):
            self.network = _fake_np_network(1)
            self.actuator = SimpleNamespace(min_green_by_tl={})
            self.corrected, self.before = pl.Corrected(min_green=10, yellow=3), pl.Corrected(min_green=10, yellow=3)
            self.rules, self.yellow, self.seen = PressureRules(), 3.0, []

        def setup(self):
            pass

        def _decide(self, light, green, spent):
            self.seen.append((self.corrected.min_green, self.rules.min_green, self.actuator.min_green_by_tl.get(light.tl)))
            return Decision("SWITCH", "fake", "switch")

    Run = cp.make_run_class(FakeBase)
    run = Run()
    run.setup()
    check("all-red added to the planners' change interval", run.yellow == 5.0 and run.corrected.yellow == 5 and run.before.yellow == 5)
    clock = {"t": 0.0}
    run.ped_watch = SimpleNamespace(update=lambda now: None, waiting={})
    import traci
    real = traci.simulation.getTime
    traci.simulation.getTime = lambda: clock["t"]
    try:
        light = SimpleNamespace(tl="J0")
        out = []
        for t, g, s, w in [(1, "EW", 20, {}), (2, "EW", 21, {"NS": 1}), (3, None, 0, {"NS": 1}), (8, "NS", 0, {"NS": 1}),
                           (20, "NS", 12, {}), (26, "NS", 18, {})]:
            clock["t"] = float(t)
            run.ped_watch.waiting = {"J0": Counter(w)}
            out.append(run._decide(light, g, s).action)
    finally:
        traci.simulation.getTime = real
    check("hook: SWITCH before PED_MIN on a called green becomes EXTEND, allowed at 18 s", out == ["SWITCH", "SWITCH", "SWITCH", "EXTEND", "EXTEND", "SWITCH"], str(out))
    check("hook: the controller saw min green 18 s while the called green was short", run.seen[3] == (18.0, 18.0, 18.0) and run.seen[5][0] == 10, str(run.seen))
    check("hook: configurations restored after the decision", run.corrected.min_green == 10 and run.rules.min_green == 10)


def t_register_guard():
    if os.path.exists(cn.FROZEN):
        check("register('confirm') guard (skipped: FROZEN.txt exists)", True)
        return
    try:
        cn.register("confirm")
        ok = False
    except PermissionError:
        ok = True
    check("register('confirm') refused before the freeze", ok)
    import generalization_arterial as ga
    cn.register("pilot")
    check("register('pilot') makes the Stage-2 folders known", ga.network_folder("ni_platoon50") == cn.folder("ni_platoon50")
          and ga.network_folder("base") == os.path.join(HERE, "arterial") and "np_six" in ga.CONDITIONS)


def t_inputs():
    import scenarios
    bad = []
    for name in list(cn.N_P) + list(cn.N_I) + ["cal_ped", "cal_feeder"]:
        d = cn.design(name)
        files = cn.input_files(d)
        for text in files.values():
            ET.fromstring(text.split("\n", 2)[2])
        nodes, edges = cn.layout(d)
        routes = scenarios.arterial_routes(len(d["xs"]), 0.0)
        for first, last, _ in routes.values():
            if first not in edges or last not in edges:
                bad.append(f"{name} {first}/{last}")
        if d["sidewalks"] and files["arterial.con.xml"].count("<crossing") != 4 * len(d["xs"]):
            bad.append(f"{name} crossings")
        for k in range(len(d["xs"])):
            for inc, outg in cn.approach_edges(d, k).values():
                if inc not in edges or outg not in edges or edges[inc][1] != f"J{k}" or edges[outg][0] != f"J{k}":
                    bad.append(f"{name} J{k} {inc}")
        if d["feeder"]:
            length = abs(nodes["FW"][0]) + d["entry"]
            if abs(length - ci.APPROACH) > 1e-6 or abs(nodes["FW"][0]) != d["feeder"]:
                bad.append(f"{name} feeder geometry")
    check("netconvert inputs well formed; route-writer edges, approaches and feeders in place", not bad, ", ".join(bad))


def t_builder_on_study1_net():
    """The builder's stages after netconvert, run on the stored base net: network.json and detectors as build_network.py wrote them"""
    folder = os.path.join(HERE, "arterial")
    net = cn.read_net(os.path.join(folder, "arterial.net.xml"))
    d = dict(cn.design("np_base"), sidewalks=False, source=None, family="test")
    progs, extra = cn._programmes(d, net)
    got = cn._network_json(d, net, progs, extra)
    want = json.load(open(os.path.join(folder, "network.json")))
    same = all(got["intersections"][k]["approaches"][a][f] == want["intersections"][k]["approaches"][a][f]
               for k in range(4) for a in "nsew" for f in ("edge", "upstream", "length"))
    same &= [i["phases"] for i in got["intersections"]] == [[[float(x), y] for x, y in i["phases"]] for i in want["intersections"]]
    same &= got["kpi_edges"] == want["kpi_edges"] and got["spacing"] == want["spacing"] and got["speed"] == want["speed"]
    check("builder network.json equals build_network.py's on the base net", same)
    with tempfile.TemporaryDirectory() as tmp:
        cn._write_detectors(tmp, got, net)
        mine = open(os.path.join(tmp, "arterial.det.xml")).read().splitlines()[3:]
    stored = open(os.path.join(folder, "arterial.det.xml")).read().splitlines()[3:]
    check("builder detectors equal build_network.py's on the base net", mine == stored, f"{len(mine)} lines")
    # the same net with four crossings per signal injected after the 16 vehicle links (as netconvert numbers them)
    text = open(os.path.join(folder, "arterial.net.xml"), encoding="utf-8").read()
    extra_xml = []
    for k in range(4):
        arms = cn.approach_edges(d, k)
        for j, arm in enumerate("nesw"):
            inc, outg = arms[arm]
            extra_xml.append(f'<edge id=":J{k}_c{j}" function="crossing" crossingEdges="{inc} {outg}"><lane id=":J{k}_c{j}_0" index="0" allow="pedestrian" speed="2.78" length="12.80" width="4.00" shape="0,0 1,1"/></edge>')
            extra_xml.append(f'<edge id=":J{k}_w{j}" function="walkingarea"><lane id=":J{k}_w{j}_0" index="0" allow="pedestrian" speed="2.78" length="3.00" width="2.00" shape="0,0 1,1"/></edge>')
            extra_xml.append(f'<connection from=":J{k}_w{j}" to=":J{k}_c{j}" fromLane="0" toLane="0" tl="J{k}" linkIndex="{16 + j}" dir="s" state="M"/>')
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "x.net.xml")
        open(path, "w", encoding="utf-8").write(text.replace("</net>", "\n".join(extra_xml) + "\n</net>"))
        net2 = cn.read_net(path)
    d2 = dict(cn.design("np_base"))
    progs2, extra2 = cn._programmes(d2, net2)
    got2 = cn._network_json(d2, net2, progs2, extra2)
    j0 = got2["intersections"][0]
    ok = (len(j0["phases"]) == 6 and j0["phases"][2] == [2.0, "r" * 20] and j0["phase_groups"] == ["NS", None, None, "EW", None, None]
          and j0["ped_min_green"] == {"NS": 19, "EW": 19} and sorted(j0["crossings"].values()) == ["EW", "EW", "NS", "NS"]
          and j0["link_groups"][16:] == [None] * 4 and got2["pedestrian_rules"]["all_red"] == 2.0
          and all(a.get("out_edge") for a in j0["approaches"].values()))
    check("builder network.json with crossings: 6 phases, groups, minima, crossings", ok, json.dumps(j0["crossing_info"][:2]))
    check("crossing over the north arm served with the east-west group", j0["crossings"][":J0_c0"] == "EW" and j0["crossings"][":J0_c1"] == "NS")
    tll = cn._tll_text(progs2)
    root = ET.fromstring(tll.split("\n", 2)[2])
    check("tllogic file of the composed programmes is valid", len(root.findall("tlLogic")) == 4)
    replaced = cn._replace_programmes(text, progs2)
    check("fallback: programmes replaced in the net text", replaced.count("rrrrrrrrrrrrrrrrrrrr") >= 8 and "GGGgrrrrGGGgrrrrrGrG" in replaced)


def t_view_every_second():
    """review finding 4 (2026-12-18): the isolated run class feeds its view every simulated second, also when no decision reads it"""
    calls = []

    class Base:
        t = 0.0
        now = property(lambda self: self.t)

        def setup(self):
            pass

        def step(self):
            self.t += 1.0
            return {}

    run = ci.make_run_class(Base)()
    run.view = SimpleNamespace(step=lambda now: calls.append(now))
    for _ in range(5):
        run.step()
    check("isolated view fed every simulated second (review finding 4)", calls == [1.0, 2.0, 3.0, 4.0, 5.0], str(calls))
    view = ci.ArrivalView(None, [(1.0, "a", "W_J0", 5.0), (2.0, "b", "W_J0", 5.0)])
    view.time, view.feeders = 0.0, {}          # bind() sets the feeders; none on this fake signal
    import traci
    real = traci.simulation.getDepartedIDList
    traci.simulation.getDepartedIDList = lambda: ["a"]
    try:
        view.step(1.0); view.step(1.0)
    finally:
        traci.simulation.getDepartedIDList = real
    check("a departed vehicle leaves the clairvoyant view's future list", [v[1] for v in view.upcoming(1.0, 10)] == ["b"])


def local():
    for fn in (t_constants, t_layout_equals_builder, t_na_designs, t_compose_matches_study1_programmes, t_compose_with_crossings,
               t_builder_on_study1_net, t_persons, t_callbook, t_supervisor_online, t_freeze, t_pedestrian_greens_and_programme, t_capacity, t_views, t_run_classes,
               t_view_every_second, t_register_guard, t_inputs):
        run_test(fn)


# ====================================================================== machine tests (SUMO, gcc)

def _start(cmd):
    import traci
    traci.start(cmd)
    return traci


def _det_ids(path):
    root = ET.parse(path).getroot()
    return ({e.get("id"): e.get("lane") for e in root.findall("inductionLoop")},
            {e.get("id"): e.get("lane") for e in root.findall("laneAreaDetector")})


def m_built_and_fingerprints():
    missing = [n for n in cn.stage2_names() + list(cn.CALIBRATION) if not os.path.exists(os.path.join(cn.folder(n), "network.json"))]
    check("every Stage-2 and calibration network is built", not missing, ", ".join(missing))
    check("files match FINGERPRINTS.txt", os.path.exists(cn.FINGERPRINTS) and not cn.verify(quiet=True))


def m_smoke(name):
    """Load one network for 60 s with a few vehicles (and persons on N-p); structure checks only, no measures kept"""
    import network_sim as ns
    import sumolib
    net = ns.load_network(cn.folder(name))
    loops, zones = _det_ids(os.path.join(net["folder"], net["det_file"]))
    with tempfile.TemporaryDirectory() as tmp:
        routes = os.path.join(tmp, "r.rou.xml")
        ci.write_test_routes(routes, dict(net, pedestrian_rules=None), 40, 991, end=60.0)
        if cp.rules_of(net):
            routes = cp.route_files(routes, net, cp.PERSON_SEEDS[0])
        traci = _start([sumolib.checkBinary("sumo"), "-n", os.path.join(net["folder"], net["net_file"]), "-r", routes,
                        "--additional-files", net["det_file"] if os.path.isabs(net["det_file"]) else os.path.join(net["folder"], net["det_file"]),
                        "--seed", "991", "--end", "60", "--no-step-log", "true"])
        problems, persons, inserted, teleports = [], 0, 0, 0
        try:
            if set(traci.inductionloop.getIDList()) != set(loops):
                problems.append("induction loops differ from the det file")
            if set(traci.lanearea.getIDList()) != set(zones):
                problems.append("zone detectors differ from the det file")
            lanes = set(traci.lane.getIDList())
            for inter in net["intersections"]:
                tl = inter["tl"]
                logic = [l for l in traci.trafficlight.getAllProgramLogics(tl) if l.programID == "0"][0]
                if [(float(p.duration), p.state) for p in logic.phases] != [(float(a), b) for a, b in inter["phases"]]:
                    problems.append(f"{tl}: programme 0 differs from network.json")
                for a, ap in inter["approaches"].items():
                    car = ap.get("lane_ids") or [f"{ap['edge']}_{i}" for i in range(ap["lanes"])]
                    for i, lane in enumerate(car):
                        if loops.get(f"far_{ap['edge']}_{i}") != lane or zones.get(f"zone_{ap['edge']}_{i}") != lane:
                            problems.append(f"{ap['edge']}_{i}: detector not on car lane {lane}")
                        if "passenger" not in traci.lane.getAllowed(lane) and traci.lane.getAllowed(lane):
                            problems.append(f"{lane} does not allow cars")
                        far = traci.inductionloop.getPosition(f"far_{ap['edge']}_{i}")
                        start = traci.lanearea.getPosition(f"zone_{ap['edge']}_{i}")
                        if not far < start or abs(traci.lanearea.getLength(f"zone_{ap['edge']}_{i}") - cn.ZONE) > 0.2:
                            problems.append(f"{lane}: loop {far:.1f} m / zone from {start:.1f} m")
                for c in inter.get("crossing_info", []):
                    lane = c["id"] + "_0"
                    controlled = traci.trafficlight.getControlledLinks(tl)[c["link"]]
                    if lane not in lanes or abs(traci.lane.getLength(lane) - c["length"]) > 0.05:
                        problems.append(f"crossing {c['id']} missing or of another length")
                    if not controlled or not any(lane in link or c["id"] in " ".join(link) for link in controlled):
                        problems.append(f"crossing {c['id']} not at link {c['link']} of {tl}")
                if inter.get("crossing_info"):
                    walking = [l for l in lanes if l.startswith(f":{tl}_w")]
                    if len(walking) < 4:
                        problems.append(f"{tl}: {len(walking)} walking areas")
            for f in net.get("feeders", []):
                logic = [l for l in traci.trafficlight.getAllProgramLogics(f["tl"]) if l.programID == "0"][0]
                if [(float(p.duration), p.state) for p in logic.phases] != [(float(a), b) for a, b in f["phases"]]:
                    problems.append(f"feeder {f['tl']} programme differs")
            while traci.simulation.getTime() < 60:
                traci.simulationStep()
                persons = max(persons, traci.person.getIDCount())
                inserted += traci.simulation.getDepartedNumber()
                teleports += traci.simulation.getStartingTeleportNumber()
        finally:
            traci.close()
    if cp.rules_of(net) and persons == 0:
        problems.append("no person walked")
    if inserted == 0 or teleports:
        problems.append(f"{inserted} vehicles inserted, {teleports} teleports")
    check(f"smoke 60 s: {name}", not problems, "; ".join(problems[:6]))


def _run_like_campaign_b(RunClass, net, arm, seed, routes, end):
    """A run built as campaign_b.run_job builds it (controller without forecast), for the calibration tests"""
    import campaign_b as b
    from dataclasses import replace
    spec = b.parse(arm)
    run = RunClass("optimizer", "heavy", seed, end=end, network=net, forecaster=None, with_baselines=False, port=None, sensors=None,
                   check=False, route_file=routes, base_program="0")
    if spec["max_green"]:
        run.rules = replace(run.rules, max_green=float(spec["max_green"]))
        for attr in ("look", "fallback_look", "teacher_look"):
            setattr(run, attr, replace(getattr(run, attr), max_green=float(spec["max_green"])))
    run.options, run.horizon, run.weight = spec["options"], spec["horizon"] or 25, 1.0 if spec["weight"] is None else spec["weight"]
    return run, spec


def m_pedestrian_lookahead():
    """cal_ped, look-ahead controller of P1 (no forecast, 70-s maximum green) with the pedestrian hook, 1200 s at 70%"""
    import campaign_b as b
    import network_sim as ns
    net = ns.load_network(cn.folder("cal_ped"))
    base = cp.make_run_class(b.make_run_class())
    record = []

    class Recorded(base):
        # Read before the controller's decision, as the CallBook reads: a read at T then shows second T - 1 for every change, made by the
        # controller or by the programme. Reads after the step (the first version) saw a change the controller made at once but one the
        # programme made one second late, so a green that began after the all-red and was ended by the controller counted 1 s short: the
        # machine test of 2026-12-18 flagged 28 called greens of 18 s that ran 19 s (= PED_MIN) by the reads before the decision.
        def _decide(self, light, green, spent):
            state = ns.traci.trafficlight.getRedYellowGreenState(light.tl)
            out = super()._decide(light, green, spent)
            record.append((ns.traci.simulation.getTime(), light.tl, green, self.ped_watch.waiting.get(light.tl, Counter()).copy(), state))
            return out

    with tempfile.TemporaryDirectory() as tmp:
        routes = os.path.join(tmp, "r.rou.xml")
        ci.write_test_routes(routes, dict(net, pedestrian_rules=None), 70, 901, end=1200.0)
        run, _ = _run_like_campaign_b(Recorded, net, "none/h25/w1/aydt2/g70", 901, cp.route_files(routes, net, 901), 1200.0)
        run.run()
    s = run.ped_summary()
    check("cal_ped look-ahead: calls registered and served", s["calls"] > 10 and s["served"] > 10, json.dumps({k: s[k] for k in ("calls", "served", "overrides")}))
    check("cal_ped look-ahead: no called green shorter than PED_MIN (CallBook)", s["violations"] == 0, str(s["short"][:3]))
    check("cal_ped look-ahead: person delay read before the trip file is deleted", (run.persons_after or {}).get("persons", 0) > 0,
          json.dumps(run.persons_after))
    # independent recount from the recorded seconds: the green group comes from the light's own colours (the state read before the
    # decision, with the network's link groups), not from the controller's green or getSpentDuration (review wf_93c91f3e-7f8: with the
    # controller's green the recount only repeated the CallBook); a green begins and ends in the same reads, so its length is exact
    mins = cp.ped_minima(net)
    links = {spec["tl"]: spec["link_groups"] for spec in net["intersections"]}

    def shown(tl, state):
        groups = {grp for grp, c in zip(links[tl], state) if grp is not None and c in "Gg"}
        return groups.pop() if len(groups) == 1 and "y" not in state.lower() else None
    viol, greens, allred_ok, differ, seconds = 0, 0, True, 0, 0
    for tl in ("J0", "J1"):
        rows = [r for r in record if r[1] == tl]
        called, cur, start, served_now = set(), None, None, set()
        for t, _, g_ctl, waiting, state in rows:
            g = shown(tl, state)
            differ += g != g_ctl; seconds += 1
            if g != cur:
                if cur is not None and cur in served_now and t - start + 0.5 < mins[(tl, cur)]:
                    viol += 1
                served_now = {g} & called if g else set()
                called -= served_now
                if g is not None:
                    greens += 1
                cur, start = g, t
            for grp, n in waiting.items():
                if n and grp != g:
                    called.add(grp)
        states = [r[4] for r in rows]
        for i in range(1, len(states) - 3):
            if "y" in states[i - 1] and "y" not in states[i]:
                allred_ok &= set(states[i]) == {"r"} and set(states[i + 1]) == {"r"}
    check("cal_ped look-ahead: independent recount (green from the light's colours) finds no short called green", viol == 0,
          f"{greens} greens; the controller's green differs from the colours shown in {differ} of {seconds} decision seconds (information)")
    check("cal_ped: 2 s of all-red after every yellow", allred_ok)


TOD_TEST_PLANS = {"fixed": ("60-0.69-0.25", "80-0.62-0.5"), "coord": ("60-0.69-0.25-3", "80-0.62-0.5-3")}   # off-peak, peak


def m_tod_programmes_stage2():
    """Every Stage-2 network, pure Python (no simulation; review wf_93c91f3e-7f8): the time-of-day periods of each level (off-peak, peak
    from minute 10, off-peak from minute 45), the fixed and coordinated time-of-day programmes of a sample plan pair written and read back,
    and on N-p every green of the plans at least the pedestrian minimum of the crossings it serves"""
    import c_tod
    import network_sim as ns
    cn.install_discharge()     # the measured discharge at the new speeds, as campaign_c.configure installs it in every run's process
    bad, done = [], 0
    for name in cn.stage2_names():
        net = ns.load_network(cn.folder(name))
        for level in ("x40ed", "x55ed", "x70ed", "x85ed", "x100ed"):
            per = c_tod.tod_periods(net, level)
            if per != [(0, "off"), (600, "peak"), (2700, "off")]:
                bad.append(f"{name} {level}: periods {per}")
        groups, per = c_tod.groups_of(net), c_tod.tod_periods(net, "x70ed")
        with tempfile.TemporaryDirectory() as tmp:
            for kind, (off, peak) in TOD_TEST_PLANS.items():
                plans = {"off": f"{kind}:{off}", "peak": f"{kind}:{peak}"}
                path = os.path.join(tmp, f"{kind}.add.xml")
                if kind == "fixed":
                    c_tod.write_fixed_tod(net, plans, per, 3600.0, path)
                else:
                    c_tod.write_coord_tod(net, plans, per, path)
                logics = ET.parse(path).getroot().findall("tlLogic")
                if len(logics) < len(net["intersections"]) or any(float(ph.get("duration")) <= 0 for lg in logics for ph in lg.findall("phase")):
                    bad.append(f"{name} {kind}: {len(logics)} programmes for {len(net['intersections'])} lights, or a phase of 0 s")
                for plan in plans.values():
                    for k, (inter, t) in enumerate(zip(net["intersections"], c_tod.light_timings(net, plan, groups))):
                        ped = inter.get("ped_min_green") or {}
                        if ped and (t["main"] < ped.get("EW", 0) - 1e-9 or t["cross"] < ped.get("NS", 0) - 1e-9):
                            bad.append(f"{name} {plan} light {k}: greens {t['main']}/{t['cross']} below the pedestrian minima {ped}")
                done += 1
    check("time-of-day periods and programmes on every Stage-2 network (pure Python)", not bad and done == 2 * len(cn.stage2_names()),
          "; ".join(bad[:6]) or f"{done} programmes")


def m_tod_plans():
    """Time-of-day plans with their changes of plan on the calibration streets (review wf_93c91f3e-7f8: no time-of-day plan had run on a
    street with crossings or on an isolated signal): cal_ped (two signals with crossings: all-red phases, the Supervisor, the held green of a
    change of coordinated plan) and cal_feeder (a signal behind a fixed-time feeder); 3600 s at 70% (test routes), the plan changing at 600 s
    and 2700 s as on the Stage-2 levels (c_tod.tod_periods stands in: m_tod_programmes_stage2 checks it on the Stage-2 networks)"""
    import c_tod
    import network_sim as ns
    import standard
    periods = [(0, "off"), (600, "peak"), (2700, "off")]
    real_street, real_periods = c_tod._street, c_tod.tod_periods
    try:
        c_tod.tod_periods = lambda network, scenario: list(periods)
        for street in ("cal_ped", "cal_feeder"):
            net = ns.load_network(cn.folder(street))
            peds = cp.rules_of(net) is not None
            c_tod._street = lambda name, net=net: ({"network": name}, net)

            def routes_fn(condition, scenario, network, folder, seed, net=net):
                path = os.path.join(folder, "veh.rou.xml")
                ci.write_test_routes(path, dict(net, pedestrian_rules=None), 70, seed, end=3600.0)
                return path
            groups = c_tod.groups_of(net)
            index = {inter["tl"]: k for k, inter in enumerate(net["intersections"])}
            hold = [max(standard.MIN_GREEN, int(round((inter.get("ped_min_green") or {}).get("EW", 0)))) for inter in net["intersections"]]
            for kind, (off, peak) in TOD_TEST_PLANS.items():
                arm = f"tod-{kind}:{off}+{peak}"
                r = c_tod.run_tod((arm, street, "x70", 902), routes_fn=routes_fn)    # person files of the calibration streets: seeds 901-903
                ok_run = r["after"]["all"]["vehicles"] > 0 and r["after"]["all"].get("delay") is not None
                check(f"{street} {arm}: runs, delay measured", ok_run, json.dumps({k: r["after"]["all"].get(k) for k in ("vehicles", "entered", "delay")}))
                if peds:
                    c = r.get("pedestrian_check") or {}
                    check(f"{street} {arm}: calls served, no called green shorter than its minimum (Supervisor)",
                          c.get("served", 0) > 10 and c.get("violations") == 0, json.dumps({k: c.get(k) for k in ("calls", "served", "violations", "extensions", "short")}))
                    check(f"{street} {arm}: person delay measured", (r.get("persons") or {}).get("persons", 0) > 0 and r["persons"].get("delay") is not None,
                          json.dumps(r.get("persons")))
                if kind != "coord":
                    continue
                new = {"tod_peak": c_tod.light_timings(net, f"coord:{peak}", groups), "tod_off": c_tod.light_timings(net, f"coord:{off}", groups)}
                rows, wrong = r.get("transitions", []), []
                for row in rows:
                    k = index[row["tl"]]; p = new[row["program"]][k]
                    after = row.get("after", [])
                    lengths = [b[1] - a[1] for a, b in zip(after, after[1:])]
                    if peds:   # main yellow, all-red, cross green, cross yellow, all-red, main green
                        seq_ok = [a[0] for a in after] == [1, 2, 3, 4, 5, 0] and len(lengths) == 5 and lengths[0] == p["y0"] and lengths[1] == p["r0"] \
                            and 10 <= lengths[2] <= p["cross"] and lengths[3] == p["y1"] and lengths[4] == p["r1"]
                    else:
                        seq_ok = [a[0] for a in after] == [1, 2, 3, 0] and len(lengths) == 3 and lengths[0] == p["y0"] and 10 <= lengths[1] <= p["cross"] \
                            and lengths[2] == p["y1"]
                    ok = (seq_ok and row.get("held_wrong") == 0 and row.get("program_after") == row["program"] and after and after[0][1] == row.get("green_end")
                          and row.get("green_end") == row.get("planned_end") and (row["green_end"] - p["offset"] - p["main"]) % p["cycle"] == 0
                          and row["green_end"] - row["switch"] >= hold[k])
                    if not ok:
                        wrong.append(row)
                check(f"{street} {arm}: every change of plan held to the new plan's coordination, then yellow{', all-red' if peds else ''} and the "
                      f"new programme as the light shows it", len(rows) == 2 * len(index) and not wrong,
                      f"{len(rows)} changes (expected {2 * len(index)}); wrong: {json.dumps(wrong[:2])}")
    finally:
        c_tod._street, c_tod.tod_periods = real_street, real_periods


def m_pedestrian_plain():
    import network_sim as ns
    net = ns.load_network(cn.folder("cal_ped"))
    with tempfile.TemporaryDirectory() as tmp:
        routes = os.path.join(tmp, "r.rou.xml")
        ci.write_test_routes(routes, dict(net, pedestrian_rules=None), 70, 902, end=1200.0)
        for arm in ("act:50-2.5", "coord:60-0.69-0.25-3", "fixed:40-0.62-0"):
            r = cp.run_plain((arm, "cal_ped", "x70", 902), net, routes, warm=300.0, end=1200.0)
            c = r["pedestrian_check"]
            check(f"cal_ped {arm}: calls served, no short called green", c["served"] > 10 and c["violations"] == 0,
                  json.dumps({k: c[k] for k in ("calls", "served", "violations", "extensions")}))
            check(f"cal_ped {arm}: person delay measured", r["persons"].get("persons", 0) > 0 and r["persons"].get("delay") is not None,
                  json.dumps(r["persons"]))


def m_views():
    """cal_feeder: identity of the range view with the truth arm's formula, accuracy of the clairvoyant view, speed factors"""
    import campaign_b as b
    import network_sim as ns
    import planners as pl
    net = ns.load_network(cn.folder("cal_feeder"))
    base = ci.make_run_class(b.make_run_class())
    stats = {"identity": 0, "mismatch": 0, "pred": [], "seen": {}}

    class Probe(base):
        def step(self):
            out = super().step()
            now = self.now
            light = self.lights[0]
            for a in light.approaches:   # vehicles passing the zone entry (adv loops), by second
                for i in range(light.lane_counts[a]):
                    for vid in ns.traci.inductionloop.getLastStepVehicleIDs(f"adv_{light.edges[a]}_{i}"):
                        stats["seen"].setdefault((a, vid), now)
            if int(now) % 10 == 0 and now >= 300:
                self.view.step(now)
                approach_only = {k: v[:1] for k, v in self.view.chains.items()}
                q1, x1 = pl.arrivals_from_positions(light, self.vehicles, 40, net["speed"])
                q2, x2 = ci.approach_inputs(light, self.vehicles.by_edge, approach_only, net["speed"], 40, 1.0, None, [], now, {}, 0.96, {}, {})
                stats["identity" if q1 == q2 and all(np.array_equal(x1[a], x2[a]) for a in x1) else "mismatch"] += 1
                _, x = self.view.inputs(self, light, 80, 1.0, offset=cn.ZONE)
                stats["pred"].append((now, {a: x[a][10:70].sum() for a in x}))
            return out

    with tempfile.TemporaryDirectory() as tmp:
        routes = os.path.join(tmp, "r.rou.xml")
        ci.write_test_routes(routes, net, 40, 903, end=1500.0)
        run, spec = _run_like_campaign_b(Probe, net, ci.CLAIR_ARM.replace("aydt6", "aydt3"), 903, routes, 1500.0)
        ci.configure(run, spec["kind"], routes)
        run.run()
        f1 = ci.probe_speed_factors(net, routes, 903, end=900.0)
        actuated = os.path.join(tmp, "allgreen.add.xml")
        n_links = len(net["intersections"][0]["phases"][0][1])
        open(actuated, "w").write(f'<additional><tlLogic id="J0" type="static" programID="g" offset="0"><phase duration="900" state="{"G" * n_links}"/></tlLogic></additional>')
        import sumolib
        import traci
        f2 = {}
        traci.start([sumolib.checkBinary("sumo"), "-n", os.path.join(net["folder"], net["net_file"]), "-r", routes, "--additional-files", actuated,
                     "--seed", "903", "--end", "900", "--no-step-log", "true", "--no-warnings", "true"])
        try:
            while traci.simulation.getTime() < 900:
                traci.simulationStep()
                for vid in traci.simulation.getDepartedIDList():
                    f2[vid] = traci.vehicle.getSpeedFactor(vid)
        finally:
            traci.close()
    check("range view on the approach edge equals the truth arm's formula in a run", stats["mismatch"] == 0 and stats["identity"] > 50,
          f"{stats['identity']} equal, {stats['mismatch']} differ")
    errors, totals = [], []
    for now, pred in stats["pred"]:
        for a, p in pred.items():
            actual = sum(1 for (aa, _), t in stats["seen"].items() if aa == a and now + 10 <= t < now + 70)
            if now + 70 <= 1500:
                errors.append(abs(p - actual))
                totals.append(actual)
    rel = sum(errors) / max(sum(totals), 1)
    check("clairvoyant view at 40%: 60-s counts at the zone entry within 15% (relative mean absolute error)", rel <= 0.15, f"{rel:.3f}")
    same = [vid for vid in f1 if vid in f2 and abs(f1[vid] - f2[vid]) < 1e-9]
    RESULTS.append({"test": "speed factors identical under two programmes (information)", "ok": True,
                    "detail": f"{len(same)} of {len(set(f1) & set(f2))} equal"})
    print(f"INFO  speed factors identical under two programmes: {len(same)} of {len(set(f1) & set(f2))}")


def m_clair_timing():
    """Timing pilot of the clairvoyant reference on cal_feeder at 85% (seconds per simulated hour); informs the protocol"""
    import campaign_b as b
    import network_sim as ns
    net = ns.load_network(cn.folder("cal_feeder"))
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        routes = os.path.join(tmp, "r.rou.xml")
        ci.write_test_routes(routes, net, 85, 901, end=900.0)
        for arm in ("none/h25/w1/aydt2/g70", "range600/h40/w1/aydt3/g70", ci.CLAIR_ARM.replace("aydt6", "aydt4"), ci.CLAIR_ARM):
            RunClass = ci.make_run_class(b.make_run_class())
            run, spec = _run_like_campaign_b(RunClass, net, arm, 901, routes, 900.0)
            if ci.is_view_arm(spec["kind"]):
                ci.configure(run, spec["kind"], routes)
            started = time.time()
            run.run()
            out[arm] = round((time.time() - started) * 4, 1)
    RESULTS.append({"test": "timing pilot (information): wall seconds per simulated hour", "ok": True, "detail": json.dumps(out)})
    print("INFO  timing pilot, wall seconds per simulated hour:", out)
    check("clairvoyant reference runs at all", all(v > 0 for v in out.values()))


def m_plain_one_signal():
    """programme() and run_plain on a single signal without crossings (standard.offsets would divide by zero there)"""
    import network_sim as ns
    net = ns.load_network(cn.folder("cal_feeder"))
    with tempfile.TemporaryDirectory() as tmp:
        routes = os.path.join(tmp, "r.rou.xml")
        ci.write_test_routes(routes, net, 70, 902, end=900.0)
        rows = {arm: cp.run_plain((arm, "cal_feeder", "x70", 902), net, routes, warm=300.0, end=900.0) for arm in ("fixed:60-0.69-0", "coord:60-0.69-0-3", "act:50-2.5")}
    check("fixed/coord/act run on one signal with programme()", all(r["after"]["all"]["vehicles"] > 0 for r in rows.values()),
          json.dumps({a: round(r["after"]["all"]["delay"], 1) for a, r in rows.items()}))


def m_discharge():
    """Repeat the discharge measurement into a scratch file: plausible values, identical to calibration/discharge.json"""
    stored = os.path.join(cn.CALIBRATION_DIR, "discharge.json")
    out = cn.measure_discharge(out_file=os.path.join(cn.CALIBRATION_DIR, "machine_test_discharge.json"))
    ok = all(0.35 < r["rate_per_lane"] < 0.75 and 0.0 <= r["startup_loss"] < 5.0 for r in out.values())
    check("discharge measured on cal_k55 and cal_k80 (plausible ranges)", ok, json.dumps({k: (round(v["rate_per_lane"], 3), round(v["startup_loss"], 2), round(v["yellow_used"], 2)) for k, v in out.items()}))
    check("discharge repeats exactly the stored calibration/discharge.json", os.path.exists(stored) and json.load(open(stored)) == out)


def machine(skip_discharge=False):
    run_test(m_built_and_fingerprints)
    for name in cn.stage2_names():
        run_test(lambda name=name: m_smoke(name))
    for fn in (m_pedestrian_lookahead, m_pedestrian_plain, m_tod_programmes_stage2, m_tod_plans, m_plain_one_signal, m_views, m_clair_timing):
        run_test(fn)
    if not skip_discharge:
        run_test(m_discharge)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--local", action="store_true")
    p.add_argument("--machine", action="store_true")
    p.add_argument("--skip-discharge", action="store_true")
    a = p.parse_args()
    if a.local:
        local()
    if a.machine:
        machine(a.skip_discharge)
        os.makedirs(cn.CALIBRATION_DIR, exist_ok=True)
        with open(os.path.join(cn.CALIBRATION_DIR, "machine_test_report.json"), "w") as f:
            json.dump(RESULTS, f, indent=1)
    failed = [r for r in RESULTS if not r["ok"]]
    print(f"\n{len(RESULTS) - len(failed)} passed, {len(failed)} failed")
    sys.exit(1 if failed else 0)

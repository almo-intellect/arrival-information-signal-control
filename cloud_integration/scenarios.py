"""
Traffic scenarios for the corridor network (cloud_integration/corridor/).

A demand plan maps each direction of travel to piecewise-constant rates:

    {"e": [(begin_s, end_s, vehicles_per_second), ...], "w": [...], "n": [...], "s": [...]}

where "e" means cars that enter at the east end and drive west through the center.
SUMO reads period="exp(X)" as a RATE of X vehicles per second, and it silently drops
flows that are not sorted by begin time, so write_routes() sorts them.
"""

import os
import random
from typing import Dict, List, Tuple

CORRIDOR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corridor")

# direction -> (first edge, last edge)
ROUTES = {"n": ("n_in", "s_out"), "s": ("s_in", "n_out"), "e": ("e_in", "w_out"), "w": ("w_in", "e_out")}


def car_type(max_speed: float = 13.89) -> str:
    """The car type; its top speed (m/s) should match the road's speed limit"""
    return (f'<vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5" minGap="2.5" '
            f'maxSpeed="{max_speed:g}"/>')


VTYPE = car_type()

Plan = Dict[str, List[Tuple[float, float, float]]]


def _constant(ew: float, ns: float, duration: float = 3600) -> Plan:
    return {"e": [(0, duration, ew)], "w": [(0, duration, ew)],
            "n": [(0, duration, ns)], "s": [(0, duration, ns)]}


DEMO_SCENARIOS = {
    "platoons": {
        "label": "platoons from upstream lights",
        "description": "720 veh/h each way east-west, 360 veh/h north-south. The mid-block lights "
                       "cycle (east 70 s, west 80 s), so east-west cars arrive in platoons.",
        "routes": "platoons.rou.xml",
        "upstream": "upstream_platoons.add.xml",
        "plan": _constant(0.2, 0.1),
    },
    "constant": {
        "label": "constant random arrivals",
        "description": "720 veh/h each way east-west, 360 veh/h north-south, random (Poisson) "
                       "arrivals: the mid-block lights stay green.",
        "routes": "constant.rou.xml",
        "upstream": "upstream_green.add.xml",
        "plan": _constant(0.2, 0.1),
    },
    "rush": {
        "label": "rush-hour surges",
        "description": "400 veh/h east-west with a surge to 1,200 veh/h from 15-30 min; 250 veh/h "
                       "north-south with a surge to 900 veh/h from 30-45 min. Mid-block lights stay green.",
        "routes": "rush.rou.xml",
        "upstream": "upstream_green.add.xml",
        "plan": {
            "e": [(0, 900, 0.11), (900, 1800, 0.33), (1800, 3600, 0.11)],
            "w": [(0, 900, 0.11), (900, 1800, 0.33), (1800, 3600, 0.11)],
            "n": [(0, 1800, 0.07), (1800, 2700, 0.25), (2700, 3600, 0.07)],
            "s": [(0, 1800, 0.07), (1800, 2700, 0.25), (2700, 3600, 0.07)],
        },
    },
}


def write_routes(path: str, plan: Plan, comment: str = ""):
    """Write a SUMO route file for a demand plan (flows sorted by begin time)"""
    flows = sorted((begin, end, rate, direction, k)
                   for direction, parts in plan.items()
                   for k, (begin, end, rate) in enumerate(parts) if rate > 0 and end > begin)
    lines = ['<?xml version="1.0" encoding="UTF-8"?>']
    if comment:
        lines.append(f"<!-- {comment} -->")
    lines.append('<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
                 'xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">')
    lines.append(f"    {VTYPE}")
    for begin, end, rate, direction, k in flows:
        first, last = ROUTES[direction]
        lines.append(f'    <flow id="{direction}{k}" type="car" begin="{begin:g}" end="{end:g}" '
                     f'period="exp({rate:.4f})" from="{first}" to="{last}" departLane="best" departSpeed="max"/>')
    lines.append("</routes>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def random_plan(rng: random.Random, duration: float = 3600) -> Plan:
    """Random piecewise-constant demand: east-west 290-900 veh/h base, north-south 140-610, x0.6-1.6 swings"""
    plan = {}
    for direction in "ewns":
        base = rng.uniform(0.08, 0.25) if direction in "ew" else rng.uniform(0.04, 0.17)
        parts, t = [], 0.0
        while t < duration:
            end = min(duration, t + rng.uniform(600, 1200))
            parts.append((round(t), round(end), base * rng.uniform(0.6, 1.6)))
            t = end
        plan[direction] = parts
    return plan


# ---------------------------------------------------------------- arterial (V10)
# Plans for the arterial: "eb"/"wb" = cars driving the whole arterial east/west,
# "cross" = cars crossing at each light, per direction and per cross street.

ARTERIAL_SCENARIOS = {
    "moderate": {
        "label": "moderate traffic",
        "description": "800 veh/h each way along the arterial, 300 veh/h each way on every cross street.",
        "routes": "moderate.rou.xml",
        "plan": {"eb": [(0, 3600, 0.222)], "wb": [(0, 3600, 0.222)], "cross": [(0, 3600, 0.083)]},
    },
    "heavy": {
        "label": "heavy traffic",
        "description": "1,200 veh/h each way along the arterial, 400 veh/h each way on every cross street.",
        "routes": "heavy.rou.xml",
        "plan": {"eb": [(0, 3600, 0.333)], "wb": [(0, 3600, 0.333)], "cross": [(0, 3600, 0.111)]},
    },
    "rush": {
        "label": "rush hour",
        "description": "The arterial surges from 600 to 1,300 veh/h each way from 15-40 min; the cross "
                       "streets from 250 to 450 veh/h from 25-50 min.",
        "routes": "rush.rou.xml",
        "plan": {
            "eb": [(0, 900, 0.167), (900, 2400, 0.361), (2400, 3600, 0.167)],
            "wb": [(0, 900, 0.167), (900, 2400, 0.361), (2400, 3600, 0.167)],
            "cross": [(0, 1500, 0.069), (1500, 3000, 0.125), (3000, 3600, 0.069)],
        },
    },
}


def arterial_routes(count: int, turn: float = 0.0) -> Dict[str, Tuple[str, str, float]]:
    """
    Route name -> (first edge, last edge, share of its entry's traffic) for an arterial with
    `count` lights. With a turn share, that share of every entry's cars turns: arterial cars
    onto the cross-street exits (evenly), cross-street cars onto the arterial (half each way).
    The names start with the entry: eb, wb, sb<k> (southbound from N), nb<k>.
    """
    last = count - 1
    exit_w, exit_e = "J0_W", f"J{last}_E"
    routes = {"eb": ("W_J0", exit_e, 1 - turn), "wb": (f"E_J{last}", exit_w, 1 - turn)}
    for k in range(count):
        exit_n, exit_s = f"N{k}_NE{k}", f"S{k}_SE{k}"
        routes[f"sb{k}"] = (f"NE{k}_N{k}", exit_s, 1 - turn)
        routes[f"nb{k}"] = (f"SE{k}_S{k}", exit_n, 1 - turn)
        if turn > 0:
            share = turn / (2 * count)
            routes[f"eb_n{k}"] = ("W_J0", exit_n, share)
            routes[f"eb_s{k}"] = ("W_J0", exit_s, share)
            routes[f"wb_n{k}"] = (f"E_J{last}", exit_n, share)
            routes[f"wb_s{k}"] = (f"E_J{last}", exit_s, share)
            routes[f"sb{k}_e"] = (f"NE{k}_N{k}", exit_e, turn / 2)
            routes[f"sb{k}_w"] = (f"NE{k}_N{k}", exit_w, turn / 2)
            routes[f"nb{k}_e"] = (f"SE{k}_S{k}", exit_e, turn / 2)
            routes[f"nb{k}_w"] = (f"SE{k}_S{k}", exit_w, turn / 2)
    return routes


def write_arterial_routes(path: str, plan: Plan, count: int, comment: str = "", max_speed: float = 13.89):
    """
    Route file for an arterial plan; "cross" applies to every cross street in both directions
    and "turn" (0-1, default 0) is the share of cars that turn at a light
    """
    turn = float(plan.get("turn", 0.0))
    routes = arterial_routes(count, turn)
    demand = {"eb": plan["eb"], "wb": plan["wb"]}
    for k in range(count):
        demand[f"sb{k}"] = demand[f"nb{k}"] = plan.get(f"cross{k}", plan["cross"])
    flows = []
    for name, (first, last, share) in routes.items():
        for i, (begin, end, rate) in enumerate(demand[name.split("_")[0]]):
            if rate * share > 0 and end > begin:
                flows.append((begin, end, rate * share, name, i, first, last))
    flows.sort()
    lines = ['<?xml version="1.0" encoding="UTF-8"?>']
    if comment:
        lines.append(f"<!-- {comment} -->")
    lines.append("<routes>")
    lines.append(f"    {car_type(max_speed)}")
    for begin, end, rate, name, i, first, last in flows:
        lines.append(f'    <flow id="{name}_{i}" type="car" begin="{begin:g}" end="{end:g}" '
                     f'period="exp({rate:.5f})" from="{first}" to="{last}" departLane="best" departSpeed="max"/>')
    lines.append("</routes>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def random_arterial_plan(rng: random.Random, count: int, duration: float = 3600, turns: bool = False) -> Plan:
    """
    Random demand for training data: arterial 400-1,300 veh/h, cross streets 150-500 veh/h,
    with swings; with turns, 4 runs in 5 have a random 5-35 % of cars turning
    """

    def pieces(low, high):
        base = rng.uniform(low, high)
        parts, t = [], 0.0
        while t < duration:
            end = min(duration, t + rng.uniform(600, 1200))
            parts.append((round(t), round(end), base * rng.uniform(0.7, 1.3)))
            t = end
        return parts

    plan = {"eb": pieces(0.11, 0.36), "wb": pieces(0.11, 0.36), "cross": pieces(0.04, 0.14)}
    for k in range(count):
        plan[f"cross{k}"] = pieces(0.04, 0.14)
    if turns:
        plan["turn"] = round(rng.uniform(0.05, 0.35), 3) if rng.random() < 0.8 else 0.0
    return plan


def write_upstream_program(path: str, links: Dict[str, int], rng: random.Random, cycling: bool):
    """Mid-block light programs: random cycles (55-100 s, 35-65% green, random offset) or always green"""
    blocks = []
    for tl_id, n in links.items():
        if not cycling:
            blocks.append(f'    <tlLogic id="{tl_id}" type="static" programID="random" offset="0">\n'
                          f'        <phase duration="3600" state="{"G" * n}"/>\n    </tlLogic>')
            continue
        cycle = rng.uniform(55, 100)
        green = round(cycle * rng.uniform(0.35, 0.65))
        red = max(round(cycle) - green - 3, 5)
        offset = round(rng.uniform(0, cycle))
        blocks.append(f'    <tlLogic id="{tl_id}" type="static" programID="random" offset="{offset}">\n'
                      f'        <phase duration="{green}" state="{"G" * n}"/>\n'
                      f'        <phase duration="3" state="{"y" * n}"/>\n'
                      f'        <phase duration="{red}" state="{"r" * n}"/>\n    </tlLogic>')
    with open(path, "w", encoding="utf-8") as f:
        f.write("<additional>\n" + "\n".join(blocks) + "\n</additional>\n")

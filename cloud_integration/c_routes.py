"""
Explicit-vehicle route files for campaign B's demand (Stage 1, and Stage 2 with a day factor).

Campaign B writes its demand as run-time flows, period="exp(rate)" (campaign_b.routes_for -> scenarios.write_arterial_routes with
campaign_b.capacity_plan). SUMO draws those vehicles while the run goes on, so nothing can know a vehicle before SUMO creates it.
This module writes the same flow file and expands every flow into explicit vehicles with a seeded generator:

- the same demand process: within each flow piece (begin, end, rate) the departures are a Poisson process at the flow's own rate,
  drawn as exponential gaps, as SUMO does for exp() flows; the rate is the one written in the flow file (rounded to 5 decimals there);
- the same 60% / 100% / 60% profile, the same arterial : cross ratio and the same turning shares, because they come from the flow file;
- the same vehicle names as SUMO gives flow vehicles (<flow id>.<k>, k = 0, 1, ...), so campaign.trip_class and the measures are unchanged;
- the same vehicle type and insertion attributes (departLane="best", departSpeed="max"; from/to, routed by SUMO as the flows were).

The file depends only on (street, turn share, scenario, seed), never on the arm, so every arm of a seed gets exactly the same vehicles,
and vehicles are known (loaded by SUMO up to --route-steps = 200 s ahead) before they enter, which the rollout oracle needs.

Scenario names (campaign_b.run_job's `scenario`):
    x<p>     one hour at p% of capacity, run-time flows (campaign B, unchanged; not handled here)
    w<p>     the same hour twice, run-time flows (campaign B, unchanged; not handled here)
    x<p>e    as x<p>, expanded into explicit vehicles
    w<p>e    as w<p>, expanded into explicit vehicles (two hours; the first one only gives the forecasts their history)
    x<p>ed   as x<p>e, with every rate times a day factor from U(0.9, 1.1) (Stage 2), drawn per (seed, street, demand level) by
             default (DAY_FACTOR_SCOPE; the alternative "seed" draws one factor per seed for every street and level)
    w<p>ed   as w<p>e, with the day factor (the same factor as x<p>ed of the same seed, street and level)

Random numbers: one numpy generator per flow piece, seeded by (seed, street | turn | x<p> or w<p>, flow id). The day-factor variant uses
the same generators: its gaps are the gaps of the plain variant divided by the factor (common random numbers).

DAY_FACTOR_SCOPE (CAMPAIGN_C.md default 1, approved by the lead author 2026-12-18): "seed-network-level" draws the factor from (seed, street, turn share,
demand level), so that the contrasts of one seed are not correlated across cells through a common demand factor (review finding 10;
the cell-stratified bootstrap of stats_c treats cells as independent); "seed" is the earlier draft (one factor per seed).

    python cloud_integration/c_routes.py --check                    # expected counts against capacity_plan, all streets and levels
    python cloud_integration/c_routes.py --write base x85e 101 out.rou.xml

No SUMO is needed by anything in this file.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PATTERN = re.compile(r"^([xw])(\d+)(e?)(d?)$")
DAY_RANGE = (0.9, 1.1)
DAY_FACTOR_SCOPE = "seed-network-level"   # approved by the lead author 2026-12-18 (CAMPAIGN_C.md default 1); "seed" was the earlier draft


def parse_scenario(name):
    """'x85e' -> {'kind': 'x', 'percent': 85, 'hours': 1, 'warm': False, 'explicit': True, 'day': False, 'base': 'x85'}; None if the
    name is not of the forms above (stored scenarios such as 'heavy', or other prefixes such as c_tod's 'c55')"""
    m = PATTERN.match(str(name))
    if not m:
        return None
    kind, percent, explicit, day = m.groups()
    if day and not explicit:
        return None
    return {"kind": kind, "percent": int(percent), "hours": 2 if kind == "w" else 1, "warm": kind == "w", "explicit": bool(explicit),
            "day": bool(day), "base": f"{kind}{percent}"}


def is_explicit(name):
    p = parse_scenario(name)
    return bool(p and p["explicit"])


def stable(text):
    """A 64-bit number from a text, the same in every process (Python's hash() is salted per process)"""
    return int.from_bytes(hashlib.sha256(str(text).encode()).digest()[:8], "big")


def day_key(condition, scenario):
    """What the day factor is drawn for besides the seed: street, turn share and demand level (x85ed and w85ed share it)"""
    sc = parse_scenario(scenario)
    return f"{condition['network']}|{float(condition['turn']):g}|{sc['percent']}"


def day_factor(seed, key=None, scope=None):
    """The Stage-2 day factor: U(0.9, 1.1). scope "seed-network-level" (DAY_FACTOR_SCOPE, the default): one factor per seed and key
    (day_key: street, turn share, level); scope "seed": one factor per seed for every street and level (key ignored)"""
    scope = scope or DAY_FACTOR_SCOPE
    parts = [int(seed), stable("day-factor")]
    if scope == "seed-network-level":
        if key is None:
            raise ValueError("the day factor per (seed, network, level) needs the key (c_routes.day_key)")
        parts.append(stable(key))
    elif scope != "seed":
        raise ValueError(f"unknown day-factor scope {scope!r}")
    rng = np.random.default_rng(np.random.SeedSequence(parts))
    return float(rng.uniform(*DAY_RANGE))


def read_flows(path):
    """The vehicle types (attribute dicts) and the flows of a route file written by scenarios.write_arterial_routes"""
    root = ET.parse(path).getroot()
    vtypes = [dict(e.attrib) for e in root.iter("vType")]
    flows = []
    for e in root.iter("flow"):
        a = dict(e.attrib)
        m = re.fullmatch(r"exp\(([0-9.eE+-]+)\)", a.get("period", ""))
        if not m:
            raise ValueError(f"flow {a.get('id')} is not an exp() flow: {a.get('period')}")
        flows.append({"id": a["id"], "begin": float(a["begin"]), "end": float(a["end"]), "rate": float(m.group(1)), "from": a["from"],
                      "to": a["to"], "type": a.get("type", "car"), "departLane": a.get("departLane", "best"),
                      "departSpeed": a.get("departSpeed", "max")})
    return vtypes, flows


def poisson_times(rng, rate, begin, end):
    """Departure times of a Poisson process of `rate` vehicles/s on [begin, end): exponential gaps from `begin`"""
    if rate <= 0 or end <= begin:
        return np.zeros(0)
    expect = rate * (end - begin)
    out, t = [], float(begin)
    while True:
        gaps = rng.standard_exponential(int(expect + 6 * math.sqrt(expect) + 16)) / rate
        times = t + np.cumsum(gaps)
        inside = times[times < end]
        out.append(inside)
        if len(inside) < len(times):
            break
        t = float(times[-1])
    return np.concatenate(out)


def expand_flows(flow_path, out_path, seed, key, factor=1.0):
    """
    Write `out_path` with one <trip> per vehicle of the exp() flows in `flow_path`. `key` names the street and demand (it seeds the
    generators with `seed`); `factor` multiplies every rate (the day factor). Returns a summary: vehicles and expected vehicles per flow.
    """
    vtypes, flows = read_flows(flow_path)
    rows, summary = [], {}
    for order, f in enumerate(flows):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), stable(key), stable(f["id"])]))
        rate = f["rate"] * factor
        times = poisson_times(rng, rate, f["begin"], f["end"])
        summary[f["id"]] = {"vehicles": int(len(times)), "expected": rate * (f["end"] - f["begin"]), "rate": rate,
                            "begin": f["begin"], "end": f["end"]}
        for k, t in enumerate(times):
            rows.append((round(float(t), 3), order, k, f))
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             f"<!-- explicit vehicles expanded from {os.path.basename(flow_path)} by c_routes.py: seed {int(seed)}, key {key}, "
             f"rate factor {factor:.6f}, {len(rows)} vehicles -->",
             "<routes>"]
    for v in vtypes:
        lines.append("    <vType " + " ".join(f'{k}="{val}"' for k, val in v.items()) + "/>")
    for t, _, k, f in rows:
        lines.append(f'    <trip id="{f["id"]}.{k}" type="{f["type"]}" depart="{t:.3f}" from="{f["from"]}" to="{f["to"]}" '
                     f'departLane="{f["departLane"]}" departSpeed="{f["departSpeed"]}"/>')
    lines.append("</routes>")
    tmp = f"{out_path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    os.replace(tmp, out_path)
    return summary


def write_flows(network, percent, hours, turn, path):
    """The flow file campaign_b.routes_for writes for x<percent> (hours 1) and w<percent> (hours 2)"""
    import campaign_b
    import scenarios
    scenarios.write_arterial_routes(path, dict(campaign_b.capacity_plan(network, float(percent), hours), turn=turn), len(network["intersections"]),
                                    max_speed=network["speed"])
    return path


def routes_key(condition, scenario):
    sc = parse_scenario(scenario)
    return f"{condition['network']}|{float(condition['turn']):g}|{sc['base']}"


def routes_for(condition, scenario, network, folder, seed):
    """The explicit-vehicle route file of a run (scenario x<p>e, w<p>e, x<p>ed or w<p>ed), written into `folder`"""
    sc = parse_scenario(scenario)
    if not sc or not sc["explicit"]:
        raise ValueError(f"not an explicit-vehicle scenario: {scenario!r}")
    if seed is None:
        raise ValueError("explicit-vehicle routes need the run's seed")
    flows = write_flows(network, sc["percent"], sc["hours"], condition["turn"], os.path.join(folder, f"{sc['base']}.flows.rou.xml"))
    path = os.path.join(folder, f"{scenario}.rou.xml")
    expand_flows(flows, path, seed, routes_key(condition, scenario), day_factor(seed, day_key(condition, scenario)) if sc["day"] else 1.0)
    return path


def fingerprint(path):
    """SHA-256 of a file (for freezing route files in CAMPAIGN_C)"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- checks (pure Python)

def load_network_json(folder):
    """network.json with the defaults network_sim.load_network sets (without importing SUMO's Python packages)"""
    with open(os.path.join(folder, "network.json")) as f:
        network = json.load(f)
    network["folder"] = folder
    network.setdefault("far_pos", 15.0)
    network.setdefault("kind", "arterial")
    network.setdefault("yellow", 3)
    return network


def network_folder(name):
    return os.path.join(HERE, "arterial") if name == "base" else os.path.join(HERE, "arterial_variants", name)


def expected_from_capacity(network, percent, hours, turn):
    """Expected vehicles per flow id, computed directly from campaign_b.capacity_plan and scenarios.arterial_routes (independently of
    the flow file): rate x share, rounded to 5 decimals as the flow file writes it, times the piece's length"""
    import campaign_b
    import scenarios
    plan = campaign_b.capacity_plan(network, float(percent), hours)
    count = len(network["intersections"])
    demand = {"eb": plan["eb"], "wb": plan["wb"]}
    for k in range(count):
        demand[f"sb{k}"] = demand[f"nb{k}"] = plan["cross"]
    out = {}
    for name, (_, _, share) in scenarios.arterial_routes(count, turn).items():
        for i, (begin, end, rate) in enumerate(demand[name.split("_")[0]]):
            if rate * share > 0 and end > begin:
                out[f"{name}_{i}"] = round(rate * share, 5) * (end - begin)
    return out


def check(streets=("base", "short", "long", "slow", "fast", "mixed", "six"), scenarios_=("x40e", "x55e", "x70e", "x85e", "x100e", "w55e", "x85ed"),
          seeds=range(101, 141), verbose=True):
    """
    1. Expected vehicles per flow in the expanded file equal those computed from capacity_plan (to 1e-9).
    2. Over `seeds`, the mean number of vehicles per street and scenario lies within 4 standard errors of the expectation (Poisson).
    3. The same (street, scenario, seed) gives a byte-identical file; another seed gives another file.
    4. Vehicle names parse to the classes campaign.trip_class gives flow vehicles.
    Returns a list of failures (empty: all passed).
    """
    import campaign
    failures = []
    with tempfile.TemporaryDirectory(prefix="c_routes_check_") as tmp:
        for street in streets:
            network = load_network_json(network_folder(street))
            condition = {"network": street, "turn": 0.0}
            for scenario in scenarios_:
                sc = parse_scenario(scenario)
                expect = expected_from_capacity(network, sc["percent"], sc["hours"], 0.0)
                totals, first = [], None
                for seed in seeds:
                    path = routes_for(condition, scenario, network, tmp, seed)
                    _, flows = read_flows(os.path.join(tmp, f"{sc['base']}.flows.rou.xml"))
                    factor = day_factor(seed, day_key(condition, scenario)) if sc["day"] else 1.0
                    for f in flows:
                        e = expect.get(f["id"])
                        got = f["rate"] * (f["end"] - f["begin"])
                        if e is None or abs(got - e) > 1e-9:
                            failures.append(f"{street} {scenario}: flow {f['id']} expected {e}, flow file gives {got}")
                    root = ET.parse(path).getroot()
                    trips = root.findall("trip")
                    totals.append((len(trips), factor * sum(expect.values())))
                    if first is None:
                        first = (seed, fingerprint(path))
                        classes = {}
                        for t in trips:
                            classes[campaign.trip_class(t.get("id"))] = classes.get(campaign.trip_class(t.get("id")), 0) + 1
                        if set(classes) - {"arterial", "cross"}:
                            failures.append(f"{street} {scenario}: unexpected trip classes {classes}")
                        departs = [float(t.get("depart")) for t in trips]
                        if departs != sorted(departs):
                            failures.append(f"{street} {scenario}: departures not sorted")
                again = routes_for(condition, scenario, network, tmp, first[0])
                if fingerprint(again) != first[1]:
                    failures.append(f"{street} {scenario}: seed {first[0]} gave two different files")
                other = routes_for(condition, scenario, network, tmp, first[0] + 1000)
                if fingerprint(other) == first[1]:
                    failures.append(f"{street} {scenario}: seeds {first[0]} and {first[0] + 1000} gave the same file")
                n = np.array([t for t, _ in totals], float); mu = np.array([m for _, m in totals], float)
                z = (n - mu).sum() / math.sqrt(mu.sum())
                if abs(z) > 4:
                    failures.append(f"{street} {scenario}: mean count {n.mean():.1f} against expected {mu.mean():.1f} (z = {z:.2f})")
                if verbose:
                    print(f"  {street:<6} {scenario:<6} vehicles per run {n.mean():8.1f}  expected {mu.mean():8.1f}  z = {z:+.2f}", flush=True)
    return failures


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--check", action="store_true", help="expected counts, determinism and names (pure Python)")
    p.add_argument("--seeds", type=int, default=40, help="seeds per street and scenario in --check")
    p.add_argument("--write", nargs=4, metavar=("STREET", "SCENARIO", "SEED", "OUT"))
    a = p.parse_args(argv)
    if a.write:
        street, scenario, seed, out = a.write
        import generalization_arterial as ga
        condition = ga.CONDITIONS[street]
        network = load_network_json(network_folder(condition["network"]))
        with tempfile.TemporaryDirectory() as tmp:
            path = routes_for(condition, scenario, network, tmp, int(seed))
            os.replace(path, out)
        print(out, fingerprint(out))
    if a.check:
        failures = check(seeds=range(101, 101 + a.seeds))
        print("\n".join(failures) if failures else "c_routes check: PASS")
        return 1 if failures else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Tests of the Stage-1 information side: explicit-vehicle routes (c_routes.py), the rollout oracle (c_oracle.py), connected vehicles
(c_connected.py) and the transformer without its data link (c_nolink.md). Written for the rented machine (Linux, SUMO 1.24 with libsumo):

    source /workspace/env.sh; cd /workspace/RD2002-exp
    python -u cloud_integration/c_tests_info.py --workers 16                     # every part, about 15-30 min (estimate)
    python -u cloud_integration/c_tests_info.py --parts pure routes              # the parts without SUMO (also on the workstation)
    python -u cloud_integration/c_tests_info.py --parts timing --workers 7       # the timing pilot alone, on a quiet machine

The parts that run campaign arms use campaign_c.py (the Stage-1/2 runner; review finding 15, 2026-12-18), which holds every Stage-1 hook
without changing campaign_b.py. The PATCH below is kept only as a record of the hooks b1 first proposed: --parts pure still checks that it
applies, and if campaign_c.py were missing the runs would fall back to a patched copy of campaign_b.py (campaign_b_s1.py in a temporary
folder). campaign.TYPES gets the 'nolink' entry at run time.

Parts and the outcome expected of each (a check prints PASS, FAIL or INFO):
  pure      no SUMO. c_connected.profile at share 1 equals the arm truth's block of campaign_b bit for bit, and at share 0 equals
            planners.arrivals_from_zone (weight 1) bit for bit, on 600 random cases; a hand case at share 0.5; equipped shares and nesting;
            c_oracle's signal follower on six hand cases with a fake signal; the patch applies once per hunk and the patched files compile.
  routes    no SUMO. c_routes.check(): expected counts per flow equal capacity_plan's; mean counts within 4 standard errors (10 seeds);
            the same seed gives the same file, another seed another file; vehicle names give the flow vehicles' classes.
  identity  rollouts leave the measured run unchanged: none/h25/w1/aydt2 against rollout/h25/w0/aydt2 (a rollout every 5 s, forecast
            weight 0), on base x85e 101, six x100e 102 and (P1) base x100e 103 with /g70, and rollout-state/h25/w0/aydt2 on base x85e 101.
            PASS: delay, vehicles, stops, standing time, greens, statistics (loaded, inserted, teleports, ...), saturation and the route
            file's SHA-256 exactly equal. Tolerance: none (bitwise).
  fidelity  the rollout reproduces the future: one run of base x85e 101 under the street's fixed programme (no controller), a rollout
            with control 'program' every 5 s from 120 s to 1740 s. Fork mode PASS: every predicted bin equals the measured bin (12 bins x
            16 approaches x 325 rollouts; tolerance 0). State mode: INFO (share of exact bins and mean absolute difference); expected at
            least 95% exact (lane-change state is not saved), not a pass condition.
  cv        cv100/h40/w1/aydt3 equals truth/h40/w1/aydt3, and cv0/h40/w1/aydt3 equals shared/h40/w1/aydt3, exactly (as identity) on base
            x85e 101 and six x70e 102; cv10, cv25 and cv50 on base x85e 101 run (INFO: delays).
  timing    truth/h40/w1/aydt3 and rollout/h40/w1/aydt3 on base x55e, base x100e and six x100e, seed 101 (rollout-state on base x85e):
            PASS if every rollout run made 696 rollouts and none was cut short; INFO: seconds per run, ratio to truth, ms per rollout.
            The plan budgets 13x a normal run (worst case 30x).
  nolink    if results/campaign/models/nolink_s0..4.pth exist: inputs (6: arrivals, far, zone_cars, zone_queue, green, travel_time),
            columns [0, 1, 2, 3, 4, 7], a forecast of shape [8, 12] from random histories; one run of nolink_s0/h40/w1/aydt3 and
            general_s0/h40/w1/aydt3 on base x55e 101 (INFO). Otherwise SKIP (train first, c_nolink.md).
The report goes to results/campaign/c_tests_info.json (or --report).
"""
import argparse
import importlib
import json
import math
import multiprocessing
import os
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

NOLINK_FEATURES = ["arrivals", "far", "zone_cars", "zone_queue", "green", "travel_time"]

# ---------------------------------------------------------------- the patch (exact text; also in the b1_oracle notes as a diff)
PATCH = {
    "campaign_b.py": [
        ('''        options, horizon, weight, pressure_rule, turn_share, warm, start_forecast = "", 25, 1.0, None, 0.0, WARM, 0.0

        def start_sumo(self, tmp, gui=False, extra_args=None):
            return super().start_sumo(tmp, gui, (extra_args or []) + ["--tripinfo-output.write-undeparted", "true"])
''',
         '''        options, horizon, weight, pressure_rule, turn_share, warm, start_forecast = "", 25, 1.0, None, 0.0, WARM, 0.0
        equipped_share = None   # Stage 1: share of connected vehicles (c_connected.py); None: every vehicle (arm truth)

        def start_sumo(self, tmp, gui=False, extra_args=None):
            more = self.forecaster.sumo_args() if hasattr(self.forecaster, "sumo_args") else []   # Stage 1: rollout oracle, state mode
            return super().start_sumo(tmp, gui, (extra_args or []) + ["--tripinfo-output.write-undeparted", "true"] + more)
'''),
        ('''            if "p" in o or (self.pressure_rule and self.pressure_rule[1] != "zone"):
                self.vehicles = ns.VehicleTable()
''',
         '''            if "p" in o or (self.pressure_rule and self.pressure_rule[1] != "zone"):
                if self.equipped_share is None:
                    self.vehicles = ns.VehicleTable()
                else:                                    # Stage 1: only the connected vehicles are tracked
                    import c_connected
                    self.vehicles = c_connected.ConnectedTable(self.equipped_share, self.seed)
'''),
        ('''            if "p" in self.options and not waiting:  # true positions on the link; later arrivals from the forecast
''',
         '''            if "p" in self.options and not waiting and self.equipped_share is not None:   # Stage 1: connected vehicles (c_connected.py)
                import c_connected
                queues, arrivals = c_connected.profile(self, light, zone, cfg.horizon, forecast)
            elif "p" in self.options and not waiting:  # true positions on the link; later arrivals from the forecast
'''),
        ('''def routes_for(condition, scenario, network, folder):
    """The route file of a run, or None for the stored one of the street"""
    import generalization_arterial as ga
    import scenarios
''',
         '''def routes_for(condition, scenario, network, folder, seed=None):
    """The route file of a run, or None for the stored one of the street"""
    import generalization_arterial as ga
    import scenarios
    import c_routes
    if c_routes.is_explicit(scenario):   # Stage 1 and 2: explicit vehicles (x85e, w85e, x85ed, w85ed)
        return c_routes.routes_for(condition, scenario, network, folder, seed)
'''),
        ('''    spec, started, forecaster = parse(arm), time.time(), None
''',
         '''    import c_connected, c_oracle, c_routes   # Stage 1
    spec, started, forecaster = parse(arm), time.time(), None
'''),
        ('''        elif kind in ("dispersed", "shared", "sharedflat", "truth", "projection1s"):
            import shared_plans
            forecaster = {"dispersed": shared_plans.Dispersed, "shared": shared_plans.Shared, "sharedflat": shared_plans.SharedFlat, "truth": shared_plans.Shared, "projection1s": shared_plans.Projection1s}[kind]()
''',
         '''        elif kind in ("dispersed", "shared", "sharedflat", "truth", "projection1s") or c_connected.share(kind) is not None:
            import shared_plans
            forecaster = shared_plans.Shared() if c_connected.share(kind) is not None else {"dispersed": shared_plans.Dispersed, "shared": shared_plans.Shared, "sharedflat": shared_plans.SharedFlat, "truth": shared_plans.Shared, "projection1s": shared_plans.Projection1s}[kind]()
        elif c_oracle.is_rollout(kind):   # Stage 1: the rollout oracle
            forecaster = c_oracle.make(kind)
'''),
        ('''        stored, warm = None if scenario[1:].isdigit() else scenario, scenario[0] == "w" and scenario[1:].isdigit()
        run = make_run_class()(controller, stored or "heavy", seed, end=7200.0 if warm else 3600.0, network=network, forecaster=forecaster, with_baselines=False, port=port, sensors=condition["sensors"],
                               check=spec["check"], route_file=routes_for(condition, scenario, network, tmp), base_program="0")
''',
         '''        sc = c_routes.parse_scenario(scenario)   # Stage 1: also x85e, w85e, x85ed, w85ed (explicit vehicles)
        stored = None if scenario[1:].isdigit() or sc else scenario
        warm = (scenario[0] == "w" and scenario[1:].isdigit()) or bool(sc and sc["warm"])
        run = make_run_class()(controller, stored or "heavy", seed, end=7200.0 if warm else 3600.0, network=network, forecaster=forecaster, with_baselines=False, port=port, sensors=condition["sensors"],
                               check=spec["check"], route_file=routes_for(condition, scenario, network, tmp, seed), base_program="0")
'''),
        ('''        run.options, run.horizon, run.weight = spec["options"] + ("p" if kind == "truth" else ""), spec["horizon"] or 25, 1.0 if spec["weight"] is None else spec["weight"]
''',
         '''        run.options, run.horizon, run.weight = spec["options"] + ("p" if kind == "truth" else ""), spec["horizon"] or 25, 1.0 if spec["weight"] is None else spec["weight"]
        if c_connected.share(kind) is not None:   # Stage 1: the arm truth with only a share of the vehicles tracked
            run.options += "p"
            run.equipped_share = c_connected.share(kind)
'''),
        ('''        result = run.run()
''',
         '''        result = run.run()
        oracle_stats = forecaster.stats() if c_oracle.is_rollout(kind) else None   # Stage 1: cost of the rollouts
        if c_oracle.is_rollout(kind):
            forecaster.close()
        routes_sha = c_routes.fingerprint(run.route_file) if c_routes.is_explicit(scenario) else None   # the same vehicles in every arm
'''),
        ('''            "seconds": round(time.time() - started, 1), "finished": round(time.time())}
''',
         '''            "seconds": round(time.time() - started, 1), "finished": round(time.time()), "oracle": oracle_stats, "routes": routes_sha}
'''),
    ],
    "standard.py": [
        ('''        routes = b.routes_for(condition, scenario, network, tmp) or os.path.join(network["folder"], f"{scenario}.rou.xml")
''',
         '''        routes = b.routes_for(condition, scenario, network, tmp, seed) or os.path.join(network["folder"], f"{scenario}.rou.xml")
'''),
    ],
    "campaign.py": [
        ('''    "turnsnoside": ("visu_arterial_turns.npz", ("upstream_side_queue",))}
''',
         '''    "turnsnoside": ("visu_arterial_turns.npz", ("upstream_side_queue",)),
    "nolink": ("visu_arterial_general.npz", ("upstream_queue", "upstream_green"))}   # Stage 1: the transformer without its data link (c_nolink.md)
'''),
    ],
}


def patched_text(name, text=None):
    """The file with the patch applied; a hunk already applied is skipped; raises if a hunk is missing or not unique"""
    text = open(os.path.join(HERE, name), encoding="utf-8").read() if text is None else text
    for old, new in PATCH[name]:
        n = text.count(old)
        if n == 0 and new in text:
            continue
        if n != 1:
            raise ValueError(f"{name}: a hunk matches {n} times:\n{old}")
        text = text.replace(old, new)
    return text


# ---------------------------------------------------------------- reporting

REPORT = {}


def record(name, ok, detail):
    REPORT[name] = {"result": ok, "detail": detail}
    word = {True: "PASS", False: "FAIL", None: "INFO", "skip": "SKIP"}[ok]
    print(f"{word:5} {name}: {detail if isinstance(detail, str) else json.dumps(detail, default=str)}", flush=True)


# ---------------------------------------------------------------- part: pure (no SUMO)

def _truth_block(light, vehicles, horizon, speed, forecast, age):
    """campaign_b RunB._decide, option p (arm truth), transcribed, with deviation 1 (2026-12-20): the forecast from the link's travel time"""
    import planners as pl
    queues, arrivals = pl.arrivals_from_positions(light, vehicles, horizon, speed)
    for a in arrivals:
        if forecast is not None:
            rate = np.repeat(np.asarray(forecast[a], float) / 5, 5)[age:]
            start = int(round(light.zone_travel[a]))
            link_time = int(round(max(light.lengths[a] - light.zone_lengths[a], 0.0) / speed))
            for s in range(start + link_time, min(horizon, start + len(rate))):
                arrivals[a][s] += rate[s - start]
    return queues, arrivals


def _old_truth_block(light, vehicles, horizon, speed, forecast, age):
    """The arm truth's block as frozen on 2026-12-18 (before deviation 1), kept only to show what the fix changes"""
    import planners as pl
    queues, arrivals = pl.arrivals_from_positions(light, vehicles, horizon, speed)
    for a in arrivals:
        if forecast is not None:
            rate = np.repeat(np.asarray(forecast[a], float) / 5, 5)[age:]
            start, lag = int(round(light.zone_travel[a])), int(round(light.travel_time[a]))
            for s in range(start + max(lag - age, 0), min(horizon, start + len(rate))):
                arrivals[a][s] += rate[s - start]
    return queues, arrivals


class _Table:
    """A ConnectedTable without SUMO: by_edge, speed, equipped set and zone ids given"""

    def __init__(self, by_edge, speed, equipped, zone):
        self.by_edge, self.speed, self._eq, self._zone = by_edge, speed, equipped, zone

    def equipped(self, v):
        return v in self._eq

    def zone_ids(self, light, a):
        return self._zone[a]


def part_pure():
    import c_connected as cc
    import c_oracle as co
    import planners as pl
    rng = np.random.default_rng(7)
    approaches = ["n", "s", "e", "w"]
    bad1 = bad0 = 0
    for case in range(600):
        light = SimpleNamespace(approaches=approaches, edges={a: f"E_{a}" for a in approaches},
                                lengths={a: float(rng.uniform(140, 440)) for a in approaches}, zone_lengths={a: 80.0 for a in approaches},
                                zone_travel={a: float(rng.choice([4.1, 5.8, 9.6])) for a in approaches},
                                travel_time={a: float(rng.uniform(3, 30)) for a in approaches}, lane_counts={a: 2 for a in approaches})
        horizon, age = int(rng.choice([25, 40, 60])), int(rng.integers(0, 5))
        forecast = None if case % 7 == 0 else {a: rng.gamma(1.0, 1.0, 12).astype(np.float32) for a in approaches}
        by_edge = {light.edges[a]: [(float(rng.uniform(0, light.lengths[a])), float(rng.choice([0.0, 0.05, rng.uniform(0, 19)])))
                                    for _ in range(int(rng.integers(0, 25)))] for a in approaches}
        zone = {}
        for a in approaches:
            cars = int(rng.integers(0, 20)); queue = int(rng.integers(0, cars + 1))
            zone[a] = {"cars": cars, "queue": queue, "moving": cars - queue}
        ids = {a: [f"{a}{k}" for k in range(zone[a]["cars"])] for a in approaches}
        # share 1: every vehicle equipped -> the arm truth
        run = SimpleNamespace(vehicles=_Table(by_edge, {}, {v for a in approaches for v in ids[a]}, ids), equipped_share=1.0, _age=age,
                              network={"speed": 13.89})
        q1, x1 = cc.profile(run, light, zone, horizon, forecast)
        qt, xt = _truth_block(light, SimpleNamespace(by_edge=by_edge), horizon, 13.89, forecast, age)
        bad1 += any(q1[a] != qt[a] or x1[a].tobytes() != xt[a].tobytes() for a in approaches)
        # share 0: no vehicle equipped -> planners.arrivals_from_zone with the forecast at weight 1 (the shared-plans arm)
        run0 = SimpleNamespace(vehicles=_Table({}, {}, set(), ids), equipped_share=0.0, _age=age, network={"speed": 13.89})
        q0, x0 = cc.profile(run0, light, zone, horizon, forecast)
        qz, xz = pl.arrivals_from_zone(zone, light.zone_travel, horizon, forecast, 1.0, age)
        bad0 += any(q0[a] != qz[a] or x0[a].tobytes() != xz[a].tobytes() for a in approaches)
    record("cv: share 1 equals the arm truth bit for bit (600 random cases)", bad1 == 0, f"{bad1} cases differ")
    record("cv: share 0 equals the shared-plans arm (weight 1) bit for bit (600 random cases)", bad0 == 0, f"{bad0} cases differ")

    # hand case, share 0.5: zone of 4 vehicles (2 standing), equipped: a standing, b moving at 5 m/s; c, d not equipped
    light = SimpleNamespace(approaches=["n"], edges={"n": "E"}, lengths={"n": 240.0}, zone_lengths={"n": 80.0}, zone_travel={"n": 5.8},
                            travel_time={"n": 10.0}, lane_counts={"n": 2})
    table = _Table({"E": [(235.0, 0.0), (180.0, 5.0)]}, {"a": 0.0, "b": 5.0}, {"a", "b"}, {"n": ["a", "b", "c", "d"]})
    run = SimpleNamespace(vehicles=table, equipped_share=0.5, _age=0, network={"speed": 13.89})
    forecast = {"n": np.full(12, 5.0, np.float32)}             # 1 vehicle/s at the zone entry
    q, x = cc.profile(run, light, {"n": {"cars": 4, "queue": 2, "moving": 2}}, 40, forecast)
    qe, xe = pl.arrivals_from_positions(light, table, 40, 13.89)
    expect = xe["n"].copy(); expect[:6] += 1 / 6                # unequipped: 2 cars, 1 queued (2 standing - 1 equipped standing), 1 moving
    expect[6:18] += 0.5                                          # within the link's travel time ((240 - 80) m / 13.89 m/s -> 12 s from second 6; deviation 1): weight 1 - 0.5
    expect[18:40] += 1.0                                         # beyond it: the forecast in full
    record("cv: hand case at share 0.5", q["n"] == qe["n"] + 1 and np.allclose(x["n"], expect), {"queue": q["n"], "arrivals_head": x["n"][:20].round(3).tolist()})

    # deviation 1 (2026-12-20): no vehicle counted twice. One approach: link 300 m, zone 80 m, far loop 15 m after the link's start (the
    # old threshold used its travel time, (300 - 80 - 15) / 13.89 = 14.76 s), 13.89 m/s; one vehicle at the speed limit 10 m after the
    # link's start (upstream of the far loop): it reaches the stop line at (300 - 10) / 13.89 = 20.9 s. Forecast: 1 vehicle per second at
    # the zone entry. Link's travel time (300 - 80) / 13.89 = 15.8 -> 16 s, so the forecast arrives from second 6 + 16 = 22, at every age.
    light = SimpleNamespace(approaches=["n"], edges={"n": "E"}, lengths={"n": 300.0}, zone_lengths={"n": 80.0}, zone_travel={"n": 5.8},
                            travel_time={"n": (300.0 - 80.0 - 15.0) / 13.89}, lane_counts={"n": 2})
    forecast = {"n": np.full(12, 5.0, np.float32)}
    one = SimpleNamespace(by_edge={"E": [(10.0, 13.89)]})
    ok, seen = True, {}
    for age in range(5):
        _, xt = _truth_block(light, one, 60, 13.89, forecast, age)
        _, xo = _old_truth_block(light, one, 60, 13.89, forecast, age)
        expect = np.zeros(60); expect[20] += 1.0; expect[22:] += 1.0
        ok &= bool(np.array_equal(xt["n"], expect))
        seen[age] = {"forecast_from_s": int(np.flatnonzero(xt["n"] - expect[20] * (np.arange(60) == 20))[0]),
                     "old_from_s": int(np.flatnonzero(xo["n"] - expect[20] * (np.arange(60) == 20))[0]),
                     "old_extra_vehicles": round(float(xo["n"].sum() - xt["n"].sum()), 3)}
    ok &= all(v["old_from_s"] == 6 + 15 - age and v["old_extra_vehicles"] == 1.0 + age for age, v in seen.items())
    record("deviation 1: truth adds the forecast only after the link's travel time, at every forecast age (hand case)", ok, seen)
    # the isolated signals' geometry: links of 689.6 m with the far loop 365.6 m after their start, at 30, 50 and 70 km/h (ni_slow30,
    # ni_random50, ni_fast70) and the Stage-2 horizons 25 (P4), 40 (P1, cv) and 60 s (P3): the arm truth adds the forecast exactly from
    # second round(80 / v) + round(609.6 / v) on, at the forecast's rate, and nothing before, at every age (before the fix: from
    # round(80 / v) + max(round(244 / v) - age, 0)). Where that second lies beyond the horizon the arm sees positions only.
    cars = SimpleNamespace(by_edge={"E": [(50.0, 8.0), (300.0, 12.0), (600.0, 5.0), (640.0, 0.0)]})
    good, firsts = True, {}
    for v in (8.33, 13.89, 19.44):
        light = SimpleNamespace(approaches=["n"], edges={"n": "E"}, lengths={"n": 689.6}, zone_lengths={"n": 80.0},
                                zone_travel={"n": round(80.0 / v, 1)}, travel_time={"n": (689.6 - 80.0 - 365.6) / v}, lane_counts={"n": 2})
        start, link_time = int(round(light.zone_travel["n"])), int(round(609.6 / v))
        for horizon in (25, 40, 60):
            for age in range(5):
                qt, xt = _truth_block(light, cars, horizon, v, forecast, age)
                qp, xp = pl.arrivals_from_positions(light, cars, horizon, v)
                expect = np.zeros(horizon)
                expect[start + link_time:min(horizon, start + 60 - age)] = 1.0          # the forecast: 1 vehicle per second
                good &= qt["n"] == qp["n"] and np.allclose(xt["n"] - xp["n"], expect, atol=1e-12, rtol=0.0)
            firsts[f"{v} m/s, h{horizon}"] = start + link_time if start + link_time < horizon else "none within the horizon"
    record("deviation 1: on the isolated signals' 689.6-m links the forecast begins at the link's travel time (30, 50, 70 km/h; "
           "horizons 25, 40, 60 s; every age)", good, firsts)
    # the fixed lines in the code that runs (campaign_b.py and campaign_c.py hold the arm truth's block, c_connected.py the cv split)
    src = {n: open(os.path.join(HERE, n), encoding="utf-8").read() for n in ("campaign_b.py", "campaign_c.py", "c_connected.py")}
    line = 'link_time = int(round(max(light.lengths[a] - light.zone_lengths[a], 0.0) / self.network["speed"]))'
    loop = "for s in range(start + link_time, min(cfg.horizon, start + len(rate))):"
    fixed = {n: src[n].count(line) == 1 and src[n].count(loop) == 1 and "max(lag - self._age, 0)" not in src[n] for n in ("campaign_b.py", "campaign_c.py")}
    fixed["c_connected.py"] = ("first = start + link_seconds(light, a, run.network[\"speed\"])" in src["c_connected.py"]
                               and "max(lag - age, 0)" not in src["c_connected.py"])
    same = all(cc.link_seconds(SimpleNamespace(lengths={"n": L}, zone_lengths={"n": 80.0}), "n", v)
               == int(round(max(L - 80.0, 0.0) / v)) for L in (99.2, 129.2, 239.6, 289.6, 463.2, 689.6) for v in (8.06, 8.33, 13.89, 22.22))
    record("deviation 1: the fixed lines are in campaign_b.py, campaign_c.py and c_connected.py, and link_seconds equals the arm truth's formula",
           all(fixed.values()) and same, {**fixed, "link_seconds_equal": same})
    u = np.array([cc.uniform(301, f"eb_1.{k}") for k in range(20000)])
    nested = all(cc.is_equipped(f"v{k}", 0.25, 5) <= cc.is_equipped(f"v{k}", 0.5, 5) and cc.is_equipped(f"v{k}", 0.1, 5) <= cc.is_equipped(f"v{k}", 0.25, 5)
                 for k in range(5000))
    record("cv: equipped shares within 1 point and nested 10% < 25% < 50%", all(abs((u < s).mean() - s) < 0.01 for s in (0.1, 0.25, 0.5)) and nested,
           {f"{s:.2f}": round(float((u < s).mean()), 4) for s in (0.1, 0.25, 0.5)})
    record("cv: arm names", cc.share("cv25") == 0.25 and cc.share("cv100") == 1.0 and cc.share("cv0") == 0.0 and cc.share("truth") is None
           and cc.share("cv101") is None, "cv25 -> 0.25, cv100 -> 1, truth -> None")

    # the rollout's signal follower against a fake signal (phases NS 42 s, yellow 3 s, EW 42 s, yellow 3 s)
    class FakeTLS:
        def __init__(self, phase, spent, now):
            self.d, self.phase, self.now = [42, 3, 42, 3], phase, now
            self.begin = now - spent; self.next = max(self.begin + self.d[phase], now + 1); self.log = []

        def getPhase(self, tl): return self.phase
        def getSpentDuration(self, tl): return float(self.now - self.begin)
        def getNextSwitch(self, tl): return float(self.next)

        def setPhase(self, tl, i):
            self.phase, self.begin, self.next = i, self.now, self.now + self.d[i]; self.log.append((self.now, "set", i))

        def setPhaseDuration(self, tl, d):
            self.next = self.now + d; self.log.append((self.now, "hold", d))

        def step(self):
            self.now += 1
            while self.now >= self.next:
                self.phase = (self.phase + 1) % 4; self.begin = self.next; self.next = self.begin + self.d[self.phase]
                self.log.append((self.begin, "auto", self.phase))

    spec = {"tl": "J0", "groups": {"NS": ["n", "s"], "EW": ["e", "w"]}, "phase_groups": ["NS", None, "EW", None], "phases": 4,
            "nominal": [42.0, 3.0, 42.0, 3.0], "min_green": 10.0}

    def follow(phase, spent, now, plan, until, after="max", extra=None):
        tls = FakeTLS(phase, spent, now)
        f = co._Follower(spec, plan, dict({"max_green": 50.0, "after": after}, **(extra or {})))
        traci = SimpleNamespace(trafficlight=tls)
        for tau in range(now, until):
            f.act(traci, tau); tls.step()
        return [e for e in tls.log if e[1] != "hold"], f.on, tls.log

    cases = []
    log, on, _ = follow(0, 20, 100, {"time": 99, "green": "NS", "changes": [10, 30]}, 190)
    cases.append(("plan with two changes, then held to the maximum green",
                  log == [(109, "set", 1), (112, "auto", 2), (129, "set", 3), (132, "auto", 0), (182, "auto", 1), (185, "auto", 2)] and not on, log))
    log, on, full = follow(2, 3, 200, {"time": 199, "green": "EW", "changes": [2]}, 215)
    cases.append(("change before the minimum green waits for it, with no other command",
                  log[:1] == [(207, "set", 3)] and not any(e for e in full if 201 <= e[0] < 207), full))
    log, on, _ = follow(1, 1, 300, {"time": 298, "green": "NS", "changes": [0, 25]}, 330)
    cases.append(("yellow at the start, plan consistent", log == [(302, "auto", 2), (323, "set", 3), (326, "auto", 0)] and on, log))
    log, on, _ = follow(1, 0, 400, {"time": 399, "green": "NS", "changes": []}, 460)
    cases.append(("yellow at the start that the plan did not want: beyond the plan, next green to the maximum",
                  log == [(403, "auto", 2), (453, "auto", 3), (456, "auto", 0)] and not on, log))
    log, on, _ = follow(1, 0, 400, {"time": 399, "green": "NS", "changes": []}, 420, after="min")
    cases.append(("the same beyond the plan with 'min': next green ends at the minimum green", log == [(403, "auto", 2), (413, "set", 3), (416, "auto", 0)], log))
    log, on, _ = follow(0, 50, 600, {"time": 599, "green": "NS", "changes": []}, 605)
    cases.append(("maximum green reached at the start: switched at once", log[:1] == [(600, "set", 1)] and not on, log))
    # pedestrian calls (review finding 13): the green running at the start serves a call with a minimum of 18 s
    log, on, _ = follow(0, 5, 700, {"time": 699, "green": "NS", "changes": [1, 21]}, 760, extra={"running_min": {"J0": 18.0}})
    cases.append(("pedestrian call on the running green: the planned change waits for 18 s of green, the next green has 10 s again",
                  log[:1] == [(713, "set", 1)] and (716, "auto", 2) in log and (726, "set", 3) in log, log))
    log, on, _ = follow(0, 5, 800, {"time": 799, "green": "NS", "changes": [1, 40]}, 860, extra={"running_min": {"J9": 18.0}})
    cases.append(("a call at another signal changes nothing here", log[:1] == [(805, "set", 1)], log))
    for name, ok, detail in cases:
        record(f"rollout follower: {name}", bool(ok), detail if not ok else "as expected")

    for name in PATCH:
        try:
            compile(patched_text(name), name, "exec")
            record(f"patch: {name} applies and compiles", True, f"{len(PATCH[name])} hunks")
        except Exception as error:
            record(f"patch: {name} applies and compiles", False, str(error)[:400])


# ---------------------------------------------------------------- part: routes (no SUMO)

def part_routes():
    import c_routes
    failures = c_routes.check(seeds=range(101, 111), verbose=False)
    record("routes: expected counts, Poisson means, determinism, names (7 streets x 7 scenarios x 10 seeds)", not failures,
           failures[:5] if failures else "all as expected")


# ---------------------------------------------------------------- the runs (in worker processes)

_MODULE = "campaign_c"


def _init(folder, module):
    global _MODULE
    for p in (folder, HERE, ROOT):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    import campaign as c
    import campaign_b as b
    c.TYPES.setdefault("nolink", ("visu_arterial_general.npz", ("upstream_queue", "upstream_green")))
    c._start_worker()
    b.BINS = tempfile.mkdtemp(prefix="c_tests_info_bins_")   # the none arms' arrival bins stay out of results/ (test runs only)
    _MODULE = module


def _job(job):
    try:
        b = importlib.import_module(_MODULE)
        return {"job": list(job), "result": b.run_job(tuple(job), 30000 + os.getpid() % 20000)}
    except Exception:
        return {"job": list(job), "error": traceback.format_exc()}


def _fidelity(mode, street="base", scenario="x85e", seed=101, end=1800):
    """A run under the fixed programme; a rollout (control 'program') every 5 s; predicted against measured bins"""
    try:
        import sumolib
        import c_oracle
        import c_routes
        import generalization_arterial as ga
        import network_sim as ns
        traci = ns.traci
        condition = ga.CONDITIONS[street]
        network = ns.load_network(ga.network_folder(condition["network"]))
        net, det = os.path.join(network["folder"], network["net_file"]), os.path.join(network["folder"], network["det_file"])
        with tempfile.TemporaryDirectory(prefix="fidelity_") as tmp:
            routes = c_routes.routes_for(condition, scenario, network, tmp, seed)
            cmd = [sumolib.checkBinary("sumo"), "-n", net, "-r", routes, "--additional-files", det, "--seed", str(seed), "--end", str(end),
                   "--step-length", "1.0", "--no-step-log", "true", "--no-warnings", "true", "--tripinfo-output", os.path.join(tmp, "trips.xml"),
                   "--tripinfo-output.write-unfinished", "true"] + (c_oracle.STATE_ARGS if mode == "state" else [])
            traci.start(cmd)
            oracle = None
            try:
                lights = [ns.Light(s, network) for s in network["intersections"]]
                for light in lights:
                    traci.trafficlight.setProgram(light.tl, "0")
                oracle = c_oracle.Oracle(mode=mode, control="program")
                helper = [sumolib.checkBinary("sumo"), "-n", net, "--additional-files", det, "--seed", str(seed), "--begin", "0",
                          "--end", str(end + 600), "--step-length", "1.0", "--no-step-log", "true", "--no-warnings", "true",
                          "--tripinfo-output", os.devnull, "--tripinfo-output.write-unfinished", "true"]
                oracle.attach(traci, lights, {}, 10.0, 50.0, helper if mode == "state" else None, end=end)
                actual = {l.tl: {a: [] for a in l.approaches} for l in lights}
                predicted = {}
                while traci.simulation.getTime() < end:
                    traci.simulationStep()
                    t = int(round(traci.simulation.getTime()))
                    if t % 5:
                        continue
                    for l in lights:
                        for a in l.approaches:
                            actual[l.tl][a].append(sum(traci.inductionloop.getLastIntervalVehicleNumber(f"adv_{l.edges[a]}_{i}") for i in range(l.lane_counts[a])))
                    if 120 <= t <= end - 60:
                        predicted[t] = oracle.forecast_at(t, {})
                stats = oracle.stats()
            finally:
                if oracle is not None:
                    oracle.close()
                traci.close()
        diffs, per_bin = [], np.zeros(12)
        for t, counts in predicted.items():
            k = t // 5                                            # actual[...][k + j] is the bin [t + 5j, t + 5j + 5)
            for tl, by in counts.items():
                for a, pred in by.items():
                    d = np.asarray(pred, float) - np.asarray(actual[tl][a][k:k + 12], float)
                    diffs.append(d); per_bin += np.abs(d)
        d = np.asarray(diffs)
        return {"mode": mode, "rollouts": len(predicted), "bins": int(d.size), "exact_share": float((d == 0).mean()),
                "mean_abs": float(np.abs(d).mean()), "max_abs": float(np.abs(d).max()), "bias": float(d.mean()),
                "mean_abs_by_bin": (per_bin / max(len(diffs), 1)).round(4).tolist(), "oracle": stats}
    except Exception:
        return {"mode": mode, "error": traceback.format_exc()}


FIELDS = ("after", "statistics", "greens", "green_max", "green_mean", "wait", "wait_after", "saturation", "routes")


def _same(r1, r2):
    return {f: json.dumps(r1.get(f), sort_keys=True) == json.dumps(r2.get(f), sort_keys=True) for f in FIELDS}


def _delay(r):
    return round(r["after"]["all"]["delay"], 3) if r.get("after", {}).get("all") else None


def run_parts(parts, workers):
    folder = tempfile.mkdtemp(prefix="c_tests_info_")
    source = open(os.path.join(HERE, "campaign_b.py"), encoding="utf-8").read()
    if os.path.exists(os.path.join(HERE, "campaign_c.py")):
        module = "campaign_c"
    elif "c_oracle" in source:
        module = "campaign_b"
    else:
        module = "campaign_b_s1"
        with open(os.path.join(folder, module + ".py"), "w", encoding="utf-8") as f:
            f.write(patched_text("campaign_b.py", source))
    print(f"runs use {module} ({folder if module == 'campaign_b_s1' else 'no patched copy'})", flush=True)

    jobs, pairs = [], []
    if "identity" in parts:
        for arm, other, street, level, seed in [("none/h25/w1/aydt2", "rollout/h25/w0/aydt2", "base", "x85e", 101),
                                                ("none/h25/w1/aydt2", "rollout/h25/w0/aydt2", "six", "x100e", 102),
                                                ("none/h25/w1/aydt2/g70", "rollout/h25/w0/aydt2/g70", "base", "x100e", 103),
                                                ("none/h25/w1/aydt2", "rollout-state/h25/w0/aydt2", "base", "x85e", 101)]:
            pairs.append(("identity", (arm, street, level, seed), (other, street, level, seed)))
    if "cv" in parts:
        for street, level, seed in [("base", "x85e", 101), ("six", "x70e", 102)]:
            pairs.append(("cv100 = truth", ("truth/h40/w1/aydt3", street, level, seed), ("cv100/h40/w1/aydt3", street, level, seed)))
            pairs.append(("cv0 = shared (w1)", ("shared/h40/w1/aydt3", street, level, seed), ("cv0/h40/w1/aydt3", street, level, seed)))
        jobs += [(f"cv{p}/h40/w1/aydt3", "base", "x85e", 101) for p in (10, 25, 50)]
    timing = []
    if "timing" in parts:
        for street, level in [("base", "x55e"), ("base", "x100e"), ("six", "x100e")]:
            timing.append((("truth/h40/w1/aydt3", street, level, 101), ("rollout/h40/w1/aydt3", street, level, 101)))
        timing.append((("truth/h40/w1/aydt3", "base", "x85e", 101), ("rollout-state/h40/w1/aydt3", "base", "x85e", 101)))
    nolink = []
    if "nolink" in parts:
        import campaign as c
        files = [os.path.join(c.MODEL_DIR, f"nolink_s{s}.pth") for s in range(5)]
        if all(os.path.exists(f) for f in files):
            try:
                from forecasters import VisuArterialForecaster
                rows = []
                for f in files:
                    m = VisuArterialForecaster(f)
                    out = m.predict_batch(np.random.default_rng(0).gamma(1.0, 1.0, (8, 24, 9)).astype(np.float32))
                    rows.append(m.feature_names == NOLINK_FEATURES and m.columns == [0, 1, 2, 3, 4, 7] and out.shape == (8, 12)
                                and bool(np.isfinite(out).all()) and bool((out >= 0).all()))
                record("nolink: five models read 6 inputs (no upstream queue, no upstream green) and forecast 12 bins", all(rows), rows)
            except Exception:
                record("nolink: five models load", False, traceback.format_exc()[-600:])
            nolink = [("nolink_s0/h40/w1/aydt3", "base", "x55e", 101)]
            if os.path.exists(os.path.join(c.MODEL_DIR, "general_s0.pth")):
                nolink.append(("general_s0/h40/w1/aydt3", "base", "x55e", 101))
            jobs += nolink
        else:
            record("nolink", "skip", "models not trained yet (c_nolink.md)")

    todo = list(dict.fromkeys([j for _, x, y in pairs for j in (x, y)] + [j for x, y in timing for j in (x, y)] + jobs))
    results = {}
    fidelity = []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init, initargs=(folder, module),
                             max_tasks_per_child=1) as pool:
        futures = [pool.submit(_job, j) for j in todo]
        if "fidelity" in parts:
            futures += [pool.submit(_fidelity, m) for m in ("fork", "state")]
        for f in futures:
            r = f.result()
            if "job" in r:
                results[tuple(r["job"])] = r
                if "error" in r:
                    print(f"ERROR {r['job']}:\n{r['error']}", flush=True)
            else:
                fidelity.append(r)

    def got(job):
        r = results.get(tuple(job), {})
        return r.get("result")

    for name, x, y in pairs:
        rx, ry = got(x), got(y)
        if rx is None or ry is None:
            record(f"{name}: {x[0]} vs {y[0]} on {x[1]} {x[2]} {x[3]}", False, "a run failed")
            continue
        same = _same(rx, ry)
        record(f"{name}: {x[0]} vs {y[0]} on {x[1]} {x[2]} {x[3]}", all(same.values()),
               {"differs": [k for k, v in same.items() if not v], "delay": [_delay(rx), _delay(ry)], "oracle": ry.get("oracle")})
    for j in jobs:
        r = got(j)
        record(f"run {j[0]} on {j[1]} {j[2]} {j[3]}", None if r else False,
               {"delay": _delay(r), "forecast_error_20s": (r.get("forecast_error") or {}).get("next_20s"), "seconds": r.get("seconds")} if r else "failed")
    for x, y in timing:
        rx, ry = got(x), got(y)
        if rx is None or ry is None:
            record(f"timing {y[0]} on {y[1]} {y[2]}", False, "a run failed")
            continue
        o = ry.get("oracle") or {}
        record(f"timing {y[0]} on {y[1]} {y[2]}: 696 rollouts, none cut short", o.get("rollouts") == 696 and o.get("truncated") == 0,
               {"seconds": [rx["seconds"], ry["seconds"]], "ratio": round(ry["seconds"] / max(rx["seconds"], 1e-9), 2), "oracle": o,
                "delay": [_delay(rx), _delay(ry)], "forecast_error_20s": (ry.get("forecast_error") or {}).get("next_20s")})
    for r in fidelity:
        if "error" in r:
            record(f"fidelity ({r['mode']} mode)", False, r["error"][-800:])
        elif r["mode"] == "fork":
            record("fidelity (fork mode): every predicted bin equals the measured bin", r["max_abs"] == 0, r)
        else:
            record("fidelity (state mode)", None, r)


def main(argv=None):
    p = argparse.ArgumentParser(description="Stage-1 information side: tests")
    p.add_argument("--parts", nargs="+", default=["pure", "routes", "identity", "fidelity", "cv", "timing", "nolink"])
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--report", default=None, help="report file (default results/campaign/c_tests_info.json)")
    a = p.parse_args(argv)
    began = time.time()
    if "pure" in a.parts:
        part_pure()
    if "routes" in a.parts:
        part_routes()
    if set(a.parts) & {"identity", "fidelity", "cv", "timing", "nolink"}:
        run_parts(a.parts, a.workers)
    failed = [k for k, v in REPORT.items() if v["result"] is False]
    print(f"\n{len(REPORT)} checks, {len(failed)} failed, {time.time() - began:.0f} s", flush=True)
    try:
        import campaign as c
        path = a.report or os.path.join(c.OUT_DIR, "c_tests_info.json")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"parts": a.parts, "report": REPORT, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1, default=str)
    except OSError as error:
        print(f"report not written: {error}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

"""
Campaign B: the corrected look-ahead controller, stronger standard controllers, demand up to capacity.

An arm is  <forecast>/h<horizon>/w<weight>/<options>  with the options of the corrected planner (planners.py):
    a  forecasts used at their age      y  the street's own yellow      d  discharge as measured in the simulator
    t  vehicles left at the horizon are served to the end instead of costing a flat 15 s      -  none of them (original)
    q  vehicles queued upstream of the detector zone are counted (vehicles in minus vehicles out between the two loops)
    S  schedule-driven control (schedule_driven.py) instead of the look-ahead planner; Q: the same with queueing dynamics
    c  traffic keeps arriving at its recent average after the planning horizon (end cost of the plan)
    u, v  a stop costs 1 s, 2 s
    p  true positions of the vehicles on the link (arm truth: with the shared plans beyond the link)
    1-9  plans with up to this many changes of light (branch and bound)      s  a stop costs the time lost by braking and accelerating
A further part g<seconds> (e.g. none/h25/w1/aydt2/g90) sets the maximum green of the planner and of the signal actuator (default 50 s; Stage 0).
Forecasts as in campaign.py (none, projection, compact, recent, ridge, stock, <type>_s<seed>, replay-<variant>, positions, timestral-...).

Scenario: moderate, heavy, rush (as before) or x<percent>: demand at that share of capacity from minute 10 to 45, 60% of it before and after.
Measures exclude trips that should start in the first 10 minutes. w<percent>: the same hour twice; the first hour only gives the forecasts their
history (every arm then runs the same controller without a forecast), and trips that should start in the second hour are measured. Runs are written to results/campaign/<file>.jsonl; finished ones are skipped.

    python campaign_b.py --file dev --jobs jobs.json --workers 28
"""
import argparse
import json
import multiprocessing
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import campaign as c  # noqa: E402

WARM = 600.0  # s: trips that should start earlier do not count
# measured by measure_discharge.py: vehicles/s per lane, start-up loss (s), seconds of yellow still used, by speed limit (km/h)
DISCHARGE = {30: (0.406, 0.18, 0.22), 40: (0.465, 0.38, 0.47), 50: (0.513, 1.44, 0.75), 70: (0.569, 2.77, 1.34)}
BINS = os.path.join(c.OUT_DIR, "bins")  # arrivals recorded by the runs without a forecast, for the near-perfect forecast


def discharge(speed):
    return DISCHARGE[int(round(speed * 3.6 / 10) * 10)]


def capacity_plan(network, percent, hours=1):
    """Arterial : cross street = 3 : 1 as in the heavy scenario; degree of saturation `percent` with the best split of a 90-s cycle"""
    rate, loss, clear = discharge(network["speed"])
    yellow = float(network["intersections"][0]["phases"][1][0])
    share = 1 - 2 * (yellow + loss - clear) / 90.0
    lanes = [[network["intersections"][0]["approaches"][a].get("lanes", network["lanes"]) for a in pair] for pair in (("e", "w"), ("n", "s"))]
    cross = percent / 100 * share * rate / (3.0 / min(lanes[0]) + 1.0 / min(lanes[1]))   # vehicles/s: the two flow ratios add up to percent * share
    step = lambda r: [(b + shift, e + shift, f * r) for shift in range(0, 3600 * hours, 3600) for b, e, f in ((0, 600, 0.6), (600, 2700, 1.0), (2700, 3600, 0.6))]
    return {"eb": step(3 * cross), "wb": step(3 * cross), "cross": step(cross)}


def parse(arm):
    parts = arm.split("/")
    spec = {"kind": parts[0].replace("+check", ""), "check": parts[0].endswith("+check"), "horizon": None, "weight": None, "options": "", "max_green": None}
    for p in parts[1:]:
        if p[0] == "h" and p[1:].isdigit():
            spec["horizon"] = int(p[1:])
        elif p[0] == "w":
            spec["weight"] = float(p[1:])
        elif p[0] == "g" and p[1:].isdigit():
            spec["max_green"] = int(p[1:])
        elif p != "-":
            spec["options"] = p
    return spec


def trips_after(path, warm):
    """Delay (time lost + time waiting to enter) of every vehicle that should have started after the warm-up, by class"""
    import numpy as np
    rows = {}
    for _, e in ET.iterparse(path):
        if e.tag != "tripinfo":
            continue
        late = max(float(e.get("departDelay")), 0.0); depart = float(e.get("depart")); arrived = float(e.get("arrival")) >= 0
        wanted = depart - late if depart >= 0 else None
        if wanted is None or wanted >= warm:
            rows.setdefault(c.trip_class(e.get("id")), []).append((max(float(e.get("timeLoss")), 0.0) + late, float(e.get("waitingTime")), int(e.get("waitingCount")), arrived, depart >= 0))
        e.clear()
    out, groups = {}, dict(rows, all=[r for v in rows.values() for r in v])
    for name, v in groups.items():
        x = np.asarray(v, float)
        if len(x):
            out[name] = {"vehicles": len(x), "delay": float(x[:, 0].mean()), "delay_p95": float(np.percentile(x[:, 0], 95)), "stopped": float(x[:, 1].mean()), "stops": float(x[:, 2].mean()),
                         "arrived": int(x[:, 3].sum()), "entered": int(x[:, 4].sum())}
    return out


def make_run_class():
    import math
    import numpy as np
    import network_sim as ns
    import planners as pl
    import schedule_driven as sd
    from pressure_controller import Decision as ns_decision
    base = c.make_run_class()

    class RunB(base):
        options, horizon, weight, pressure_rule, turn_share, warm, start_forecast = "", 25, 1.0, None, 0.0, WARM, 0.0

        def start_sumo(self, tmp, gui=False, extra_args=None):
            return super().start_sumo(tmp, gui, (extra_args or []) + ["--tripinfo-output.write-undeparted", "true"])

        def setup(self):
            super().setup()
            speed, yellow = self.network["speed"], float(self.network["intersections"][0]["phases"][1][0])
            rate, loss, clear = discharge(speed)
            o = self.options
            self.yellow = yellow if "y" in o else 3.0
            self.corrected = pl.Corrected(horizon=self.horizon, min_green=self.rules.min_green, max_green=self.rules.max_green, yellow=int(self.yellow),
                                          startup=loss if "d" in o else 2, clear=clear if "d" in o else 0.0, tail=int("t" in o), forecast_weight=self.weight,
                                          levels=next((int(x) for x in o if x.isdigit()), 0), stop=pl.stop_loss(speed) if "s" in o else 1.0 if "u" in o else 2.0 if "v" in o else 0.0)
            if "d" in o or self.pressure_rule:
                self.saturations = {l.tl: {a: rate * l.lane_counts[a] for a in l.approaches} for l in self.lights}
            self.before = pl.Corrected(horizon=40, min_green=self.rules.min_green, max_green=self.rules.max_green, yellow=int(yellow), startup=loss, clear=clear, tail=1, levels=3)
            self.mark, self.plans, self.behind = None, {}, {}
            if self.start_forecast and self.forecaster is not None:
                later = self.forecaster.predict_network
                self.forecaster = Later(self.forecaster, lambda lights: later(lights) if self.now >= self.start_forecast else {light.tl: None for light in lights})
            if "p" in o or (self.pressure_rule and self.pressure_rule[1] != "zone"):
                self.vehicles = ns.VehicleTable()

        def queue_behind(self, light, a):
            """Vehicles queued upstream of the detector zone: counted in at the upstream loop, not yet counted at the zone's entry, and no
            longer on their way at free-flow speed. Set to zero when traffic flows freely through the zone on green (so that counts cannot drift)"""
            rows, key = light.bins[a], (light.tl, a)
            n, value, offset, stock = self.behind.get(key, (0, 0.0, 0.0, 0.0))
            if len(rows) != n:
                last = rows[-1]; stock += last[1] - last[0]
                lag = max(1, math.ceil(light.travel_time[a] / ns.BIN_SECONDS))
                way = sum(r[1] for r in rows[-lag:])
                zone = self.zones[light.tl][a]
                if last[4] >= 1.0 and zone["queue"] == 0 and (zone["cars"] == 0 or zone["speed"] > 0.8 * self.network["speed"]):
                    offset = stock - way
                value = max(stock - offset - way, 0.0)
                self.behind[key] = (len(rows), value, offset, stock)
            return value

        @property
        def now(self):
            return ns.traci.simulation.getTime()

        def step(self):
            out = super().step()
            if self.mark is None and ns.traci.simulation.getTime() >= self.warm:
                self.mark = (self.kpi.halting_seconds, len(self.kpi.passages))
            return out

        def max_pressure(self, light, green, spent):
            """Max-pressure (Varaiya 2013): vehicles upstream minus vehicles downstream, times the discharge rate, every `interval` s"""
            if green is None:
                return ns_decision("MAINTAIN", "yellow clearance in progress", "none")
            interval, count = self.pressure_rule
            if spent >= self.rules.max_green:
                return ns_decision("FORCE_SWITCH", "max green reached", "safety")
            if spent < self.rules.min_green or int(round(spent - self.rules.min_green)) % interval:
                return ns_decision("EXTEND", "between decisions", "none")

            def vehicles(tl, a):
                if count == "zone":
                    return self.zones[tl][a]["cars"]
                on_link = self.vehicles.by_edge.get(self.by_tl[tl].edges[a], ())
                return len(on_link) if count == "link" else sum(v < 1.39 for _, v in on_link)

            def pressure(group):
                total = 0.0
                for a in light.groups[group]:
                    after = self.downstream.get((light.tl, a)); share = 1 - self.turn_share / len(self.lights)
                    total += self.saturations[light.tl][a] * (vehicles(light.tl, a) - (share * vehicles(*after) if after else 0.0))
                return total

            if pressure(light.other_group(green)) > pressure(green):
                return ns_decision("SWITCH", "higher pressure on the other group", "switch")
            return ns_decision("EXTEND", "pressure favours the running group", "none")

        def _decide(self, light, green, spent):
            if self.pressure_rule:
                return self.max_pressure(light, green, spent)
            if not self.options or self.rule is not None or self.controller in ("pressure", "policy"):
                return super()._decide(light, green, spent)
            zone, groups, cfg = self.zones[light.tl], light.groups, self.corrected
            waiting = self.now < self.start_forecast  # the hour that only gives the forecasts their history
            if waiting:
                cfg = self.before
            sat = dict(self.saturations[light.tl])
            blocked = self.blocked(zone, light, green, spent)
            if any(blocked.values()):
                sat = {a: ns.BLOCKED_SATURATION if blocked.get(a) else sat[a] for a in sat}
                zone = {a: dict(z, queue=0, moving=0, cars=0) if blocked.get(a) else z for a, z in zone.items()}
            forecast = self.forecasts.get(light.tl)
            if self.controller == "teacher" and not waiting:
                if "a" in self.options:
                    queues, arrivals = pl.arrivals_from_positions(light, self.vehicles, cfg.horizon, self.network["speed"], weight=cfg.forecast_weight)
                else:
                    queues, arrivals = ns.tracked_profile(light, self.vehicles, cfg.horizon)
            elif self.controller in ns.FORECAST_CONTROLLERS and forecast is not None:
                queues, arrivals = pl.arrivals_from_zone(zone, light.zone_travel, cfg.horizon, forecast, cfg.forecast_weight, self._age if "a" in self.options else 0)
            else:
                queues, arrivals = pl.arrivals_from_zone(zone, light.zone_travel, cfg.horizon)
            if "p" in self.options and not waiting:  # true positions on the link; later arrivals from the forecast
                queues, arrivals = pl.arrivals_from_positions(light, self.vehicles, cfg.horizon, self.network["speed"])
                for a in arrivals:
                    if forecast is not None:
                        rate = np.repeat(np.asarray(forecast[a], float) / ns.BIN_SECONDS, ns.BIN_SECONDS)[self._age:]
                        # rate[0] is now (the forecast's age is cut off). Zone entries sooner than the link's travel time (from the start
                        # of the approach link to the stop-line zone at the speed limit) are vehicles already on the link, counted above
                        # from their positions; the forecast adds only the later ones. Deviation 1 (experiments/CAMPAIGN_C_DEVIATIONS.md,
                        # 2026-12-20): the forecast began at the far loop's travel time minus the forecast's age, so the vehicles reaching
                        # the zone between that time and the link's travel time were counted twice
                        start = int(round(light.zone_travel[a]))
                        link_time = int(round(max(light.lengths[a] - light.zone_lengths[a], 0.0) / self.network["speed"]))
                        for s in range(start + link_time, min(cfg.horizon, start + len(rate))):
                            arrivals[a][s] += rate[s - start]
            if "q" in self.options and green is not None:
                queues = {a: q + (0.0 if blocked.get(a) else self.queue_behind(light, a)) for a, q in queues.items()}
            rates = None
            if "c" in self.options:  # average flow of the last 5 minutes at the zone's entry, in every arm
                rates = {a: (sum(r[0] for r in light.bins[a][-60:]) / (ns.BIN_SECONDS * min(len(light.bins[a]), 60)) if light.bins[a] else 0.0) for a in light.approaches}
            changes = []
            if ("S" in self.options or "Q" in self.options) and not waiting:
                decision = sd.decide(green, spent, self.with_spillback(zone, queues), arrivals, cfg, sat, groups, self.yellow, plan=changes, dynamics="Q" in self.options)
            else:
                decision = pl.decide(green, spent, self.with_spillback(zone, queues), arrivals, cfg, saturations=sat, groups=groups, yellow=self.yellow, plan=changes, rates=rates)
            if green is not None and (cfg.levels or "S" in self.options or "Q" in self.options):
                self.plans[light.tl] = {"time": self.now, "green": green, "spent": spent, "changes": changes}
            return decision

        def _traci_run(self, tmp):
            out = super()._traci_run(tmp)
            self.after = trips_after(self.trip_file, self.warm)
            h, n = self.mark or (0.0, 0)
            self.wait_after = (self.kpi.halting_seconds - h) / max(len(self.kpi.passages) - n, 1)
            return out

        def _plain_run(self, tmp):
            out = super()._plain_run(tmp)
            return out

    return RunB


class Later:
    """A forecaster that starts late: everything else is passed on to the original"""

    def __init__(self, forecaster, predict):
        self._forecaster, self.predict_network = forecaster, predict

    def __getattr__(self, name):
        return getattr(self._forecaster, name)


def routes_for(condition, scenario, network, folder):
    """The route file of a run, or None for the stored one of the street"""
    import generalization_arterial as ga
    import scenarios
    if scenario[0] in "xw" and scenario[1:].isdigit():
        path = os.path.join(folder, f"{scenario}.rou.xml")
        scenarios.write_arterial_routes(path, dict(capacity_plan(network, float(scenario[1:]), 2 if scenario[0] == "w" else 1), turn=condition["turn"]), len(network["intersections"]), max_speed=network["speed"])
        return path
    return ga.route_file(condition, scenario, network, folder) if condition["turn"] else None


def run_job(job, port):
    import numpy as np
    import generalization_arterial as ga
    import network_sim as ns
    arm, name, scenario, seed = job
    if arm.startswith(("fixed:", "coord:", "act:")):
        import standard
        return standard.run_plain(job)
    spec, started, forecaster = parse(arm), time.time(), None
    kind, condition = spec["kind"], ga.CONDITIONS[name]
    network = ns.load_network(ga.network_folder(condition["network"]))
    bins_file = os.path.join(BINS, f"{condition['network']}_{int(100 * condition['turn'])}_{scenario}_{seed}.npy")
    if kind == "none" or kind.startswith("mp:"):
        controller = "optimizer"
    elif kind == "positions":
        controller, ns.TEACHER_BEYOND_WEIGHT = "teacher", spec["weight"]
    elif kind in ("pressure", "actuated", "greenwave", "fixed"):
        controller = kind
    elif kind in ("maxpressure_cars",):
        controller = "pressure"
    elif kind == "chronos2":
        controller = "timestral"   # the controller that takes a foundation model's forecast
        if kind not in c._models:
            from chronos2_forecaster import Chronos2Forecaster
            c._models[kind] = Chronos2Forecaster()
        forecaster = c._models[kind]; forecaster.seconds = 0.0
    elif c.foundation_model(kind):
        controller = "timestral"
        if kind not in c._models:
            from extra_forecasters import make_timestral
            size, point = c.foundation_model(kind); c._models[kind] = make_timestral(size, point=point)
        forecaster = c._models[kind]; forecaster.seconds = 0.0
    else:
        controller = "visu"
        path = c.MODEL_FILE if kind == "compact" else c.trained_model(kind)
        if path:
            if path not in c._models:
                from forecasters import VisuArterialForecaster
                c._models[path] = VisuArterialForecaster(path)
            forecaster = c._models[path]
        elif kind.startswith("replay-"):
            from extra_forecasters import ReplayOracle
            forecaster = ReplayOracle(kind[len("replay-"):], f"{name}|{scenario}|{seed}", np.load(bins_file))
        elif kind in ("dispersed", "shared", "sharedflat", "truth", "projection1s"):
            import shared_plans
            forecaster = {"dispersed": shared_plans.Dispersed, "shared": shared_plans.Shared, "sharedflat": shared_plans.SharedFlat, "truth": shared_plans.Shared, "projection1s": shared_plans.Projection1s}[kind]()
        else:
            from extra_forecasters import make_forecaster
            forecaster = make_forecaster(kind, f"{name}|{scenario}|{seed}", c.RIDGE_FILE)
    with tempfile.TemporaryDirectory(prefix="campaign_b_", ignore_cleanup_errors=True) as tmp:
        stored, warm = None if scenario[1:].isdigit() else scenario, scenario[0] == "w" and scenario[1:].isdigit()
        run = make_run_class()(controller, stored or "heavy", seed, end=7200.0 if warm else 3600.0, network=network, forecaster=forecaster, with_baselines=False, port=port, sensors=condition["sensors"],
                               check=spec["check"], route_file=routes_for(condition, scenario, network, tmp), base_program="0")
        run.turn_share = condition["turn"]
        if spec["max_green"]:   # Stage 0: the same rules with another maximum green, for the planner and the actuator alike
            from dataclasses import replace as _replace
            run.rules = _replace(run.rules, max_green=float(spec["max_green"]))
            for _attr in ("look", "fallback_look", "teacher_look"):
                if hasattr(run, _attr):
                    setattr(run, _attr, _replace(getattr(run, _attr), max_green=float(spec["max_green"])))
        if warm:
            run.warm = run.start_forecast = 3600.0
        if kind.startswith("mp:"):
            interval, count = kind[3:].split("-"); run.pressure_rule = (int(interval), count)
        run.options, run.horizon, run.weight = spec["options"] + ("p" if kind == "truth" else ""), spec["horizon"] or 25, 1.0 if spec["weight"] is None else spec["weight"]
        if kind == "maxpressure_cars":
            run.rule = kind
        if spec["horizon"] is not None and not spec["options"]:
            from dataclasses import replace
            run.look = replace(run.look, horizon=spec["horizon"])
            if spec["weight"] is not None and kind != "positions":
                run.look = replace(run.look, forecast_weight=spec["weight"])
        result = run.run()
    if kind == "none" and not os.path.exists(bins_file):
        os.makedirs(BINS, exist_ok=True)
        x = np.asarray([[row[0] for row in light.bins[a]] for light in run.lights for a in light.approaches], dtype=np.float32)
        tmp = f"{bins_file}.{os.getpid()}.npy"; np.save(tmp, x); os.replace(tmp, bins_file)
    return {"arm": arm, "condition": name, "scenario": scenario, "seed": seed, "wait": result["wait"], "wait_after": run.wait_after, "after": run.after, "statistics": run.statistics,
            "forecast_error": run.forecast_error(), "saturation": run.saturation_degree(), "check_off": result["check_off"], "greens": len(run.green_durations), "green_max": max(run.green_durations, default=None), "green_mean": round(sum(run.green_durations) / len(run.green_durations), 2) if run.green_durations else None,
            "seconds": round(time.time() - started, 1), "finished": round(time.time())}


def key(job):
    return "|".join(map(str, job))


def run_queue(jobs, workers, path):
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line); done.add(key((r["arm"], r["condition"], r["scenario"], r["seed"])))
            except json.JSONDecodeError:
                pass
    todo = [tuple(j) for j in jobs if key(j) not in done]
    todo = [j for j in todo if j[0].startswith("none")] + [j for j in todo if not j[0].startswith("none")]  # they record the arrivals others replay
    first = sum(j[0].startswith("none") for j in todo)
    print(f"{len(todo)} of {len(jobs)} runs to do on {workers} workers", flush=True)
    begun, n, number, failed = time.time(), 0, 0, {}
    for part in (todo[:first], todo[first:]):
        part = list(part)
        while part:
            pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=c._start_worker, max_tasks_per_child=25)
            running = {}
            try:
                while part or running:
                    while part and len(running) < 2 * workers:
                        j = part.pop(0); running[pool.submit(run_job, j, 30000 + number % 20000)] = j; number += 1
                    for f in wait(running, timeout=60, return_when=FIRST_COMPLETED)[0]:
                        j = running.pop(f)
                        try:
                            r = f.result()
                        except BrokenProcessPool:
                            running[f] = j; raise
                        except Exception as error:
                            failed[j] = failed.get(j, 0) + 1
                            print(f"  failed ({failed[j]}) {key(j)}: {type(error).__name__}: {error}", flush=True)
                            if failed[j] < 3:
                                part.append(j)
                            continue
                        with open(path, "a", encoding="utf-8") as out:
                            out.write(json.dumps(r) + "\n"); out.flush()
                        n += 1
                        if n % 50 == 0 or n == len(todo):
                            print(f"  {n}/{len(todo)} runs, {time.time() - begun:.0f} s, about {(time.time() - begun) / n * (len(todo) - n) / 60:.0f} min left", flush=True)
            except BrokenProcessPool:
                lost = list(running.values())
                for j in lost:
                    failed[j] = failed.get(j, 0) + 1
                print(f"  a worker died; {len(lost)} runs go back", flush=True); part = [j for j in lost if failed[j] < 4] + part
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
    print(f"DONE {n} runs in {time.time() - begun:.0f} s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--file", required=True); p.add_argument("--jobs", required=True); p.add_argument("--workers", type=int, default=28)
    a = p.parse_args(); os.makedirs(c.OUT_DIR, exist_ok=True)
    run_queue(json.load(open(a.jobs)), a.workers, os.path.join(c.OUT_DIR, f"{a.file}.jsonl"))

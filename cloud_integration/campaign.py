"""
Campaign A: what in the closed-loop benefit is due to the learned forecast?

Runs the look-ahead controller with and without forecasts, at equal planning horizons, with
non-learned, simple learned and oracle forecasts in the compact forecaster's place, plus
standard controllers. The simulator (network_sim.py) is used unchanged; this file adds arms,
measures and a resumable queue.

    python cloud_integration/campaign.py --stage check            # both SUMO interfaces give the same waits?
    python cloud_integration/campaign.py --stage core more ...    # run stages in this order
    python cloud_integration/campaign.py --list                   # stages and numbers of runs

An arm's name is its complete setting:  <forecast>/h<horizon s>/w<forecast weight>, for example
    none/h20                  the controller without a forecast
    compact/h25/w0.5          with the compact forecaster ("+check": with the online forecast check)
    projection/h25/w0.5       with the projection of the upstream counts
    positions/h25/w1          with the cars' true positions, cars beyond the stop-line zone at weight 1
    pressure, maxpressure, greenwave, actuated, fixed, plan:<cycle>-<share>-<offsets>

Every finished run is one line of results/campaign/runs.jsonl; a restart skips the runs in it.
All runs use the static base programme. Streets, demand and seeds are those of
generalization_arterial.py (seeds 1-5; tuning on seeds 101-103).
"""

import argparse
import json
import math
import multiprocessing
import os
import platform
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
for _path in (PROJECT_DIR, SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

OUT_DIR = os.path.join(SCRIPT_DIR, "results", "campaign")
RUNS_FILE = os.path.join(OUT_DIR, "runs.jsonl")
RIDGE_FILE = os.path.join(OUT_DIR, "ridge.npz")
MODEL_FILE = os.path.join(SCRIPT_DIR, "models", "visu_arterial_general.pth")
MODEL_DIR = os.path.join(OUT_DIR, "models")  # E5: <type>_s<training seed>.pth, trained by vast/train_e5.sh
TYPES = {  # E5 model type -> (training file, inputs left out)
    "general": ("visu_arterial_general.npz", ()), "notime": ("visu_arterial_general.npz", ("travel_time",)),
    "single": ("visu_arterial.npz", ()), "turns": ("visu_arterial_turns.npz", ()),
    "turnsnoside": ("visu_arterial_turns.npz", ("upstream_side_queue",))}
TRAINING_SEEDS = [0, 1, 2, 3, 4]
CITY_MODELS = ("cityft", "cityscratch")  # E4: the two stored city-network models
# E4: networks outside generalization_arterial.CONDITIONS -> (folder, base programme)
EXTRA = {"city": (os.path.join("city", "porto"), "actuated"), "base_act": ("arterial", "actuated")}
FM_WORKERS = 14  # simulations that share the graphics card

STREETS = ["base", "short", "long", "slow", "fast", "mixed", "six"]  # without turning
FAULTS = ["miss20", "far_dead"]  # the reference arterial with faulty loops
TURNS = ["turns20", "turns35", "mixed_turns", "cross1_turns", "wide_turns"]
ALL = STREETS + FAULTS + TURNS
SCENARIOS, SEEDS = ["moderate", "heavy", "rush"], [1, 2, 3, 4, 5]
TUNE_SCENARIOS, TUNE_SEEDS = ["moderate", "heavy"], [101, 102, 103]
BASE_PROGRAM = "0"
FIRST_PORT = 20000
SATURATION = 0.5  # cars/s per lane, the controller's assumption

# arms that never read the loops: a fault condition is the same run as the intact street
LOOP_FREE = ("none", "positions", "pressure", "maxpressure", "maxpressure_cars", "greenwave", "actuated", "fixed", "plan:")
PLAIN_ARMS = ("greenwave", "actuated", "fixed", "plan:")

PLANS = [f"plan:{c}-{s}-{p}" for c in (60, 80, 100) for s in (0.6, 0.7) for p in ("simultaneous", "eb", "wb", "alternate")]
TUNE_GRID = {
    "none": [f"none/h{h}" for h in (15, 20, 25, 30)],
    "compact": [f"compact/h25/w{w}" for w in ("0.25", "0.5", "0.75", "1")],
    "projection": [f"projection/h25/w{w}" for w in ("0.25", "0.5", "0.75", "1")],
    "positions": [f"positions/h25/w{w}" for w in ("0.25", "0.5", "0.75", "1")],
}
REPLAYS = ["exact", "jitter5", "jitter10", "jitter20", "swap25", "swap50", "bias08", "bias12", "late1", "early1"]
ORACLES = ["exact", "noise025", "noise05", "noise10", "noise20", "bias08", "bias12", "late1", "late2", "early1"]


# ---------------------------------------------------------------- arms and jobs

def parse_arm(arm: str) -> dict:
    """'compact+check/h25/w0.5' -> forecast, check, horizon, weight"""
    parts = arm.split("/")
    kind, check = (parts[0][:-len("+check")], True) if parts[0].endswith("+check") else (parts[0], False)
    spec = {"kind": kind, "check": check, "horizon": None, "weight": None}
    for part in parts[1:]:
        if part.startswith("h"):
            spec["horizon"] = int(part[1:])
        elif part.startswith("w"):
            spec["weight"] = float(part[1:])
        else:
            raise ValueError(f"cannot read arm {arm!r}")
    if kind in LOOP_FREE or kind.startswith("plan:"):
        pass
    elif kind not in ("compact", "projection", "balance", "stock", "recent", "ridge") and not kind.startswith(("oracle-", "replay-")) \
            and not trained_model(kind) and not foundation_model(kind):
        raise ValueError(f"unknown arm {arm!r}")
    if kind not in ("pressure", "maxpressure", "maxpressure_cars") and not kind.startswith(PLAIN_ARMS) and spec["horizon"] is None:
        raise ValueError(f"arm {arm!r} must state its horizon")
    return spec


def trained_model(kind: str):
    """File of an E5 model named <type>_s<seed>, or None"""
    name, _, seed = kind.rpartition("_s")
    return os.path.join(MODEL_DIR, kind + ".pth") if name in TYPES and seed.isdigit() or kind in CITY_MODELS else None


def foundation_model(kind: str):
    """'timestral-<size>' or 'timestral-<size>-median' -> (size, point rule), or None"""
    parts = kind.split("-")
    if parts[0] != "timestral" or len(parts) < 2 or parts[1] not in ("5M", "28M", "123M", "209M"):
        return None
    return parts[1], parts[2] if len(parts) > 2 else "mean"


def job_key(job) -> str:
    return "|".join(map(str, job))


def jobs_for(arms, conditions, scenarios=SCENARIOS, seeds=SEEDS) -> list:
    """(arm, condition, scenario, seed); loop-free arms run once per street, not per loop fault"""
    out, seen = [], set()
    for condition in conditions:
        for scenario in scenarios:
            for seed in seeds:
                for arm in arms:
                    c = "base" if condition in FAULTS and arm.startswith(LOOP_FREE) else condition
                    job = (arm, c, scenario, seed)
                    if job not in seen:
                        seen.add(job)
                        out.append(job)
    return out


def best_setting(done: dict, arms, condition="base", scenarios=TUNE_SCENARIOS, seeds=TUNE_SEEDS):
    """The arm with the lowest mean wait over the tuning runs, or None if some are missing"""
    means = {}
    for arm in arms:
        waits = [done.get(job_key((arm, condition, sc, s)), {}).get("wait") for sc in scenarios for s in seeds]
        if any(w is None for w in waits):
            return None
        means[arm] = sum(waits) / len(waits)
    return min(means, key=lambda a: (means[a], arms.index(a)))


def stage_jobs(stage: str, done: dict) -> list:
    tuning = [a for arms in TUNE_GRID.values() for a in arms]
    if stage in SEED_STAGES:
        return seed_stage(stage)
    if stage in FM_STAGES:
        return fm_stage(stage)
    if stage == "pilot":  # one run of every kind of arm, to find mistakes early
        arms = ["none/h20", "none/h25", "compact/h25/w0.5", "compact/h20/w0.5", "compact+check/h25/w0.5",
                "projection/h25/w0.5", "recent/h25/w0.5", "balance/h25/w0.5", "ridge/h25/w0.5", "oracle-exact/h25/w0.5",
                "positions/h25/w1", "positions/h25/w0.5", "pressure", "maxpressure", "greenwave", "actuated", "fixed"]
        return jobs_for(arms, ["base"], ["moderate"], [1]) + jobs_for(
            ["none/h20", "compact/h25/w0.5", "projection/h25/w0.5"], ["wide_turns", "miss20"], ["heavy"], [1])
    if stage == "core":
        return jobs_for(["none/h20", "none/h25", "compact/h25/w0.5", "compact/h20/w0.5", "projection/h25/w0.5"], ALL)
    if stage == "more":
        return jobs_for(["compact+check/h25/w0.5", "recent/h25/w0.5", "projection/h25/w1", "positions/h25/w1",
                         "positions/h25/w0.5"], ALL)
    if stage == "tune":
        return jobs_for(tuning, ["base"], TUNE_SCENARIOS, TUNE_SEEDS)
    if stage == "tuned":  # each arm's best setting on the seven streets (nothing new if it is the stored one)
        best = [best_setting(done, arms) for arms in TUNE_GRID.values()]
        return jobs_for([b for b in best if b], STREETS)
    if stage == "simple":
        return jobs_for(["balance/h25/w0.5", "ridge/h25/w0.5"], ALL)
    if stage == "oracle":
        return jobs_for([f"oracle-{v}/h25/w0.5" for v in ORACLES], ["base", "long", "slow"]) + jobs_for(
            [f"oracle-{v}/h25/w{w}" for v in ("exact", "noise05", "noise20") for w in ("0.25", "0.75", "1")], ["base"])
    if stage == "corrected":  # added after the code review of 2026-12-17, before any result was read
        return jobs_for(["stock/h25/w0.5"], ALL) + jobs_for(["maxpressure_cars"], STREETS) \
            + jobs_for([f"replay-{v}/h25/w0.5" for v in REPLAYS], ["base", "long", "slow"]) \
            + jobs_for([f"replay-{v}/h25/w{w}" for v in ("exact", "jitter10", "swap50") for w in ("0.25", "0.75", "1")], ["base"])
    if stage == "standard":
        return jobs_for(["pressure", "maxpressure", "greenwave", "actuated", "fixed"], STREETS)
    if stage == "plans":  # fixed-time plans tuned per street
        return jobs_for(PLANS, STREETS, TUNE_SCENARIOS, TUNE_SEEDS)
    if stage == "best_plans":
        return [job for street in STREETS for job in jobs_for([b for b in [best_setting(done, PLANS, street)] if b], [street])]
    if stage == "sensitivity":
        return jobs_for(tuning, ["base"])
    raise ValueError(f"unknown stage {stage}")


def seed_arms(kind: str, checks) -> list:
    return [f"{kind}_s{s}{c}/h25/w0.5" for c in checks for s in TRAINING_SEEDS]


def seed_stage(stage: str) -> list:
    """E5: the stored designs of the manuscript, with five training seeds per model type"""
    if stage == "seeds_main":  # with and without the online check on the streets and faults
        return jobs_for(seed_arms("general", ["", "+check"]) + seed_arms("single", ["", "+check"]), STREETS + FAULTS)
    if stage == "seeds_turning":
        return jobs_for(seed_arms("general", ["+check"]), TURNS) + jobs_for(seed_arms("turns", ["+check"]), ALL) \
            + jobs_for(seed_arms("turnsnoside", ["+check"]), ["turns20", "turns35", "cross1_turns", "wide_turns"])
    return jobs_for(seed_arms("notime", [""]), STREETS)


def fm_stage(stage: str) -> list:
    """E4: the foundation model in the loop; names ending in _cpu use no graphics card"""
    ten, twenty = list(range(1, 11)), list(range(1, 21))
    nets, f1 = ["base", "long", "slow", "city"], "timestral-123M+check/h25/w0.5"
    if stage == "fm_pilot":
        return jobs_for([f1], ["base"], seeds=[1, 2, 3, 4])
    if stage == "fm_anchor_cpu":
        return jobs_for(["compact+check/h25/w0.5"], ["base_act"])
    if stage == "fm_anchor":  # against the stored runs on the actuated base
        return jobs_for([f1], ["base_act"])
    if stage == "fm_controls_cpu":
        return jobs_for(["none/h20", "compact+check/h25/w0.5"], nets, seeds=ten) \
            + jobs_for(["none/h20", "compact+check/h25/w0.5"], ["base", "long"], seeds=twenty[10:]) \
            + jobs_for(["compact/h25/w0.5"], nets, seeds=ten) + jobs_for([f"{m}+check/h25/w0.5" for m in CITY_MODELS], ["city"], seeds=ten)
    if stage == "fm_primary":
        return jobs_for([f1], nets, seeds=ten) + jobs_for([f1], ["base", "long"], seeds=twenty[10:])
    return jobs_for(["timestral-123M/h25/w0.5", "timestral-28M+check/h25/w0.5", "timestral-5M+check/h25/w0.5",
                     "timestral-123M+check/h25/w1"], nets, seeds=ten) + jobs_for(["timestral-123M-median+check/h25/w0.5"], ["base"], seeds=ten)


FM_STAGES = ["fm_pilot", "fm_anchor_cpu", "fm_anchor", "fm_controls_cpu", "fm_primary", "fm_secondary"]
SEED_STAGES = ["seeds_main", "seeds_turning", "seeds_notime"]
STAGES = ["pilot", "core", "more", "tune", "tuned", "simple", "oracle", "standard", "plans", "best_plans", "sensitivity", "corrected"]


# ---------------------------------------------------------------- one run (in a worker process)

_models = {}


def trip_class(vehicle_id: str) -> str:
    """Flow names (scenarios.arterial_routes): eb/wb = along the arterial, sb<k>/nb<k> = cross street, *_x = turning"""
    name = vehicle_id.rsplit(".", 1)[0].rsplit("_", 1)[0]
    if "_" in name:
        return "turning"
    return "arterial" if name in ("eb", "wb") else "cross"


def read_trips(path: str) -> dict:
    """Per-trip measures from --tripinfo-output, over all cars and per class"""
    import numpy as np
    finished, total_delay, unfinished = {}, 0.0, 0
    for _, e in ET.iterparse(path):
        if e.tag != "tripinfo":
            continue
        loss, late = float(e.get("timeLoss")), float(e.get("departDelay"))
        total_delay += loss + late
        if float(e.get("arrival")) < 0:
            unfinished += 1
        else:
            finished.setdefault(trip_class(e.get("id")), []).append(
                (loss, float(e.get("waitingTime")), int(e.get("waitingCount")), float(e.get("duration")), late))
        e.clear()
    out = {"unfinished": unfinished, "total_delay_h": total_delay / 3600}
    groups = dict(finished, all=[t for rows in finished.values() for t in rows])
    for name, rows in groups.items():
        x = np.asarray(rows, dtype=float)
        if len(x):
            out[name] = {"trips": len(x), "time_loss": x[:, 0].mean(), "time_loss_p95": float(np.percentile(x[:, 0], 95)),
                         "stopped": x[:, 1].mean(), "stops": x[:, 2].mean(), "duration": x[:, 3].mean(),
                         "depart_delay": x[:, 4].mean()}
    return out


def read_statistics(path: str) -> dict:
    root = ET.parse(path).getroot()
    out = {}
    for tag, names in (("vehicles", ("loaded", "inserted", "running", "waiting")), ("teleports", ("total",)),
                       ("safety", ("collisions", "emergencyStops"))):
        e = root.find(tag)
        for name in names:
            out[f"{tag}_{name}"] = int(float(e.get(name))) if e is not None and e.get(name) is not None else None
    return out


def make_run_class():
    """The instrumented run; defined here because network_sim starts TraCI or libsumo when it is imported"""
    import numpy as np
    import kpis
    import network_sim as ns
    import sumolib
    from pressure_controller import Decision

    class InstrumentedRun(ns.NetworkRun):
        """network_sim.NetworkRun plus measurements; the simulation and the decisions are unchanged"""

        rule = None

        def start_sumo(self, tmp, gui=False, extra_args=None):
            self.trip_file = os.path.join(tmp, "trips.xml")
            self.stats_file = super().start_sumo(tmp, gui, (extra_args or []) + [
                "--tripinfo-output", self.trip_file, "--tripinfo-output.write-unfinished", "true"])
            return self.stats_file

        def setup(self):
            super().setup()
            self.issued = []  # (bins seen, {tl: forecast [approaches, 12]})
            self.true_arrivals = {light.tl: {a: [] for a in light.approaches} for light in self.lights}
            self._exact_row = {}
            if hasattr(self.forecaster, "bind"):
                self.vehicles = ns.VehicleTable()
                self.forecaster.bind(self)
            # approach of the next light that a through movement feeds, for max-pressure
            self.downstream = {(light.upstream[a]["tl"], light.upstream[a]["approach"]): (light.tl, a)
                               for light in self.lights for a in light.approaches if light.upstream[a]}

        def _degrade(self, light):
            self._exact_row[light.tl] = {a: row[0] for a, row in light.last_bin.items()}
            super()._degrade(light)

        def step(self):
            before = len(self.lights[0].bins[self.lights[0].approaches[0]])
            marked = super().step()
            n = len(self.lights[0].bins[self.lights[0].approaches[0]])
            if n > before:
                for light in self.lights:
                    exact = self._exact_row.get(light.tl)
                    for a in light.approaches:
                        self.true_arrivals[light.tl][a].append(exact[a] if exact else light.bins[a][-1][0])
                if self.controller in ns.FORECAST_CONTROLLERS and all(f is not None for f in self.forecasts.values()):
                    self.issued.append((n, {light.tl: np.stack([self.forecasts[light.tl][a] for a in light.approaches])
                                            for light in self.lights}))
            return marked

        def _decide(self, light, green, spent):
            if self.rule is None:
                return super()._decide(light, green, spent)
            if green is None:
                return Decision("MAINTAIN", "yellow clearance in progress", "none")
            if spent >= self.rules.max_green:
                return Decision("FORCE_SWITCH", "max green reached", "safety")
            if spent < self.rules.min_green or int(round(spent)) % 5:
                return Decision("EXTEND", "between decisions", "none")

            def pressure(group):
                total = 0.0
                for a in light.groups[group]:
                    after = self.downstream.get((light.tl, a))
                    # maxpressure counts stopped cars only and then cycles at the minimum green; maxpressure_cars
                    # counts every car in the detector zone, as the controller in the literature does
                    what = "queue" if self.rule == "maxpressure" else "cars"
                    total += self.zones[light.tl][a][what] - (self.zones[after[0]][after[1]][what] if after else 0)
                return total

            if pressure(light.other_group(green)) > pressure(green):
                return Decision("SWITCH", "higher pressure on the other group", "switch")
            return Decision("EXTEND", "pressure favours the current group", "none")

        def _traci_run(self, tmp):
            out = super()._traci_run(tmp)
            self.trips, self.statistics = read_trips(self.trip_file), read_statistics(self.stats_file)
            return out

        def _plain_run(self, tmp):
            """kpis.start_sumo_run with the per-trip output switched on"""
            edges, trips, stats = (os.path.join(tmp, n) for n in ("edges.xml", "trips.xml", "stats.xml"))
            kpi = os.path.join(tmp, "kpi.add.xml")
            with open(kpi, "w") as f:
                f.write(f'<additional>\n    <edgeData id="kpi" file="{edges}" period="{kpis.KPI_PERIOD}" '
                        f'edges="{" ".join(self.network["kpi_edges"])}"/>\n</additional>\n')
            subprocess.run([sumolib.checkBinary("sumo"), "-n", self.net_file, "-r", self.route_file, "--additional-files",
                            ",".join(self.program_files(self.controller, tmp) + [kpi]), "--seed", str(self.seed),
                            "--begin", "0", "--end", str(self.end), "--step-length", "1.0", "--statistic-output", stats,
                            "--duration-log.statistics", "true", "--no-step-log", "true", "--no-warnings", "true",
                            "--tripinfo-output", trips, "--tripinfo-output.write-unfinished", "true"],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            _, curve = kpis.read_edgedata_curve(edges)
            self.trip_stats = kpis.read_trip_stats(stats)
            self.trips, self.statistics = read_trips(trips), read_statistics(stats)
            return float(curve[-1]), self.trip_stats["trips"]

        def forecast_error(self):
            """Error of the forecasts the controller received, against the true arrivals (cars per approach)"""
            if not getattr(self, "issued", None):
                return None
            sums = {"next_10s": [], "next_20s": [], "next_30s": [], "per_bin": [], "bias_20s": []}
            for light in self.lights:
                actual = np.array([self.true_arrivals[light.tl][a] for a in light.approaches], dtype=float)
                for n, forecasts in self.issued:
                    future = actual[:, n:n + 12]
                    if future.shape[1] < 12:
                        continue
                    diff = forecasts[light.tl] - future
                    sums["per_bin"].append(np.abs(diff).mean())
                    for k, name in ((2, "next_10s"), (4, "next_20s"), (6, "next_30s")):
                        sums[name].append(np.abs(diff[:, :k].sum(axis=1)).mean())
                    sums["bias_20s"].append(diff[:, :4].sum(axis=1).mean())
            return {name: float(np.mean(v)) for name, v in sums.items()}

        def saturation_degree(self):
            """Arrival flow / (assumed saturation flow x measured green share) per approach"""
            if not self.lights:
                return None
            out = {"arterial": [], "cross": []}
            for light in self.lights:
                for a in light.approaches:
                    rows = np.asarray(light.bins[a], dtype=float)
                    flow = np.sum(self.true_arrivals[light.tl][a]) / (len(rows) * 5)
                    capacity = SATURATION * light.lane_counts[a] * rows[:, 4].mean()
                    out["arterial" if a in ("e", "w") else "cross"].append(flow / capacity if capacity else float("inf"))
            return {f"{name}_{stat}": float(f(v)) for name, v in out.items()
                    for stat, f in (("mean", np.mean), ("max", np.max))}

    return InstrumentedRun


def fixed_plan(network: dict, arm: str) -> dict:
    """plan:<cycle>-<E-W share>-<offset pattern>, the search space of tune_arterial.py, for streets with uneven links"""
    cycle, share, pattern = arm[len("plan:"):].split("-")
    cycle, share = int(cycle), float(share)
    inters = network["intersections"]
    # s from the first light to each light at the speed limit, from the distances between the lights
    spacings = network.get("spacings") or [network["spacing"]] * (len(inters) - 1)
    travel = [sum(spacings[:k]) / network["speed"] for k in range(len(inters))]
    offset = {"simultaneous": lambda k: 0, "eb": lambda k: travel[k], "wb": lambda k: travel[-1] - travel[k],
              "alternate": lambda k: k * cycle / 2}[pattern]
    green = cycle - 6
    ew = round(share * green)
    return {"greens": {"EW": ew, "NS": green - ew},
            "offsets": {inter["tl"]: round(offset(k)) % cycle for k, inter in enumerate(inters)}}


def run_job(job, port: int, end: float = 3600.0, record: bool = False) -> dict:
    """One run; returns everything that is stored (record: also the recorded bins, for E1)"""
    from dataclasses import replace

    import generalization_arterial as ga
    import network_sim as ns
    arm, name, scenario, seed = job
    spec, base = parse_arm(arm), BASE_PROGRAM
    kind = spec["kind"]
    if name in EXTRA:
        condition, base = {"turn": 0.0, "sensors": None}, EXTRA[name][1]
        network = ns.load_network(os.path.join(SCRIPT_DIR, EXTRA[name][0]))
    else:
        condition = ga.CONDITIONS[name]
        network = ns.load_network(ga.network_folder(condition["network"]))
    started, plan, forecaster = time.time(), None, None
    if kind.startswith("plan:"):
        controller, plan = "fixed", fixed_plan(network, kind)
    elif kind in ("maxpressure", "maxpressure_cars"):
        controller = "pressure"
    elif kind in ("pressure", "greenwave", "actuated", "fixed"):
        controller = kind
    elif kind == "none":
        controller = "optimizer"
    elif kind == "positions":
        controller, ns.TEACHER_BEYOND_WEIGHT = "teacher", spec["weight"]
    elif foundation_model(kind):
        controller = "timestral"
        if kind not in _models:
            from extra_forecasters import make_timestral
            size, point = foundation_model(kind)
            _models[kind] = make_timestral(size, point=point)
        forecaster = _models[kind]
        forecaster.seconds = 0.0
    else:
        controller = "visu"
        path = MODEL_FILE if kind == "compact" else trained_model(kind)
        if path:
            if path not in _models:
                from forecasters import VisuArterialForecaster
                _models[path] = VisuArterialForecaster(path)
            forecaster = _models[path]
        else:
            from extra_forecasters import make_forecaster
            forecaster = make_forecaster(kind, f"{name}|{scenario}|{seed}", RIDGE_FILE)
    with tempfile.TemporaryDirectory(prefix="campaign_", ignore_cleanup_errors=True) as tmp:
        routes = ga.route_file(condition, scenario, network, tmp) if condition["turn"] else None
        run = make_run_class()(controller, scenario, seed, end=end, network=network, forecaster=forecaster,
                               with_baselines=False, port=port, sensors=condition["sensors"], check=spec["check"],
                               route_file=routes, plan=plan, base_program=base)
        if controller == "pressure" and kind != "pressure":
            run.rule = kind
        if spec["horizon"] is not None:
            run.look = replace(run.look, horizon=spec["horizon"])
            if spec["weight"] is not None and kind != "positions":
                run.look = replace(run.look, forecast_weight=spec["weight"])
        result = run.run()
    traci_run = controller not in ns.PLAIN
    extra = {"forecast_seconds": round(forecaster.seconds, 2)} if controller == "timestral" else {}
    if record:
        import numpy as np
        extra["bins"] = np.asarray([light.bins[a] for light in run.lights for a in light.approaches], dtype=np.float32)
    return {**extra, "arm": arm, "condition": name, "scenario": scenario, "seed": seed, "end": end, "wait": result["wait"],
            "driven": result["forecast_driven"], "check_off": result["check_off"], "trips": run.trips,
            "statistics": run.statistics, "forecast_error": run.forecast_error() if traci_run else None,
            "saturation": run.saturation_degree() if traci_run else None,
            "greens": result["greens"], "interface": interface(), "seconds": round(time.time() - started, 1),
            "finished": round(time.time())}


def interface() -> str:
    import traci
    return "libsumo" if "libsumo" in getattr(traci.simulation.getTime, "__module__", "") or \
        "LIBSUMO_AS_TRACI" in os.environ and not hasattr(traci, "main") else "traci"


def _start_worker():
    import torch
    torch.set_num_threads(1)
    if "LIBSUMO_AS_TRACI" in os.environ:  # in-process SUMO prints its messages itself; results come back another way
        os.dup2(os.open(os.devnull, os.O_WRONLY), 1)


# ---------------------------------------------------------------- the queue

def load_done() -> dict:
    done = {}
    if os.path.exists(RUNS_FILE):
        with open(RUNS_FILE, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut off by a stop; its run is repeated
                done[job_key((r["arm"], r["condition"], r["scenario"], r["seed"]))] = r
    return done


def run_queue(jobs, workers: int, deadline: float, store: bool = True) -> list:
    """Run the jobs; each result is written as soon as it is there. A crashed worker only costs its job a retry."""
    results, failures, todo, number = [], {}, list(jobs), 0
    context = multiprocessing.get_context("spawn")
    os.makedirs(OUT_DIR, exist_ok=True)
    begun = time.time()
    while todo and time.time() < deadline:
        pool = ProcessPoolExecutor(workers, mp_context=context, initializer=_start_worker, max_tasks_per_child=25)
        running = {}
        try:
            while (todo or running) and time.time() < deadline:
                while todo and len(running) < workers * 2:
                    job = todo.pop(0)
                    running[pool.submit(run_job, job, FIRST_PORT + number % 25000)] = job
                    number += 1
                finished, _ = wait(running, timeout=60, return_when=FIRST_COMPLETED)
                for future in finished:
                    job = running.pop(future)
                    try:
                        result = future.result()
                    except BrokenProcessPool:
                        running[future] = job
                        raise
                    except Exception as error:
                        failures[job] = failures.get(job, 0) + 1
                        print(f"  failed ({failures[job]}): {job_key(job)}: {type(error).__name__}: {error}", flush=True)
                        if failures[job] < 3:
                            todo.append(job)
                        continue
                    results.append(result)
                    if store:
                        with open(RUNS_FILE, "a", encoding="utf-8") as f:
                            f.write(json.dumps(result) + "\n")
                            f.flush()
                            os.fsync(f.fileno())
                    if len(results) % 25 == 0 or len(results) == len(jobs):
                        rate = (time.time() - begun) / len(results)
                        print(f"  {len(results)}/{len(jobs)} runs, {time.time() - begun:.0f} s, about "
                              f"{rate * (len(jobs) - len(results)) / 60:.0f} min left", flush=True)
        except BrokenProcessPool:
            lost = list(running.values())
            for job in lost:
                failures[job] = failures.get(job, 0) + 1
            print(f"  a worker died; {len(lost)} unfinished runs go back into the queue", flush=True)
            todo = [job for job in lost if failures[job] < 4] + todo
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    given_up = [job_key(j) for j, n in failures.items() if n >= 3 and j not in todo
                and job_key(j) not in {job_key((r["arm"], r["condition"], r["scenario"], r["seed"])) for r in results}]
    if given_up:
        print(f"  gave up on {len(given_up)} runs: {given_up[:5]}", flush=True)
    return results


def check_interfaces(workers: int):
    """The same runs through TraCI and through libsumo must give identical waits; writes the choice to a file"""
    jobs = jobs_for(["none/h20", "compact/h25/w0.5", "positions/h25/w1"], ["base", "wide_turns"], ["heavy"], [1])
    waits, seconds = {}, {}
    for name in ("traci", "libsumo"):
        env = dict(os.environ)
        env.pop("LIBSUMO_AS_TRACI", None)
        if name == "libsumo":
            env["LIBSUMO_AS_TRACI"] = "quiet"
        out = subprocess.run([sys.executable, os.path.abspath(__file__), "--run-json", json.dumps(jobs), "--workers",
                              str(min(workers, len(jobs)))], env=env, capture_output=True, text=True)
        lines = [line for line in out.stdout.splitlines() if line.startswith("RESULT ")]
        rows = [json.loads(line[len("RESULT "):]) for line in lines]
        if len(rows) != len(jobs) or any(r["interface"] != name for r in rows):
            print(f"{name}: not usable here ({len(rows)}/{len(jobs)} runs)\n{out.stderr[-1500:]}")
            continue
        waits[name] = {job_key((r["arm"], r["condition"], r["scenario"], r["seed"])): r["wait"] for r in rows}
        seconds[name] = sum(r["seconds"] for r in rows) / len(rows)
        print(f"{name}: {seconds[name]:.0f} s per run")
    same = "libsumo" in waits and "traci" in waits and waits["libsumo"] == waits["traci"]
    choice = "libsumo" if same else "traci"
    if "libsumo" in waits and "traci" in waits:
        print("identical waits" if same else f"DIFFERENT waits: {[(k, waits['traci'][k], waits['libsumo'][k]) for k in waits['traci'] if waits['traci'][k] != waits['libsumo'][k]]}")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "interface.json"), "w") as f:
        json.dump({"use": choice, "waits": waits, "seconds_per_run": seconds}, f, indent=1)
    print(f"use: {choice}")


def record_bins(workers: int):
    """E1: the controller without a forecast on every street, with its detector bins kept; waits must not change"""
    import numpy as np
    folder = os.path.join(OUT_DIR, "features")
    os.makedirs(folder, exist_ok=True)
    done, streets = load_done(), STREETS + TURNS
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_start_worker) as pool:
        futures = {(c, sc, s): pool.submit(run_job, ("none/h20", c, sc, s), 46000 + i, 3600.0, True)
                   for i, (c, sc, s) in enumerate((c, sc, s) for c in streets for sc in SCENARIOS for s in SEEDS)}
        changed = 0
        for c in streets:
            bins = []
            for sc in SCENARIOS:
                for s in SEEDS:
                    r = futures[(c, sc, s)].result()
                    bins.append(r["bins"])
                    changed += done[job_key(("none/h20", c, sc, s))]["wait"] != r["wait"]
            from network_sim import APPROACH_FEATURES
            np.savez_compressed(os.path.join(folder, f"{c}.npz"), features=np.stack(bins), feature_names=np.array(APPROACH_FEATURES))
    print(f"recorded {len(futures)} hours on {len(streets)} streets; repeated runs with another wait: {changed}", flush=True)


def write_provenance(args):
    """What produced the runs; one entry per start of the queue"""
    def output(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, cwd=PROJECT_DIR, timeout=60).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return None
    import sumolib
    entry = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "arguments": vars(args),
             "interface": "libsumo" if "LIBSUMO_AS_TRACI" in os.environ else "traci",
             "commit": output("git", "rev-parse", "HEAD") or (open(os.path.join(PROJECT_DIR, "COMMIT")).read().strip()
                                                              if os.path.exists(os.path.join(PROJECT_DIR, "COMMIT")) else None),
             "python": sys.version, "platform": platform.platform(), "cpus": os.cpu_count(),
             "cpu": output("sh", "-c", "lscpu | grep 'Model name'") if os.name != "nt" else platform.processor(),
             "sumo": (output(sumolib.checkBinary("sumo"), "--version") or "").splitlines()[:1],
             "packages": [p for p in (output(sys.executable, "-m", "pip", "freeze") or "").splitlines()
                          if p.lower().startswith(("torch", "numpy", "scipy", "eclipse", "libsumo", "traci", "sumolib"))]}
    with open(os.path.join(OUT_DIR, "provenance.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Campaign A: closed-loop arms with and without learned forecasts")
    parser.add_argument("--stage", nargs="+", choices=STAGES + SEED_STAGES + FM_STAGES + ["check", "record"], default=[])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--max-hours", type=float, default=12.0, help="stop starting new work after this long")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--run-json", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    deadline = time.time() + args.max_hours * 3600
    if args.run_json:
        for result in run_queue([tuple(j) for j in json.loads(args.run_json)], args.workers, deadline, store=False):
            print("RESULT " + json.dumps(result), flush=True)
        return
    if args.list:
        done, total, seen = load_done(), 0, set()
        for stage in STAGES + SEED_STAGES + FM_STAGES:
            jobs = stage_jobs(stage, done)
            new = [j for j in jobs if j not in seen]
            seen.update(jobs)
            left = sum(job_key(j) not in done for j in new)
            total += len(new)
            print(f"{stage:<12}{len(jobs):6d} runs{len(new):7d} not in an earlier stage{left:7d} still to run")
        print(f"{'total':<12}{total:6d} runs (stages 'tuned' and 'best_plans' are known only after their tuning stage)")
        return
    if "check" in args.stage:
        check_interfaces(args.workers)
    if "record" in args.stage:
        record_bins(args.workers)
    stages = [s for s in args.stage if s not in ("check", "record")]
    if not stages:
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    write_provenance(args)
    for stage in stages:
        done = load_done()
        jobs = [j for j in stage_jobs(stage, done) if job_key(j) not in done]
        print(f"stage {stage}: {len(jobs)} runs to do on {args.workers} workers", flush=True)
        if jobs:
            run_queue(jobs, args.workers, deadline)
        if time.time() >= deadline:
            print("time limit reached; start again to continue", flush=True)
            break
    print("QUEUE FINISHED" if time.time() < deadline else "QUEUE STOPPED", flush=True)


if __name__ == "__main__":
    main()

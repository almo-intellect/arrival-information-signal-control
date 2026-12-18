"""
Does VISU generalize beyond the arterial it was trained on?

The first VISU arterial model learned from one network: lights 250 m apart, 50 km/h, exact
detectors, through traffic only. Here one or more models (--model) forecast for the
optimizer on streets they never saw, with turning traffic, other lane counts and faulty loop
detectors, with or without the online forecast check (network_sim.ForecastCheck, --check).
For each condition:
  - forecast error: VISU against simple forecasts, on runs of the optimizer without forecast
  - waiting: the optimizer without forecast, with VISU, and with the true car positions
Seeds 1-5 and the moderate/heavy/rush scenarios, as in compare_arterial.py.

Usage (from the project root):
    python cloud_integration/generalization_arterial.py --stage build
    python cloud_integration/generalization_arterial.py --stage test
    python cloud_integration/generalization_arterial.py --stage test --conditions turns20 cross1_turns \\
        --model cloud_integration/models/visu_arterial_general.pth cloud_integration/models/visu_arterial_turns.pth \\
        --check both
    python cloud_integration/generalization_arterial.py --stage test --policy cloud_integration/models/visu_policy.pth

--policy evaluates a learned policy (policy.py, controller 'policy') the same way; it uses
the default VISU model for its forecasts.

--stage build writes the test streets to arterial_variants/<name>/ and the random layouts the
general models are trained on to arterial_variants/train/ (spacing and speed) and
arterial_variants/train2/ (also lane counts); the trained network (arterial/) is never
modified. Finished runs are cached in results/generalization_runs.json, so another model
only needs its own VISU runs.
"""

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
for _path in (PROJECT_DIR, SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

VARIANT_DIR = os.path.join(SCRIPT_DIR, "arterial_variants")
TRAIN_DIR = os.path.join(VARIANT_DIR, "train")
TRAIN2_DIR = os.path.join(VARIANT_DIR, "train2")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
CACHE_FILE = os.path.join(RESULTS_DIR, "generalization_runs.json")
NETWORKS = {  # test street -> build_network.py options ("base" is the trained network, arterial/)
    "short": ["--spacing", "150"],
    "long": ["--spacing", "400"],
    "slow": ["--kmh", "30"],
    "fast": ["--kmh", "70"],
    "mixed": ["--spacings", "180,420,300", "--kmh", "40"],
    "six": ["--spacings", "200,350,160,450,260"],
    "cross1": ["--cross-lanes", "1"],
    "wide": ["--lanes", "3"],
}
# name -> street, share of cars that turn, simulated loop-detector faults, description
CONDITIONS = {
    "base": dict(network="base", turn=0.0, sensors=None, label="trained street: 250 m apart, 50 km/h"),
    "short": dict(network="short", turn=0.0, sensors=None, label="lights 150 m apart"),
    "long": dict(network="long", turn=0.0, sensors=None, label="lights 400 m apart"),
    "slow": dict(network="slow", turn=0.0, sensors=None, label="30 km/h speed limit"),
    "fast": dict(network="fast", turn=0.0, sensors=None, label="70 km/h speed limit"),
    "mixed": dict(network="mixed", turn=0.0, sensors=None, label="uneven: 180/420/300 m, 40 km/h"),
    "six": dict(network="six", turn=0.0, sensors=None, label="6 lights, uneven: 160-450 m"),
    "miss20": dict(network="base", turn=0.0, sensors={"miss": 0.2}, label="loops miss 20% of cars"),
    "far_dead": dict(network="base", turn=0.0, sensors={"dead": ["far"]}, label="loops after upstream light dead"),
    "turns20": dict(network="base", turn=0.2, sensors=None, label="trained street, 20% of cars turn"),
    "turns35": dict(network="base", turn=0.35, sensors=None, label="trained street, 35% of cars turn"),
    "mixed_turns": dict(network="mixed", turn=0.2, sensors=None, label="uneven street, 20% turn"),
    "cross1_turns": dict(network="cross1", turn=0.2, sensors=None, label="1-lane cross streets, 20% turn"),
    "wide_turns": dict(network="wide", turn=0.2, sensors=None, label="3-lane arterial, 20% turn"),
}
# The general models' training layouts: 4 lights, every link 130-500 m, 25-75 km/h. 48 layouts
# with 5 runs each, so every layout is run all five ways (generate_arterial_data.py).
# train2 adds lane counts: arterial 1-3 lanes, cross streets 1-2.
TRAIN_LAYOUTS, TRAIN_SPACING, TRAIN_KMH = 48, (130, 500), (25, 75)
SCENARIOS = ("moderate", "heavy", "rush")
SEEDS = (1, 2, 3, 4, 5)
FIRST_PORT = 40000
# These experiments (and their cache) were run with the controllers alone timing the greens (the static base
# program); the demos now default to the actuated base, see network_sim.BASE_PROGRAMS
BASE_PROGRAM = "0"
_forecasters = {}
_policies = {}


def network_folder(name: str) -> str:
    import network_sim as ns
    return ns.ARTERIAL_DIR if name == "base" else os.path.join(VARIANT_DIR, name)


def traffic_key(condition: dict) -> str:
    """Street plus turn share: what the baseline runs and the recorded features depend on"""
    return condition["network"] + (f"~t{round(condition['turn'] * 100)}" if condition["turn"] else "")


def features_file(key: str) -> str:
    return os.path.join(RESULTS_DIR, f"generalization_features_{key}.npz")


def training_layouts(count: int = TRAIN_LAYOUTS, seed: int = 0, lanes: bool = False, prefix: str = "g") -> dict:
    """Random layouts for a general model: folder name -> build_network.py options"""
    rng = random.Random(seed)
    layouts = {}
    for k in range(count):
        spacings = [round(rng.uniform(*TRAIN_SPACING)) for _ in range(3)]
        options = ["--spacings", ",".join(map(str, spacings)), "--kmh", str(round(rng.uniform(*TRAIN_KMH)))]
        if lanes:
            options += ["--lanes", str(rng.choice((1, 2, 2, 3))), "--cross-lanes", str(rng.choice((1, 2)))]
        layouts[f"{prefix}{k:02d}"] = options
    return layouts


def _build(options, folder):
    out = subprocess.run([sys.executable, os.path.join(SCRIPT_DIR, "arterial", "build_network.py"), *options,
                          "--out", folder], check=True, capture_output=True, text=True).stdout
    lengths = [line for line in out.splitlines() if line.startswith("approach lengths")]
    return lengths[0] if lengths else ""


def build():
    for name, options in NETWORKS.items():
        print(f"{name:<6} {' '.join(options):<38} {_build(options, network_folder(name))}")
    for folder, layouts in ((TRAIN_DIR, training_layouts()),
                            (TRAIN2_DIR, training_layouts(seed=1, lanes=True, prefix="h"))):
        for name, options in layouts.items():
            _build(options, os.path.join(folder, name))
        print(f"{len(layouts)} training layouts in {folder}")


def _init_worker():
    import torch
    torch.set_num_threads(1)


def route_file(condition: dict, scenario: str, network: dict, folder: str) -> str:
    """The scenario's routes on this street, with the condition's turn share"""
    import scenarios
    plan = dict(scenarios.ARTERIAL_SCENARIOS[scenario]["plan"], turn=condition["turn"])
    path = os.path.join(folder, f"{scenario}.rou.xml")
    scenarios.write_arterial_routes(path, plan, len(network["intersections"]), max_speed=network["speed"])
    return path


def run_one(job):
    """One hour of one controller; the optimizer's runs also return the recorded features"""
    kind, name, controller, scenario, seed, port, model_path, check = job
    import network_sim as ns

    condition = CONDITIONS[name] if kind == "condition" else next(
        c for c in CONDITIONS.values() if traffic_key(c) == name)
    sensors = condition["sensors"] if kind == "condition" else None
    network = ns.load_network(network_folder(condition["network"]))
    forecaster = policy = None
    if controller in ns.FORECAST_USERS:
        from forecasters import ARTERIAL_MODEL_PATH, VisuArterialForecaster
        key = model_path if controller == "visu" else ARTERIAL_MODEL_PATH
        if key not in _forecasters:
            _forecasters[key] = VisuArterialForecaster(key)
        forecaster = _forecasters[key]
    if controller == "policy":
        from policy import Policy
        if model_path not in _policies:
            _policies[model_path] = Policy(model_path)
        policy = _policies[model_path]
    with tempfile.TemporaryDirectory(prefix="visu_gen_", ignore_cleanup_errors=True) as tmp:
        routes = route_file(condition, scenario, network, tmp) if condition["turn"] else None
        run = ns.NetworkRun(controller, scenario, seed, network=network, forecaster=forecaster, with_baselines=False,
                            port=port, sensors=sensors, check=check, route_file=routes, policy=policy,
                            base_program=BASE_PROGRAM)
        result = run.run()
    features = None
    if controller == "optimizer":
        features = np.asarray([light.bins[a] for light in run.lights for a in light.approaches], dtype=np.float32)
    return job, {"wait": result["wait"], "driven": result["forecast_driven"], "check_off": result["check_off"],
                 "check_events": len(result["check_events"]), "trips": result["trips"]}, features


def model_tag(model_path: str) -> str:
    """Model file name plus its training time, so a retrained model never reuses cached runs"""
    import torch
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    return f"{os.path.basename(model_path)}@{checkpoint.get('trained', '?')}"


def run_key(kind, name, controller, scenario, seed, tag=None) -> str:
    return "|".join([kind, name, controller, scenario, str(seed)] + ([tag] if tag else []))


def teacher_tag(controller: str):
    """The teacher's runs are cached under its far-car weight, so a new weight never reuses them"""
    import network_sim as ns
    return f"w{ns.TEACHER_BEYOND_WEIGHT:g}" if controller == "teacher" else None


def result_key(job, tags) -> str:
    """
    Cache key of a finished job (kind, name, controller, scenario, seed, port, model path, check): a
    condition run carries its setup's tag (model file and training time), a network run the teacher's weight
    """
    kind, name, controller, sc, seed, _, path, check = job
    tag = tags.get((controller, path, check)) if kind == "condition" else teacher_tag(controller)
    return run_key(kind, name, controller, sc, seed, tag)


def degrade(seqs: np.ndarray, sensors: dict, rng) -> np.ndarray:
    """The loop-detector faults of network_sim.NetworkRun (sensors=...), applied to recorded bins"""
    import network_sim as ns
    out = seqs.copy()
    miss = sensors.get("miss", 0.0)
    if miss:
        for i in (0, 1):
            out[..., i] = rng.binomial(out[..., i].astype(np.int64), 1 - miss)
    for name in sensors.get("dead", ()):
        out[..., ns.APPROACH_FEATURES.index(name)] = 0
    return out


LEGACY_FEATURES = ("arrivals", "far", "zone_cars", "zone_queue", "green", "upstream_queue", "upstream_green",
                   "travel_time")


def align_features(features: np.ndarray, names, network: dict) -> np.ndarray:
    """
    Recorded runs [runs, approaches, bins, F] with the columns `names` -> the current
    network_sim.APPROACH_FEATURES. Columns older recordings lack are rebuilt: travel_time
    from the geometry, upstream_side_queue from the other approaches' zone queues.
    """
    import network_sim as ns
    names = list(names)
    if names == list(ns.APPROACH_FEATURES):
        return features
    inters = network["intersections"]
    index = {(inter["tl"], a): 4 * k + i for k, inter in enumerate(inters) for i, a in enumerate(ns.APPROACHES)}
    columns = []
    for name in ns.APPROACH_FEATURES:
        if name in names:
            columns.append(features[..., names.index(name)])
        elif name == "travel_time":
            tt = np.asarray([ns.travel_times(spec, network)[a] for spec in inters for a in ns.APPROACHES],
                            dtype=np.float32)
            columns.append(np.broadcast_to(tt[None, :, None], features.shape[:-1]))
        elif name == "upstream_side_queue":
            queue = features[..., names.index("zone_queue")]
            side = np.zeros(features.shape[:-1], dtype=np.float32)
            for spec in inters:
                for a in ns.APPROACHES:
                    up = spec["approaches"][a]["upstream"]
                    if up is None:
                        continue
                    others = [b for members in ns.GROUPS.values() if up["approach"] not in members for b in members]
                    side[:, index[(spec["tl"], a)]] = sum(queue[:, index[(up["tl"], b)]] for b in others)
            columns.append(side)
        else:
            raise ValueError(f"cannot rebuild feature {name}")
    return np.stack(columns, axis=-1)


def load_features(key: str, network: dict) -> np.ndarray:
    data = np.load(features_file(key))
    names = [str(n) for n in data["feature_names"]] if "feature_names" in data.files \
        else LEGACY_FEATURES[:data["features"].shape[-1]]
    return align_features(data["features"], names, network)


def forecast_errors(features: np.ndarray, forecaster, sensors) -> dict:
    """
    Error of VISU and simple forecasts on recorded runs [runs, approaches, bins, F]. With
    detector faults, the forecasts read the faulty counts and are scored on the true arrivals.
    """
    from train_visu_arterial import PRED, SEQ, all_starts, best_lag, evaluate

    seqs = features.reshape(-1, features.shape[2], features.shape[3])
    inputs = degrade(seqs, sensors, np.random.default_rng(0)) if sensors else seqs
    starts = all_starts(seqs, stride=2)
    y = np.stack([seqs[n, t:t + PRED, 0] for n, t in starts])
    visu = np.concatenate([forecaster.predict_batch(np.stack([inputs[n, t - SEQ:t] for n, t in starts[i:i + 8192]]))
                           for i in range(0, len(starts), 8192)])
    lag = best_lag(seqs)  # travel time from the far loop to the advance loop, calibrated on exact counts
    recent = np.repeat(np.stack([inputs[n, t - 6:t, 0] for n, t in starts]).mean(axis=1, keepdims=True), PRED, axis=1)
    shift = recent.copy()
    shift[:, :lag] = np.stack([inputs[n, t - lag:t, 1] for n, t in starts])
    return {"lag": lag, "VISU": evaluate(visu, y), "shift": evaluate(shift, y), "recent": evaluate(recent, y)}


def load_cache() -> dict:
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE) as f:
            return json.load(f)
    return {}


def save_cache(cache: dict):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=1, sort_keys=True)


def setup_tag(model_tag_: str, check: bool) -> str:
    import network_sim as ns
    return model_tag_ + (f"+check{ns.ForecastCheck.OFF_RATIO:g}" if check else "")


def run_all(conditions, setups, workers, cache):
    """Every run the report needs that isn't cached yet; setups = [(controller, model path, tag, check)]"""
    keys = sorted({traffic_key(CONDITIONS[c]) for c in conditions})
    jobs = []
    for key in keys:
        missing_features = not os.path.exists(features_file(key))
        for controller in ("optimizer", "tracked", "teacher"):
            for sc in SCENARIOS:
                for seed in SEEDS:
                    if run_key("network", key, controller, sc, seed, teacher_tag(controller)) not in cache or (
                            controller == "optimizer" and missing_features):
                        jobs.append(("network", key, controller, sc, seed, None, False))
    for controller, path, tag, check in setups:
        for c in conditions:
            for sc in SCENARIOS:
                for seed in SEEDS:
                    if run_key("condition", c, controller, sc, seed, tag) not in cache:
                        jobs.append(("condition", c, controller, sc, seed, path, check))
    jobs = [job[:5] + (FIRST_PORT + i,) + job[5:] for i, job in enumerate(jobs)]
    if not jobs:
        return
    import network_sim as ns
    tags = {(controller, path, check): tag for controller, path, tag, check in setups}
    print(f"{len(jobs)} runs of 60 simulated min on {workers} workers...")
    start, recorded = time.time(), {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        futures = [pool.submit(run_one, job) for job in jobs]
        for k, future in enumerate(as_completed(futures), 1):
            job, result, features = future.result()
            _, name, _, sc, seed = job[:5]
            cache[result_key(job, tags)] = result
            if features is not None:
                recorded[(name, sc, seed)] = features
            if k % 15 == 0 or k == len(jobs):
                save_cache(cache)
                print(f"  {k}/{len(jobs)} ({time.time() - start:.0f} s)", flush=True)
    for key in keys:
        if all((key, sc, seed) in recorded for sc in SCENARIOS for seed in SEEDS):
            np.savez_compressed(features_file(key), feature_names=np.array(ns.APPROACH_FEATURES), features=np.stack(
                [recorded[(key, sc, seed)] for sc in SCENARIOS for seed in SEEDS]))


def report(conditions, controller, path, tag, check, cache) -> dict:
    import network_sim as ns
    from forecasters import ARTERIAL_MODEL_PATH, VisuArterialForecaster

    forecaster = VisuArterialForecaster(path if controller == "visu" else ARTERIAL_MODEL_PATH)
    print(f"\nModel: {tag}" + ("   (with the online forecast check)" if check else "")
          + ("   (learned policy; the forecast error is the default VISU model's)" if controller == "policy" else ""))
    print(f"{'':<40}{'forecast error, next 20 s':^31} {'waiting':^40}")
    print(f"{'Condition':<40}{'VISU':>7}{'shift':>12}{'recent':>8}   {'no forecast':>12}{'VISU':>15}"
          f"{'true positions':>18}{'teacher':>14}{'VISU wins':>11}" + (f"{'forecast off':>14}" if check else ""))
    changes = {}
    for c in conditions:
        cond = CONDITIONS[c]
        key, sensors, label = traffic_key(cond), cond["sensors"], cond["label"]
        network = ns.load_network(network_folder(cond["network"]))
        errors = forecast_errors(load_features(key, network), forecaster, sensors)

        def runs(kind, name, controller, run_tag=None):
            return {(sc, seed): cache[run_key(kind, name, controller, sc, seed, run_tag)]
                    for sc in SCENARIOS for seed in SEEDS}

        opt, visu, tracked = runs("network", key, "optimizer"), runs("condition", c, controller, tag), \
            runs("network", key, "tracked")
        teacher = runs("network", key, "teacher", teacher_tag("teacher"))
        mean = {name: statistics.mean(r["wait"] for r in rs.values())
                for name, rs in (("opt", opt), ("visu", visu), ("tracked", tracked), ("teacher", teacher))}
        wins = sum(visu[k]["wait"] < opt[k]["wait"] for k in opt)
        line = (f"{label:<40}{errors['VISU']['next_20s']:7.2f}{errors['shift']['next_20s']:7.2f} (l{errors['lag']})"
                f"{errors['recent']['next_20s']:8.2f}   {mean['opt']:12.2f}"
                f"{mean['visu']:8.2f} ({(mean['visu'] / mean['opt'] - 1) * 100:+4.0f}%)"
                f"{mean['tracked']:11.2f} ({(mean['tracked'] / mean['opt'] - 1) * 100:+4.0f}%)"
                f"{mean['teacher']:7.2f} ({(mean['teacher'] / mean['opt'] - 1) * 100:+4.0f}%)"
                f"{wins:>8}/{len(opt)}")
        if check:
            line += f"{statistics.mean(r['check_off'] for r in visu.values()) * 100:12.0f}%"
        print(line)
        changes[c] = {"change": (mean["visu"] / mean["opt"] - 1) * 100, "error": errors["VISU"]["next_20s"],
                      "per_scenario": [(statistics.mean(visu[(sc, s)]["wait"] for s in SEEDS) /
                                        statistics.mean(opt[(sc, s)]["wait"] for s in SEEDS) - 1) * 100
                                       for sc in SCENARIOS]}
    return changes


def test(conditions, model_paths, check_mode, workers, policy_paths=()):
    checks = {"off": [False], "on": [True], "both": [False, True]}[check_mode]
    setups = [("visu", path, setup_tag(model_tag(path), check), check) for path in model_paths for check in checks]
    setups += [("policy", path, model_tag(path), False) for path in policy_paths]
    cache = load_cache()
    run_all(conditions, setups, workers, cache)
    print("\nForecast error: mean absolute error of the cars arriving in the next 20 s, per approach, on the "
          "no-forecast optimizer's runs; 'shift' = the far loop's count moved by the travel time (l = lag in "
          "5 s bins), calibrated per street.\nWaiting: average wait per car at each light (s), mean over "
          f"{len(SCENARIOS)} scenarios x {len(SEEDS)} seeds; change vs the optimizer without forecast. "
          "'forecast off': share of the time the check had switched an approach's forecast off.")
    summary = {tag: report(conditions, controller, path, tag, check, cache) for controller, path, tag, check in setups}
    if len(setups) > 1:
        print("\nVISU vs no forecast (mean of the scenarios' changes in brackets: moderate/heavy/rush)")
        names = [tag.split("@")[0].replace(".pth", "") + (" +check" if check else "") for _, _, tag, check in setups]
        print(f"{'Condition':<40}" + "".join(f"{n:>30}" for n in names))
        for c in conditions:
            cells = []
            for _, _, tag, _ in setups:
                s = summary[tag][c]
                cells.append(f"{s['change']:+.0f}% ({'/'.join(f'{x:+.0f}' for x in s['per_scenario'])})")
            print(f"{CONDITIONS[c]['label']:<40}" + "".join(f"{cell:>30}" for cell in cells))


def main(argv=None):
    import forecasters
    parser = argparse.ArgumentParser(description="Test VISU on arterials and detectors it was not trained on")
    parser.add_argument("--stage", choices=("build", "test"), required=True)
    parser.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    parser.add_argument("--model", nargs="*", default=None,
                        help="VISU model(s) to test as 'visu' (default: the default model; none with --policy only)")
    parser.add_argument("--policy", nargs="*", default=[], help="learned policies to test as 'policy'")
    parser.add_argument("--check", choices=("off", "on", "both"), default="off",
                        help="run VISU without the online forecast check, with it, or both")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args(argv)
    if args.stage == "build":
        build()
    else:
        models = args.model if args.model is not None else ([] if args.policy else [forecasters.ARTERIAL_MODEL_PATH])
        test(args.conditions, [os.path.abspath(m) for m in models], args.check, args.workers,
             [os.path.abspath(p) for p in args.policy])


if __name__ == "__main__":
    main()

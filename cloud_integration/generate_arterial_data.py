"""
Training data for the VISU arterial forecaster: simulated hours on the arterial with random
demand and different ways of running the lights (so VISU sees many kinds of upstream
releases), recorded per approach in 5 s bins (network_sim.APPROACH_FEATURES).

Seeds: training runs use 3000+ (the general model 7000+), controller tuning 101-103, the
final comparison 1-5.

Usage (from the project root):
    python cloud_integration/generate_arterial_data.py        # the general model's data (after --stage build)
    python cloud_integration/generate_arterial_data.py --network cloud_integration/arterial \
        --runs 120 --first-seed 3000 --out cloud_integration/training_data/visu_arterial.npz
    python cloud_integration/generate_arterial_data.py --network cloud_integration/arterial_variants/long \
        --runs 24 --first-seed 5000 --out cloud_integration/training_data/visu_arterial_long.npz

By default it simulates the 48 random layouts that generalization_arterial.py --stage build
writes to arterial_variants/train/ (240 runs, seeds 7000+). The first model's data came
from the demo's arterial alone (second command).

With several --network folders (all with the same number of lights), run k simulates
network k mod N and runs its lights the way k mod 5 says. With 5N runs and N not a
multiple of 5, every network is run all five ways.

Output: cloud_integration/training_data/visu_arterial_general.npz (or --out)
    features [runs, approaches, bins, features], feature_names, run descriptions (JSON)
"""

import argparse
import json
import os
import random
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
for _path in (PROJECT_DIR, SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

OUT_FILE = os.path.join(SCRIPT_DIR, "training_data", "visu_arterial_general.npz")
TRAIN_DIR = os.path.join(SCRIPT_DIR, "arterial_variants", "train")
FIRST_SEED = 7000
FIRST_PORT = 32000
DURATION = 3600
MODES = ("fixed", "greenwave", "actuated", "pressure", "optimizer")


def simulate(job) -> dict:
    run_id, folders, first_seed, first_port, turns = job
    folder = folders[run_id % len(folders)]
    import torch
    torch.set_num_threads(1)
    import network_sim as ns
    import scenarios

    seed = first_seed + run_id
    rng = random.Random(seed)
    network = ns.load_network(folder)
    count = len(network["intersections"])
    city = network["kind"] == "city"
    modes = [m for m in MODES if not (city and m == "greenwave")]
    mode = modes[run_id % len(modes)]
    plan = None
    if mode == "fixed" and not city:
        cycle = rng.choice((50, 60, 70, 80, 90, 100))
        ew = round(rng.uniform(0.5, 0.75) * (cycle - 6))
        plan = {"greens": {"EW": ew, "NS": cycle - 6 - ew},
                "offsets": {i["tl"]: rng.randrange(cycle) for i in network["intersections"]}}
    with tempfile.TemporaryDirectory(prefix="visu_art_") as tmp:
        routes = os.path.join(tmp, "routes.rou.xml")
        if city:
            demand = random_city_demand(rng, network, routes)
        else:
            demand = scenarios.random_arterial_plan(rng, count, DURATION, turns=turns)
            scenarios.write_arterial_routes(routes, demand, count, max_speed=network["speed"])
        run = ns.NetworkRun(mode, seed=seed, end=DURATION, network=network, with_baselines=False,
                            port=first_port + run_id, route_file=routes, plan=plan, record=True)
        result = run.run()
    features = np.asarray([light.bins[a] for light in run.lights for a in light.approaches], dtype=np.float32)
    return {"features": features, "settings": {"seed": seed, "control": mode, "plan": plan,
                                              "turn": demand.get("turn", 0.0), "wait": result["wait"],
                                              "network": network["folder"]}}


def random_city_demand(rng: random.Random, network: dict, routes: str) -> dict:
    """Random demand on a city network: 900-2,600 cars/h entering, swinging every 10-20 minutes"""
    from city.build_city import write_routes
    base = rng.uniform(900, 2600)
    pieces, t = [], 0.0
    while t < DURATION:
        end = min(DURATION, t + rng.uniform(600, 1200))
        pieces.append((round(t), round(end), round(base * rng.uniform(0.7, 1.3))))
        t = end
    write_routes(os.path.join(network["folder"], network["net_file"]), routes, pieces, seed=rng.randrange(10 ** 6))
    return {"pieces": pieces}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate VISU arterial training data")
    parser.add_argument("--runs", type=int, default=240)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--network", nargs="+", default=None,
                        help="network folder(s) (default: the layouts in arterial_variants/train)")
    parser.add_argument("--first-seed", type=int, default=FIRST_SEED)
    parser.add_argument("--first-port", type=int, default=FIRST_PORT)
    parser.add_argument("--out", default=OUT_FILE)
    parser.add_argument("--turns", action="store_true", help="random turn shares (5-35 %% in 4 runs of 5)")
    args = parser.parse_args(argv)

    import network_sim as ns
    if args.network:
        folders = [os.path.abspath(f) for f in args.network]
    else:
        folders = sorted(os.path.join(TRAIN_DIR, f) for f in os.listdir(TRAIN_DIR)) if os.path.isdir(TRAIN_DIR) else []
        if not folders:
            parser.error("no training layouts: run generalization_arterial.py --stage build first, or pass --network")
    if len({len(ns.load_network(f)["intersections"]) for f in folders}) > 1:
        parser.error("all networks need the same number of lights")
    if len(folders) > 1 and len(folders) % len(MODES) == 0:
        parser.error(f"use a number of networks that is not a multiple of {len(MODES)}")
    if len(folders) == 1 and ns.load_network(folders[0])["kind"] == "city":
        print(f"city network {folders[0]}: random demand from randomTrips, controllers fixed/actuated/pressure/optimizer")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    start = time.time()
    results = []
    jobs = [(run_id, folders, args.first_seed, args.first_port, args.turns) for run_id in range(args.runs)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, result in enumerate(pool.map(simulate, jobs), 1):
            results.append(result)
            if k % 10 == 0 or k == args.runs:
                print(f"  {k}/{args.runs} runs ({time.time() - start:.0f} s)")
    bins = min(r["features"].shape[1] for r in results)
    features = np.stack([r["features"][:, :bins] for r in results])
    print(f"per approach: {features.shape[1]} approaches per run")
    np.savez_compressed(args.out, features=features, feature_names=np.array(ns.APPROACH_FEATURES),
                        settings=json.dumps([r["settings"] for r in results]))
    print(f"Saved {args.out}: {features.shape} (runs, approaches, bins, features); "
          f"mean arrivals per approach per 5 s: {features[..., 0].mean():.2f}")


if __name__ == "__main__":
    main()

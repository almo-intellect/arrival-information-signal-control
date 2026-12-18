"""
Standard signal control for campaign B, as SUMO signal programmes, and their tuning on development seeds.

    fixed:<cycle>-<share>-<step>           fixed-time plan; share: the main street's share of the green time; step: offset from one light to the next
                                           as a share of the cycle (scaled by the distance on streets with uneven blocks)
    coord:<cycle>-<share>-<step>-<gap>     coordinated actuated: the main street's green ends at a fixed point of the cycle, the cross street's green ends
                                           early when no vehicle follows within <gap> seconds (at the latest after its share), and the main street gets the rest
    act:<max green>-<gap>                  free actuated control, minimum green 10 s
    mp:<interval>-<zone|link|queue>            max-pressure (Varaiya 2013): every <interval> s after the minimum green the phase with the larger pressure
                                           (vehicles upstream minus vehicles downstream, times discharge rate), counted in the detector zones, on the whole links, or only standing vehicles

    python standard.py --tune 101 --workers 56      successive halving: all settings on one seed, the best 20 on two more, the best 5 on two more
"""
import argparse
import itertools
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MIN_GREEN, MAX_GREEN = 10, 50
CYCLES, SHARES, STEPS = (40, 50, 60, 70, 80, 90, 100, 120), (0.62, 0.69, 0.75, 0.80), tuple(k / 8 for k in range(8))


def greens(cycle, share, lost):
    total = cycle - lost
    cross = max(MIN_GREEN, round((1 - share) * total))
    return total - cross, cross


def offsets(network, cycle, step):
    n = len(network["intersections"])
    gaps = network.get("spacings") or [network["spacing"]] * (n - 1)
    mean = sum(gaps) / max(len(gaps), 1)
    return [round(step * cycle * sum(gaps[:k]) / mean) % cycle for k in range(n)]


def programme(network, arm, path):
    """Write the signal programme of an arm for every light; phase 0 is the main street's green"""
    import network_sim as ns
    kind, rest = arm.split(":"); v = rest.split("-"); lines = ["<additional>"]
    groups = ns.phase_groups(network)
    for k, inter in enumerate(network["intersections"]):
        phases, g = inter["phases"], groups[inter["tl"]]
        e, n = g.index("EW"), g.index("NS")
        y = [int(phases[(x + 1) % len(phases)][0]) for x in (e, n)]
        state = {"E": phases[e][1], "Ey": phases[(e + 1) % len(phases)][1], "N": phases[n][1], "Ny": phases[(n + 1) % len(phases)][1]}
        if kind in ("fixed", "coord"):
            cycle, share, step = int(v[0]), float(v[1]), float(v[2])
            ew, cross = greens(cycle, share, sum(y)); off = offsets(network, cycle, step)[k]
        if kind == "fixed":
            lines.append(f'<tlLogic id="{inter["tl"]}" type="static" programID="std" offset="{off}">')
            lines += [f'<phase duration="{d}" state="{s}"/>' for d, s in ((ew, state["E"]), (y[0], state["Ey"]), (cross, state["N"]), (y[1], state["Ny"]))]
        elif kind == "coord":
            lines.append(f'<tlLogic id="{inter["tl"]}" type="actuated" programID="std" offset="{off}">')
            lines += ['<param key="coordinated" value="true"/>', f'<param key="cycleTime" value="{cycle}"/>', f'<param key="max-gap" value="{v[3]}"/>', '<param key="jam-threshold" value="30"/>']
            lines.append(f'<phase duration="{ew}" minDur="{MIN_GREEN}" maxDur="{2 * cycle}" state="{state["E"]}" earliestEnd="{ew}" latestEnd="{ew}"/>')
            lines.append(f'<phase duration="{y[0]}" state="{state["Ey"]}"/>')
            lines.append(f'<phase duration="{cross}" minDur="{MIN_GREEN}" maxDur="{cross}" state="{state["N"]}"/>')
            lines.append(f'<phase duration="{y[1]}" state="{state["Ny"]}"/>')
        else:
            lines.append(f'<tlLogic id="{inter["tl"]}" type="actuated" programID="std" offset="0">')
            lines += [f'<param key="max-gap" value="{v[1]}"/>', '<param key="jam-threshold" value="30"/>']
            for a in "EN":
                lines.append(f'<phase duration="30" minDur="{MIN_GREEN}" maxDur="{v[0]}" state="{state[a]}"/>')
                lines.append(f'<phase duration="{y["EN".index(a)]}" state="{state[a + "y"]}"/>')
        lines.append("</tlLogic>")
    with open(path, "w") as f:
        f.write("\n".join(lines + ["</additional>"]))
    return path


def run_plain(job):
    """One hour of plain SUMO under a programme; returns the same measures as campaign_b.run_job"""
    import sumolib
    import campaign_b as b
    import generalization_arterial as ga
    import network_sim as ns
    arm, name, scenario, seed = job
    started, condition = time.time(), ga.CONDITIONS[name]
    network = ns.load_network(ga.network_folder(condition["network"]))
    with tempfile.TemporaryDirectory(prefix="standard_", ignore_cleanup_errors=True) as tmp:
        routes = b.routes_for(condition, scenario, network, tmp) or os.path.join(network["folder"], f"{scenario}.rou.xml")
        trips = os.path.join(tmp, "trips.xml")
        subprocess.run([sumolib.checkBinary("sumo"), "-n", os.path.join(network["folder"], network["net_file"]), "-r", routes, "--additional-files", programme(network, arm, os.path.join(tmp, "p.add.xml")),
                        "--seed", str(seed), "--begin", "0", "--end", "3600", "--step-length", "1.0", "--no-step-log", "true", "--no-warnings", "true", "--tripinfo-output", trips,
                        "--tripinfo-output.write-unfinished", "true", "--tripinfo-output.write-undeparted", "true"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        after = b.trips_after(trips, b.WARM)
    return {"arm": arm, "condition": name, "scenario": scenario, "seed": seed, "after": after, "seconds": round(time.time() - started, 1), "finished": round(time.time())}


def run_any(numbered):
    """Max-pressure needs the running simulation, the others are plain programmes"""
    number, job = numbered
    if not job[0].startswith("mp:"):
        return run_plain(job)
    import campaign_b as b
    return b.run_job(job, 20000 + number % 9000)


def settings(kind):
    if kind == "fixed":
        return [f"fixed:{c}-{s}-{o}" for c, s, o in itertools.product(CYCLES, SHARES, STEPS)]
    if kind == "coord":
        return [f"coord:{c}-{s}-{o}-3" for c, s, o in itertools.product(CYCLES, SHARES[:3], STEPS)]
    if kind == "mp":
        return [f"mp:{i}-{w}" for i, w in itertools.product((5, 10, 15, 20, 30), ("zone", "link", "queue"))]
    return [f"act:{m}-{g}" for m, g in itertools.product((30, 50, 70), (1.5, 2, 2.5, 3, 4, 5))]


def tune(streets, loads, seeds, workers, path, kinds=("act", "mp", "fixed", "coord")):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line); done[(r["arm"], r["condition"], r["scenario"], r["seed"])] = r["delay"]

    def run(jobs):
        jobs = [j for j in dict.fromkeys(jobs) if j not in done]; begun = time.time()
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool, open(path, "a") as f:
            for n, r in enumerate(pool.map(run_any, list(enumerate(jobs)), chunksize=4), 1):
                d = r["after"]["all"]["delay"]; done[(r["arm"], r["condition"], r["scenario"], r["seed"])] = d
                f.write(json.dumps({"arm": r["arm"], "condition": r["condition"], "scenario": r["scenario"], "seed": r["seed"], "delay": round(d, 4), "finished": r["finished"]}) + "\n")
                if n % 500 == 0 or n == len(jobs):
                    f.flush(); print(f"  {n}/{len(jobs)} runs, {time.time() - begun:.0f} s", flush=True)

    def best(candidates, cell, used, keep):
        score = lambda a: sum(done[(a, *cell, s)] for s in used) / len(used)
        return sorted(candidates, key=score)[:keep]

    cells, result = [(s, l) for s in streets for l in loads], {}
    for kind in kinds:
        left = {c: settings(kind) for c in cells}
        for used, keep in ((seeds[:1], 20), (seeds[:3], 5), (seeds[:5], 1)):
            print(f"{kind}: {sum(len(v) for v in left.values())} settings on seeds {used}", flush=True)
            run([(a, *c, s) for c in cells for a in left[c] for s in used])
            left = {c: best(left[c], c, used, keep) for c in cells}
            if kind == "coord" and keep == 5:     # the gap is tuned for the five best plans
                left = {c: list(dict.fromkeys(v + [a.rsplit("-", 1)[0] + f"-{g}" for a in v for g in (1.5, 2, 4)])) for c, v in left.items()}
        for c in cells:
            a = left[c][0]; result.setdefault("|".join(c), {})[kind] = {"arm": a, "delay": round(sum(done[(a, *c, s)] for s in seeds[:5]) / len(seeds[:5]), 3)}
        json.dump(result, open(path.replace(".jsonl", "_best.json"), "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    import campaign as c
    p = argparse.ArgumentParser(); p.add_argument("--workers", type=int, default=56); p.add_argument("--streets", nargs="+", default=["base", "short", "long", "slow", "fast", "mixed", "six"])
    p.add_argument("--loads", nargs="+", default=["x40", "x55", "x70", "x85", "x100"]); p.add_argument("--file", default="standard")
    p.add_argument("--cycles", nargs="+", type=int); p.add_argument("--kinds", nargs="+", default=["act", "mp", "fixed", "coord"])
    a = p.parse_args()
    if a.cycles:   # an extension of the grid, kept in its own file
        CYCLES = tuple(a.cycles)
    tune(a.streets, a.loads, [101, 102, 103, 104, 105], a.workers, os.path.join(c.OUT_DIR, f"{a.file}.jsonl"), tuple(a.kinds))

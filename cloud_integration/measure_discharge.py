"""How a standing queue discharges in the simulator: vehicles over the stop line by second of green and yellow, per lane.
Fixed programme, demand above capacity, seeds 901 to 903 (used nowhere else).   LIBSUMO_AS_TRACI=quiet python measure_discharge.py"""
import json, os, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.dirname(HERE), HERE]


def one(job):
    street, seed = job
    import generalization_arterial as ga, network_sim as ns, scenarios, traci, sumolib
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    net = ns.load_network(ga.network_folder(street))
    phases = [p[0] for p in net["intersections"][0]["phases"]]; green, yellow = int(phases[0]), int(phases[1])
    curves = {"arterial": [], "cross": []}
    with tempfile.TemporaryDirectory() as tmp:
        routes = os.path.join(tmp, "r.rou.xml")
        scenarios.write_arterial_routes(routes, {"eb": [(0, 2400, 1.0)], "wb": [(0, 2400, 1.0)], "cross": [(0, 2400, 0.6)]}, len(net["intersections"]), max_speed=net["speed"])
        traci.start([sumolib.checkBinary("sumo"), "-n", os.path.join(net["folder"], net["net_file"]), "-r", routes, "--additional-files", os.path.join(net["folder"], net["det_file"]),
                     "--seed", str(seed), "--no-warnings", "true", "--no-step-log", "true"])
        first = net["intersections"][0]  # the entry approaches of the first light have an unlimited queue behind them
        last = net["intersections"][-1]
        watch = [(i["tl"], a, i["approaches"][a]["edge"]) for i in (first, last) for a in i["approaches"] if i["approaches"][a]["upstream"] is None]
        before, start, count, open_ = {}, {}, {}, {}
        for t in range(2400):
            traci.simulationStep()
            for tl, a, e in watch:
                now = set(traci.edge.getLastStepVehicleIDs(e)); gone = len(before.get(e, set()) - now); before[e] = now
                state = traci.trafficlight.getRedYellowGreenState(tl); lanes = traci.trafficlight.getControlledLanes(tl)
                g = any(c in "Gg" for c, l in zip(state, lanes) if l.rsplit("_", 1)[0] == e)
                if g and not open_.get(e): start[e], count[e] = t, np.zeros(green + yellow + 6)
                open_[e] = g
                if e in start:
                    k = t - start[e]
                    if k < len(count[e]): count[e][k] += gone
                    elif k == len(count[e]) and t > 600 and traci.edge.getLastStepHaltingNumber(e) > 0:
                        curves["arterial" if a in ("e", "w") else "cross"].append((count[e] / traci.edge.getLaneNumber(e)).tolist())
        traci.close()
    return street, green, yellow, curves


if __name__ == "__main__":
    import multiprocessing as mp
    with ProcessPoolExecutor(14, mp_context=mp.get_context("spawn")) as pool:
        res = list(pool.map(one, [(s, k) for s in ("base", "slow", "fast", "mixed") for k in (901, 902, 903)]))
    out = {}
    for street in ("base", "slow", "fast", "mixed"):
        part = [r for r in res if r[0] == street]; green, yellow = part[0][1], part[0][2]
        x = np.array([c for r in part for kind in r[3].values() for c in kind]); m = x.mean(0); cum = np.cumsum(m)
        rate = (cum[green - 3] - cum[14]) / (green - 3 - 14)   # steady part
        lost = 15 - cum[14] / rate; used = m[green:].sum() / rate
        out[street] = {"cycles": len(x), "green": green, "yellow": yellow, "rate_per_lane": float(rate), "startup_loss": float(lost), "yellow_used": float(used), "by_second": m.round(3).tolist()}
        print(street, "cycles", len(x), f"rate {rate:.3f} vehicle/s per lane ({3600 * rate:.0f}/h), start-up loss {lost:.2f} s, green-equivalent seconds used after green ends {used:.2f} of {yellow}", "first 12 s", m[:12].round(2), "after green", m[green:].round(2))
    json.dump(out, open(os.path.join(HERE, "results", "campaign", "discharge.json"), "w"), indent=1)

"""Development only: what the corrected controller believes and does, against the true state. python look_inside.py <arm> <street> <scenario> <seed>"""
import json, os, sys, tempfile
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")  # one core per run
import numpy as np
import campaign_b as b
import generalization_arterial as ga, network_sim as ns, planners as pl

arm, name, scenario, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
spec, condition = b.parse(arm), ga.CONDITIONS[name]
network = ns.load_network(ga.network_folder(condition["network"]))
base = b.make_run_class()
log = {"green": {}, "queue": [], "arr": []}

class Look(base):
    def _decide(self, light, green, spent):
        out = super()._decide(light, green, spent)
        t = self.now
        if 600 <= t <= 2700 and int(t) % 5 == 2:
            for a in light.approaches:
                true = [(light.lengths[a] - p, v) for p, v in self.table.by_edge.get(light.edges[a], ())]
                slow = sum(v < 2 for d, v in true); beyond = sum(v < 2 for d, v in true if d > light.zone_lengths[a])
                zone = self.zones[light.tl][a]
                log["queue"].append((a in ("E", "W", "e", "w") or light.upstream[a] is not None, slow, beyond, zone["queue"], self.queue_behind(light, a), len(true), sum(d > light.zone_lengths[a] for d, v in true)))
        return out
    def step(self):
        self.table.update() if hasattr(self, "table") else None
        out = super().step()
        return out
    def setup(self):
        super().setup(); self.table = ns.VehicleTable(); self.seen = {}
        self.history = {l.tl: [] for l in self.lights}

ga_route = b.routes_for
kind = spec["kind"]
if kind == "compact":
    import torch; torch.set_num_threads(1)
    from forecasters import VisuArterialForecaster
    fc = VisuArterialForecaster(b.c.MODEL_FILE)
elif kind in ("shared", "truth"):
    import shared_plans; fc = shared_plans.Shared()
elif kind == "none":
    fc = None
else:
    from extra_forecasters import make_forecaster
    fc = make_forecaster(kind, "x", b.c.RIDGE_FILE)
with tempfile.TemporaryDirectory() as tmp:
    run = Look("optimizer" if kind == "none" else "visu", "heavy", seed, end=3600.0, network=network, forecaster=fc, with_baselines=False, port=29000 + os.getpid() % 500, sensors=condition["sensors"],
               check=False, route_file=ga_route(condition, scenario, network, tmp), base_program="0")
    run.turn_share = condition["turn"]; run.options, run.horizon, run.weight = spec["options"] + ("p" if kind == "truth" else ""), spec["horizon"], spec["weight"]
    # greens per group
    greens = {}
    original = ns.NetworkRun.step
    def step(self):
        before = {l.tl: self._greens[l.tl] for l in self.lights} if hasattr(self, "_greens") else {}
        out = original(self)
        for l in self.lights:
            g0, s0 = before.get(l.tl, (None, 0)); g1, _ = self._greens[l.tl]
            if g0 is not None and g1 != g0 and 600 <= self.now <= 2700: greens.setdefault(g0, []).append(s0)
        return out
    ns.NetworkRun.step = step
    r = run.run()
q = np.array(log["queue"], float)
print(arm, name, scenario, seed, "delay", {k: round(v["delay"], 1) for k, v in run.after.items()})
print("  greens:", {g: (len(v), round(float(np.mean(v)), 1), f"at max {np.mean(np.array(v) >= 49.5):.2f}") for g, v in greens.items()})
for flag, label in ((1, "with upstream light"), (0, "entry")):
    x = q[q[:, 0] == flag]
    if len(x): print(f"  {label}: slow vehicles {x[:,1].mean():.2f}, of which beyond the zone {x[:,2].mean():.2f}; zone count {x[:,3].mean():.2f}, counted behind {x[:,4].mean():.2f} (error {np.abs(x[:,4]-x[:,2]).mean():.2f}); on link {x[:,5].mean():.2f}, beyond zone {x[:,6].mean():.2f}")
print("  forecast error", {k: round(v, 2) for k, v in (run.forecast_error() or {}).items()})

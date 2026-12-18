"""The hour before the test hour must be identical in every arm: same vehicles at the same places at second 3600, whatever the forecast."""
import hashlib, json, os, sys
import campaign_b as b
import network_sim as ns
out = {}
original = b.make_run_class
def recording():
    R = original()
    class W(R):
        def step(self):
            m = super().step()
            if abs(self.now - 3600) < 0.5:
                ids = sorted(ns.traci.vehicle.getIDList()); state = [(v, round(ns.traci.vehicle.getLanePosition(v), 3), round(ns.traci.vehicle.getSpeed(v), 3)) for v in ids]
                out["state"] = hashlib.sha256(json.dumps(state).encode()).hexdigest()[:16]; out["vehicles"] = len(ids)
            return m
    return W
b.make_run_class = recording
r = b.run_job((sys.argv[1], "base", "w55", 101), 28000 + os.getpid() % 900)
print("RESULT", sys.argv[1], out, "delay", round(r["after"]["all"]["delay"], 2), "vehicles", r["after"]["all"]["vehicles"], "error", r["forecast_error"] and round(r["forecast_error"]["next_20s"], 3), r["seconds"], "s")

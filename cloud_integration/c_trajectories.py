"""
Vehicle trajectories and signal states of a few Stage-1 runs, for the time-space figure and the side-by-side video only. No analysis
uses them. Written 2026-12-18 at the lead author's request ("proceed with ... the trajectories"); runs on the rented machine only.

Each job runs through campaign_c's own code, with two outputs added:
  - SUMO's floating-car data (--fcd-output): every vehicle's lane, position and speed each second (gzipped);
  - the signal states at each change: one SaveTLSStates timedEvent per signal, in tls.xml.
Neither output changes the simulation. --check runs every job a second time through campaign_c.run_job without recording and requires
the same measures (the whole `after` block of campaign_b.trips_after, all vehicles and both trip classes), so the figure shows exactly
the runs the protocol's code produces.

    python cloud_integration/c_trajectories.py <out folder> [--seed 104] [--street base] [--check]

Jobs (seed 104 by default: a Stage-1 pilot seed, so no test or tuning seed is shown):
  100% of capacity (x100e): the fixed-time plan campaign B chose for 100% (known demand), P0 without a forecast (50-s greens), the same
                            with 70-s greens (/g70);
  55% of capacity (x55e):   the fixed-time plan chosen for 55%, P0 without a forecast, P0 with the shared plans, P0 with true positions.
The fixed-time plans are read from config/standard_plans.json (campaign B's known-demand plans), path given by --plans.

Output: <out>/<label>/fcd.xml.gz, <out>/<label>/tls.xml, <out>/<label>/result.json, and <out>/runs.jsonl (one line per recorded run,
with "check": the measures without recording, when --check is given).
"""
import argparse
import json
import os
import re
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import campaign_c as cc  # noqa: E402

_REC = {"fcd": None, "tls_add": None}


def tls_additional(network, path, dest):
    """An additional file with one SaveTLSStates event per signal of the network, all writing to dest"""
    with open(path, "w", encoding="utf-8") as f:
        f.write("<additional>\n")
        for inter in network["intersections"]:
            f.write(f'    <timedEvent type="SaveTLSStates" source="{inter["tl"]}" dest="{dest}"/>\n')
        f.write("</additional>\n")
    return path


def _install():
    """campaign_c builds its run class through _run_c(); the recording class adds the two outputs to that class's SUMO start"""
    if getattr(cc, "_recording_installed", False):
        return
    original = cc._run_c

    def run_c_recording():
        base = original()

        class RunRecording(base):
            def start_sumo(self, tmp, gui=False, extra_args=None):
                more = ["--fcd-output", _REC["fcd"]] if _REC["fcd"] else []
                return super().start_sumo(tmp, gui, (extra_args or []) + more)

            def program_files(self, controller, tmp):
                files = super().program_files(controller, tmp)
                return files + [_REC["tls_add"]] if _REC["tls_add"] else files

        return RunRecording

    cc._run_c = run_c_recording
    cc._recording_installed = True


def run_plan_recorded(job, fcd, tls_add):
    """A fixed:/coord: programme on explicit vehicles with both outputs; the same SUMO options as c_pedestrians.run_plain (streets
    without pedestrian crossings only)"""
    import subprocess
    import sumolib
    import campaign_b as b
    import c_pedestrians as cp
    import c_routes
    arm, name, scenario, seed = job
    condition, network = cc._street(name)
    if cp.rules_of(network):
        raise SystemExit("recording of plain programmes is written for streets without pedestrian crossings only")
    started = time.time()
    with tempfile.TemporaryDirectory(prefix="c_traj_", ignore_cleanup_errors=True) as tmp:
        vehicles = cc.vehicle_routes(condition, scenario, network, tmp, seed)
        trips = os.path.join(tmp, "trips.xml")
        cmd = [sumolib.checkBinary("sumo"), "-n", os.path.join(network["folder"], network["net_file"]),
               "-r", cp.route_files(vehicles, network, seed),
               "--additional-files", ",".join([cp.programme(network, arm, os.path.join(tmp, "p.add.xml")), tls_add]),
               "--seed", str(seed), "--begin", "0", "--end", "3600", "--step-length", "1.0", "--no-step-log", "true",
               "--no-warnings", "true", "--tripinfo-output", trips, "--tripinfo-output.write-unfinished", "true",
               "--tripinfo-output.write-undeparted", "true", "--fcd-output", fcd]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        after = b.trips_after(trips, b.WARM)
        routes = c_routes.fingerprint(vehicles)
    return {"arm": arm, "condition": name, "scenario": scenario, "seed": seed, "after": after, "routes": routes,
            "seconds": round(time.time() - started, 1), "finished": round(time.time())}


def run_recorded(job, folder):
    """One job with both outputs into folder; returns campaign_c's result (or the plain programme's)"""
    os.makedirs(folder, exist_ok=True)
    fcd = os.path.join(folder, "fcd.xml.gz")
    tls = os.path.join(folder, "tls.xml")
    condition, network = cc._street(job[1])
    tls_add = tls_additional(network, os.path.join(folder, "tls.add.xml"), tls)
    if job[0].startswith(("fixed:", "coord:")):
        return run_plan_recorded(job, fcd, tls_add)
    _install()
    _REC.update(fcd=fcd, tls_add=tls_add)
    try:
        return cc.run_job(tuple(job), port=31000)
    finally:
        _REC.update(fcd=None, tls_add=None)


def run_plain_check(job):
    """The same job through campaign_c.run_job, nothing recorded"""
    _REC.update(fcd=None, tls_add=None)
    return cc.run_job(tuple(job), port=31500)


def jobs_for(street, seed, plans):
    p100 = plans[f"{street}|x100"]["fixed"]["arm"]
    p55 = plans[f"{street}|x55"]["fixed"]["arm"]
    return [
        (p100, street, "x100e", seed),
        ("none/h25/w1/aydt2", street, "x100e", seed),
        ("none/h25/w1/aydt2/g70", street, "x100e", seed),
        (p55, street, "x55e", seed),
        ("none/h25/w1/aydt2", street, "x55e", seed),
        ("shared/h60/w0.5/aydt4", street, "x55e", seed),
        ("truth/h40/w1/aydt3", street, "x55e", seed),
    ]


def label(job):
    arm, street, scenario, seed = job
    return f"{street}_{scenario}_{seed}_" + re.sub(r"[^A-Za-z0-9.]+", "-", arm).strip("-")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out")
    p.add_argument("--seed", type=int, default=104)
    p.add_argument("--street", default="base")
    p.add_argument("--plans", default=os.path.join(os.path.dirname(HERE), "config", "standard_plans.json"))
    p.add_argument("--check", action="store_true", help="run every job again without recording and require the same measures")
    a = p.parse_args(argv)
    if a.seed in range(301, 321) or a.seed in range(401, 411):
        raise SystemExit("trajectories use a development or pilot seed, never a test seed (401-410) or a Stage-2 seed (301-320)")
    with open(a.plans, encoding="utf-8") as f:
        plans = json.load(f)
    cc.configure(stage=1)
    jobs = jobs_for(a.street, a.seed, plans)
    cc.check_jobs([list(j) for j in jobs if not j[0].startswith(("fixed:", "coord:"))])
    os.makedirs(a.out, exist_ok=True)
    failed = 0
    with open(os.path.join(a.out, "runs.jsonl"), "a", encoding="utf-8") as log:
        for job in jobs:
            name = label(job)
            t0 = time.time()
            result = run_recorded(job, os.path.join(a.out, name))
            line = {"label": name, "job": list(job), "result": result, "record_seconds": round(time.time() - t0, 1)}
            if a.check:
                plain = run_plain_check(job)
                same = plain.get("after") == result.get("after")
                line["check"] = {"after": plain.get("after"), "same_measures": same}
                failed += 0 if same else 1
            with open(os.path.join(a.out, name, "result.json"), "w", encoding="utf-8") as f:
                json.dump(line, f, indent=1)
            log.write(json.dumps(line) + "\n")
            log.flush()
            delay = ((result.get("after") or {}).get("all") or {}).get("delay")
            shown = "none" if delay is None else f"{delay:.3f} s"
            print(f"{name}: delay {shown}" + (f", same without recording: {line['check']['same_measures']}" if a.check else ""), flush=True)
    if a.check:
        print(f"{len(jobs) - failed} of {len(jobs)} recorded runs have the same measures as without recording", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

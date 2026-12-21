"""
Gate B of run_stage1_tests.sh (review section 3, "Order of machine tests", B): campaign_c.py against campaign B, bit for bit, on campaign B's
run-time flow scenarios. Written 2026-12-18 by the integrator; it has not run yet (it needs SUMO 1.24 with libsumo).

    python cloud_integration/stage1_gates.py identity --workers 12 --report <file.json>

B1  campaign_c.run_job and campaign_b.run_job on the same machine give identical results (fields of campaign_b.run_job) for:
    none/h25/w1/aydt2 on base x55 seed 101, and none/shared/compact/truth with /g70 on base x100 seed 101 (Stage 0's arms).
B2  campaign_c.run_job reproduces the stored runs of stage1_identity_refs.json bit for bit (every field the reference holds):
    none/h25/w1/aydt2 base x55 101 = 18.578069918358803 s (campaign B), its /g50 twin (Stage 0), and the four /g70 arms on base x100 101
    (vast_results/stage0/s0_grid.jsonl: 88.25112554610256, 108.07970682915612, 95.62138997470683, 85.08060243734192 s).
    If B1 passes and only B2 fails, the runner is not at fault: this machine reproduces the stored runs differently (CPU, libraries);
    the gate still stops, for the lead author to decide.
B3  plain plans through campaign_c (c_pedestrians.run_plain) equal standard.run_plain (field "after") for fixed:, coord: and act: on base
    x55 101 and six x70 102.
Every run is made in a fresh worker process (spawn, max_tasks_per_child=1) with campaign_c.init. Exit code 0 only if every check passes.
"""
import argparse
import json
import multiprocessing
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FIELDS_B = ("after", "statistics", "greens", "green_max", "green_mean", "wait", "wait_after", "saturation", "check_off", "forecast_error")
LOOK = [("none/h25/w1/aydt2", "base", "x55", 101), ("none/h25/w1/aydt2/g70", "base", "x100", 101), ("shared/h60/w0.5/aydt4/g70", "base", "x100", 101),
        ("compact/h40/w1/aydt3/g70", "base", "x100", 101), ("truth/h40/w1/aydt3/g70", "base", "x100", 101)]
PLAIN = [(a, s, l, k) for a in ("fixed:40-0.69-0.5", "coord:40-0.75-0.5-3", "act:30-1.5") for s, l, k in (("base", "x55", 101), ("six", "x70", 102))]


def _init():
    import campaign_b as b
    import tempfile
    import campaign_c
    campaign_c.init(1)
    b.BINS = tempfile.mkdtemp(prefix="gate_b_bins_")      # the none arm's arrival bins stay out of results/


def _run(which, job):
    try:
        if which == "c":
            import campaign_c
            return {"ok": True, "result": campaign_c.run_job(tuple(job), 30000 + os.getpid() % 20000)}
        if which == "b":
            import campaign_b
            return {"ok": True, "result": campaign_b.run_job(tuple(job), 30000 + os.getpid() % 20000)}
        import standard
        return {"ok": True, "result": standard.run_plain(tuple(job))}
    except Exception:
        return {"ok": False, "error": traceback.format_exc()[-2000:]}


def _dump(x):
    return json.dumps(x, sort_keys=True)


def identity(workers, report):
    refs = json.load(open(os.path.join(HERE, "stage1_identity_refs.json")))
    todo = [("c", j) for j in LOOK] + [("b", j) for j in LOOK] + [("c", tuple(r[k] for k in ("arm", "condition", "scenario", "seed"))) for r in refs["runs"]]
    todo += [("c", j) for j in PLAIN] + [("s", j) for j in PLAIN]
    todo = list(dict.fromkeys((w, tuple(j)) for w, j in todo))
    began, out = time.time(), {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init, max_tasks_per_child=1) as pool:
        futures = {pool.submit(_run, w, j): (w, j) for w, j in todo}
        for f, key in futures.items():
            out[key] = f.result()
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail if isinstance(detail, str) else json.dumps(detail, default=str)[:600]}", flush=True)

    def got(w, j):
        r = out.get((w, tuple(j)))
        return r["result"] if r and r["ok"] else None

    for (w, j), r in out.items():
        if not r["ok"]:
            check(f"run {w} {j}", False, r["error"])
    for j in LOOK:
        rc, rb = got("c", j), got("b", j)
        if rc is None or rb is None:
            continue
        diff = [f for f in FIELDS_B if _dump(rc.get(f)) != _dump(rb.get(f))]
        check(f"B1 campaign_c = campaign_b: {j[0]} {j[1]} {j[2]} {j[3]}", not diff, {"differs": diff, "delay": [rc["after"]["all"]["delay"], rb["after"]["all"]["delay"]]})
    for ref in refs["runs"]:
        j = tuple(ref[k] for k in ("arm", "condition", "scenario", "seed"))
        rc = got("c", j)
        if rc is None:
            continue
        fields = [f for f in refs["fields"] if f in ref]
        diff = [f for f in fields if _dump(rc.get(f)) != _dump(ref[f])]
        check(f"B2 stored run reproduced: {j[0]} {j[1]} {j[2]} {j[3]} ({ref['source']})", not diff,
              {"differs": diff, "delay": [repr(rc["after"]["all"]["delay"]), repr(ref["after"]["all"]["delay"])]})
    for j in PLAIN:
        rc, rs = got("c", j), got("s", j)
        if rc is None or rs is None:
            continue
        check(f"B3 plain plan through campaign_c = standard.run_plain: {j[0]} {j[1]} {j[2]} {j[3]}", _dump(rc["after"]) == _dump(rs["after"]),
              {"delay": [rc["after"]["all"]["delay"], rs["after"]["all"]["delay"]]})
    failed = [c for c in checks if not c["ok"]]
    b1_ok = all(c["ok"] for c in checks if c["check"].startswith("B1"))
    note = None
    if failed and b1_ok and all(c["check"].startswith("B2") for c in failed):
        note = "B1 passed and only B2 failed: campaign_c equals campaign_b on this machine, but this machine does not reproduce the stored runs"
        print("NOTE  " + note, flush=True)
    summary = {"gate": "B", "passed": not failed, "checks": checks, "note": note, "minutes": round((time.time() - began) / 60, 1),
               "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    if report:
        os.makedirs(os.path.dirname(os.path.abspath(report)), exist_ok=True)
        json.dump(summary, open(report, "w"), indent=1, default=str)
    print(f"gate B: {len(checks) - len(failed)} of {len(checks)} checks passed ({summary['minutes']} min)", flush=True)
    return 0 if not failed and len(checks) >= len(LOOK) + len(refs["runs"]) + len(PLAIN) else 1


def main(argv=None):
    p = argparse.ArgumentParser(description="gate B: campaign_c against campaign B, bit for bit")
    p.add_argument("part", choices=("identity",))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--report")
    a = p.parse_args(argv)
    return identity(a.workers, a.report)


if __name__ == "__main__":
    sys.exit(main())

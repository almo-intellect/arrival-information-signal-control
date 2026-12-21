"""
Checks of c_tod.py that need SUMO; run on the rented machine before any Stage-1 run of c_tod's arms:

    python cloud_integration/tests_c_tod.py [--report <file.json>]   (about 20 one-hour runs, one after the other; a few minutes)

Every check prints PASS or FAIL with the numbers; the script ends with exit code 1 if any check failed and writes all numbers to --report
(run_stage1_tests.sh: its own report folder; default results/campaign/tests_c_tod.json). Expected outcomes:

 1. selftest: the pure-Python checks pass.
 2. tod-fixed:P+P gives exactly the delay of fixed:P (two streets). The time-of-day programme of a single plan is written out phase by phase
    from time 0; equality shows that it starts each light where SUMO starts the plan with its offset.
 3. tod-coord:P+P gives exactly the delay of coord:P (run under TraCI against the plain run).
 4. The fixed time-of-day programme with two plans shows, every second of the hour, the state that fixed_timeline computed. TraCI
    reports at time T the state of second T - 1 (SUMO switches a light at the start of a step); the plain plan, which SUMO places itself
    from its offset, checks that reading first.
 5. tod-coord:A+B: at each boundary every light changes programme at or after the boundary and within one old cycle; the main-street green
    that follows lasts at least 10 s and ends where the new plan's coordination puts it ((end - offset - main green) mod cycle = 0), at the
    second c_tod.coord_change_end planned. As the light shows it (c_tod._CoordChange's records): the main-street green throughout the hold,
    then the new programme with its main-street yellow of y0 s, a cross-street green between its minimum (10 s) and its share, its yellow
    of y1 s and the main-street green again. The first version left the change to SUMO (setProgram and setPhase(0)) and failed on the
    machine (2026-12-18: greens of 1-5 s); a review of SUMO's source then showed that setPhase keeps the programme's pending switch time,
    so the yellow after a hold needs setPhaseDuration. Informative: whether the next main-street green ends one cycle later.
 6. The design scenario c85 holds the expected number of vehicles (constant demand at the peak rate of x85; within 4 standard deviations).
 7. mpx without flags repeats campaign B's mp exactly (two settings, and one with /g70).
 8. The corrected max-pressure variants run; their greens stay within 70 s.
 9. Informative only (no PASS or FAIL): switches with and without the lost-time flag, and seconds per run of each kind.
10. Explicit vehicles (review blocker 2, 2026-12-18), through campaign_c.run_job as Stage 1 runs them: tod-fixed:P+P equals fixed:P and
    tod-coord:P+P equals coord:P on base x55e 101; the plain plans, the time-of-day plans, max-pressure (mpx) and the look-ahead controller
    carry the same route-file SHA-256 on one street, level and seed (the same vehicles in every arm); a stored scenario name ("heavy") is
    refused.
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import c_tod  # noqa: E402

failures, record = [], {}


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)
    record[name] = {"ok": bool(ok), "detail": detail}
    if not ok:
        failures.append(name)


def delay(r):
    return r["after"]["all"]["delay"]


def main(report=None):
    import campaign_b as b
    import standard
    started = time.time()

    # 1
    try:
        c_tod.selftest(); check("selftest", True, "pure-Python checks")
    except AssertionError as error:
        check("selftest", False, repr(error))

    # 2, 3: identity of single-plan time-of-day programmes with the plain plans
    for street, scenario, plan in (("base", "x55", "40-0.69-0.5"), ("six", "x70", "40-0.69-0.625")):
        ref, tod = standard.run_plain((f"fixed:{plan}", street, scenario, 101)), c_tod.run_job((f"tod-fixed:{plan}+{plan}", street, scenario, 101))
        check(f"identity fixed {street}", delay(ref) == delay(tod) and ref["after"]["all"]["vehicles"] == tod["after"]["all"]["vehicles"],
              f"fixed:{plan} {delay(ref)!r} s, tod-fixed {delay(tod)!r} s")
    for street, scenario, plan in (("base", "x55", "40-0.75-0.5-3"), ("mixed", "x70", "40-0.75-0.75-3")):
        ref, tod = standard.run_plain((f"coord:{plan}", street, scenario, 101)), c_tod.run_job((f"tod-coord:{plan}+{plan}", street, scenario, 101), 31000)
        check(f"identity coord {street}", delay(ref) == delay(tod), f"coord:{plan} {delay(ref)!r} s, tod-coord {delay(tod)!r} s; "
              f"transitions recorded: {len(tod.get('transitions', []))} (expected 0)")

    # 4: the fixed programme as SUMO runs it, second by second. TraCI reports at time T the state of second T - 1 (SUMO switches a light at
    # the start of a step), so the state read before step T is compared with fixed_timeline's second T - 1. The plain plan, which SUMO places
    # itself from its offset attribute, checks this reading first (machine test of 2026-12-18, first version of this check: 0 of 14392
    # light-seconds of the time-of-day programme differed read one second late, 1146 read at T).
    import tempfile
    import traci
    from ports import free_port
    condition, network = c_tod._street("base")
    groups = __import__("network_sim").phase_groups(network)
    plans = {"off": "fixed:40-0.69-0.5", "peak": "fixed:60-0.75-0.125"}
    periods = c_tod.tod_periods(network, "x85")
    timings = {k: c_tod.light_timings(network, a, groups) for k, a in plans.items()}

    def expected_states(schedule):
        out = {}
        for k, inter in enumerate(network["intersections"]):
            segs = c_tod.fixed_timeline({n: t[k] for n, t in timings.items()}, schedule, 3600)
            states = [None] * 3600
            for s, d, key in segs:
                for t in range(s, min(s + d, 3600)):
                    states[t] = timings["off"][k][key]
            out[inter["tl"]] = states
        return out

    def run_states(additional, route_file, trips):
        devnull = open(os.devnull, "w")
        traci.start(c_tod._sumo_command(network, route_file, additional, 101, 3600, trips), port=free_port(32000), stdout=devnull)
        seen = {inter["tl"]: [] for inter in network["intersections"]}
        try:
            for t in range(3600):
                for tl in seen:
                    seen[tl].append(traci.trafficlight.getRedYellowGreenState(tl))
                traci.simulationStep()
        finally:
            traci.close(); devnull.close()
        return seen

    def differ(seen, want, lag):
        return sum(1 for tl in seen for t in range(2, 3599) if seen[tl][t] != want[tl][t - lag])

    with tempfile.TemporaryDirectory() as tmp:
        route_file, trips = c_tod.routes(condition, "x85", network, tmp), os.path.join(tmp, "trips.xml")
        plain = run_states(standard.programme(network, plans["off"], os.path.join(tmp, "plain.add.xml")), route_file, trips)
        additional = os.path.join(tmp, "tod.add.xml")
        c_tod.write_fixed_tod(network, plans, periods, 3600, additional)
        seen = run_states(additional, route_file, trips)
    n = len(seen) * 3597
    want_plain, want = expected_states([(0, "off")]), expected_states(periods)
    wrong = differ(plain, want_plain, 1)
    check("reading of the light states (plain plan, placed by SUMO)", wrong == 0,
          f"{wrong} of {n} light-seconds differ from fixed_timeline read one second late; read at T: {differ(plain, want_plain, 0)}")
    wrong = differ(seen, want, 1)
    check("fixed programme second by second", wrong == 0, f"{wrong} of {n} light-seconds differ from fixed_timeline (read one second late)")
    first = periods[1][0]
    wrong = sum(1 for tl in seen for t in range(2, first) if seen[tl][t] != plain[tl][t])
    check("time-of-day programme equals the plain plan before the first change", wrong == 0,
          f"{wrong} of {len(seen) * (first - 2)} light-seconds differ (no model: both read the same way)")
    for lag in (0, 2):
        print(f"      (diagnostic) read with a lag of {lag} s: {differ(seen, want, lag)} differ", flush=True)

    # 5: coordinated time-of-day plans: the changes of programme
    a_plan, b_plan = "40-0.75-0.5-3", "60-0.75-0.125-2"
    r = c_tod.run_job((f"tod-coord:{a_plan}+{b_plan}", "base", "x85", 101), 33000)
    new = {"tod_peak": c_tod.light_timings(network, f"coord:{b_plan}", groups), "tod_off": c_tod.light_timings(network, f"coord:{a_plan}", groups)}
    old_cycle = {"tod_peak": 40, "tod_off": 60}
    index = {inter["tl"]: k for k, inter in enumerate(network["intersections"])}
    rows = r.get("transitions", [])
    check("coord changes recorded", len(rows) == 2 * len(index), f"{len(rows)} changes (expected {2 * len(index)})")
    timing_ok, aligned, planned, shown, following, wrong_rows = True, 0, 0, 0, 0, []
    for row in rows:
        p = new[row["program"]][index[row["tl"]]]
        lag, green = row["switch"] - row["boundary"], row.get("green_end", math.inf) - row["switch"]
        timing_ok &= 0 <= lag <= old_cycle[row["program"]] and green >= 10
        aligned += (row.get("green_end", -1) - p["offset"] - p["main"]) % p["cycle"] == 0
        planned += row.get("green_end") == row.get("planned_end")
        after = row.get("after", [])
        lengths = [b[1] - a[1] for a, b in zip(after, after[1:])]
        ok = (row.get("held_wrong") == 0 and row.get("program_after") == row["program"] and [a[0] for a in after] == [1, 2, 3, 0]
              and after[0][1] == row.get("green_end") and len(lengths) == 3 and lengths[0] == p["y0"] and 10 <= lengths[1] <= p["cross"]
              and lengths[2] == p["y1"])
        shown += ok
        if not ok:
            wrong_rows.append(row)
        following += row.get("next_green_end") == row.get("green_end", math.nan) + p["cycle"]
    check("coord change timing", timing_ok, json.dumps(rows))
    check("coord first green ends on the new plan's coordination", aligned == len(rows) and planned == len(rows),
          f"{aligned} on the coordination, {planned} at the planned second, of {len(rows)} (expected all; see 5 above)")
    check("coord change as the light shows it", shown == len(rows),
          f"{shown} of {len(rows)}: main-street green throughout the hold, then the new programme: yellow y0, cross-street green 10 s to its "
          f"share, yellow y1, main-street green; not so: {json.dumps(wrong_rows)}")
    print(f"INFO  next main-street green one cycle later under the new programme: {following} of {len(rows)} (SUMO's coordinated mode "
          f"ends it earlier when the cross street's green gaps out early)", flush=True)
    record["coord_tod_delay"] = delay(r)

    # 6: the design scenario
    d = c_tod.run_job(("fixed:60-0.75-0.125", "base", "c85", 101))
    plan = c_tod.design_plan(network, 85)
    rate = plan["eb"][0][2] + plan["wb"][0][2] + 2 * len(network["intersections"]) * plan["cross"][0][2]
    want, got = rate * (3600 - b.WARM), d["after"]["all"]["vehicles"]
    check("design demand c85", abs(got - want) <= 4 * math.sqrt(want), f"{got} vehicles wanted after minute 10, expected {want:.0f} +- {4 * math.sqrt(want):.0f}")

    # 7: mpx without flags is campaign B's mp
    for setting, street, scenario in (("15-link", "base", "x70"), ("10-zone", "base", "x55"), ("15-queue/g70", "long", "x85")):
        ref, new_run = b.run_job((f"mp:{setting}", street, scenario, 101), 34000), c_tod.run_job((f"mpx:{setting}", street, scenario, 101), 34500)
        check(f"identity mp:{setting}", delay(ref) == delay(new_run) and ref["greens"] == new_run["greens"],
              f"mp {delay(ref)!r} s / {ref['greens']} greens, mpx {delay(new_run)!r} s / {new_run['greens']} greens")

    # 8, 9: the corrected variants
    seconds = {}
    for arm in ("mpx:9-queue-ln/g70", "mpx:9-zone-u/g70", "mpx:5-link-l/g70", "mpx:5-zone/g70", "mpx:5-zone-l/g70"):
        t0 = time.time(); r = c_tod.run_job((arm, "base", "x85", 101), 35000); seconds[arm] = round(time.time() - t0, 1)
        check(f"runs {arm}", math.isfinite(delay(r)) and r["greens"] > 0 and (r["green_max"] or 0) <= 71,
              f"delay {delay(r):.2f} s, main {r['after'].get('arterial', {}).get('delay', float('nan')):.1f} s, cross {r['after'].get('cross', {}).get('delay', float('nan')):.1f} s, "
              f"{r['greens']} greens, longest {r['green_max']} s")
        record[f"mpx {arm}"] = {"delay": delay(r), "greens": r["greens"], "green_max": r["green_max"]}
    print(f"INFO  greens without and with the lost-time flag (mpx:5-zone): {record['mpx mpx:5-zone/g70']['greens']} and "
          f"{record['mpx mpx:5-zone-l/g70']['greens']} (fewer expected with the flag)", flush=True)
    for arm in (f"tod-fixed:40-0.69-0.5+60-0.75-0.125", f"tod-coord:{a_plan}+{b_plan}"):
        t0 = time.time(); c_tod.run_job((arm, "base", "x100", 102), 36000); seconds[arm] = round(time.time() - t0, 1)
    print(f"INFO  seconds per run: {seconds}", flush=True)
    record["seconds"] = seconds

    # 10: explicit vehicles through campaign_c (Stage 1's runner)
    import campaign_c
    b.BINS = __import__("tempfile").mkdtemp(prefix="bins_test_")   # keep the none arm's arrival bins out of results/
    rows = {}
    for arm in ("fixed:40-0.69-0.5", "tod-fixed:40-0.69-0.5+40-0.69-0.5", "coord:40-0.75-0.5-3", "tod-coord:40-0.75-0.5-3+40-0.75-0.5-3",
                "tod-fixed:40-0.69-0.5+60-0.75-0.125", "mpx:15-link/g70", "none/h25/w1/aydt2/g70"):
        rows[arm] = campaign_c.run_job((arm, "base", "x55e", 101), 37000)
    check("explicit: tod-fixed:P+P = fixed:P", delay(rows["fixed:40-0.69-0.5"]) == delay(rows["tod-fixed:40-0.69-0.5+40-0.69-0.5"]),
          f"{delay(rows['fixed:40-0.69-0.5'])!r} / {delay(rows['tod-fixed:40-0.69-0.5+40-0.69-0.5'])!r}")
    check("explicit: tod-coord:P+P = coord:P", delay(rows["coord:40-0.75-0.5-3"]) == delay(rows["tod-coord:40-0.75-0.5-3+40-0.75-0.5-3"]),
          f"{delay(rows['coord:40-0.75-0.5-3'])!r} / {delay(rows['tod-coord:40-0.75-0.5-3+40-0.75-0.5-3'])!r}")
    shas = {arm: r.get("routes") for arm, r in rows.items()}
    check("explicit: one route file for every arm of the seed", len(set(shas.values())) == 1 and None not in shas.values(), json.dumps(shas))
    try:
        campaign_c.run_job(("fixed:40-0.69-0.5", "base", "heavy", 101), 37000); refused = False
    except ValueError:
        refused = True
    check("explicit: a stored scenario name is refused (no silent fallback)", refused, "heavy")

    import campaign as c
    report = report or os.path.join(c.OUT_DIR, "tests_c_tod.json")
    os.makedirs(os.path.dirname(os.path.abspath(report)), exist_ok=True)
    json.dump({"failures": failures, "checks": record, "minutes": round((time.time() - started) / 60, 1)}, open(report, "w"), indent=1)
    print(f"{'ALL PASSED' if not failures else 'FAILED: ' + ', '.join(failures)} ({(time.time() - started) / 60:.1f} min)", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="c_tod.py checks that need SUMO")
    p.add_argument("--report", help="where the numbers are written (default results/campaign/tests_c_tod.json)")
    main(p.parse_args().report)

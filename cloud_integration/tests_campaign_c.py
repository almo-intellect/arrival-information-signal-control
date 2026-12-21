"""
Pure-Python checks of campaign_c.py (no SUMO is started; network_sim is imported, which needs SUMO's Python packages installed).
Written 2026-12-18 by the integrator. Gate A of run_stage1_tests.sh runs it.

    python cloud_integration/tests_campaign_c.py

Checks: the arm grammar (every Stage-1/2 arm name parses, typical mistakes are refused), the scenario names (unknown forms raise; review
finding 16), the route function refuses unknown scenarios before writing anything, the Stage-2 guards (seeds 301-320, Stage-2 networks in a
Stage-1 queue, pilot seeds, pilot output = seconds only), the jam indicator, the order of the run-class wrappers (RunC -> pedestrians ->
isolated views -> Final), that campaign B's arms reach campaign_b's own RunB._decide, that self-control sees the raised minimum green
while a pedestrian call holds the green (review finding 7) and that its settings are restored, and that the queue refuses a job file mixing
oracle and other arms. Section 7 (the checker's findings, workflows/results/24_stage12_integration/checker.md): P2/P3 terms that a run
would ignore are refused (finding 2); flows only with --identity and never in Stage 2, main() passes --identity through, routes_c refuses
flows in Stage 2 (finding 0); the values block must agree with c_routes.DAY_FACTOR_SCOPE and PEDESTRIAN_CAPACITY (finding 5); a refused
confirm leaves _STATE unchanged, frozen_ok only after a passed freeze check, guard() needs it (finding 1); PILOT_BEFORE_FREEZE reaches
c_networks.register (finding 4). The last line reads "ALL ... CHECKS PASSED".
"""
import os
import sys
import tempfile
from dataclasses import replace
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import campaign_c as cc  # noqa: E402

n = 0


def check(ok, what):
    global n
    if not ok:
        raise AssertionError(what)
    n += 1


def refused(fn, *args, errors=(ValueError,)):
    try:
        fn(*args)
    except errors:
        return True
    return False


# 1. grammar
for arm in ("none/h25/w1/aydt2", "rollout/h40/w1/aydt3/g70", "rollout-state/h25/w0/aydt2", "cv25/h40/w1/aydt3", "nolink_s3/h40/w1/aydt3",
            "general_s0/h40/w1/aydt3/g70", "none/h25/w1/aydt2K1E30/g70", "shared/h60/w0.5/aydt4L3E60B/g70", "none/h60/w1/aydX90/g70",
            "truth/h40/w1/aydQ/g70", "range300/h40/w1/aydt3/g70", "clair/h120/w1/aydt6/g70", "mp:15-link", "mpx:9-queue-ln/g70",
            "fixed:60-0.75-0.125", "coord:40-0.75-0.5-3", "act:30-1.5", "tod-fixed:40-0.69-0.5+60-0.75-0.125", "tod-coord:40-0.75-0.5-3+60-0.75-0.125-2"):
    check(cc.parse_c(arm)["family"] in ("lookahead", "plain", "mpx", "tod"), arm)
for arm in ("oracle/h40/w1/aydt3/g70", "nolink/h40/w1/aydt3", "none/h40/w1/aydt3p", "rollout/h40/w1/ayd", "none/h25/w1/aydt2B/g70",
            "none/h25/w1/aydL3/g70", "none/h40/w1/aydt3LK/g70", "cv101/h40/w1/aydt3", "dispersed/h40/w1/aydt3", "none+check/h25/w1/aydt2",
            "mp:15-lane", "fixed:60-0.75", "act:30-1.5/g70", "TODO:none/h25", "TUNE:P1|none", "none/h25/w1/aydt2/xyz", "none//h25"):
    check(refused(cc.parse_c, arm), f"not refused: {arm}")
spec = cc.parse_c("shared/h60/w0.7/aydX90M150/g70")
check(spec["options"] == "ayd" and spec["selfcontrol"] == {"T": 90.0, "T_max": 150.0} and spec["max_green"] == 70, spec)
spec = cc.parse_c("none/h25/w1/aydt2/g70")
check(spec["cap_terms"] is None and spec["selfcontrol"] is None and spec["options"] == "aydt2", spec)

# 2. scenarios and routes
check([cc.scenario_kind(s) for s in ("x55e", "w55e", "x85ed", "x55", "w70", "c55")] == ["explicit"] * 3 + ["flows"] * 2 + ["design"], "kinds")
for s in ("heavy", "moderate", "rush", "x55f", "c55e", "x55de", "55"):
    check(refused(cc.scenario_kind, s), f"scenario {s}")
with tempfile.TemporaryDirectory() as tmp:
    check(refused(cc.routes_c, {"network": "base", "turn": 0.0}, "heavy", {}, tmp, 101), "routes_c heavy")
    check(not os.listdir(tmp), "nothing written for a refused scenario")

# 3. job checks by stage
check(cc.check_jobs([["none/h25/w1/aydt2", "base", "x55e", 401], ["fixed:40-0.62-0.5", "base", "c55", 101]], 1) == {"lookahead": 1, "plain": 1}, "stage 1")
for job, why in ((["none/h25/w1/aydt2", "base", "x55", 401], "flows without --identity"), (["none/h25/w1/aydt2", "base", "x55ed", 401], "day factor in Stage 1"),
                 (["none/h25/w1/aydt2", "base", "x55e", 305], "Stage-2 seed in Stage 1"), (["range300/h40/w1/aydt3/g70", "base", "x55e", 401], "isolated arm"),
                 (["none/h25/w1/aydt2", "np_base", "x55ed", 301], "Stage-2 network in Stage 1"), (["none/h25/w1/aydt2", "base", "c55", 101], "look-ahead on c55"),
                 (["fixed:40-0.62-0.5", "base", "c55", 401], "design on a test seed")):
    check(refused(cc.check_job, job, 1), why)
check(cc.check_job(["none/h25/w1/aydt2", "base", "x55", 101], 1, identity=True)["family"] == "lookahead", "identity flows")
check(cc.check_jobs([["none/h40/w1/aydt3/g70", "np_base", "x55ed", 301], ["range40/h40/w1/aydt3/g70", "ni_random50", "x100ed", 302]], 2) == {"lookahead": 2}, "stage 2")
check(refused(cc.check_job, ["none/h40/w1/aydt3/g70", "np_base", "x55e", 301], 2), "Stage 2 needs x<p>ed")
check(refused(cc.check_job, ["none/h40/w1/aydt3/g70", "base", "x55ed", 301], 2), "Study-1 street in Stage 2")

# 4. guards (the state a pool initializer would set)
saved = dict(cc._STATE)
try:
    cc._STATE.update(stage=1, purpose=None)
    check(refused(cc.guard, ("none/h25/w1/aydt2", "base", "x55e", 305), errors=(PermissionError,)), "seed 305 before the freeze")
    check(refused(cc.guard, ("none/h25/w1/aydt2", "np_base", "x55ed", 101), errors=(PermissionError,)), "Stage-2 network in Stage 1")
    cc.guard(("none/h25/w1/aydt2", "base", "x55e", 401))
    cc._STATE.update(stage=2, purpose="pilot", jam_arm="none/h40/w1/aydt3/g70")
    check(refused(cc.guard, ("none/h25/w1/aydt2", "np_base", "x55ed", 106), errors=(PermissionError,)), "pilot seed 106")
    check(refused(cc.guard, ("none/h25/w1/aydt2", "np_base", "x55ed", 301), errors=(PermissionError,)), "pilot seed 301")
    cc.guard(("none/h25/w1/aydt2", "np_base", "x55ed", 101))
    full = {"arm": "none/h40/w1/aydt3/g70", "condition": "np_base", "scenario": "x55ed", "seed": 101, "seconds": 12.5,
            "after": {"all": {"delay": 30.0, "vehicles": 1000, "entered": 985}}, "statistics": {"teleports_total": 0}}
    out = cc.pilot_view(("none/h40/w1/aydt3/g70", "np_base", "x55ed", 101), full)
    check(set(out) == {"arm", "condition", "scenario", "seed", "seconds", "jam"} and out["jam"] is True, out)   # 1.5% never entered
    out = cc.pilot_view(("shared/h40/w1/aydt3/g70", "np_base", "x55ed", 101), dict(full, arm="shared/h40/w1/aydt3/g70"))
    check(set(out) == {"arm", "condition", "scenario", "seed", "seconds"}, out)
    check(cc.jam_indicator(dict(full, after={"all": {"vehicles": 1000, "entered": 995}})) is False, "jam at 0.5%")
    check(cc.jam_indicator(dict(full, after={"all": {"vehicles": 1000, "entered": 1000}}, statistics={"teleports_total": 2})) is True, "teleports")
    cc._STATE.update(stage=1, purpose=None, jam_arm=None)
    check(cc.pilot_view(None, full) is full, "Stage 1 results pass unchanged")
finally:
    cc._STATE.clear(); cc._STATE.update(saved)

# 5. the run classes: order, dispatch to campaign B's decision code, self-control's minimum green under a pedestrian call
import campaign_b as b  # noqa: E402
fake_np = {"pedestrian_rules": {"all_red": 2.0}}
cls = cc.make_run_class_c(fake_np, "range300")
names = [k.__name__ for k in cls.__mro__]
check(names.index("FinalRun") < names.index("IsolatedRun") < names.index("PedestrianRun") < names.index("RunC") < names.index("RunB"), names)
check("PedestrianRun" not in [k.__name__ for k in cc.make_run_class_c({}, "none").__mro__], "no pedestrian wrapper without rules")
check("IsolatedRun" not in [k.__name__ for k in cc.make_run_class_c({}, "none").__mro__], "no view wrapper for other arms")
cls = cc.make_run_class_c({}, "none")
RunB = next(k for k in cls.__mro__ if k.__name__ == "RunB")
seen = []
RunB._decide = lambda self, light, green, spent: seen.append("RunB") or "from RunB"
run = object.__new__(cls)
for attrs in ({"options": "aydt2"}, {"options": "aydQ"}, {"options": "aydt3p"}, {"options": ""}, {"options": "aydt2", "pressure_rule": (15, "link")}):
    run.__dict__.clear()
    run.__dict__.update(dict(pressure_rule=None, rule=None, controller="optimizer", equipped_share=None, cap_terms=None, selfcontrol=None), **attrs)
    check(run._decide(None, "EW", 12.0) == "from RunB", f"campaign B arm through RunB._decide: {attrs}")
check(len(seen) == 5, seen)

import planners_cap as pc  # noqa: E402
import c_selfcontrol as sc  # noqa: E402
got = {}


def fake_policy(run_, light, green, spent, *rest):
    got["min_green"] = run_.sc_cfg.min_green
    return "from policy"


real_policy, pc.policy_decide = pc.policy_decide, fake_policy
try:
    run.__dict__.clear()
    zone = {a: {"cars": 0, "queue": 0, "moving": 0, "speed": 13.0} for a in "ewns"}
    light = SimpleNamespace(tl="J0", groups={"EW": ["e", "w"], "NS": ["n", "s"]}, zone_travel={a: 5.8 for a in "ewns"}, approaches=list("ewns"),
                            bins={a: [] for a in "ewns"})
    cfg = SimpleNamespace(horizon=60, forecast_weight=1.0, levels=0)
    run.__dict__.update(pressure_rule=None, rule=None, controller="optimizer", equipped_share=None, cap_terms=None, selfcontrol={"T": 90.0, "T_max": 135.0},
                        options="ayd", zones={"J0": zone}, corrected=cfg, before=cfg, start_forecast=0.0, saturations={"J0": {a: 1.0 for a in "ewns"}},
                        forecasts={"J0": None}, rules=SimpleNamespace(min_green=18.0), yellow=5.0, plans={},
                        sc_cfg=sc.SelfControlConfig(min_green=10.0), _age=0)
    run.blocked = lambda zone_, light_, green_, spent_: {}
    run.with_spillback = lambda zone_, queues: queues
    type(run).now = property(lambda self: 100.0)
    check(run._decide(light, "EW", 12.0) == "from policy", "self-control arm through policy_decide")
    check(got["min_green"] == 18.0 and run.sc_cfg.min_green == 10.0, f"P3 saw the called minimum green and its settings were restored: {got}")
    check(run.plans["J0"]["green"] == "EW", "self-control's plan stored for the shared plans")
    run.rules = SimpleNamespace(min_green=10.0)
    run._decide(light, "EW", 12.0)
    check(got["min_green"] == 10.0, "no call: P3 keeps its own minimum green")
finally:
    pc.policy_decide = real_policy

# 6. the queue keeps oracle arms in files of their own
check(refused(cc.run_queue, [["rollout/h40/w1/aydt3/g70", "base", "x55e", 401], ["none/h25/w1/aydt2", "base", "x55e", 401]], 1,
              os.path.join(tempfile.gettempdir(), "never.jsonl"), errors=(SystemExit,)), "mixed oracle file refused")
check(cc.is_oracle("rollout-min/h40/w1/aydt3") and not cc.is_oracle("none/h25/w1/aydt2"), "is_oracle")

# 7. the checker's findings (workflows/results/24_stage12_integration/checker.md), fixed 2026-12-18
import json  # noqa: E402
import c_networks as cn  # noqa: E402
import c_routes  # noqa: E402

# 7a (finding 2): P2/P3 terms that the run would ignore are refused; the forms the job lists write still parse
for arm in ("none/h60/w1/X90/g70", "none/h60/w1/X90M150/g70", "none/h25/w1/aydQX90/g70", "shared/h40/w1/aydSX90/g70", "truth/h40/w1/aydt3QK1/g70",
            "none/h40/w1/aydt3SE20/g70", "range80/h40/w1/aydt3K1/g70", "range300/h40/w1/aydX90/g70", "clair/h120/w1/aydt6E60/g70",
            "clair/h120/w1/aydX120/g70"):
    check(refused(cc.parse_c, arm), f"finding 2: not refused: {arm}")
for arm in ("none/h60/w1/aydX90/g70", "truth/h60/w1/aydX60/g70", "none/h40/w1/aydt3K1E60/g70", "shared/h40/w0.7/aydt3K0.5E20B/g70",
            "rollout/h60/w1/aydt4L3/g70", "cv25/h40/w1/aydt3L3/g70", "truth/h40/w1/aydQ/g70", "range300/h40/w1/aydt3/g70", "clair/h120/w1/aydt6/g70"):
    check(cc.parse_c(arm)["family"] == "lookahead", f"finding 2: refused although the run uses its terms: {arm}")

# 7b (finding 0): flows only with --identity, never in Stage 2; main() passes --identity through; routes_c refuses flows in Stage 2
check(refused(cc.check_job, ["none/h25/w1/aydt2", "na_short", "x55", 301], 2, True), "finding 0: Stage 2 refuses flows even with identity")
check(refused(cc.check_job, ["none/h25/w1/aydt2", "na_short", "x55", 101], 2), "finding 0: Stage 2 refuses flows")
calls = []
real_queue, cc.run_queue = cc.run_queue, lambda *args, **kw: calls.append(args) or 0
try:
    with tempfile.TemporaryDirectory() as tmp:
        jobs_file = os.path.join(tmp, "jobs.json")
        json.dump([["none/h25/w1/aydt2", "base", "x55", 101]], open(jobs_file, "w"))
        check(refused(cc.main, ["--file", "never_written", "--jobs", jobs_file]) and not calls, "finding 0: a run queue without --identity refuses flows")
        cc.main(["--file", "never_written", "--jobs", jobs_file, "--identity"])
        check(len(calls) == 1 and calls[0][0] == [["none/h25/w1/aydt2", "base", "x55", 101]], "finding 0: --identity admits flows in Stage 1")
        json.dump([["none/h25/w1/aydt2", "base", "x55e", 401]], open(jobs_file, "w"))
        cc.main(["--file", "never_written", "--jobs", jobs_file])
        check(len(calls) == 2, "finding 0: explicit-vehicle jobs run without --identity")
finally:
    cc.run_queue = real_queue
saved = dict(cc._STATE)
try:
    cc._STATE.update(stage=2, purpose="confirm", frozen_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        check(refused(cc.routes_c, {"network": "na_short", "turn": 0.0}, "x55", {}, tmp, 301, errors=(PermissionError,)) and not os.listdir(tmp),
              "finding 0: routes_c refuses flows in Stage 2 before writing anything")
finally:
    cc._STATE.clear(); cc._STATE.update(saved)

# 7c (finding 5): the values block must agree with c_routes.DAY_FACTOR_SCOPE and PEDESTRIAN_CAPACITY
good = {"day_factor_scope": c_routes.DAY_FACTOR_SCOPE, "pedestrian_capacity": cc.PEDESTRIAN_CAPACITY}
check(cc.check_values(dict(good, levels=["x55ed"])) is True, "finding 5: matching values pass")
for bad in (dict(good, day_factor_scope="seed"), dict(good, pedestrian_capacity=not cc.PEDESTRIAN_CAPACITY), dict(good, pedestrian_capacity=int(cc.PEDESTRIAN_CAPACITY)),
            dict(good, day_factor_scope=None), {"pedestrian_capacity": cc.PEDESTRIAN_CAPACITY}):
    check(refused(cc.check_values, bad, errors=(PermissionError,)), f"finding 5: mismatch not refused: {bad}")
protocol = cn.campaign_c_path()
if protocol:   # the draft protocol beside the code (workstation layout, or the machine's experiments/)
    check(cc.check_values(cc.read_values(protocol)) is True, f"finding 5: {protocol} agrees with the code")
with tempfile.TemporaryDirectory() as tmp:
    two = os.path.join(tmp, "CAMPAIGN_C.md")
    open(two, "w", encoding="utf-8").write("```json campaign_c_values\n{}\n```\n\n```json campaign_c_values\n{}\n```\n")
    check(refused(cc.read_values, two, errors=(PermissionError,)), "finding 5: two values blocks refused")

# 7d (finding 1): configure() changes _STATE only on success; frozen_ok only after a passed freeze check; guard() needs it in confirm mode
saved = dict(cc._STATE)
real = {k: getattr(cn, k) for k in ("register", "install_discharge", "FROZEN")}
real_read = cc.read_values
try:
    if not os.path.exists(cn.FROZEN):   # the real register('confirm') refuses before the freeze; nothing changes
        cc._STATE.update(stage=2, purpose="pilot", jam_arm="none/h40/w1/aydt3/g70", frozen_ok=False)
        before = dict(cc._STATE)
        check(refused(cc.configure, 2, "confirm", None, None, errors=(PermissionError,)), "finding 1: confirm refused before the freeze")
        check(cc._STATE == before, f"finding 1: a refused confirm leaves _STATE as it was: {cc._STATE}")
    got = []
    cn.register = lambda purpose, campaign_c=None, pilot_needs_freeze=False: got.append((purpose, pilot_needs_freeze))
    cn.install_discharge = lambda: got.append("discharge")
    cc.read_values = lambda path=None: dict(good)
    cc._STATE.clear(); cc._STATE.update(saved)
    cc.configure(2, "confirm", "CAMPAIGN_C.md", None)
    check(cc._STATE["stage"] == 2 and cc._STATE["purpose"] == "confirm" and cc._STATE["frozen_ok"] is True and got == [("confirm", False), "discharge"],
          f"finding 1: a passed freeze check sets frozen_ok: {cc._STATE} {got}")
    cc.guard(("none/h40/w1/aydt3/g70", "np_base", "x55ed", 101))
    with tempfile.TemporaryDirectory() as tmp:
        cn.FROZEN = os.path.join(tmp, "FROZEN.txt"); open(cn.FROZEN, "w").write("# test\n")
        cc.guard(("none/h40/w1/aydt3/g70", "np_base", "x55ed", 305))
        cc._STATE["frozen_ok"] = False        # confirm mode set without the check (the checker's in-process case)
        check(refused(cc.guard, ("none/h40/w1/aydt3/g70", "np_base", "x55ed", 305), errors=(PermissionError,)), "finding 1: seed 305 without frozen_ok")
        check(refused(cc.guard, ("none/h40/w1/aydt3/g70", "np_base", "x55ed", 101), errors=(PermissionError,)), "finding 1: Stage-2 network without frozen_ok")
        cc.guard(("none/h25/w1/aydt2", "base", "x55e", 401))    # Study-1 streets are not affected
    cn.FROZEN = real["FROZEN"]
    before = dict(cc._STATE)
    cc.read_values = lambda path=None: dict(good, day_factor_scope="seed")
    check(refused(cc.configure, 2, "confirm", "CAMPAIGN_C.md", None, errors=(PermissionError,)) and cc._STATE == before,
          "finding 5 in configure: values that disagree refuse confirm mode; _STATE unchanged")
    got.clear(); cc.configure(1)
    check(cc._STATE["stage"] == 1 and cc._STATE["purpose"] is None and cc._STATE["frozen_ok"] is False and not got, f"finding 1: Stage 1 clears frozen_ok: {cc._STATE}")
    cc.configure(2, "pilot", None, "none/h40/w1/aydt3/g70")
    check(cc._STATE["purpose"] == "pilot" and cc._STATE["frozen_ok"] is False and got[0] == ("pilot", not cc.PILOT_BEFORE_FREEZE),
          f"finding 4: pilot registered with pilot_needs_freeze = not PILOT_BEFORE_FREEZE: {got}")
    cn.register = real["register"]
    if not os.path.exists(cn.FROZEN):
        real_flag, cc.PILOT_BEFORE_FREEZE = cc.PILOT_BEFORE_FREEZE, False
        try:
            cc._STATE.clear(); cc._STATE.update(saved); before = dict(cc._STATE)
            check(refused(cc.configure, 2, "pilot", None, None, errors=(PermissionError,)) and cc._STATE == before,
                  "finding 4: with PILOT_BEFORE_FREEZE = False the pilot is refused before the freeze")
        finally:
            cc.PILOT_BEFORE_FREEZE = real_flag
finally:
    for k, v in real.items():
        setattr(cn, k, v)
    cc.read_values = real_read
    cc._STATE.clear(); cc._STATE.update(saved)

print(f"ALL {n} CHECKS PASSED")

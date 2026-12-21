"""
Campaign C runner: Stage 1 (discovery, experiments/STAGE1.md) and Stage 2 (confirmation, experiments/CAMPAIGN_C.md).

Written 2026-12-18 by the integrator along the integration plan of the Stage-1/2 review (workflows/results/23_stage12_build/review.md,
section 3). NOTHING HERE HAS RUN IN SUMO: the machine tests are run_stage1_tests.sh (gates A-C). No existing file is changed:
campaign.py, campaign_b.py, standard.py, network_sim.py, planners.py, planner.c, shared_plans.py ... keep their fingerprints. This file
imports campaign_b and subclasses its run class; for the arms campaign B already had (P0, P1, P4, the max-pressure of campaign B) the
decision code that runs is campaign_b's own (RunC._decide hands those arms to RunB._decide unchanged), so their results must equal
campaign B's bit for bit (gate B of run_stage1_tests.sh). The checker's findings 0-6 (workflows/results/24_stage12_integration/checker.md)
were fixed the same day (workflows/results/25_stage12_fixes/fixer.md); campaign B's arms still take the same code path.

    python campaign_c.py --file <name> --jobs <jobs.json> --workers 56 [--stage 1|2] [--purpose pilot|confirm] [--fresh]
                         [--campaign-c <CAMPAIGN_C.md>] [--jam-arm <arm>] [--identity]
    python campaign_c.py --check --jobs <jobs.json> [--stage 1|2] [--identity]     every arm and scenario parsed, nothing run (pure Python)
    --identity admits campaign B's flow scenarios x<p>, w<p> (identity checks, Stage 1 only); without it every queue refuses them.
    python campaign_c.py --tod-design --streets <names> --workers 56 --stage 2 --purpose confirm --campaign-c <CAMPAIGN_C.md>
                         the fixed time-of-day design procedure on Stage-2 networks (after the freeze; CAMPAIGN_C.md section 4)

Results go to results/campaign/<name>.jsonl, one line per run, in campaign B's format plus the fields below; finished runs are skipped.

ARM GRAMMAR (parse_c; anything else raises ValueError)
  look-ahead   <info>/h<H>/w<w>/<options>[/g<G>]
    info       none, projection1s, shared, compact, truth                      (campaign B)
               nolink_s<k>, general_s<k>                                       the transformer without / with its data link, model seed k
               cv<p>                                                           connected vehicles, p% (c_connected.py)
               rollout, rollout-min, rollout-state                             the rollout oracle (c_oracle.py; the layout's info key is "oracle")
               range<m>, clair                                                 isolated signals only (c_isolated.py)
    options    campaign B's letters a y d t q c u v s S Q and a digit (number of changes);
               P2 (planners_cap.py): L<w> or K<w> switching cost, E<W> capped end cost, B[s] storage-capped shared plans (shared, truth, cv only);
               P3 (c_selfcontrol.py): X<T> self-control, M<T_max>.  The letter p is internal (added for truth and cv), never written.
               P2 and P3 terms are refused where the run would ignore them: without campaign B's letters, with S or Q, on range<m>/clair.
  standard     fixed:<c>-<s>-<o>, coord:<c>-<s>-<o>-<gap>, act:<max>-<gap>     (standard.py; c_pedestrians.programme on N-p)
               mp:<interval>-<zone|link|queue>[/g<G>]                          (campaign B's max-pressure, look-ahead run class)
               mpx:<interval>-<count>[-<flags>][/g<G>]                         (c_tod.py, the re-checked max-pressure)
               tod-fixed:<off>+<peak>, tod-coord:<off>+<peak>                  (c_tod.py, time-of-day plans)

SCENARIOS (scenario_kind; anything else raises; review finding 16)
  x<p>e, w<p>e      Stage 1: explicit vehicles (c_routes.py), seeded by the run's seed: every arm of a seed gets the same vehicles
  x<p>ed, w<p>ed    Stage 2: the same with the day factor
  x<p>, w<p>        campaign B's run-time flows: identity checks against campaign B only (--identity, Stage 1; refused in Stage 2)
  c<p>              the constant design demand of the time-of-day plans (plain plans only)

RUN CLASS (built per job, in this order; review section 3)
  1. RunC(campaign_b.make_run_class()): equipped_share (cv), cap_terms (P2), selfcontrol (P3); start_sumo adds the forecaster's
     sumo_args (oracle state mode); setup puts a c_connected.ConnectedTable in place of the vehicle table for cv arms; _decide is
     campaign_b's RunB._decide for every other arm, and a copy of it with (a) the connected-vehicle profile before the truth block,
     (b) planners_cap.policy_decide in place of planners.decide, with P3's minimum green raised to rules.min_green while a pedestrian
     call holds the green (finding 7), (c) self-control's plans stored for the shared plans.
  2. c_pedestrians.make_run_class on networks with pedestrian rules (N-p).
  3. c_isolated.make_run_class for range<m> and clair (with the per-second view fix of finding 4).
  4. Final: setup() calls planners_cap.setup_run after everything above (so the all-red is in Capacity and in self-control's settings).
  mpx: c_pedestrians.make_run_class(c_tod.make_mpx_class()) on N-p (inside c_tod.run_mpx).

STAGE-2 GUARDS (finding 11)
  - Seeds 301-320 are refused unless stage2_networks/FROZEN.txt exists and the queue runs with --stage 2 --purpose confirm, which checks
    the fingerprints and the SHA-256 of CAMPAIGN_C.md (c_networks.check_frozen) in every worker. configure() changes _STATE only after
    that check (and check_values) passed and then sets _STATE["frozen_ok"]; without it guard() refuses seeds 301-320 and Stage-2 networks
    in confirm mode (checker 24, finding 1).
  - Confirm mode: CAMPAIGN_C.md's values day_factor_scope and pedestrian_capacity must equal c_routes.DAY_FACTOR_SCOPE and
    PEDESTRIAN_CAPACITY (check_values; in main, in every worker and in jobs_stage2.py confirm).
  - The pilot may run before the freeze while PILOT_BEFORE_FREEZE is True; set to False, it needs the freeze check as confirm does.
  - --purpose pilot writes only {arm, condition, scenario, seed, seconds} (plus "jam" for the --jam-arm, see JAM_*), and pilot runs use
    seeds 101-105 only; no arrival bins are stored.
  - In confirm mode every explicit route file of a Stage-2 network must match stage2_networks/ROUTES.txt (c_networks.route_matches);
    run-time flows (no manifest) are refused in Stage 2 by check_job and routes_c.
  - Stage-2 networks are refused in a Stage-1 queue.

FIELDS ADDED to campaign B's result: routes (SHA-256 of the vehicle route file of explicit scenarios), oracle (rollout cost), pedestrians
(c_pedestrians: calls, served, violations, overrides) and persons (person delay) on N-p, selfcontrol (decision counts), storage_cap_bound
(P2 with B), green_min.

DEFAULTS AWAITING THE LEAD AUTHOR (single named constants; listed in CAMPAIGN_C.md and STAGE1.md)
  PEDESTRIAN_CAPACITY, JAM_NOT_ENTERED_SHARE, PILOT_SEEDS, PILOT_BEFORE_FREEZE (and c_routes.DAY_FACTOR_SCOPE).
"""
import argparse
import json
import multiprocessing
import os
import re
import sys
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import campaign as c  # noqa: E402
import campaign_b as b  # noqa: E402
import c_routes  # noqa: E402

# ---------------------------------------------------------------- constants
NOLINK_TYPE = ("visu_arterial_general.npz", ("upstream_queue", "upstream_green"))   # campaign.TYPES entry (c_nolink.md)
FROZEN_SEEDS = range(301, 321)          # Stage-2 seeds: refused before the freeze (CAMPAIGN_C.md section 3)
PILOT_SEEDS = (101, 102, 103, 104, 105)  # approved by the lead author 2026-12-18, about 10:10 UTC (CAMPAIGN_C.md default 4): the seeds a Stage-2 pilot may use
DESIGN_SEEDS = (101, 102, 103, 104, 105)  # time-of-day design runs (c<p>), Stage 1 and the fixed Stage-2 procedure
PEDESTRIAN_CAPACITY = False             # approved by the lead author 2026-12-18, about 10:10 UTC (default 2): N-p demand levels WITHOUT the all-red (campaign_b.capacity_plan)
JAM_NOT_ENTERED_SHARE = 0.01            # approved by the lead author 2026-12-18, about 10:10 UTC (default 5): pilot jam indicator = teleports > 0 or > 1% of vehicles never entered
PILOT_BEFORE_FREEZE = True              # approved by the lead author 2026-12-18, about 10:10 UTC (CAMPAIGN_C.md default 12): the Stage-2 timing pilot may run before the
                                        # freeze; False (the review's order E): only after it (register('pilot') then checks FROZEN.txt)
VALUES_FENCE = re.compile(r"```json campaign_c_values\s*\n(.*?)\n```", re.S)   # CAMPAIGN_C.md's values block (as jobs_stage2.read_values)
INFO_NAMES = ("none", "projection1s", "shared", "compact", "truth", "rollout", "rollout-min", "rollout-state", "clair")
INFO_PATTERNS = (re.compile(r"^nolink_s\d+$"), re.compile(r"^general_s\d+$"), re.compile(r"^cv\d{1,3}$"), re.compile(r"^range\d+$"))
BASE_LETTERS = set("aydtqcuvsSQ")       # campaign_b's option letters (p is internal)
STANDARD_PREFIXES = ("fixed:", "coord:", "act:", "mp:", "mpx:", "tod-fixed:", "tod-coord:")

_STATE = {"stage": 1, "purpose": None, "campaign_c": None, "jam_arm": None, "frozen_ok": False}


# ---------------------------------------------------------------- worker initializer

def _ensure_types():
    c.TYPES.setdefault("nolink", NOLINK_TYPE)


def init(stage=1, purpose=None, campaign_c_md=None, jam_arm=None):
    """Pool initializer (every worker, before the first job). Stage 2: registers the Stage-2 networks ('pilot' or 'confirm'; confirm checks
    FROZEN.txt, the fingerprints and CAMPAIGN_C.md), installs the discharge of the new speeds, and the all-red demand definition if
    PEDESTRIAN_CAPACITY is set"""
    c._start_worker()
    _ensure_types()
    configure(stage, purpose, campaign_c_md, jam_arm)


def configure(stage=1, purpose=None, campaign_c_md=None, jam_arm=None):
    """The part of init() that a test harness can call in its own process. The Stage-2 networks are registered and the discharge installed
    first; _STATE changes only when all of that succeeded (a refused confirm leaves the process as it was; checker 24, finding 1).
    _STATE["frozen_ok"] is True only after register('confirm') has passed c_networks.check_frozen and the values block agrees with the code
    (check_values); guard() refuses Stage-2 networks in confirm mode without it."""
    stage = int(stage)
    if stage not in (1, 2):
        raise ValueError("stage 1 or 2")
    if stage == 1 and purpose is not None:
        raise ValueError("--purpose is for Stage 2 only")
    if stage == 2 and purpose not in ("pilot", "confirm"):
        raise ValueError("Stage 2 needs --purpose pilot or confirm")
    _ensure_types()
    frozen_ok = False
    if stage == 2:
        import c_networks as cn
        cn.register(purpose, campaign_c_md, pilot_needs_freeze=not PILOT_BEFORE_FREEZE)   # confirm: check_frozen raises before the freeze
        if purpose == "confirm":
            check_values(read_values(campaign_c_md))
            frozen_ok = True
        cn.install_discharge()
        if PEDESTRIAN_CAPACITY:
            import c_pedestrians as cp
            b.capacity_plan = cp.capacity_plan
    _STATE.update(stage=stage, purpose=purpose, campaign_c=campaign_c_md, jam_arm=jam_arm, frozen_ok=frozen_ok)


def read_values(campaign_c_md=None):
    """The values block of the protocol file (c_networks.campaign_c_path: the given path, else $CAMPAIGN_C_MD, else experiments/CAMPAIGN_C.md)"""
    import c_networks as cn
    path = cn.campaign_c_path(campaign_c_md)
    if path is None:
        raise PermissionError(f"CAMPAIGN_C.md not found: give its path (campaign_c.py --campaign-c, or ${cn.CAMPAIGN_C_ENV})")
    found = VALUES_FENCE.findall(open(path, encoding="utf-8").read())
    if len(found) != 1:
        raise PermissionError(f"{path}: expected one ```json campaign_c_values block, found {len(found)}")
    return json.loads(found[0])


def check_values(values):
    """The values block's day_factor_scope and pedestrian_capacity must equal the constants that decide at run time
    (c_routes.DAY_FACTOR_SCOPE, PEDESTRIAN_CAPACITY; checker 24, finding 5). Raises PermissionError naming every difference"""
    code = {"day_factor_scope": c_routes.DAY_FACTOR_SCOPE, "pedestrian_capacity": PEDESTRIAN_CAPACITY}
    bad = {k: {"values block": values.get(k), "code": v} for k, v in code.items() if not (type(values.get(k)) is type(v) and values.get(k) == v)}
    if bad:
        raise PermissionError(f"CAMPAIGN_C.md's values block and the code disagree: {bad} (change one of them before the freeze)")
    return True


# ---------------------------------------------------------------- grammar (pure Python)

def info_known(kind):
    return kind in INFO_NAMES or any(p.match(kind) for p in INFO_PATTERNS)


def _numbers(text, count, what):
    parts = text.split("-")
    try:
        ok = len(parts) == count and all(float(x) >= 0 for x in parts)
    except ValueError:
        ok = False
    if not ok:
        raise ValueError(f"{what} needs {count} numbers separated by '-': {text!r}")
    return parts


def parse_c(arm):
    """
    The spec of an arm (see the module text): campaign_b.parse, then planners_cap.split_all on the options, with every part checked.
    Returns {"family": "lookahead" | "plain" | "mpx" | "tod", "kind", "horizon", "weight", "options" (campaign B's letters only),
    "max_green", "cap_terms", "selfcontrol", "check"}. Raises ValueError on anything campaign_c cannot run.
    """
    if not isinstance(arm, str) or not arm or "" in arm.split("/"):
        raise ValueError(f"not an arm: {arm!r}")
    if arm.startswith(("tod-fixed:", "tod-coord:")):
        import c_tod
        kind, plans = c_tod.parse_tod(arm)
        for p in plans.values():
            _numbers(p.split(":", 1)[1], 3 if kind == "fixed" else 4, p)
        return {"family": "tod", "kind": arm.split(":")[0], "plans": plans}
    if arm.startswith("mpx:"):
        import c_tod
        return dict(c_tod.parse_mpx(arm), family="mpx", kind="mpx")
    if arm.startswith(("fixed:", "coord:", "act:")):
        kind, rest = arm.split(":", 1)
        if "/" in rest:
            raise ValueError(f"plain plans take no further parts: {arm!r}")
        _numbers(rest, {"fixed": 3, "coord": 4, "act": 2}[kind], arm)
        return {"family": "plain", "kind": kind}
    spec = b.parse(arm)
    if spec["check"]:
        raise ValueError(f"+check arms are not part of campaign C: {arm!r}")
    kind = spec["kind"]
    if kind.startswith("mp:"):
        m = re.fullmatch(r"mp:(\d+)-(zone|link|queue)", kind)
        if not m or spec["options"] or spec["horizon"] is not None or spec["weight"] is not None:
            raise ValueError(f"max-pressure arm mp:<interval>-<zone|link|queue>[/g<G>]: {arm!r}")
        return dict(spec, family="lookahead", cap_terms=None, selfcontrol=None)
    if not info_known(kind):
        raise ValueError(f"unknown information {kind!r} in {arm!r} (the oracle is 'rollout'; see campaign_c.py)")
    if sum(1 for part in arm.split("/")[1:] if not (part[0] in "hwg" and (part[1:].replace(".", "", 1).isdigit()))) > 1:
        raise ValueError(f"more than one options part in {arm!r}")
    import c_connected
    import c_oracle
    import planners_cap as pc
    options, cap, sc = pc.split_all(spec["options"])
    if "p" in options:
        raise ValueError(f"option p is added by the runner (truth, cv), never written: {arm!r}")
    bad = set(options) - BASE_LETTERS - set("0123456789")
    if bad:
        raise ValueError(f"unknown option letters {sorted(bad)} in {arm!r}")
    digits = any(ch.isdigit() for ch in options)
    if cap or sc:   # forms whose P2/P3 terms the run would silently ignore (checker 24, finding 2)
        import c_isolated as ci
        what = "P2 terms (L, K, E, B)" if cap else "self-control terms (X, M)"
        if not options:
            raise ValueError(f"{what} without campaign B's option letters: the Study-1 controller would run and ignore them: {arm!r}")
        if "S" in options or "Q" in options:
            raise ValueError(f"{what} with S or Q: schedule_driven.decide would run and ignore them: {arm!r}")
        if ci.is_view_arm(kind):
            raise ValueError(f"{what} on an isolated-signal view (range<m>, clair): its run calls planners.decide and would ignore them: {arm!r}")
    if cap and not digits:
        raise ValueError(f"P2 terms need the search over several changes (a digit in the options): {arm!r}")
    if cap and cap.get("storage") and kind not in ("shared", "truth") and c_connected.share(kind) is None:
        raise ValueError(f"B (storage-capped shared plans) needs shared plans (shared, truth, cv): {arm!r}")
    if c_oracle.is_rollout(kind) and not (digits or "S" in options or "Q" in options):
        raise ValueError(f"the rollout oracle needs plans: a number of changes or S/Q in the options: {arm!r}")
    if c_connected.share(kind) is None and kind.startswith("cv"):
        raise ValueError(f"connected vehicles cv0..cv100: {arm!r}")
    return dict(spec, options=options, cap_terms=cap, selfcontrol=sc, family="lookahead")


def scenario_kind(scenario):
    """'explicit' (x<p>e, w<p>e, x<p>ed, w<p>ed), 'flows' (x<p>, w<p>) or 'design' (c<p>); anything else raises"""
    sc = c_routes.parse_scenario(scenario)
    if sc:
        return "explicit" if sc["explicit"] else "flows"
    if isinstance(scenario, str) and scenario[:1] == "c" and scenario[1:].isdigit():
        return "design"
    raise ValueError(f"unknown scenario {scenario!r}: x<p>e, w<p>e (Stage 1), x<p>ed, w<p>ed (Stage 2), x<p>, w<p> (identity checks "
                     f"against campaign B) or c<p> (time-of-day design)")


def stage2_names():
    import c_networks as cn
    return set(cn.stage2_names())


def check_job(job, stage=1, identity=False):
    """Pure check of one job [arm, street, scenario, seed] against the grammar and the stage rules; returns the parsed arm"""
    arm, name, scenario, seed = job
    spec = parse_c(arm)
    kind = scenario_kind(scenario)
    sc = c_routes.parse_scenario(scenario)
    seed = int(seed)
    stage2_net = name in stage2_names()
    if kind == "design":
        if spec["family"] != "plain" or spec["kind"] not in ("fixed", "coord", "act"):
            raise ValueError(f"design scenarios {scenario} take plain plans only: {job}")
        if seed not in DESIGN_SEEDS:
            raise ValueError(f"design runs use seeds {DESIGN_SEEDS[0]}-{DESIGN_SEEDS[-1]}: {job}")
    elif kind == "flows" and (stage == 2 or not identity):    # checker 24, finding 0: production queues refuse flows; Stage 2 always
        raise ValueError(f"run-time flows {scenario} are for identity checks against campaign B only (Stage 1, --identity): {job}")
    if stage == 1:
        if stage2_net:
            raise ValueError(f"Stage-2 network in a Stage-1 list: {job}")
        if sc and sc["day"]:
            raise ValueError(f"day-factor scenarios are Stage 2's: {job}")
        if seed in FROZEN_SEEDS:
            raise ValueError(f"seeds 301-320 belong to Stage 2: {job}")
        if spec["family"] == "lookahead" and (spec["kind"] == "clair" or spec["kind"].startswith("range")):
            raise ValueError(f"isolated-signal arms belong to Stage 2: {job}")
    else:
        if not stage2_net:
            raise ValueError(f"not a Stage-2 network: {job}")
        if kind == "explicit" and not sc["day"]:
            raise ValueError(f"Stage 2 runs on x<p>ed / w<p>ed: {job}")
    return spec


def check_jobs(jobs, stage=1, identity=False):
    """Every job checked; returns counts by family. Raises at the first bad job"""
    counts = {}
    for j in jobs:
        spec = check_job(j, stage, identity)
        fam = "oracle" if spec["family"] == "lookahead" and spec["kind"].startswith("rollout") else spec["family"]
        counts[fam] = counts.get(fam, 0) + 1
    return counts


def is_oracle(arm):
    return arm.split("/")[0] in ("rollout", "rollout-min", "rollout-state")


# ---------------------------------------------------------------- routes (finding 16: no silent fallback)

def routes_c(condition, scenario, network, folder, seed, persons=False):
    """
    The vehicle route file of a run: c_routes.routes_for for explicit scenarios (with the seed), campaign_b.routes_for for x<p>/w<p>,
    c_tod.routes for c<p>; anything else raises. In Stage-2 confirm mode an explicit route file must match ROUTES.txt. persons=True adds
    the person file on N-p streets (c_pedestrians.route_files: "<vehicles>,<persons>").
    """
    kind = scenario_kind(scenario)
    if kind == "flows" and _STATE["stage"] == 2:   # no manifest exists for flows: Stage 2 runs explicit vehicles only (checker 24, finding 0)
        raise PermissionError(f"run-time flows {scenario} are not run in Stage 2 (x<p>ed / w<p>ed only)")
    if kind == "explicit":
        path = c_routes.routes_for(condition, scenario, network, folder, seed)
    elif kind == "flows":
        path = b.routes_for(condition, scenario, network, folder)
    else:
        import c_tod
        path = c_tod.routes(condition, scenario, network, folder, seed)
    if path is None or not os.path.exists(path):
        raise RuntimeError(f"no route file for {condition['network']} {scenario} {seed}")
    if _STATE["stage"] == 2 and _STATE["purpose"] == "confirm" and kind == "explicit" and condition["network"] in stage2_names():
        import c_networks as cn
        if not cn.route_matches(condition["network"], scenario, seed, path):
            raise PermissionError(f"route file of {condition['network']} {scenario} {seed} differs from stage2_networks/ROUTES.txt")
    if persons:
        import c_pedestrians as cp
        return cp.route_files(path, network, seed)
    return path


def vehicle_routes(condition, scenario, network, folder, seed):
    """routes_c without persons: the routes_fn that c_tod.run_tod / run_mpx / run_plain_routes take (they add the persons themselves)"""
    return routes_c(condition, scenario, network, folder, seed, persons=False)


# ---------------------------------------------------------------- guards (finding 11)

def guard(job):
    arm, name, scenario, seed = job
    import c_networks as cn
    seed = int(seed)
    confirmed = _STATE["stage"] == 2 and _STATE["purpose"] == "confirm" and _STATE.get("frozen_ok") is True
    if seed in FROZEN_SEEDS:
        if not os.path.exists(cn.FROZEN):
            raise PermissionError(f"seed {seed}: seeds 301-320 are closed until CAMPAIGN_C.md is frozen (stage2_networks/FROZEN.txt)")
        if not confirmed:
            raise PermissionError(f"seed {seed}: seeds 301-320 run only in a queue with --stage 2 --purpose confirm whose freeze check passed")
    stage2_net = name in stage2_names()
    if stage2_net and _STATE["stage"] != 2:
        raise PermissionError(f"{name} is a Stage-2 network: run it with --stage 2")
    if stage2_net and _STATE["purpose"] == "confirm" and not confirmed:   # confirm mode set without a passed check_frozen (checker 24, finding 1)
        raise PermissionError(f"{name}: confirm mode without a passed freeze check (campaign_c.configure sets frozen_ok)")
    if _STATE["stage"] == 2 and _STATE["purpose"] == "pilot" and seed not in PILOT_SEEDS:
        raise PermissionError(f"seed {seed}: pilot runs use seeds {PILOT_SEEDS}")


def jam_indicator(result):
    """The pilot's jam indicator, fixed before the pilot: SUMO teleports, or more than JAM_NOT_ENTERED_SHARE of the vehicles that should
    have started after the warm-up never entered"""
    st = result.get("statistics") or {}
    a = (result.get("after") or {}).get("all") or {}
    vehicles, entered = a.get("vehicles") or 0, a.get("entered") or 0
    return bool((st.get("teleports_total") or 0) > 0 or (vehicles and (vehicles - entered) / vehicles > JAM_NOT_ENTERED_SHARE))


def pilot_view(job, result):
    """Stage-2 pilot: the run's seconds only (plus the jam indicator of the one reference arm named by --jam-arm)"""
    if not (_STATE["stage"] == 2 and _STATE["purpose"] == "pilot"):
        return result
    out = {k: result.get(k) for k in ("arm", "condition", "scenario", "seed", "seconds")}
    if _STATE["jam_arm"] and job[0] == _STATE["jam_arm"]:
        out["jam"] = jam_indicator(result)
    return out


# ---------------------------------------------------------------- the run class

def make_run_class_c(network=None, kind="none"):
    """RunC -> pedestrians (N-p) -> isolated views (range, clair) -> Final (planners_cap.setup_run last)"""
    import c_isolated as ci
    import c_pedestrians as cp
    import planners_cap as pc
    cls = _run_c()
    if network is not None and cp.rules_of(network):
        cls = cp.make_run_class(cls)
    if ci.is_view_arm(kind):
        cls = ci.make_run_class(cls)

    class FinalRun(cls):
        def setup(self):
            super().setup()
            if self.cap_terms or self.selfcontrol:   # after the all-red is added: Capacity and sc_cfg carry it (finding 7)
                pc.setup_run(self)

    return FinalRun


def _run_c():
    from dataclasses import replace
    import numpy as np
    import network_sim as ns
    import planners as pl
    import planners_cap as pc
    import schedule_driven as sd
    RunB = b.make_run_class()

    class RunC(RunB):
        equipped_share, cap_terms, selfcontrol = None, None, None

        def start_sumo(self, tmp, gui=False, extra_args=None):
            more = self.forecaster.sumo_args() if hasattr(self.forecaster, "sumo_args") else []   # the rollout oracle, state mode
            return super().start_sumo(tmp, gui, (extra_args or []) + more)

        def setup(self):
            super().setup()
            if self.equipped_share is not None:   # connected vehicles: only the equipped ones are tracked (no subscription made yet)
                import c_connected
                self.vehicles = c_connected.ConnectedTable(self.equipped_share, self.seed)

        def _decide(self, light, green, spent):
            if self.pressure_rule or not self.options or self.rule is not None or self.controller in ("pressure", "policy") \
                    or (self.equipped_share is None and not self.cap_terms and not self.selfcontrol):
                return super()._decide(light, green, spent)          # campaign B's decision code, unchanged
            # a copy of campaign_b RunB._decide with the three Stage-1 changes (a), (b), (c)
            zone, groups, cfg = self.zones[light.tl], light.groups, self.corrected
            waiting = self.now < self.start_forecast
            if waiting:
                cfg = self.before
            sat = dict(self.saturations[light.tl])
            blocked = self.blocked(zone, light, green, spent)
            if any(blocked.values()):
                sat = {a: ns.BLOCKED_SATURATION if blocked.get(a) else sat[a] for a in sat}
                zone = {a: dict(z, queue=0, moving=0, cars=0) if blocked.get(a) else z for a, z in zone.items()}
            forecast = self.forecasts.get(light.tl)
            if self.controller == "teacher" and not waiting:
                if "a" in self.options:
                    queues, arrivals = pl.arrivals_from_positions(light, self.vehicles, cfg.horizon, self.network["speed"], weight=cfg.forecast_weight)
                else:
                    queues, arrivals = ns.tracked_profile(light, self.vehicles, cfg.horizon)
            elif self.controller in ns.FORECAST_CONTROLLERS and forecast is not None:
                queues, arrivals = pl.arrivals_from_zone(zone, light.zone_travel, cfg.horizon, forecast, cfg.forecast_weight, self._age if "a" in self.options else 0)
            else:
                queues, arrivals = pl.arrivals_from_zone(zone, light.zone_travel, cfg.horizon)
            if "p" in self.options and not waiting and self.equipped_share is not None:   # (a) connected vehicles
                import c_connected
                queues, arrivals = c_connected.profile(self, light, zone, cfg.horizon, forecast)
            elif "p" in self.options and not waiting:  # true positions on the link; later arrivals from the forecast
                queues, arrivals = pl.arrivals_from_positions(light, self.vehicles, cfg.horizon, self.network["speed"])
                for a in arrivals:
                    if forecast is not None:
                        rate = np.repeat(np.asarray(forecast[a], float) / ns.BIN_SECONDS, ns.BIN_SECONDS)[self._age:]
                        # rate[0] is now (the forecast's age is cut off). Zone entries sooner than the link's travel time (from the start
                        # of the approach link to the stop-line zone at the speed limit) are vehicles already on the link, counted above
                        # from their positions; the forecast adds only the later ones. Deviation 1 (experiments/CAMPAIGN_C_DEVIATIONS.md,
                        # 2026-12-20): the forecast began at the far loop's travel time minus the forecast's age, so the vehicles reaching
                        # the zone between that time and the link's travel time were counted twice
                        start = int(round(light.zone_travel[a]))
                        link_time = int(round(max(light.lengths[a] - light.zone_lengths[a], 0.0) / self.network["speed"]))
                        for s in range(start + link_time, min(cfg.horizon, start + len(rate))):
                            arrivals[a][s] += rate[s - start]
            if "q" in self.options and green is not None:
                queues = {a: q + (0.0 if blocked.get(a) else self.queue_behind(light, a)) for a, q in queues.items()}
            rates = None
            if "c" in self.options:
                rates = {a: (sum(r[0] for r in light.bins[a][-60:]) / (ns.BIN_SECONDS * min(len(light.bins[a]), 60)) if light.bins[a] else 0.0) for a in light.approaches}
            changes = []
            if ("S" in self.options or "Q" in self.options) and not waiting:
                decision = sd.decide(green, spent, self.with_spillback(zone, queues), arrivals, cfg, sat, groups, self.yellow, plan=changes, dynamics="Q" in self.options)
            else:                                                  # (b) P3 / P2 where set, else planners.decide with the same arguments
                held = getattr(self, "sc_cfg", None)
                if self.selfcontrol and held is not None and float(self.rules.min_green) > held.min_green:
                    self.sc_cfg = replace(held, min_green=float(self.rules.min_green))   # a pedestrian call raised the minimum green
                try:
                    decision = pc.policy_decide(self, light, green, spent, self.with_spillback(zone, queues), arrivals, cfg, sat, groups, changes, rates, waiting)
                finally:
                    if held is not None:
                        self.sc_cfg = held
            if green is not None and (cfg.levels or "S" in self.options or "Q" in self.options or (self.selfcontrol and not waiting)):   # (c)
                self.plans[light.tl] = {"time": self.now, "green": green, "spent": spent, "changes": changes}
            return decision

    return RunC


# ---------------------------------------------------------------- one run

def run_job(job, port=30000):
    """One run of any campaign-C arm (see the module text); returns campaign B's measures plus the fields listed there"""
    _ensure_types()
    guard(job)
    arm = job[0]
    if arm.startswith(("tod-", "mpx:", "fixed:", "coord:", "act:")):
        result = _run_standard(job, port)
    else:
        result = _run_lookahead(job, port)
    return pilot_view(job, result)


def _street(name):
    import generalization_arterial as ga
    import network_sim as ns
    condition = ga.CONDITIONS[name]
    return condition, ns.load_network(ga.network_folder(condition["network"]))


def _run_standard(job, port):
    import c_tod
    arm, name, scenario, seed = job
    spec = parse_c(arm)
    kind = scenario_kind(scenario)
    if spec["family"] == "tod":
        if kind == "design":
            raise ValueError(f"time-of-day plans run on demand scenarios, not {scenario}")
        return c_tod.run_tod(job, port, routes_fn=vehicle_routes)
    if spec["family"] == "mpx":
        if kind == "design":
            raise ValueError(f"max-pressure runs on demand scenarios, not {scenario}")
        return c_tod.run_mpx(job, port or 30000, routes_fn=vehicle_routes)
    if kind == "design":
        return c_tod.run_design(job)
    # fixed:, coord:, act: on demand scenarios: c_pedestrians.run_plain takes the route file; on streets without crossings it runs
    # standard.programme's programme with standard.run_plain's SUMO options (identity checked in gate B on flows)
    import c_pedestrians as cp
    condition, network = _street(name)
    warm = bool(c_routes.parse_scenario(scenario)["warm"])
    with tempfile.TemporaryDirectory(prefix="campaign_c_plain_", ignore_cleanup_errors=True) as tmp:
        vehicles = vehicle_routes(condition, scenario, network, tmp, seed)
        out = cp.run_plain(job, network, vehicles, warm=3600.0 if warm else b.WARM, end=7200.0 if warm else 3600.0)
        out["routes"] = c_routes.fingerprint(vehicles) if kind == "explicit" else None
    return out


def _run_lookahead(job, port):
    """campaign_b.run_job with the Stage-1/2 changes (review section 3)"""
    import numpy as np
    import c_connected
    import c_isolated as ci
    import c_oracle
    import c_pedestrians as cp
    import planners_cap as pc
    arm, name, scenario, seed = job
    spec, started, forecaster = parse_c(arm), time.time(), None
    kind = spec["kind"]
    sc_kind = scenario_kind(scenario)
    if sc_kind == "design":
        raise ValueError(f"look-ahead arms do not run on the design scenario {scenario}")
    condition, network = _street(name)
    bins_file = os.path.join(b.BINS, f"{condition['network']}_{int(100 * condition['turn'])}_{scenario}_{seed}.npy")
    share = c_connected.share(kind)
    if kind == "none" or kind.startswith("mp:") or ci.is_view_arm(kind):
        controller = "optimizer"
    else:
        controller = "visu"
        path = c.MODEL_FILE if kind == "compact" else c.trained_model(kind)
        if path:
            if path not in c._models:
                from forecasters import VisuArterialForecaster
                c._models[path] = VisuArterialForecaster(path)
            forecaster = c._models[path]
        elif kind in ("shared", "truth", "projection1s"):
            import shared_plans
            forecaster = {"shared": shared_plans.Shared, "truth": shared_plans.Shared, "projection1s": shared_plans.Projection1s}[kind]()
        elif share is not None:
            import shared_plans
            forecaster = shared_plans.Shared()
        elif c_oracle.is_rollout(kind):
            forecaster = c_oracle.make(kind)
        else:
            raise ValueError(f"no forecaster for {kind!r}")
    sc = c_routes.parse_scenario(scenario)
    warm = bool(sc["warm"])
    cls = make_run_class_c(network, kind)
    with tempfile.TemporaryDirectory(prefix="campaign_c_", ignore_cleanup_errors=True) as tmp:
        vehicles = vehicle_routes(condition, scenario, network, tmp, seed)
        route_file = cp.route_files(vehicles, network, seed) if cp.rules_of(network) else vehicles
        run = cls(controller, "heavy", seed, end=7200.0 if warm else 3600.0, network=network, forecaster=forecaster, with_baselines=False, port=port,
                  sensors=condition["sensors"], check=False, route_file=route_file, base_program="0")
        run.turn_share = condition["turn"]
        if spec["max_green"]:   # Stage 0: the same rules with another maximum green, for the planner and the actuator alike
            from dataclasses import replace as _replace
            run.rules = _replace(run.rules, max_green=float(spec["max_green"]))
            for _attr in ("look", "fallback_look", "teacher_look"):
                if hasattr(run, _attr):
                    setattr(run, _attr, _replace(getattr(run, _attr), max_green=float(spec["max_green"])))
        if warm:
            run.warm = run.start_forecast = 3600.0
        if kind.startswith("mp:"):
            interval, count = kind[3:].split("-"); run.pressure_rule = (int(interval), count)
        run.options, run.horizon, run.weight = spec["options"] + ("p" if kind == "truth" else ""), spec["horizon"] or 25, 1.0 if spec["weight"] is None else spec["weight"]
        if share is not None:   # the arm truth with only a share of the vehicles tracked
            run.options += "p"
            run.equipped_share = share
        run.cap_terms, run.selfcontrol = spec["cap_terms"], spec["selfcontrol"]
        if spec["horizon"] is not None and not spec["options"]:
            from dataclasses import replace
            run.look = replace(run.look, horizon=spec["horizon"])
            if spec["weight"] is not None:
                run.look = replace(run.look, forecast_weight=spec["weight"])
        if ci.is_view_arm(kind):
            ci.configure(run, kind, vehicles)
        try:
            result = run.run()
        finally:
            if c_oracle.is_rollout(kind):
                forecaster.close()
        oracle_stats = forecaster.stats() if c_oracle.is_rollout(kind) else None
        routes_sha = c_routes.fingerprint(vehicles) if sc_kind == "explicit" else None
    if kind == "none" and not os.path.exists(bins_file) and not (_STATE["stage"] == 2 and _STATE["purpose"] == "pilot"):
        os.makedirs(b.BINS, exist_ok=True)
        x = np.asarray([[row[0] for row in light.bins[a]] for light in run.lights for a in light.approaches], dtype=np.float32)
        tmp = f"{bins_file}.{os.getpid()}.npy"; np.save(tmp, x); os.replace(tmp, bins_file)
    extra = {}
    if getattr(run, "sc_state", None):   # P3: decisions by regime, summed over the signals
        extra["selfcontrol"] = {k: sum(s.counts[k] for s in run.sc_state.values()) for k in ("decisions", "stabilising", "joins", "switch_opt", "switch_stab", "forced")}
    if isinstance(run.forecaster, pc.SharedCapped):   # P2 with B: forecasts changed by the storage cap
        extra["storage_cap_bound"] = run.forecaster.capped
    if getattr(run, "ped_book", None) is not None:
        extra["pedestrians"], extra["persons"] = run.ped_summary(), getattr(run, "persons_after", None)
    return dict({"arm": arm, "condition": name, "scenario": scenario, "seed": seed, "wait": result["wait"], "wait_after": run.wait_after, "after": run.after,
                 "statistics": run.statistics, "forecast_error": run.forecast_error(), "saturation": run.saturation_degree(), "check_off": result["check_off"],
                 "greens": len(run.green_durations), "green_max": max(run.green_durations, default=None),
                 "green_mean": round(sum(run.green_durations) / len(run.green_durations), 2) if run.green_durations else None,
                 "green_min": round(min(run.green_durations), 1) if run.green_durations else None,
                 "seconds": round(time.time() - started, 1), "finished": round(time.time()), "oracle": oracle_stats, "routes": routes_sha}, **extra)


# ---------------------------------------------------------------- the queue

def key(job):
    return "|".join(map(str, job))


def run_queue(jobs, workers, path, stage=1, purpose=None, fresh=False, campaign_c_md=None, jam_arm=None):
    """campaign_b.run_queue with init() as the initializer. fresh: a new worker process for every run (max_tasks_per_child=1), required
    for job files with oracle arms (minor 21: a worker that started other threads before a fork could deadlock the forked rollout)"""
    oracle = [j for j in jobs if is_oracle(j[0])]
    if oracle and len(oracle) != len(jobs):
        raise SystemExit("oracle arms run in their own job file (fresh workers); split the file (jobs_stage1.py writes them apart)")
    if oracle and not fresh:
        print("oracle job file: fresh workers (max_tasks_per_child=1)", flush=True)
        fresh = True
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line); done.add(key((r["arm"], r["condition"], r["scenario"], r["seed"])))
            except json.JSONDecodeError:
                pass
    todo = [tuple(j) for j in jobs if key(j) not in done]
    todo = [j for j in todo if j[0].startswith("none")] + [j for j in todo if not j[0].startswith("none")]  # they record the arrivals others replay
    first = sum(j[0].startswith("none") for j in todo)
    print(f"{len(todo)} of {len(jobs)} runs to do on {workers} workers (stage {stage}{', ' + purpose if purpose else ''}{', fresh workers' if fresh else ''})", flush=True)
    begun, n, number, failed = time.time(), 0, 0, {}
    for part in (todo[:first], todo[first:]):
        part = list(part)
        while part:
            pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=init,
                                       initargs=(stage, purpose, campaign_c_md, jam_arm), max_tasks_per_child=1 if fresh else 25)
            running = {}
            try:
                while part or running:
                    while part and len(running) < 2 * workers:
                        j = part.pop(0); running[pool.submit(run_job, j, 30000 + number % 20000)] = j; number += 1
                    for f in wait(running, timeout=60, return_when=FIRST_COMPLETED)[0]:
                        j = running.pop(f)
                        try:
                            r = f.result()
                        except BrokenProcessPool:
                            running[f] = j; raise
                        except PermissionError as error:   # a guard: never retried
                            failed[j] = 99
                            print(f"  refused {key(j)}: {error}", flush=True)
                            continue
                        except Exception as error:
                            failed[j] = failed.get(j, 0) + 1
                            print(f"  failed ({failed[j]}) {key(j)}: {type(error).__name__}: {error}", flush=True)
                            if failed[j] < 3:
                                part.append(j)
                            continue
                        with open(path, "a", encoding="utf-8") as out:
                            out.write(json.dumps(r) + "\n"); out.flush()
                        n += 1
                        if n % 50 == 0 or n == len(todo):
                            print(f"  {n}/{len(todo)} runs, {time.time() - begun:.0f} s, about {(time.time() - begun) / n * (len(todo) - n) / 60:.0f} min left", flush=True)
            except BrokenProcessPool:
                lost = list(running.values())
                for j in lost:
                    failed[j] = failed.get(j, 0) + 1
                print(f"  a worker died; {len(lost)} runs go back", flush=True); part = [j for j in lost if failed[j] < 4] + part
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
    refused = sum(1 for v in failed.values() if v == 99)
    print(f"DONE {n} runs in {time.time() - begun:.0f} s" + (f"; {refused} refused by a guard" if refused else ""), flush=True)
    return n


def main(argv=None):
    p = argparse.ArgumentParser(description="Campaign C runner (Stage 1 and Stage 2)")
    p.add_argument("--file", help="results/campaign/<file>.jsonl")
    p.add_argument("--jobs", help="job file: [[arm, street, scenario, seed], ...]")
    p.add_argument("--workers", type=int, default=56)
    p.add_argument("--stage", type=int, default=1, choices=(1, 2))
    p.add_argument("--purpose", choices=("pilot", "confirm"))
    p.add_argument("--fresh", action="store_true", help="a new worker for every run (oracle job files)")
    p.add_argument("--campaign-c", help="CAMPAIGN_C.md (Stage-2 confirm mode; or $CAMPAIGN_C_MD)")
    p.add_argument("--jam-arm", help="Stage-2 pilot: the reference arm whose jam indicator is written")
    p.add_argument("--check", action="store_true", help="parse every job, run nothing")
    p.add_argument("--identity", action="store_true", help="allow campaign B's flow scenarios x<p>, w<p> (identity checks against campaign B; "
                                                            "Stage 1 only; production queues leave it out and refuse flows)")
    p.add_argument("--tod-design", action="store_true", help="the time-of-day design procedure (c_tod.tune) on --streets")
    p.add_argument("--streets", nargs="+")
    a = p.parse_args(argv)
    if a.stage == 2 and not a.purpose and not a.check:
        p.error("--stage 2 needs --purpose pilot or confirm")
    if a.check:
        jobs = json.load(open(a.jobs))
        counts = check_jobs(jobs, a.stage, a.identity)
        print(f"{a.jobs}: {len(jobs)} jobs, all valid for stage {a.stage}: {counts}")
        return 0
    if a.stage == 2:
        import c_networks as cn
        if a.purpose == "confirm" or (a.purpose == "pilot" and not PILOT_BEFORE_FREEZE):
            cn.check_frozen(a.campaign_c)        # fail here, before any worker starts
        if a.purpose == "confirm":
            check_values(read_values(a.campaign_c))
    if a.tod_design:
        import c_tod
        if not a.streets:
            p.error("--tod-design needs --streets")
        if a.stage == 2 and a.purpose != "confirm":
            p.error("the Stage-2 time-of-day design runs only after the freeze (--purpose confirm)")
        os.makedirs(c.OUT_DIR, exist_ok=True)
        configure(a.stage, a.purpose, a.campaign_c, None)     # this process reads the Stage-2 network.json files too
        name = a.file or ("tod_design_stage2" if a.stage == 2 else "tod_design")
        c_tod.tune(a.streets, list(DESIGN_SEEDS), a.workers, os.path.join(c.OUT_DIR, f"{name}.jsonl"), initializer=init,
                   initargs=(a.stage, a.purpose, a.campaign_c, None))
        return 0
    if not (a.file and a.jobs):
        p.error("--file and --jobs are needed")
    jobs = json.load(open(a.jobs))
    check_jobs(jobs, a.stage, identity=a.identity)           # fail before the pool starts; flows only with --identity (checker 24, finding 0)
    os.makedirs(c.OUT_DIR, exist_ok=True)
    run_queue(jobs, a.workers, os.path.join(c.OUT_DIR, f"{a.file}.jsonl"), a.stage, a.purpose, a.fresh, a.campaign_c, a.jam_arm)
    return 0


if __name__ == "__main__":
    sys.exit(main())

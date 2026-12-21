"""
Stage-1 job lists (experiments/STAGE1.md), with the exact arm names that cloud_integration/campaign_c.py accepts (every arm written is
checked by campaign_c.check_job before a file is written). Rewritten 2026-12-18 by the integrator (review findings 1, 3, 8, 9 and the
integration plan). Nothing here runs a simulation.

    python jobs_stage1.py tune  <out> [settings.json]            tuning, round 1 (no settings: reference, P1, P3, P4; the oracle apart)
                                                                 or round 2 (with P1 picked: P2's terms on each arm's P1 setting)
    python jobs_stage1.py pick  <settings.json> <tune .jsonl> ...  the setting of every (policy, information) by the Study-1 rule
    python jobs_stage1.py test  <out> <settings.json>             test jobs (seeds 401-410, 7 streets, 5 levels), layout_stage1.json
    python jobs_stage1.py standard <out> --plans <standard_plans.json> [--best <tod_design_best.json>]
                                                                 standard control through c_tod.py on the explicit-vehicle scenarios:
                                                                 time-of-day test and pilot, cross-level, known-demand, max-pressure re-check
    python jobs_stage1.py smoke <out> [settings.json]             one run of every distinct ready arm (base, x100e, seed 104)
    python jobs_stage1.py smokecheck <smoke .jsonl> ... <smoke job file> ...   finished, caps respected, /g70 used, one route file per
                                                                 seed; give every results file and both job files (smoke_stage1.json,
                                                                 smoke_stage1_oracle.json); exit code 1 if the smoke check fails
    python jobs_stage1.py count [settings.json]                   run counts and machine hours from the measured speeds
  option --code <cloud_integration folder> (default $CLOUD_INTEGRATION, else ../../../RD2002-exp/cloud_integration from the workstation's
  paper-orchestra-run, else a sibling cloud_integration folder)

A job is [arm, street, scenario, seed]. Runner:  python cloud_integration/campaign_c.py --file <name> --jobs <file> --workers 56
Files whose name contains "oracle" hold only rollout-oracle arms: campaign_c runs them with fresh workers (max_tasks_per_child=1).

Scenarios: x<p>e (explicit vehicles, c_routes.py; review finding 1): scen("x55") = "x55e". The layout keeps the level names x40..x100;
stats_c.read normalises every run's scenario to its level.

Tuning rule (campaign B's): every candidate setting runs on the 4 tuning streets x 5 levels x seeds 101-103 (60 runs); the one with the
lowest mean of delay / delay of REFERENCE (same street, level, seed, on the same expanded route files) is chosen for all streets and levels.
P2 (b2_policies.md section 7): per arm, its P1 setting plus the terms switching {-, L3, K0.5, K1} x end cost {-, E20, E60} x storage
{-, B} (B for shared and truth only); the all-off setting is the P1 arm itself (its round-1 runs count); values within P2_TIE_POINTS of
the best are tied and the setting with fewer terms wins (then the lower mean).
"""
import itertools
import json
import os
import re
import sys

LEVELS = ["x40", "x55", "x70", "x85", "x100"]
SCENARIO_SUFFIX = "e"               # explicit vehicles (c_routes.py); every arm of a seed gets the same vehicles
STREETS = ["base", "short", "long", "slow", "fast", "mixed", "six"]      # campaign B; short, mixed and six were never used for tuning
TUNE_STREETS = ["base", "long", "slow", "fast"]
TEST_SEEDS, TUNE_SEEDS, SMOKE_SEED = list(range(401, 411)), [101, 102, 103], 104
P1_GREEN = 70                       # Stage 0, rule 1
REFERENCE = "none/h25/w1/aydt2"     # P0 without a forecast (campaign B); reference of the tuning rule and of points
HC = (("h25", 2), ("h40", 3), ("h60", 4))     # horizon and the most changes of light, as in campaign B
WEIGHTS = ("0.5", "0.7", "1")
ORACLE_KIND = "rollout"             # c_oracle.py (review finding 3); the layout's information key stays "oracle"
ORACLE_RULE = "max"                 # default awaiting the lead author: beyond the plan, greens run to the maximum (rollout); "min" = rollout-min
P2_ARMS = ("none", "shared", "compact", "truth")
P2_TERMS = {"switch": ("", "L3", "K0.5", "K1"), "end": ("", "E20", "E60"), "storage": ("", "B")}   # b2_policies.md section 7
P2_STORAGE_ARMS = ("shared", "truth")
P2_TIE_POINTS = 1.0                 # b2's rule: within 1 point of the best = tied, fewer terms wins
P2_ORACLE_TERMS_FROM = "truth"      # default awaiting the lead author: P2's oracle = P1's oracle + the switching and end terms chosen for P2 truth
P3_T, P3_HORIZON = (60, 90, 120), "h60"      # b2: T in {60, 90, 120} s (T_max = 1.5 T), horizon 60 s; none and truth at weight 1
ROTATED = ("nolink", "general")     # review finding 9: model seed k = (run seed - first seed) mod MODELS, one model per seed
MODELS = 5
NOLINK_TUNING_MODEL = 0             # default awaiting the lead author: P1's nolink setting is tuned on nolink_s0 (seeds 101-103)
GENERAL_POLICIES = ("P0",)          # default awaiting the lead author: the matched with-link arm general_s<k> runs under P0 only (350 runs)

# speeds measured on the rented machine (AMD EPYC 7V13, 64 threads, USD 0.62/h)
LOOK_BELOW_PER_HOUR = 11_000        # campaign B: 4,550 one-hour look-ahead runs in 1,447 s with 38 workers (40-100%, 12 worker-s per run)
LOOK_NEAR_PER_HOUR = 816 / (4 / 60)  # Stage 0: 816 runs at 85-120% in about 4 minutes with 56 workers (16.7 worker-s per run) = 12,240/h
SHORT_PER_HOUR, RENTAL_FACTOR, USD_PER_HOUR = 62_000, 1.5, 0.62
MULTIPLIER = {"oracle": (13, 30), "P2": (1.0, 1.5), "P3": (1.0, 1.5)}   # estimates (plan); the timing pilot measures the oracle
ORACLE_BUILDER_ESTIMATE = (2, 7)    # c_oracle.py's own estimate in fork mode (b1_oracle.md), printed beside
PILOT_RUNS = 600                    # plan's allowance for pilots and machine tests

SHORT_RUNS = {   # standard control (c_tod.py counts with config/standard_plans.json, 2026-12-18); plain SUMO runs unless stated
    "time-of-day design, c55 and c85, seeds 101-105, successive halving": 11_042,
    "time-of-day development pilot (seeds 101-103)": 210,
    "time-of-day test, 2 kinds x 350": 700,
    "cross-level test of campaign B's plans (distinct simulations)": 2_480,
    "known-demand plans on the test seeds (fixed and coordinated)": 700,
}
MP_RECHECK_RUNS = 3_000             # one-hour TraCI runs of the max-pressure run class: counted with the look-ahead runs


# ---------------------------------------------------------------- the code folder (campaign_c, c_tod)

def code_folder(argv=()):
    args = list(argv)
    if "--code" in args:
        return args[args.index("--code") + 1]
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.environ.get("CLOUD_INTEGRATION"), os.path.join(here, "..", "..", "..", "..", "RD2002-exp", "cloud_integration"),
                 os.path.join(here, "..", "cloud_integration"), os.path.join(here, "cloud_integration")):
        if path and os.path.isfile(os.path.join(path, "campaign_c.py")):
            return os.path.abspath(path)
    return None


def _code(argv=()):
    folder = code_folder(argv)
    if folder is None:
        raise SystemExit("cloud_integration (campaign_c.py) not found: give --code <folder> or set CLOUD_INTEGRATION")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import campaign_c
    return campaign_c


# ---------------------------------------------------------------- arm names (pure)

def scen(level, suffix=SCENARIO_SUFFIX):
    """'x55' -> 'x55e' (review finding 1)"""
    return f"x{level[1:]}{suffix}"


def arm_name(kind, h, w, options, g=P1_GREEN):
    return f"{kind}/{h}/w{w}/{options}" + (f"/g{g}" if g else "")


def parts_of(arm):
    """'none/h40/w1/aydt3K1/g70' -> ('none', 'h40', '1', 'aydt3K1', 70)"""
    p = arm.split("/")
    g = next((int(x[1:]) for x in p[1:] if x[0] == "g" and x[1:].isdigit()), None)
    return p[0], p[1], p[2][1:], p[3], g


def with_kind(arm, kind, g="same"):
    p = arm.split("/"); p[0] = kind
    if g != "same":
        p = [x for x in p if not (x[0] == "g" and x[1:].isdigit())] + ([f"g{g}"] if g else [])
    return "/".join(p)


def model_kind(base, seed, first):
    return f"{base}_s{(int(seed) - first) % MODELS}"


def label_of(arm):
    """the rotated arm's label: 'nolink_s3/h40/w1/aydt3' -> 'nolink/h40/w1/aydt3' (stats_c.relabel does the same to the runs)"""
    k = arm.split("/")[0]
    m = re.fullmatch(r"(nolink|general)_s\d+", k)
    return with_kind(arm, m.group(1)) if m else arm


def p1_candidates(kind, n, opts="aydt"):
    ws = WEIGHTS if n == 9 else ("1",)
    if opts == "aydt":
        return [arm_name(kind, h, w, f"aydt{c}") for h, c in HC for w in ws]
    return [arm_name(kind, h, w, opts) for h, _ in HC for w in ws]


def p3_candidates(kind, n):
    ws = WEIGHTS if n == 9 else ("1",)
    return [arm_name(kind, P3_HORIZON, w, f"aydX{t}") for t in P3_T for w in ws]


def p2_terms(info):
    """the P2 term strings of an arm, the all-off setting first"""
    storage = P2_TERMS["storage"] if info in P2_STORAGE_ARMS else ("",)
    return ["".join(t) for t in itertools.product(P2_TERMS["switch"], P2_TERMS["end"], storage)]


def term_count(extra):
    return len(re.findall(r"[LKEB]", extra))


def add_terms(arm, extra, drop_storage=False):
    if drop_storage:
        extra = re.sub(r"B(\d+(\.\d+)?)?", "", extra)
    kind, h, w, opts, g = parts_of(arm)
    return arm_name(kind, h, w, opts + extra, g)


def terms_of(p2_arm, p1_arm):
    """the P2 letters added to a P1 arm"""
    o2, o1 = parts_of(p2_arm)[3], parts_of(p1_arm)[3]
    return o2[len(o1):] if o2.startswith(o1) else None


# ---------------------------------------------------------------- the specification of every (policy, information)

def fixed(arm):
    return {"how": "fixed", "arm": arm}


def tuned(kind, n, family="P1", rotate=False):
    return {"how": "tuned", "kind": kind, "n": n, "family": family, "rotate": rotate}


def follows(source, kind, g="same", rotate=False, extra_from=None):
    """another (policy, information)'s chosen setting with this kind (and another maximum green when g is not "same"); extra_from: add the
    P2 terms chosen for that (policy, information), without B"""
    return {"how": "follows", "source": source, "kind": kind, "g": g, "rotate": rotate, "extra_from": extra_from}


def p2(info):
    return {"how": "p2", "info": info}


SPEC = {
    "P0": {   # the Study-1 controller: 50-s maximum green and campaign-B settings; new information arms take existing settings
        "none": fixed(REFERENCE),
        "projection1s": fixed("projection1s/h60/w0.5/aydt4"),     # run in campaign B with the projection's setting
        "shared": fixed("shared/h60/w0.5/aydt4"),
        "compact": fixed("compact/h40/w1/aydt3"),
        "nolink": follows(("P0", "compact"), "nolink", rotate=True),     # the transformer's setting; models rotated over the seeds
        "general": follows(("P0", "compact"), "general", rotate=True),   # the matched with-link arm: general - nolink = the link's value
        "cv10": follows(("P0", "truth"), "cv10"),
        "cv25": follows(("P0", "truth"), "cv25"),
        "cv50": follows(("P0", "truth"), "cv50"),
        "truth": fixed("truth/h40/w1/aydt3"),
        "oracle": follows(("P1", "oracle"), ORACLE_KIND, g=None),       # P1's oracle setting without /g70
    },
    "P1": {   # the same search with Stage 0's maximum green (70 s), settings re-chosen by the Study-1 rule
        "none": tuned("none", 3),
        "projection1s": tuned("projection1s", 9),
        "shared": tuned("shared", 9),
        "compact": tuned("compact", 9),
        "nolink": tuned("nolink", 9, rotate=True),                 # tuned on nolink_s<NOLINK_TUNING_MODEL>, test arms rotated
        "cv25": follows(("P1", "truth"), "cv25"),
        "truth": tuned("truth", 3),
        "oracle": tuned(ORACLE_KIND if ORACLE_RULE == "max" else f"{ORACLE_KIND}-min", 3),
    },
    "P2": dict({i: p2(i) for i in P2_ARMS},
               oracle=follows(("P1", "oracle"), ORACLE_KIND, extra_from=("P2", P2_ORACLE_TERMS_FROM))),
    "P3": {i: tuned(i, 3 if i in ("none", "truth") else 9, family="P3") for i in ("none", "projection1s", "shared", "compact", "truth")},
    "P4": {i: tuned(i, 3 if i in ("none", "truth") else 9, family="P4") for i in ("none", "projection1s", "shared", "compact", "truth")},
}
if "P0" not in GENERAL_POLICIES:
    SPEC["P0"].pop("general")
SENSITIVITY = {k: f"{k}/h60/w0.7/aydt4" for k in ("projection1s", "shared", "compact")}     # one common setting under P0
FORECASTS = ["projection1s", "shared", "compact", "nolink", "general", "cv10", "cv25", "cv50", "truth"]   # the arms the oracle must dominate
STANDARD = {"tod_fixed": "tod-fixed", "tod_coord": "tod-coord", "known_fixed": "fixed", "known_coord": "coord"}
# s of green lost per cycle: 2 x (yellow + start-up loss - yellow used), from network.json and campaign_b.DISCHARGE
LOST_PER_CYCLE = {"base": 7.38, "short": 7.38, "long": 7.38, "slow": 5.92, "fast": 12.86, "mixed": 5.82, "six": 7.38}


def candidates(policy, info, settings=None):
    """the candidate arms of a tuned group ([] if it is not tuned, or its round-2 source is not chosen yet). P2: the all-off setting
    (the P1 arm) first"""
    spec = SPEC[policy][info]
    if spec["how"] == "tuned":
        kind = f"{spec['kind']}_s{NOLINK_TUNING_MODEL}" if spec["rotate"] else spec["kind"]
        if spec["family"] == "P3":
            return p3_candidates(kind, spec["n"])
        if spec["family"] == "P4":
            return p1_candidates(kind, spec["n"], opts="aydQ")
        return p1_candidates(kind, spec["n"])
    if spec["how"] == "p2":
        base = (settings or {}).get(f"P1|{info}", {}).get("arm")
        return [add_terms(base, t) for t in p2_terms(info)] if base else []
    return []


def round_of(policy, info):
    return 2 if SPEC[policy][info]["how"] == "p2" else 1


def resolve(policy, info, settings):
    """(label arm or placeholder, ready, reason). The label of a rotated arm has the kind without _s<k>"""
    spec, key = SPEC[policy][info], f"{policy}|{info}"
    if spec["how"] == "fixed":
        return spec["arm"], True, None
    if spec["how"] in ("tuned", "p2"):
        a = (settings or {}).get(key, {}).get("arm")
        if not a:
            why = "setting not chosen yet (tune, run, pick)" if spec["how"] == "tuned" else "P2: round 2 after P1's picks (tune with settings.json)"
            return f"TUNE:{key}", False, why
        return label_of(a), True, None
    src, ready, why = resolve(*spec["source"], settings)
    if not ready:
        return f"TUNE:{key}", False, f"follows {spec['source']}: {why}"
    a = with_kind(src, spec["kind"], spec["g"])
    if spec["extra_from"]:
        p2a = (settings or {}).get("|".join(spec["extra_from"]), {}).get("arm")
        p1a = (settings or {}).get(f"P1|{spec['extra_from'][1]}", {}).get("arm")
        if not (p2a and p1a):
            return f"TUNE:{key}", False, f"waits for the P2 terms of {spec['extra_from']}"
        a = add_terms(a, terms_of(p2a, p1a) or "", drop_storage=True)
    return a, True, None


def rotated(policy, info):
    spec = SPEC[policy][info]
    return bool(spec.get("rotate"))


def arm_for_seed(label, policy, info, seed, first):
    """the job's arm: for a rotated information the model of this seed"""
    if not rotated(policy, info):
        return label
    return with_kind(label, model_kind(label.split("/")[0], seed, first))


def grid(arms, streets, levels, seeds):
    return [[a, s, scen(l), k] for k in seeds for a in arms for s in streets for l in levels]


def oracle_split(jobs):
    o = [j for j in jobs if j[0].split("/")[0].startswith(ORACLE_KIND)]
    return [j for j in jobs if j not in o], o


# ---------------------------------------------------------------- tuning

def tune_jobs(settings=None):
    """round 1 (no P1 picks yet): reference + P1 + P3 + P4 candidates; round 2 (P1 picked): P2's candidates without the all-off ones (their
    runs exist). Returns (jobs, arms, pending)"""
    settings = settings or {}
    p1_done = all(f"P1|{i}" in settings for i in P2_ARMS)
    arms, pending = [], []
    if not p1_done:
        arms.append(REFERENCE)
        for p, d in SPEC.items():
            for i in d:
                if round_of(p, i) == 1:
                    arms += candidates(p, i, settings)
                else:
                    pending.append({"policy": p, "info": i, "settings": len(p2_terms(i)) - 1, "runs": 60 * (len(p2_terms(i)) - 1),
                                    "reason": "round 2: after P1's picks"})
    else:
        for i in P2_ARMS:
            arms += candidates("P2", i, settings)[1:]
    arms = list(dict.fromkeys(arms))
    return grid(arms, TUNE_STREETS, LEVELS, TUNE_SEEDS), arms, pending


def pick(tune_files, out):
    """Study-1 rule on the tuning runs (runs normalised to levels, so x55e runs count as x55); only candidates with all 60 runs count"""
    import numpy as np
    runs = {}
    for f in tune_files:
        for line in open(f, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                level = re.sub(r"^x(\d+)e$", r"x\1", r["scenario"])
                runs[(r["arm"], r["condition"], level, r["seed"])] = r["after"]["all"]["delay"]
    ref = {k[1:]: v for k, v in runs.items() if k[0] == REFERENCE}
    settings = json.load(open(out)) if os.path.exists(out) else {}
    full_n = len(TUNE_STREETS) * len(LEVELS) * len(TUNE_SEEDS)
    for p, d in SPEC.items():
        for i in d:
            c = candidates(p, i, settings)
            if not c:
                continue
            have = {a: {k[1:] for k in runs if k[0] == a} & set(ref) for a in c}
            full = [a for a in c if len(have[a]) >= full_n]
            if not full or (SPEC[p][i]["how"] == "p2" and c[0] not in full):
                continue
            common = set.intersection(*[have[a] for a in full])
            score = {a: float(np.mean([runs[(a, *k)] / ref[k] for k in common])) for a in full}
            best = min(score, key=score.get)
            if SPEC[p][i]["how"] == "p2":     # within P2_TIE_POINTS of the best: fewer terms wins, then the lower mean
                tied = [a for a in full if 100 * (score[a] - score[best]) <= P2_TIE_POINTS]
                best = min(tied, key=lambda a: (term_count(terms_of(a, c[0]) or ""), score[a]))
            settings[f"{p}|{i}"] = {"arm": best, "score": score[best], "runs": len(common), "candidates": len(c), "complete": len(full), "all": score}
            print(f"{p}|{i}: {best}  (mean delay / reference {score[best]:.4f}, {len(full)} of {len(c)} candidates complete, {len(common)} runs)")
    json.dump(settings, open(out, "w"), indent=1)
    return settings


# ---------------------------------------------------------------- test runs and the layout

def layout(settings):
    pol = {p: {i: resolve(p, i, settings)[0] for i in d} for p, d in SPEC.items()}
    return {"streets": STREETS, "levels": LEVELS, "scenario_suffix": SCENARIO_SUFFIX, "reference": REFERENCE, "base": "P0", "policies": pol,
            "forecasts": FORECASTS, "sensitivity": SENSITIVITY, "standard": STANDARD, "standard_best": None, "signals": {"six": 6},
            "lost_per_cycle": LOST_PER_CYCLE, "test_seeds": TEST_SEEDS, "p1_max_green": P1_GREEN,
            "rotation": {k: {"models": MODELS, "first_seed": TEST_SEEDS[0], "label": f"{k}/<setting>"} for k in ROTATED}}


def test_jobs(settings):
    """{part: jobs} (oracle arms in their own parts) and the pending list; a job appears once over all parts"""
    parts, pending, seen = {}, [], set()
    for p, d in SPEC.items():
        jobs = []
        for i in d:
            a, ok, why = resolve(p, i, settings)
            if not ok:
                pending.append({"policy": p, "info": i, "placeholder": a, "runs": len(STREETS) * len(LEVELS) * len(TEST_SEEDS), "reason": why})
                continue
            for k in TEST_SEEDS:
                arm = arm_for_seed(a, p, i, k, TEST_SEEDS[0])
                jobs += [[arm, s, scen(l), k] for s in STREETS for l in LEVELS]
        jobs = [j for j in jobs if tuple(j) not in seen and not seen.add(tuple(j))]
        plain, oracle = oracle_split(jobs)
        parts[p.lower()] = plain
        if oracle:
            parts[p.lower() + "_oracle"] = oracle
    common = [j for j in grid(list(SENSITIVITY.values()), STREETS, LEVELS, TEST_SEEDS) if tuple(j) not in seen]
    parts["p0_common_setting"] = common
    return parts, pending


def smoke_jobs(settings):
    """one run of every distinct ready arm (test arms with every rotated model, tuning candidates, common setting) on the reference street
    at 100%, development seed 104 (not used by the tuning)"""
    arms = set(tune_jobs(settings)[1]) | set(SENSITIVITY.values())
    for p, d in SPEC.items():
        for i in d:
            a, ok, _ = resolve(p, i, settings)
            if ok:
                arms |= {arm_for_seed(a, p, i, TEST_SEEDS[0] + k, TEST_SEEDS[0]) for k in range(MODELS if rotated(p, i) else 1)}
    return oracle_split([[a, "base", scen("x100"), SMOKE_SEED] for a in sorted(arms)])


def smoke_check(paths, jobs):
    """every smoke job finished; the maximum green respected (50 s, or the /g value); /g70 arms used a green above 50 s at least once; every
    run of the seed carries the same route file (routes SHA-256: the same vehicles in every arm). paths: one results .jsonl or several;
    jobs: the jobs of every smoke job file (smoke_stage1.json and smoke_stage1_oracle.json together, so the oracle arms are checked too)"""
    done = {}
    for path in [paths] if isinstance(paths, str) else paths:
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line); done[r["arm"]] = r
    bad = []
    for a, *_ in jobs:
        r = done.get(a)
        if r is None:
            bad.append(f"missing: {a}"); continue
        cap = next((int(q[1:]) for q in a.split("/") if q[0] == "g" and q[1:].isdigit()), 50)
        if r.get("green_max") is not None and r["green_max"] > cap + 1.0:
            bad.append(f"green {r['green_max']} s above the cap {cap} s: {a}")
        if not (0 < r["after"]["all"]["delay"] < 1000):
            bad.append(f"implausible delay {r['after']['all']['delay']}: {a}")
        if not r.get("routes"):
            bad.append(f"no route fingerprint (not an explicit-vehicle run?): {a}")
    shas = {r.get("routes") for a, *_ in jobs for r in [done.get(a)] if r}
    if len(shas) > 1:
        bad.append(f"{len(shas)} different route files on one street, level and seed (the arms are not paired)")
    longer = [a for a, *_ in jobs if a.endswith(f"/g{P1_GREEN}") and done.get(a, {}).get("green_max") and done[a]["green_max"] > 50.5]
    print(f"{len(done)} of {len(jobs)} smoke runs found; {len(longer)} arms with /g{P1_GREEN} held a green above 50 s")
    for x in bad:
        print("  BAD", x)
    ok = not bad and bool(longer)
    print("SMOKE PASSED" if ok else "SMOKE FAILED (or no /g70 arm used a green above 50 s: look at the runs)")
    return ok


# ---------------------------------------------------------------- standard control (c_tod.py on explicit vehicles)

def standard_jobs(plans, best=None, argv=()):
    """{part: jobs} from c_tod's job builders with the explicit-vehicle scenarios (x<p>e) and the cross-level table"""
    _code(argv)
    import c_tod
    loads = tuple(scen(l) for l in LEVELS)
    parts = {}
    if best:
        parts["tod_test"] = c_tod.tod_jobs(best, loads=loads, seeds=tuple(TEST_SEEDS))
        parts["tod_dev"] = c_tod.tod_jobs(best, loads=loads, seeds=tuple(TUNE_SEEDS))
    parts["cross"], table = c_tod.cross_level_jobs(plans, loads=loads, seeds=tuple(TEST_SEEDS))
    parts["known"] = c_tod.known_jobs(plans, loads=loads, seeds=tuple(TEST_SEEDS))
    parts["mp_recheck"] = c_tod.mp_recheck_jobs(plans, loads=loads)
    return {k: [list(j) for j in v] for k, v in parts.items()}, table


# ---------------------------------------------------------------- counts and hours

def hours(below, near, short=0, oracle=(0, 0), p2=(0, 0), p3=(0, 0), mult=None):
    """compute and rental hours, low and high. below / near: ordinary one-hour runs at 40-70% / 85-100%; oracle, p2, p3: (below, near) runs
    of those kinds, counted with their cost multipliers"""
    mult = mult or MULTIPLIER
    out = {}
    for j, name in ((0, "low"), (1, "high")):
        b_eq = below + oracle[0] * mult["oracle"][j] + p2[0] * mult["P2"][j] + p3[0] * mult["P3"][j]
        n_eq = near + oracle[1] * mult["oracle"][j] + p2[1] * mult["P2"][j] + p3[1] * mult["P3"][j]
        comp = b_eq / LOOK_BELOW_PER_HOUR + n_eq / LOOK_NEAR_PER_HOUR + short / SHORT_PER_HOUR
        out[name] = {"run_equivalents": b_eq + n_eq, "compute_h": comp, "rental_h": comp * RENTAL_FACTOR, "usd": comp * RENTAL_FACTOR * USD_PER_HOUR}
    return out


def count(settings=None):
    """every Stage-1 run, ready or not, with its kind (for the hour estimate); splits 3/5 below and 2/5 near capacity (levels)"""
    per_arm = len(STREETS) * len(LEVELS) * len(TEST_SEEDS)
    rows = []
    for p, d in SPEC.items():
        for i, spec in d.items():
            kind = "oracle" if i == "oracle" else (p if p in ("P2", "P3") else "look")
            rows.append({"part": "test", "policy": p, "info": i, "runs": per_arm, "kind": kind})
            if spec["how"] == "tuned":
                rows.append({"part": "tuning", "policy": p, "info": i, "runs": 60 * len(candidates(p, i)), "kind": kind})
            elif spec["how"] == "p2":
                rows.append({"part": "tuning", "policy": p, "info": i, "runs": 60 * (len(p2_terms(i)) - 1), "kind": kind})
    rows.append({"part": "tuning", "policy": "reference", "info": "none", "runs": 60, "kind": "look"})
    rows.append({"part": "test", "policy": "P0", "info": "common setting (3 arms)", "runs": 3 * per_arm, "kind": "look"})
    rows.append({"part": "standard", "policy": "-", "info": "max-pressure re-check (one-hour TraCI runs)", "runs": MP_RECHECK_RUNS, "kind": "look"})
    rows.append({"part": "pilot", "policy": "-", "info": "machine tests and pilots (plan's allowance)", "runs": PILOT_RUNS, "kind": "look"})
    total = lambda part=None, kind=None: sum(r["runs"] for r in rows if (part is None or r["part"] == part) and (kind is None or r["kind"] == kind))
    split = lambda n: (n * 3 / 5, n * 2 / 5)
    look = split(total(kind="look"))
    short = sum(SHORT_RUNS.values())
    est = hours(look[0], look[1], short, split(total(kind="oracle")), split(total(kind="P2")), split(total(kind="P3")))
    alt = hours(look[0], look[1], short, split(total(kind="oracle")), split(total(kind="P2")), split(total(kind="P3")),
                mult=dict(MULTIPLIER, oracle=ORACLE_BUILDER_ESTIMATE))
    return {"rows": rows, "short": SHORT_RUNS, "test_runs": total("test"), "tuning_runs": total("tuning"),
            "oracle_runs": total(kind="oracle"), "oracle_test": total("test", "oracle"), "oracle_tuning": total("tuning", "oracle"),
            "short_runs": short, "one_hour_runs": total(), "estimate": est, "estimate_builder_oracle": alt}


# ---------------------------------------------------------------- writing files (every arm checked by campaign_c)

def write(out, name, jobs, campaign_c=None, stage=1):
    if campaign_c is not None and jobs:
        counts = campaign_c.check_jobs(jobs, stage)
        if "oracle" in name and set(counts) != {"oracle"}:
            raise SystemExit(f"{name}: an oracle file must hold only oracle arms ({counts})")
        if "oracle" not in name and "oracle" in counts:
            raise SystemExit(f"{name}: oracle arms outside an oracle file ({counts})")
    path = os.path.join(out, f"{name}.json")
    json.dump(jobs, open(path, "w"))
    print(f"  {name}: {len(jobs)} runs -> {path}")
    return path


def main(argv):
    cmd, args = argv[0], argv[1:]
    opt = lambda name, default=None: args[args.index(name) + 1] if name in args else default
    pos = [a for k, a in enumerate(args) if not a.startswith("--") and (k == 0 or not args[k - 1].startswith("--"))]
    if cmd == "pick":
        return pick(pos[1:], pos[0])
    if cmd == "count":
        settings = json.load(open(pos[0])) if pos else {}
        c = count(settings)
        for r in c["rows"]:
            print(f"  {r['part']:<8} {r['policy']:<9} {r['info']:<44} {r['runs']:>6}  {r['kind']}")
        for k, v in c["short"].items():
            print(f"  short    {k:<70} {v:>6}")
        print(f"test {c['test_runs']} (oracle {c['oracle_test']}), tuning {c['tuning_runs']} (oracle {c['oracle_tuning']}), "
              f"one-hour runs in all {c['one_hour_runs']}, short runs {c['short_runs']}")
        for name, e in (("plan's oracle multiplier 13-30x", c["estimate"]), ("builder's oracle estimate 2-7x", c["estimate_builder_oracle"])):
            lo, hi = e["low"], e["high"]
            print(f"{name}: run-equivalents {lo['run_equivalents']:.0f}-{hi['run_equivalents']:.0f}; compute {lo['compute_h']:.1f}-{hi['compute_h']:.1f} h; "
                  f"rental {lo['rental_h']:.1f}-{hi['rental_h']:.1f} h; USD {lo['usd']:.1f}-{hi['usd']:.1f}")
        return c
    if cmd == "smokecheck":   # results (.jsonl) and job files (.json) in any number: smoke_stage1.json and smoke_stage1_oracle.json together
        results, job_files = [a for a in pos if a.endswith(".jsonl")], [a for a in pos if not a.endswith(".jsonl")]
        if not results or not job_files:
            raise SystemExit("smokecheck <results .jsonl> ... <smoke job file .json> ...: at least one of each")
        ok = smoke_check(results, [j for f in job_files for j in json.load(open(f))])
        if __name__ == "__main__":
            sys.exit(0 if ok else 1)
        return ok
    cc = _code(args)
    out = pos[0]; os.makedirs(out, exist_ok=True)
    settings = json.load(open(pos[1])) if len(pos) > 1 else {}
    if cmd == "smoke":
        plain, oracle = smoke_jobs(settings)
        write(out, "smoke_stage1", plain, cc)
        if oracle:
            write(out, "smoke_stage1_oracle", oracle, cc)
        return plain, oracle
    if cmd == "tune":
        jobs, arms, pending = tune_jobs(settings)
        plain, oracle = oracle_split(jobs)
        r = 2 if all(f"P1|{i}" in settings for i in P2_ARMS) else 1
        write(out, f"tune_stage1_r{r}", plain, cc)
        if oracle:
            write(out, f"tune_stage1_r{r}_oracle", oracle, cc)
        json.dump(pending, open(os.path.join(out, f"pending_tune_r{r}.json"), "w"), indent=1)
        print(f"round {r}: {len(arms)} arms, {len(jobs)} runs (oracle {len(oracle)}); pending: {sum(p['runs'] for p in pending)} runs")
        return jobs, pending
    if cmd == "test":
        parts, pending = test_jobs(settings)
        plan = []
        for name, jobs in parts.items():
            if jobs:
                write(out, f"test_{name}", jobs, cc); plan.append({"file": f"test_{name}.json", "total": len(jobs)})
        json.dump(plan, open(os.path.join(out, "test_plan_stage1.json"), "w"), indent=1)
        json.dump(pending, open(os.path.join(out, "pending_test.json"), "w"), indent=1)
        json.dump(layout(settings), open(os.path.join(out, "layout_stage1.json"), "w"), indent=1)
        print(f"ready: {sum(p['total'] for p in plan)} runs; pending: {sum(p['runs'] for p in pending)} runs of {len(pending)} arms (pending_test.json)")
        return parts, pending
    if cmd == "standard":
        plans = json.load(open(opt("--plans")))
        best = json.load(open(opt("--best"))) if opt("--best") else None
        parts, table = standard_jobs(plans, best, args)
        for name, jobs in parts.items():
            write(out, f"stage1_{name}", jobs, cc)
        json.dump(table, open(os.path.join(out, "cross_table.json"), "w"), indent=0)
        if not best:
            print("  no --best: time-of-day jobs wait for the design (campaign_c.py --tod-design is for Stage 2; Stage 1: c_tod.py tune)")
        return parts
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])

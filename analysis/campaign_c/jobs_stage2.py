"""
Stage-2 job lists (experiments/CAMPAIGN_C.md), written 2026-12-18 by the integrator; revised before the freeze after Stage 1 (H3 in either
direction, repeated jobs dropped, P2 as an alias of P1, np_subset checked; reviews wf_2c8e5d7d-f61 and wf_93c91f3e-7f8). Nothing here runs a
simulation.

    python jobs_stage2.py rules --plans <config/standard_plans.json>
        the Stage-2 settings of actuated and max-pressure control by the frozen rule (the setting chosen most often over the 35 Study-1
        cells; ties: the first in standard.settings order), to be written into CAMPAIGN_C.md's values block before the freeze
    python jobs_stage2.py pilot <out> --settings <settings.json> [--campaign-c <CAMPAIGN_C.md>]
        the timing pilot (CAMPAIGN_C section 13): every Stage-2 arm once per network, level and pilot seed (values: pilot_levels,
        pilot_seeds; never a seed of 301-320). Allowed before the freeze while campaign_c.PILOT_BEFORE_FREEZE is True (CAMPAIGN_C.md
        default 12; False: refused before it): campaign_c.py --stage 2 --purpose pilot writes seconds only.
    python jobs_stage2.py confirm <out> --settings <settings.json> --campaign-c <CAMPAIGN_C.md> [--tod-best <tod_design_stage2_best.json>]
        the confirmation runs and layout_stage2.json for stats_c.py stage2. REFUSED unless stage2_networks/FROZEN.txt exists, every
        fingerprint and the SHA-256 of CAMPAIGN_C.md match the freeze (c_networks.check_frozen), the values block has no open value,
        its day_factor_scope and pedestrian_capacity equal c_routes.DAY_FACTOR_SCOPE and campaign_c.PEDESTRIAN_CAPACITY
        (campaign_c.check_values), and settings.json has the SHA-256 written in the values block.
  option --code <cloud_integration folder> as in jobs_stage1.py

The values are read from CAMPAIGN_C.md, from the one fenced block that starts with ```json campaign_c_values (read_values). Arms come from
Stage 1's settings.json through jobs_stage1.resolve (the same names as in Stage 1, the levels x<p>ed). Every job is checked by
campaign_c.check_jobs(jobs, stage=2) before a file is written; oracle arms go to files of their own (fresh workers).
"""
import collections
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import jobs_stage1 as J  # noqa: E402

VALUES_FENCE = re.compile(r"```json campaign_c_values\s*\n(.*?)\n```", re.S)
REQUIRED = ("levels", "primary_seeds", "secondary_seeds", "pilot_seeds", "pilot_levels", "settings_sha256", "B", "h3", "delta", "standard",
            "day_factor_scope", "pedestrian_capacity", "clair_arm", "np_subset")
PRIMARY = [("P1", "none"), ("P1", "shared"), ("P1", "compact"), ("P1", "oracle"), ("P2", "none")]
SECONDARY = [("P1", "projection1s"), ("P1", "nolink"), ("P1", "cv25"), ("P1", "truth"), ("P2", "shared"), ("P2", "compact"), ("P2", "oracle"),
             ("P0", "none"), ("P0", "compact")] + [(p, i) for p in ("P3", "P4") for i in ("none", "shared", "compact", "truth")]
ISOLATED_CV = ("cv10", "cv50")                 # isolated signals only: connected vehicles at 10 and 50% (P1 truth's setting)
RANGES = (40, 80, 150, 300, 600)               # c_isolated.RANGES: detection range arms with P1 truth's setting


def read_values(path):
    """The values block of CAMPAIGN_C.md as a dict (raises if it is missing or not JSON)"""
    text = open(path, encoding="utf-8").read()
    m = VALUES_FENCE.findall(text)
    if len(m) != 1:
        raise SystemExit(f"{path}: expected one ```json campaign_c_values block, found {len(m)}")
    values = json.loads(m[0])
    missing = [k for k in REQUIRED if k not in values]
    if missing:
        raise SystemExit(f"{path}: the values block lacks {missing}")
    return values


def open_values(values):
    """names of values still null (to be filled before the freeze). np_subset counts as open while null: after the pilot it is written as
    the explicit list of the N-p networks kept (all seven when the pilot removes none), so the frozen file shows the pilot's outcome
    (review wf_93c91f3e-7f8); the pilot itself runs on every N-p network while it is null"""
    out = [k for k in REQUIRED if values[k] is None]
    out += [f"standard.{k}" for k, v in (values.get("standard") or {}).items() if v is None]
    return out


def seeds(pair):
    return list(range(int(pair[0]), int(pair[1]) + 1))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def most_chosen(plans, kind):
    """the arm chosen most often over the cells of campaign B's known-demand plans; ties go to the first in standard.settings(kind)"""
    import standard
    counts = collections.Counter(cell[kind]["arm"] for cell in plans.values() if kind in cell)
    order = standard.settings(kind)
    top = max(counts.values())
    tied = [a for a in counts if counts[a] == top]
    return min(tied, key=lambda a: order.index(a) if a in order else len(order)), dict(counts.most_common(5))


def networks(values):
    """The Stage-2 networks by kind. np_subset: null (the pilot: every N-p network) or the non-empty list of N-p network names kept after the
    pilot (np_base ... np_six); a name that is not an N-p network, a repeated name or an empty list is refused (review wf_93c91f3e-7f8:
    Study-1 names such as "base" would otherwise drop every N-p street without a word). A network left out of np_subset is left out of
    every group (primary, secondary, standard, time-of-day and its design), CAMPAIGN_C.md default 6"""
    import c_networks as cn
    sub = values.get("np_subset")
    if sub is None:
        n_p = list(cn.N_P)
    else:
        if not isinstance(sub, list) or not sub:
            raise SystemExit(f"np_subset must be null or a non-empty list of N-p network names {list(cn.N_P)}, not {sub!r}")
        bad = [n for n in sub if n not in cn.N_P]
        if bad or len(set(sub)) != len(sub):
            raise SystemExit(f"np_subset holds names that are not N-p networks or repeats: {bad or sub} (names: {list(cn.N_P)})")
        n_p = [n for n in cn.N_P if n in sub]
    return {"N-a": list(cn.N_A), "N-p": n_p, "N-i": list(cn.N_I)}


def signal_counts(names):
    """{network: number of signals}: the lights of its network.json (on the machine, after --build), else the design (N-a: --count, 4 by
    default; N-p: the Study-1 street's, 6 on six; N-i: 1, the feeder of ni_platoon50 not being one of its lights). For the cycle column of
    stats_c.table (verification wf_96c3ada9-f39: without it every Stage-2 network counted as four signals)"""
    import c_networks as cn
    out = {}
    for n in names:
        path = os.path.join(cn.folder(n), "network.json")
        if os.path.exists(path):
            out[n] = len(json.load(open(path))["intersections"])
        elif n in cn.N_A:
            opts = cn.N_A[n].get("options", [])
            out[n] = int(opts[opts.index("--count") + 1]) if "--count" in opts else 4
        elif n in cn.N_P:
            out[n] = 6 if cn.N_P[n] == "six" else 4
        else:
            out[n] = 1
    return out


def h3_restated(values):
    """H3 on P1 without a forecast and P0 with the oracle, in either direction: restated by STAGE1.md section 8.3, or reversed by the lead
    author's decision of 2026-12-18 (x = P0 oracle, y = P1 none); P0 with the oracle is then a primary arm"""
    h = values.get("h3")
    return h is not None and {tuple(h["x"]), tuple(h["y"])} == {("P1", "none"), ("P0", "oracle")}


def arm_lists(settings, values):
    """{group: [(policy, info, label)]} with the labels of Stage 1's settings; refuses an arm whose setting is not chosen"""
    def label(p, i):
        a, ok, why = J.resolve(p, i, settings)
        if not ok:
            raise SystemExit(f"{p}|{i}: {why} (Stage 1's settings.json must hold every setting)")
        return a
    primary = [x for x in PRIMARY if not (h3_restated(values) and x == ("P2", "none"))]
    secondary = list(SECONDARY)
    if h3_restated(values):
        primary.append(("P0", "oracle"))       # H3 restated: P1 none minus P0 oracle (CAMPAIGN_C section 5)
        secondary.append(("P2", "none"))
    truth = label("P1", "truth")
    out = {"primary": [(p, i, label(p, i)) for p, i in primary], "secondary": [(p, i, label(p, i)) for p, i in secondary]}
    out["isolated"] = [("P1", c, J.with_kind(truth, c)) for c in ISOLATED_CV] + [("isolated", f"range{r}", J.with_kind(truth, f"range{r}")) for r in RANGES] \
        + [("isolated", "clair", values["clair_arm"])]
    std = []
    for k in ("act", "mp"):
        a = (values.get("standard") or {}).get(k)
        if a and a != "dropped":
            std.append(("standard", k, a))
    out["standard"] = std
    return out


def expand(label, policy, info, nets, levels, seed_list):
    """jobs of one arm; the rotated models (nolink) by k = (seed - first seed) mod 5"""
    jobs = []
    for sd in seed_list:
        arm = J.arm_for_seed(label, policy, info, sd, seed_list[0]) if policy in J.SPEC and info in J.SPEC[policy] else label
        jobs += [[arm, n, l, sd] for n in nets for l in levels]
    return jobs


def build(settings, values, tod_best=None, pilot=False):
    """{part: jobs} and the layout for stats_c.stage2"""
    nets = networks(values)
    corridor, isolated = nets["N-a"] + nets["N-p"], nets["N-i"]
    every = corridor + isolated
    arms = arm_lists(settings, values)
    if pilot:
        levels, s_primary = values["pilot_levels"], seeds(values["pilot_seeds"])
        s_secondary = s_primary
    else:
        levels, s_primary, s_secondary = values["levels"], seeds(values["primary_seeds"]), seeds(values["secondary_seeds"])
    if set(s_primary + s_secondary) & set(range(301, 321)) and pilot:
        raise SystemExit("pilot seeds must not include 301-320")
    parts = collections.OrderedDict()
    seen = set()          # a job runs once: arms of a later group with an earlier group's label (P2 = P1 after Stage 1) are dropped
    for group, seed_list, nets_ in (("primary", s_primary, every), ("secondary", s_secondary, every), ("standard", s_secondary, every),
                                    ("isolated", s_secondary, isolated)):
        jobs = []
        for p, i, a in arms[group]:
            for j in expand(a, p, i, nets_, levels, seed_list):
                if tuple(j) not in seen:
                    seen.add(tuple(j)); jobs.append(j)
        plain, oracle = J.oracle_split(jobs)
        parts[group] = plain
        if oracle:
            parts[group + "_oracle"] = oracle
    if tod_best and not pilot:
        import c_tod
        tod = c_tod.tod_arms(tod_best, streets=every)
        parts["tod"] = [[tod[n][k], n, l, sd] for sd in s_primary for n in every for l in levels for k in ("fixed", "coord")]
    pol = collections.defaultdict(dict)
    for group in ("primary", "secondary", "isolated"):
        for p, i, a in arms[group]:
            if p in J.SPEC:
                pol[p][i] = a
    aliases = {}
    if pol.get("P2") and all(pol["P1"].get(i) == a for i, a in pol["P2"].items()):
        del pol["P2"]              # Stage 1 picked the all-off terms for every P2 arm, so P2 = P1: its rows would only copy P1's
        aliases["P2"] = "P1"
    layout = {"streets": every, "levels": J.LEVELS, "scenario_suffix": "ed", "reference": pol["P1"]["none"], "base": "P0", "policies": dict(pol),
              "aliases": aliases,
              "forecasts": ["projection1s", "shared", "compact", "nolink", "cv25", "truth"], "primary": corridor, "kinds": nets,
              "B": values["B"], "h3": values["h3"], "delta": values["delta"],
              "standard": dict({"tod_fixed": "tod-fixed", "tod_coord": "tod-coord"}, **{k: a for _, k, a in arms["standard"]}),
              "isolated": {i: a for p, i, a in arms["isolated"]}, "rotation": {"nolink": {"models": J.MODELS, "first_seed": s_secondary[0]}},
              "jam_arm": pol["P1"]["none"], "signals": signal_counts(every)}
    return parts, layout


def write_parts(out, prefix, parts, cc):
    os.makedirs(out, exist_ok=True)
    total = 0
    for name, jobs in parts.items():
        if jobs:
            J.write(out, f"{prefix}_{name}", jobs, cc, stage=2)
            total += len(jobs)
    print(f"{total} runs in {sum(1 for v in parts.values() if v)} files")


def main(argv):
    cmd, args = argv[0], argv[1:]
    opt = lambda name, default=None: args[args.index(name) + 1] if name in args else default
    pos = [a for k, a in enumerate(args) if not a.startswith("--") and (k == 0 or not args[k - 1].startswith("--"))]
    cc = J._code(args)
    import c_networks as cn
    if cmd == "rules":
        plans = json.load(open(opt("--plans")))
        for kind in ("act", "mp"):
            arm, top = most_chosen(plans, kind)
            print(f"{kind}: {arm}   (counts: {top})")
        return 0
    protocol = cn.campaign_c_path(opt("--campaign-c"))
    if protocol is None:
        raise SystemExit("CAMPAIGN_C.md not found: --campaign-c <path>")
    values = read_values(protocol)
    settings_path = opt("--settings")
    if not settings_path:
        raise SystemExit("--settings <Stage 1's settings.json> is needed")
    settings = json.load(open(settings_path))
    out = pos[0]
    if cmd == "pilot":
        if not cc.PILOT_BEFORE_FREEZE:           # CAMPAIGN_C.md default 12: the pilot only after the freeze
            cn.check_frozen(protocol)
        parts, layout = build(settings, values, pilot=True)
        write_parts(out, "stage2_pilot", parts, cc)
        print(f"run with: campaign_c.py --stage 2 --purpose pilot --jam-arm '{layout['jam_arm']}' (oracle files with fresh workers)")
        return parts
    if cmd == "confirm":
        cn.check_frozen(protocol)                # FROZEN.txt, fingerprints, and this protocol's SHA-256 as frozen
        left = open_values(values)
        if left:
            raise SystemExit(f"CAMPAIGN_C.md's values block still has open values {left}: fill them before the freeze")
        cc.check_values(values)                  # day_factor_scope and pedestrian_capacity = the code's constants (checker 24, finding 5)
        if sha(settings_path) != values["settings_sha256"]:
            raise SystemExit(f"{settings_path} is not the settings.json frozen in CAMPAIGN_C.md (SHA-256 differs)")
        tod_best = json.load(open(opt("--tod-best"))) if opt("--tod-best") else None
        parts, layout = build(settings, values, tod_best)
        write_parts(out, "stage2", parts, cc)
        json.dump(layout, open(os.path.join(out, "layout_stage2.json"), "w"), indent=1)
        if not tod_best:
            print("time-of-day jobs wait for the Stage-2 design: campaign_c.py --tod-design --stage 2 --purpose confirm, then --tod-best")
        return parts
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])

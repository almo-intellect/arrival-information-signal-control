"""
The networks of Stage 2, the confirmation (plan PLAN_GOOD_PAPER.md, section 6, Stage 2): 16 networks with SHA-256
fingerprints, built into stage2_networks/<name>/. Nothing here has been run in SUMO; netconvert is not run on the
workstation either. Build on the rented machine:

    python cloud_integration/c_networks.py --build all          # netconvert, detectors, programmes, network.json, persons
    python cloud_integration/c_networks.py --discharge          # discharge at the new speeds, on calibration streets only
    python cloud_integration/c_networks.py --fingerprints       # stage2_networks/FINGERPRINTS.txt (copy it back to the workstation)
    python cloud_integration/tests_stage2_networks.py --machine # load every network 60 s, check detectors and crossings
Pure Python (allowed anywhere): --list, --inputs (the XML inputs that need no netconvert), --verify, --freeze.

N-a  five new two-phase arterials, built by the existing builder arterial/build_network.py (same detectors: 80-m stop-line
     zone, upstream loop 15 m after the start of the block; network.json as on the existing streets):
       na_rand2, na_rand3  drawn by generalization_arterial.training_layouts with the new seeds 2 and 3 (the general models'
                           layouts used seeds 0 and 1): 4 signals, blocks 130-500 m, 25-75 km/h
       na_short            120-m blocks at 50 km/h, 4 signals: blocks below the training range (130-500 m). The plan's example
                           of 100 m cannot keep the detector layout: a 100-m block leaves a lane of about 79 m, shorter than the
                           80-m zone plus the 15-m loop; 120 m (lane about 99 m) is the shortest block that keeps it.
       na_fast             300-m blocks at 80 km/h, 4 signals: speed above the training range (25-75 km/h)
       na_eight            450-m blocks at 40 km/h, 8 signals: inside the training ranges, the longest block travel time
     The last three sweep the block travel time against the controller's commitment window (horizons 25-60 s): block
     length / speed = 8.6 s, 13.5 s and 40.5 s; upstream loop to stop-line zone about 0.3 s, 8 s and 30 s.
N-p  the seven Study-1 streets (base short long slow fast mixed six) with sidewalks, a crossing over every arm of every
     signal, walking areas, persons, push-button calls, minimum green on call and a 2-s all-red: c_pedestrians.py.
N-i  four isolated signals (50 km/h random arrivals; 50 km/h platooned by a fixed-time feeder 350 m upstream; 30 km/h;
     70 km/h): c_isolated.py.
Calibration streets (stage2_networks/calibration/, NOT Stage-2 networks; used only by the machine tests and to measure the
discharge at speeds campaign_b.DISCHARGE lacks): cal_k55, cal_k80 (base layout at 55 and 80 km/h), cal_ped (two signals
with crossings), cal_feeder (an isolated signal with a feeder 300 m upstream).

THE RULE OF STAGE 2: the Stage-2 networks are not used for any tuning and no result on them is looked at before
CAMPAIGN_C.md is frozen. register() refuses purpose "confirm" until stage2_networks/FROZEN.txt exists (written by --freeze
with the SHA-256 of CAMPAIGN_C.md and of FINGERPRINTS.txt), every fingerprint still matches and the protocol file given to it
(or $CAMPAIGN_C_MD) still has the SHA-256 recorded at the freeze; --freeze itself is refused unless ROUTES.txt (--routes) is listed in
FINGERPRINTS.txt, so the order on the machine is --routes, --fingerprints, --freeze (review finding 11). Purpose "pilot" (run times
only, as the plan's pilot; campaign_c.py then writes only the seconds of each run) is allowed before the freeze and says so, unless
campaign_c.PILOT_BEFORE_FREEZE is set to False (then register('pilot', pilot_needs_freeze=True) checks the freeze as confirm does).
The machine tests only load the Stage-2 networks for 60 s; every test that looks at traffic runs on the calibration streets.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import c_isolated as ci     # noqa: E402
import c_pedestrians as cp  # noqa: E402

STAGE2_DIR = os.path.join(HERE, "stage2_networks")
CALIBRATION_DIR = os.path.join(STAGE2_DIR, "calibration")
FINGERPRINTS = os.path.join(STAGE2_DIR, "FINGERPRINTS.txt")
FROZEN = os.path.join(STAGE2_DIR, "FROZEN.txt")
BUILD_NETWORK = os.path.join(HERE, "arterial", "build_network.py")

# Geometry and detectors of arterial/build_network.py (the tests check that they are still the same)
ENTRY, CROSS, CROSS_ENTRY = 300.0, 250.0, 150.0
ZONE, FAR_POS = 80.0, 15.0
LANES = CROSS_LANES = 2
MIN_GREEN, MAX_GREEN = 10, 50
SIDEWALK = 2.0   # m, width of the sidewalks of the N-p streets
NETCONVERT_OPTIONS = ["--no-turnarounds", "true", "--tls.default-type", "static"]   # as build_network.py
# generalization_arterial.py: the ranges of the general models' training layouts (checked by the tests)
TRAIN_SPACING, TRAIN_KMH = (130, 500), (25, 75)

N_A = {
    "na_rand2": {"seed": 2, "design": "random layout, generator seed 2"},
    "na_rand3": {"seed": 3, "design": "random layout, generator seed 3"},
    "na_short": {"options": ["--spacing", "120", "--kmh", "50"], "design": "120-m blocks at 50 km/h: blocks below the training range"},
    "na_fast": {"options": ["--spacing", "300", "--kmh", "80"], "design": "300-m blocks at 80 km/h: speed above the training range"},
    "na_eight": {"options": ["--spacing", "450", "--count", "8", "--kmh", "40"], "design": "eight signals, 450-m blocks at 40 km/h"},
}
STUDY1 = ("base", "short", "long", "slow", "fast", "mixed", "six")
N_P = {f"np_{s}": s for s in STUDY1}
N_I = dict(ci.ISOLATED)
CALIBRATION = {
    "cal_k55": {"options": ["--kmh", "55"], "design": "base layout at 55 km/h: discharge for na_rand3 (55 km/h)"},
    "cal_k80": {"options": ["--kmh", "80"], "design": "base layout at 80 km/h: discharge for na_fast"},
    "cal_ped": {"xs": [0.0, 250.0], "kmh": 50, "design": "two signals 250 m apart with crossings: tests of the pedestrian hooks"},
    "cal_feeder": {"kmh": 50, "feeder": 300.0, "design": "isolated signal, feeder 300 m upstream: tests of the views"},
}
CALIBRATION_SEEDS = (901, 902, 903)   # used nowhere else (as in measure_discharge.py)


# ------------------------------------------------------------------ names, folders, registry

def stage2_names():
    return list(N_A) + list(N_P) + list(N_I)


def folder(name: str) -> str:
    return os.path.join(CALIBRATION_DIR if name in CALIBRATION else STAGE2_DIR, name)


def label(name: str) -> str:
    if name in N_A:
        return N_A[name]["design"]
    if name in N_P:
        return f"Study-1 street {N_P[name]} with pedestrian crossings"
    if name in N_I:
        d = N_I[name]
        return f"isolated signal, {d['kmh']} km/h" + (f", feeder {d['feeder']:g} m upstream" if d["feeder"] else ", random arrivals")
    return CALIBRATION[name]["design"]


CONDITIONS = {name: dict(network=name, turn=0.0, sensors=None, label=label(name)) for name in stage2_names()}


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _patch_folders(names):
    import generalization_arterial as ga
    original = ga.network_folder
    known = set(names)
    if getattr(original, "stage2_names", None) is not None:
        original.stage2_names.update(known)
        return

    def network_folder(name):
        return folder(name) if name in network_folder.stage2_names else original(name)

    network_folder.stage2_names = known
    ga.network_folder = network_folder


def register(purpose: str, campaign_c: str = None, pilot_needs_freeze: bool = False):
    """
    Make the Stage-2 networks known to generalization_arterial (CONDITIONS, network_folder), so that campaign_b.run_job and
    standard.run_plain find them. Call it in every worker process before the first run (e.g. in the pool initializer).
    purpose "confirm": only after --freeze, with every fingerprint matching and CAMPAIGN_C.md (campaign_c, or $CAMPAIGN_C_MD)
    unchanged since the freeze; "pilot": run times only (campaign_c.py returns only the seconds of a pilot run). pilot_needs_freeze:
    the pilot too only after the freeze (campaign_c passes not PILOT_BEFORE_FREEZE; CAMPAIGN_C.md default 12).
    """
    if purpose == "confirm":
        check_frozen(campaign_c)
    elif purpose == "pilot":
        if pilot_needs_freeze:
            check_frozen(campaign_c)
        print("c_networks.register('pilot'): Stage-2 networks registered for the timing pilot; read run times only, no results.", file=sys.stderr)
    else:
        raise ValueError("purpose must be 'confirm' or 'pilot'")
    import generalization_arterial as ga
    ga.CONDITIONS.update(CONDITIONS)
    _patch_folders(stage2_names())


def register_calibration():
    """The calibration streets (tests and discharge only; never part of Stage 2)"""
    import generalization_arterial as ga
    ga.CONDITIONS.update({n: dict(network=n, turn=0.0, sensors=None, label=label(n)) for n in CALIBRATION})
    _patch_folders(CALIBRATION)


CAMPAIGN_C_ENV = "CAMPAIGN_C_MD"   # environment variable naming the protocol file on the machine


def campaign_c_path(path: str = None) -> str:
    """The protocol file: the given path, else $CAMPAIGN_C_MD, else experiments/CAMPAIGN_C.md beside the code (machine layout
    <root>/experiments, or the workstation layout RD2002-3/paper-orchestra-run/experiments); None if none exists"""
    candidates = [path, os.environ.get(CAMPAIGN_C_ENV), os.path.join(os.path.dirname(HERE), "experiments", "CAMPAIGN_C.md"),
                  os.path.join(os.path.dirname(os.path.dirname(HERE)), "RD2002-3", "paper-orchestra-run", "experiments", "CAMPAIGN_C.md")]
    if path:
        candidates = [path]
    return next((c for c in candidates if c and os.path.isfile(c)), None)


def frozen_record() -> dict:
    """{name: sha256} written by --freeze (CAMPAIGN_C.md, FINGERPRINTS.txt)"""
    return dict(line.split("  ", 1)[::-1] for line in open(FROZEN, encoding="utf-8").read().splitlines() if "  " in line and not line.startswith("#"))


def check_frozen(campaign_c: str = None):
    """Raises PermissionError unless FROZEN.txt exists, FINGERPRINTS.txt and every listed file are unchanged, and the protocol file
    (campaign_c_path) has the SHA-256 recorded at the freeze (review finding 11)"""
    if not os.path.exists(FROZEN):
        raise PermissionError("Stage-2 networks are closed until CAMPAIGN_C.md is frozen (c_networks.py --freeze CAMPAIGN_C.md)")
    recorded = frozen_record()
    if recorded.get("FINGERPRINTS.txt") != _sha(FINGERPRINTS):
        raise PermissionError("FINGERPRINTS.txt changed after the freeze")
    protocol = campaign_c_path(campaign_c)
    if protocol is None:
        raise PermissionError(f"CAMPAIGN_C.md not found: give its path (campaign_c.py --campaign-c, or ${CAMPAIGN_C_ENV})")
    if recorded.get("CAMPAIGN_C.md") != _sha(protocol):
        raise PermissionError(f"{protocol} differs from the CAMPAIGN_C.md frozen in FROZEN.txt")
    bad = verify(quiet=True)
    if bad:
        raise PermissionError(f"{len(bad)} Stage-2 files differ from FINGERPRINTS.txt, e.g. {bad[:3]}")


def freeze(campaign_c: str, refreeze: bool = False):
    """Writes FROZEN.txt. Refused unless ROUTES.txt (the vehicle-route manifest, written by --routes) exists and is listed in
    FINGERPRINTS.txt (so --routes must come before --fingerprints), and every listed file still matches. Refused when FROZEN.txt exists
    (review wf_93c91f3e-7f8: the freeze is recorded once); with refreeze=True (--refreeze) the old record is kept as FROZEN.<UTC time>.txt
    and the new freeze needs a written deviation"""
    if os.path.exists(FROZEN) and not refreeze:
        raise PermissionError(f"{FROZEN} exists: the freeze is recorded once (--refreeze keeps the old record and needs a written deviation)")
    if not os.path.exists(ROUTES):
        raise PermissionError("ROUTES.txt is missing: run --routes before --fingerprints and --freeze")
    listed = {line.split()[2] for line in open(FINGERPRINTS, encoding="utf-8") if line.strip() and not line.startswith("#")}
    if "ROUTES.txt" not in listed:
        raise PermissionError("ROUTES.txt is not listed in FINGERPRINTS.txt: run --fingerprints after --routes")
    bad = verify(quiet=True)
    if bad:
        raise PermissionError(f"{len(bad)} Stage-2 files differ from FINGERPRINTS.txt, e.g. {bad[:3]}")
    # the deviations file (CAMPAIGN_C.md, approved defaults: fingerprinted at the freeze, only appended to afterwards) and the code
    # (CAMPAIGN_C.md section 13: the code's SHA-256 at freezing); check_frozen checks neither, since a later change of either is a
    # written deviation, not a reason to stop
    deviations = os.path.join(os.path.dirname(os.path.abspath(campaign_c)), "CAMPAIGN_C_DEVIATIONS.md")
    if not os.path.exists(deviations):
        raise PermissionError(f"{deviations} is missing: the deviations file is fingerprinted at the freeze")
    if os.path.exists(FROZEN):     # --refreeze, after every check: the old record stays beside it (FROZEN.<UTC>.txt, never fingerprinted)
        os.replace(FROZEN, os.path.join(STAGE2_DIR, time.strftime("FROZEN.%Y%m%dT%H%M%SZ.txt", time.gmtime())))
    with open(FROZEN, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# Stage-2 networks frozen with the confirmation protocol, {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}\n")
        f.write(f"{_sha(campaign_c)}  CAMPAIGN_C.md\n{_sha(FINGERPRINTS)}  FINGERPRINTS.txt\n{_sha(deviations)}  CAMPAIGN_C_DEVIATIONS.md\n")
        # its length too: later entries are only appended, so its first <bytes> bytes must keep this SHA-256
        f.write(f"# CAMPAIGN_C_DEVIATIONS.md bytes: {os.path.getsize(deviations)}\n")
        for rel, digest in code_rows():
            f.write(f"{digest}  code/{rel}\n")
        for rel, digest in model_rows():
            f.write(f"{digest}  model/{rel}\n")
    print(f"wrote {FROZEN}")


def model_rows():
    """(path relative to cloud_integration, SHA-256) of the trained models and training data the runs load: models/*.pth (the compact arm,
    campaign.MODEL_FILE), results/campaign/models/*.pth (the no-link models nolink_s<k>, campaign.trained_model; on the machine a link to
    Stage 1's models) and training_data/*.npz (review wf_93c91f3e-7f8)"""
    rows = []
    for sub, ext in (("models", ".pth"), ("results/campaign/models", ".pth"), ("training_data", ".npz")):
        base = os.path.join(HERE, *sub.split("/"))
        if os.path.isdir(base):
            rows += [f"{sub}/{n}" for n in sorted(os.listdir(base)) if n.endswith(ext) and os.path.isfile(os.path.join(base, n))]
    return [(rel, _sha(os.path.join(HERE, *rel.split("/")))) for rel in rows]


def code_rows():
    """(path relative to the code root, SHA-256) of the code that runs and analyses Stage 2: cloud_integration's own files (not its
    networks, results, models or data), analysis/campaign_c, src, vast/stage2_*.sh and config"""
    root = os.path.dirname(HERE)
    rows = []
    for name in sorted(os.listdir(HERE)):
        if name.endswith((".py", ".c", ".sh")) and os.path.isfile(os.path.join(HERE, name)):
            rows.append(f"cloud_integration/{name}")
    for sub, pattern in (("analysis/campaign_c", (".py",)), ("src", (".py",)), ("config", (".json",))):
        base = os.path.join(root, *sub.split("/"))
        for dirpath, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", "results"))
            for name in sorted(files):
                if name.endswith(pattern):
                    rows.append(os.path.relpath(os.path.join(dirpath, name), root).replace(os.sep, "/"))
    vast = os.path.join(root, "vast")
    if os.path.isdir(vast):
        rows += [f"vast/{n}" for n in sorted(os.listdir(vast)) if n.startswith("stage2_") and n.endswith(".sh")]
    return [(rel, _sha(os.path.join(root, *rel.split("/")))) for rel in rows]


# ------------------------------------------------------------------ fingerprints

def content_sha(path: str) -> str:
    """SHA-256 of a netconvert output without its leading comment (date and input paths), to compare two builds"""
    text = open(path, "rb").read()
    text = re.sub(rb"^(<\?xml[^>]*>\s*)<!--.*?-->", rb"\1", text, count=1, flags=re.S)
    return hashlib.sha256(text).hexdigest()


OLD_FROZEN = re.compile(r"^FROZEN\.\d{8}T\d{6}Z\.txt$")     # earlier freeze records kept by --refreeze (not fingerprinted)


def fingerprint_rows():
    rows = []
    for root, dirs, files in os.walk(STAGE2_DIR):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(files):
            path = os.path.join(root, name)
            rel = os.path.relpath(path, STAGE2_DIR).replace(os.sep, "/")
            if rel in ("FINGERPRINTS.txt", "FROZEN.txt") or OLD_FROZEN.match(rel) or rel.startswith("calibration/machine_test"):
                continue
            extra = f"  content:{content_sha(path)}" if name.endswith(".net.xml") else ""
            rows.append((rel, _sha(path), os.path.getsize(path), extra))
    return rows


def write_fingerprints():
    if not os.path.exists(ROUTES):
        print("WARNING: ROUTES.txt does not exist yet; --freeze needs it listed, so run --routes and then --fingerprints again", file=sys.stderr)
    rows = fingerprint_rows()
    built = [n for n in stage2_names() if os.path.exists(os.path.join(folder(n), "network.json"))]
    with open(FINGERPRINTS, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# SHA-256 of every file under stage2_networks/ (c_networks.py --fingerprints), {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}\n")
        f.write(f"# Stage-2 networks with a network.json: {len(built)} of {len(stage2_names())}"
                + ("" if len(built) == len(stage2_names()) else " -- INCOMPLETE: netconvert outputs missing, run --build all on the machine") + "\n")
        f.write("# Lines: sha256  bytes  path  [content: sha256 of a .net.xml without netconvert's header comment]\n")
        for rel, sha, size, extra in rows:
            f.write(f"{sha}  {size}  {rel}{extra}\n")
    print(f"wrote {FINGERPRINTS}: {len(rows)} files, {len(built)} of {len(stage2_names())} Stage-2 networks built")


def verify(quiet=False):
    """Files whose SHA-256 differs from FINGERPRINTS.txt, and files missing or not listed"""
    listed = {}
    for line in open(FINGERPRINTS, encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        listed[parts[2]] = parts[0]
    now = {rel: sha for rel, sha, _, _ in fingerprint_rows()}
    bad = sorted([f"changed {r}" for r in listed if r in now and now[r] != listed[r]] + [f"missing {r}" for r in listed if r not in now]
                 + [f"not listed {r}" for r in now if r not in listed])
    if not quiet:
        print("fingerprints match" if not bad else "\n".join(bad))
    return bad


# ------------------------------------------------------------------ designs of the networks built here (N-p, N-i, calibration)

def kmh_speed(kmh: float) -> float:
    return round(kmh / 3.6, 2)   # as build_network.py


def study1_options(street: str):
    """build_network.py options of a Study-1 street (generalization_arterial.NETWORKS; base = the defaults)"""
    import generalization_arterial as ga
    return [] if street == "base" else list(ga.NETWORKS[street])


def options_design(options) -> dict:
    """xs and speed of a build_network.py option list"""
    spacing, spacings, count, kmh = 250.0, None, None, 50.0
    it = iter(options)
    for key in it:
        value = next(it)
        if key == "--spacing":
            spacing = float(value)
        elif key == "--spacings":
            spacings = [float(v) for v in value.split(",")]
        elif key == "--count":
            count = int(value)
        elif key == "--kmh":
            kmh = float(value)
        elif key in ("--lanes", "--cross-lanes"):
            if int(value) != 2:
                raise ValueError("Stage-2 streets keep 2 lanes")
    links = spacings or [spacing] * ((count or 4) - 1)
    return {"xs": [float(sum(links[:k])) for k in range(len(links) + 1)], "kmh": kmh, "links": links}


def design(name: str) -> dict:
    """Everything the builder needs for an N-p, N-i or calibration street built here"""
    if name in N_P:
        d = options_design(study1_options(N_P[name]))
        return {"name": name, "family": "N-p", "xs": d["xs"], "kmh": d["kmh"], "entry": ENTRY, "cross": CROSS, "cross_entry": CROSS_ENTRY,
                "sidewalks": True, "feeder": None, "source": N_P[name]}
    if name in N_I or name in ("cal_feeder",):
        d = N_I.get(name) or CALIBRATION[name]
        feeder = d["feeder"]
        return {"name": name, "family": "N-i" if name in N_I else "calibration", "xs": [0.0], "kmh": d["kmh"],
                "entry": ci.APPROACH - (feeder or 0.0), "cross": ci.APPROACH, "cross_entry": CROSS_ENTRY, "sidewalks": False,
                "feeder": feeder, "source": None}
    if name == "cal_ped":
        d = CALIBRATION[name]
        return {"name": name, "family": "calibration", "xs": d["xs"], "kmh": d["kmh"], "entry": ENTRY, "cross": CROSS,
                "cross_entry": CROSS_ENTRY, "sidewalks": True, "feeder": None, "source": None}
    raise KeyError(name)


def layout(d: dict):
    """Nodes (id -> x, y, type) and edges (id -> from, to, lanes) with build_network.py's names"""
    xs, cross, cross_entry, feeder = d["xs"], d["cross"], d["cross_entry"], d["feeder"]
    nodes, edges = {}, {}
    if feeder is None:
        nodes["W"] = (xs[0] - d["entry"], 0.0, "priority")
        nodes["E"] = (xs[-1] + d["entry"], 0.0, "priority")
    for k, x in enumerate(xs):
        nodes[f"J{k}"] = (x, 0.0, "traffic_light")
        nodes[f"N{k}"] = (x, cross, "priority")
        nodes[f"S{k}"] = (x, -cross, "priority")
        nodes[f"NE{k}"] = (x, cross + cross_entry, "priority")
        nodes[f"SE{k}"] = (x, -cross - cross_entry, "priority")
        for a, b in ((f"NE{k}", f"N{k}"), (f"N{k}", f"J{k}"), (f"SE{k}", f"S{k}"), (f"S{k}", f"J{k}")):
            edges[f"{a}_{b}"] = (a, b, CROSS_LANES)
            edges[f"{b}_{a}"] = (b, a, CROSS_LANES)
    if feeder is None:
        chain = ["W"] + [f"J{k}" for k in range(len(xs))] + ["E"]
        for a, b in zip(chain, chain[1:]):
            edges[f"{a}_{b}"] = (a, b, LANES)
            edges[f"{b}_{a}"] = (b, a, LANES)
    else:
        if len(xs) != 1:
            raise ValueError("a feeder is defined for one signal only")
        f, e = feeder, d["entry"]
        nodes.update({"WW": (-f - e, 0.0, "priority"), "FW": (-f, 0.0, "traffic_light"), "FE": (f, 0.0, "traffic_light"),
                      "EE": (f + e, 0.0, "priority")})
        # entry and exit edges keep the names scenarios.arterial_routes uses (W_J0, J0_W, E_J0, J0_E)
        edges.update({"W_J0": ("WW", "FW", LANES), "FW_J0": ("FW", "J0", LANES), "J0_FW": ("J0", "FW", LANES), "J0_W": ("FW", "WW", LANES),
                      "E_J0": ("EE", "FE", LANES), "FE_J0": ("FE", "J0", LANES), "J0_FE": ("J0", "FE", LANES), "J0_E": ("FE", "EE", LANES)})
    return nodes, edges


def approach_edges(d: dict, k: int) -> dict:
    """arm -> (incoming approach edge, outgoing edge) of signal k"""
    n = len(d["xs"])
    if d["feeder"] is not None:
        return {"n": ("N0_J0", "J0_N0"), "s": ("S0_J0", "J0_S0"), "w": ("FW_J0", "J0_FW"), "e": ("FE_J0", "J0_FE")}
    west = f"J{k - 1}" if k > 0 else "W"
    east = f"J{k + 1}" if k < n - 1 else "E"
    return {"n": (f"N{k}_J{k}", f"J{k}_N{k}"), "s": (f"S{k}_J{k}", f"J{k}_S{k}"), "w": (f"{west}_J{k}", f"J{k}_{west}"),
            "e": (f"{east}_J{k}", f"J{k}_{east}")}


def input_files(d: dict):
    """The plain-XML inputs of netconvert (pure Python): name -> text"""
    nodes, edges = layout(d)
    head = '<?xml version="1.0" encoding="UTF-8"?>\n<!-- Generated by c_networks.py; edit that script instead. -->\n'
    speed = kmh_speed(d["kmh"])
    walk = f' sidewalkWidth="{SIDEWALK:g}"' if d["sidewalks"] else ""
    out = {"arterial.nod.xml": head + "<nodes>\n" + "\n".join(f'    <node id="{n}" x="{x:g}" y="{y:g}" type="{t}"/>' for n, (x, y, t) in nodes.items()) + "\n</nodes>\n",
           "arterial.edg.xml": head + "<edges>\n" + "\n".join(f'    <edge id="{e}" from="{a}" to="{b}" numLanes="{n}" speed="{speed}"{walk}/>'
                                                               for e, (a, b, n) in edges.items()) + "\n</edges>\n"}
    if d["sidewalks"]:
        lines = []
        for k in range(len(d["xs"])):
            for arm, (inc, outg) in approach_edges(d, k).items():
                lines.append(f'    <crossing node="J{k}" edges="{inc} {outg}" priority="true"/>')
        out["arterial.con.xml"] = head + "<connections>\n" + "\n".join(lines) + "\n</connections>\n"
    return out


def write_inputs(name: str) -> str:
    d, path = design(name), folder(name)
    os.makedirs(path, exist_ok=True)
    for fname, text in input_files(d).items():
        with open(os.path.join(path, fname), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    with open(os.path.join(path, "stage2.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(metadata(name), f, indent=1)
    return path


def metadata(name: str) -> dict:
    """Design record of a network (stage2.json); travel times from the design, not from the built network"""
    if name in N_A or name in ("cal_k55", "cal_k80"):
        opts = na_options(name)
        d = options_design(opts)
        speed = kmh_speed(d["kmh"])
        inside = {"spacing": all(TRAIN_SPACING[0] <= s <= TRAIN_SPACING[1] for s in d["links"]), "speed": TRAIN_KMH[0] <= d["kmh"] <= TRAIN_KMH[1]}
        return {"name": name, "family": "N-a" if name in N_A else "calibration", "design": label(name), "builder": "arterial/build_network.py",
                "options": opts, "signals": len(d["xs"]), "blocks_m": d["links"], "kmh": d["kmh"],
                "block_travel_s": [round(s / speed, 1) for s in d["links"]], "inside_training_ranges": inside,
                "generator_seed": N_A.get(name, {}).get("seed")}
    d = design(name)
    out = {"name": name, "family": d["family"], "design": label(name), "builder": "c_networks.py", "signals": len(d["xs"]), "kmh": d["kmh"],
           "xs": d["xs"], "entry_m": d["entry"], "cross_m": d["cross"], "sidewalks": d["sidewalks"], "feeder_m": d["feeder"]}
    if d["sidewalks"]:
        out["pedestrians"] = {"walk_s": cp.WALK, "clearance_speed": cp.PED_SPEED, "all_red_s": cp.ALL_RED, "per_crossing_per_hour": cp.PED_PER_HOUR,
                              "design_values": "unverified, see c_pedestrians.py"}
    if d["feeder"]:
        out["feeder_programme"] = ci.FEEDER
    return out


def na_options(name: str):
    if name in CALIBRATION:
        return list(CALIBRATION[name]["options"])
    spec = N_A[name]
    if "seed" in spec:
        import generalization_arterial as ga
        return list(next(iter(ga.training_layouts(count=1, seed=spec["seed"], prefix=name).values())))
    return list(spec["options"])


# ------------------------------------------------------------------ reading a built network (ElementTree, no SUMO)

def read_net(path: str) -> dict:
    root = ET.parse(path).getroot()
    edges, lanes = {}, {}
    for e in root.iter("edge"):
        rows = []
        for ln in e.findall("lane"):
            rows.append({"id": ln.get("id"), "index": int(ln.get("index")), "length": float(ln.get("length")), "allow": ln.get("allow") or "",
                         "width": float(ln.get("width", 3.2))})
            lanes[ln.get("id")] = float(ln.get("length"))
        edges[e.get("id")] = {"function": e.get("function") or "normal", "crossed": (e.get("crossingEdges") or "").split(), "lanes": rows}
    links, via = {}, {}
    for c in root.iter("connection"):
        src, dst = c.get("from"), c.get("to")
        if c.get("via") and edges.get(src, {}).get("function") == "normal" and edges.get(dst, {}).get("function") == "normal":
            via.setdefault((src, dst), []).append(lanes.get(c.get("via"), 0.0))
        tl = c.get("tl")
        if tl is None:
            continue
        idx = int(c.get("linkIndex"))
        if edges.get(dst, {}).get("function") == "crossing":
            links.setdefault(tl, {})[idx] = {"index": idx, "kind": "crossing", "crossing": dst}
        else:
            links.setdefault(tl, {})[idx] = {"index": idx, "kind": "vehicle", "from": src, "to": dst, "dir": c.get("dir", "s"),
                                             "fromLane": int(c.get("fromLane"))}
    programs = {}
    for t in root.iter("tlLogic"):
        programs[(t.get("id"), t.get("programID"))] = {"offset": float(t.get("offset", 0)), "type": t.get("type"),
                                                       "phases": [(float(p.get("duration")), p.get("state")) for p in t.findall("phase")]}
    return {"edges": edges, "lanes": lanes, "links": {tl: [v[i] for i in sorted(v)] for tl, v in links.items()}, "via": via, "programs": programs}


def car_lanes(net: dict, edge: str):
    return [ln for ln in sorted(net["edges"][edge]["lanes"], key=lambda x: x["index"]) if ln["allow"] != "pedestrian"]


# ------------------------------------------------------------------ building (machine: netconvert)

def netconvert(args):
    import sumolib
    subprocess.run([sumolib.checkBinary("netconvert")] + args, check=True, capture_output=True, text=True)


def netconvert_version() -> str:
    import sumolib
    out = subprocess.run([sumolib.checkBinary("netconvert"), "--version"], capture_output=True, text=True).stdout
    return out.splitlines()[0].strip() if out else "?"


def build_na(name: str):
    """N-a and the two calibration speed streets: the existing builder, unchanged"""
    path = folder(name)
    os.makedirs(path, exist_ok=True)
    out = subprocess.run([sys.executable, BUILD_NETWORK, *na_options(name), "--out", path], check=True, capture_output=True, text=True).stdout
    with open(os.path.join(path, "stage2.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(dict(metadata(name), netconvert=netconvert_version()), f, indent=1)
    return out.strip().splitlines()[-1] if out.strip() else ""


def _programmes(d: dict, net: dict):
    """Composed base programmes: signals (with crossings and all-red on pedestrian streets) and feeders"""
    progs, extra = {}, {}
    red = cp.ALL_RED if d["sidewalks"] else 0.0
    for k in range(len(d["xs"])):
        tl = f"J{k}"
        arms = approach_edges(d, k)
        edge_arm = {inc: arm for arm, (inc, _) in arms.items()}
        crossing_arm = {}
        for link in net["links"][tl]:
            if link["kind"] == "crossing":
                crossed = net["edges"][link["crossing"]]["crossed"]
                hit = [arm for arm, (inc, outg) in arms.items() if inc in crossed or outg in crossed]
                if len(hit) != 1:
                    raise ValueError(f"crossing {link['crossing']} at {tl} crosses {crossed}: no single arm")
                crossing_arm[link["crossing"]] = hit[0]
        default = net["programs"][(tl, "0")]["phases"]
        yellow = next(p[0] for p in default if "y" in p[1])
        if d["source"]:   # N-p: the Study-1 street's base programme durations
            study = json.load(open(os.path.join(HERE, "arterial" if d["source"] == "base" else os.path.join("arterial_variants", d["source"]), "network.json")))
            sp = study["intersections"][k]["phases"]
            if float(sp[1][0]) != yellow:
                raise ValueError(f"{d['name']}: yellow {yellow} differs from the Study-1 street's {sp[1][0]}")
            green = {"NS": float(sp[0][0]), "EW": float(sp[2][0])}
        else:
            greens = [p[0] for p in default if "y" not in p[1] and ("G" in p[1] or "g" in p[1])]
            green = {"NS": greens[0], "EW": greens[-1]}
        phases = cp.compose_phases(net["links"][tl], edge_arm, crossing_arm, green, yellow, red)
        if not d["sidewalks"] and [p[1] for p in phases] != [p[1] for p in default]:
            raise ValueError(f"{d['name']} {tl}: composed programme {phases} differs from netconvert's {default}")
        progs[tl] = (phases, 0)
        extra[tl] = {"edge_arm": edge_arm, "crossing_arm": crossing_arm}
    if d["feeder"]:
        for tl, inbound in (("FW", "W_J0"), ("FE", "E_J0")):
            progs[tl] = (ci.feeder_phases(net["links"][tl], {inbound}), ci.FEEDER["offsets"][tl])
    return progs, extra


def _tll_text(progs) -> str:
    blocks = []
    for tl, (phases, offset) in progs.items():
        blocks.append(f'    <tlLogic id="{tl}" type="static" programID="0" offset="{offset:g}">\n'
                      + "\n".join(f'        <phase duration="{dur:g}" state="{state}"/>' for dur, state in phases) + "\n    </tlLogic>")
    return '<?xml version="1.0" encoding="UTF-8"?>\n<!-- Generated by c_networks.py -->\n<tlLogics>\n' + "\n".join(blocks) + "\n</tlLogics>\n"


def _programmes_ok(net: dict, progs, links_before) -> bool:
    for tl, (phases, offset) in progs.items():
        p = net["programs"].get((tl, "0"))
        if p is None or [(float(a), b) for a, b in p["phases"]] != [(float(a), b) for a, b in phases] or float(p["offset"]) != float(offset):
            return False
    return net["links"] == links_before


def _replace_programmes(text: str, progs) -> str:
    """Fallback if netconvert does not take the loaded programmes: replace the tlLogic elements of program 0 in the net file"""
    for tl, (phases, offset) in progs.items():
        block = (f'<tlLogic id="{tl}" type="static" programID="0" offset="{offset:g}">\n'
                 + "\n".join(f'        <phase duration="{dur:g}" state="{state}"/>' for dur, state in phases) + "\n    </tlLogic>")
        text, n = re.subn(rf'<tlLogic id="{re.escape(tl)}" type="static" programID="0"[^>]*>.*?</tlLogic>', lambda m: block, text, count=1, flags=re.S)
        if n != 1:
            raise ValueError(f"no programme 0 of {tl} in the net file")
    return text


def build_street(name: str):
    """N-p, N-i and the calibration streets with crossings or a feeder: two netconvert passes, then detectors and network.json"""
    d, path = design(name), write_inputs(name)
    with tempfile.TemporaryDirectory(prefix="stage2_build_") as tmp:
        first = os.path.join(tmp, "pass1.net.xml")
        args = ["--node-files", os.path.join(path, "arterial.nod.xml"), "--edge-files", os.path.join(path, "arterial.edg.xml")]
        if d["sidewalks"]:
            args += ["--connection-files", os.path.join(path, "arterial.con.xml")]
        netconvert(args + NETCONVERT_OPTIONS + ["-o", first])
        net1 = read_net(first)
        progs, extra = _programmes(d, net1)
        tll = os.path.join(path, "arterial.tll.xml")
        with open(tll, "w", encoding="utf-8", newline="\n") as f:
            f.write(_tll_text(progs))
        final = os.path.join(path, "arterial.net.xml")
        method = "netconvert"
        netconvert(["--sumo-net-file", first, "--tllogic-files", tll, "--no-turnarounds", "true", "-o", final])
        net = read_net(final)
        if not _programmes_ok(net, progs, net1["links"]):
            method = "replace"
            with open(first, encoding="utf-8") as f:
                text = _replace_programmes(f.read(), progs)
            with open(final, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            net = read_net(final)
            if not _programmes_ok(net, progs, net1["links"]):
                raise RuntimeError(f"{name}: the programmes could not be put into the net file")
    network = _network_json(d, net, progs, extra)
    _write_detectors(path, network, net)
    _write_actuated(path, network)
    with open(os.path.join(path, "network.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(network, f, indent=2)
    meta = dict(metadata(name), netconvert=netconvert_version(), tls_method=method)
    with open(os.path.join(path, "stage2.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=1)
    if d["sidewalks"]:
        write_person_files(name, network)
    return f"{name}: {len(network['intersections'])} signals, programmes by {method}"


def _network_json(d: dict, net: dict, progs, extra) -> dict:
    speed, n = kmh_speed(d["kmh"]), len(d["xs"])
    inters = []
    for k in range(n):
        tl = f"J{k}"
        approaches = {}
        for arm, (inc, outg) in approach_edges(d, k).items():
            lanes = car_lanes(net, inc)
            length = round(lanes[0]["length"], 2)
            up = None
            if d["feeder"] is None and arm == "w" and k > 0:
                up = {"tl": f"J{k - 1}", "approach": "w"}
            if d["feeder"] is None and arm == "e" and k < n - 1:
                up = {"tl": f"J{k + 1}", "approach": "e"}
            ap = {"edge": inc, "upstream": up, "length": length, "lanes": len(lanes)}
            if d["sidewalks"]:
                ap["lane_ids"] = [ln["id"] for ln in lanes]
                ap["out_edge"] = outg
            if d["family"] in ("N-i",) or d["name"] == "cal_feeder":
                ap["far_pos"] = FAR_POS if (d["feeder"] and arm in ("w", "e")) else round(max(FAR_POS, length - ci.FAR_FROM_STOP), 2)
                ap["chain"] = _chain(d, net, inc, arm)
            approaches[arm] = ap
        phases = progs[tl][0]
        spec = {"tl": tl, "x": d["xs"][k], "approaches": approaches, "phases": [[p[0], p[1]] for p in phases]}
        if d["sidewalks"]:
            edge_arm, crossing_arm = extra[tl]["edge_arm"], extra[tl]["crossing_arm"]
            spec["phase_groups"] = cp.phase_groups_of(phases, net["links"][tl], edge_arm)
            link_groups = []
            for link in net["links"][tl]:
                link_groups.append(cp.GROUP_OF_ARM[edge_arm[link["from"]]] if link["kind"] == "vehicle" else None)
            spec["link_groups"] = link_groups
            info = []
            for link in net["links"][tl]:
                if link["kind"] == "crossing":
                    cid = link["crossing"]
                    length = net["edges"][cid]["lanes"][0]["length"]
                    info.append({"id": cid, "link": link["index"], "arm": crossing_arm[cid], "group": cp.CROSSING_GROUP[crossing_arm[cid]],
                                 "length": round(length, 2), "ped_min": cp.ped_min_green(length)})
            spec["crossing_info"] = info
            spec["crossings"] = {c["id"]: c["group"] for c in info}
            spec["ped_min_green"] = {g: max(c["ped_min"] for c in info if c["group"] == g) for g in ("NS", "EW")}
        inters.append(spec)
    links = [d["xs"][k + 1] - d["xs"][k] for k in range(n - 1)]
    out = {"name": d["name"], "lanes": LANES, "intersections": inters,
           "kpi_edges": [a["edge"] for i in inters for a in i["approaches"].values()],
           "spacing": sum(links) / len(links) if links else 0.0, "spacings": links, "speed": speed, "zone_length": ZONE,
           "far_pos": FAR_POS, "cross_lanes": CROSS_LANES}
    if d["sidewalks"]:
        out["pedestrian_rules"] = {"walk": cp.WALK, "ped_speed": cp.PED_SPEED, "all_red": cp.ALL_RED, "vehicle_min_green": cp.VEHICLE_MIN_GREEN,
                                   "per_crossing_per_hour": cp.PED_PER_HOUR, "status": "design values unverified (c_pedestrians.py)"}
    if d["feeder"]:
        out["feeders"] = []
        for tl, (inbound, outbound, arm) in (("FW", ("W_J0", "FW_J0", "w")), ("FE", ("E_J0", "FE_J0", "e"))):
            first = next(link["index"] for link in net["links"][tl] if link["kind"] == "vehicle" and link["from"] == inbound)
            out["feeders"].append({"tl": tl, "approach": arm, "edge_in": inbound, "edge_out": outbound, "inbound_link": first,
                                   "lanes": len(car_lanes(net, inbound)), "offset": progs[tl][1], "phases": [[p[0], p[1]] for p in progs[tl][0]]})
        out["edge_note"] = ("W_J0 and E_J0 are the entry edges before the feeders FW and FE (names kept for scenarios.arterial_routes); "
                            "J0's main approaches are FW_J0 and FE_J0")
    return out


def _chain(d: dict, net: dict, approach: str, arm: str):
    """Edges from J0's stop line upstream to the network edge: length of the car lanes and distance from the edge's end to the stop line"""
    upstream = {"w": ["W_J0"] if d["feeder"] else [], "e": ["E_J0"] if d["feeder"] else [], "n": ["NE0_N0"], "s": ["SE0_S0"]}[arm]
    if d["feeder"] is None and arm in ("w", "e"):
        upstream = []
    chain = [{"edge": approach, "length": round(car_lanes(net, approach)[0]["length"], 2), "to_stop": 0.0, "feeder": None}]
    down = approach
    for edge in upstream:
        via = min(net["via"].get((edge, down), [0.0]))
        to_stop = chain[-1]["to_stop"] + chain[-1]["length"] + via
        feeder = {"W_J0": "FW", "E_J0": "FE"}.get(edge) if d["feeder"] else None
        chain.append({"edge": edge, "length": round(car_lanes(net, edge)[0]["length"], 2), "to_stop": round(to_stop, 2), "feeder": feeder})
        down = edge
    return chain


def _write_detectors(path: str, network: dict, net: dict):
    """As build_network.py: per car lane a loop at far_pos, a loop and an 80-m lane-area detector before the stop line"""
    lines = []
    for inter in network["intersections"]:
        for a in inter["approaches"].values():
            lanes = car_lanes(net, a["edge"])
            far = a.get("far_pos", network["far_pos"])
            for i, ln in enumerate(lanes):
                length = ln["length"]
                if length - ZONE <= far:
                    raise ValueError(f"{a['edge']}: lane of {length:.1f} m too short for the 80-m zone and the loop at {far} m")
                lines.append(f'    <inductionLoop id="far_{a["edge"]}_{i}" lane="{ln["id"]}" pos="{far:.2f}" period="5" file="NUL"/>')
                lines.append(f'    <inductionLoop id="adv_{a["edge"]}_{i}" lane="{ln["id"]}" pos="{length - ZONE:.2f}" period="5" file="NUL"/>')
                lines.append(f'    <laneAreaDetector id="zone_{a["edge"]}_{i}" lane="{ln["id"]}" pos="{length - ZONE:.2f}" '
                             f'endPos="{length - 0.1:.2f}" period="5" file="NUL"/>')
    with open(os.path.join(path, "arterial.det.xml"), "w", encoding="utf-8", newline="\n") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<!-- Generated by c_networks.py; edit that script instead. -->\n<additional>\n'
                + "\n".join(lines) + "\n</additional>\n")


def _write_actuated(path: str, network: dict):
    """SUMO actuated programme with the base programme's phases (greens 10-50 s, as build_network.py)"""
    blocks = []
    for inter in network["intersections"]:
        phases = []
        for duration, state in inter["phases"]:
            green = "y" not in state and ("G" in state or "g" in state)
            extra = f' minDur="{MIN_GREEN}" maxDur="{MAX_GREEN}"' if green else ""
            phases.append(f'        <phase duration="{duration:g}" state="{state}"{extra}/>')
        blocks.append(f'    <tlLogic id="{inter["tl"]}" type="actuated" programID="actuated" offset="0">\n' + "\n".join(phases) + "\n    </tlLogic>")
    with open(os.path.join(path, "actuated.add.xml"), "w", encoding="utf-8", newline="\n") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<!-- Generated by c_networks.py; edit that script instead. -->\n<additional>\n'
                + "\n".join(blocks) + "\n</additional>\n")


def write_person_files(name: str, network: dict = None):
    """Persons of an N-p street for the pilot and Stage-2 seeds (calibration street: its own seeds)"""
    network = network or json.load(open(os.path.join(folder(name), "network.json")))
    out = os.path.join(folder(name), "persons")
    os.makedirs(out, exist_ok=True)
    seeds = CALIBRATION_SEEDS if name in CALIBRATION else cp.PERSON_SEEDS
    return sum(cp.write_persons(os.path.join(out, f"persons_{s}.rou.xml"), network, name, s) for s in seeds)


def build(names):
    for name in names:
        started = time.time()
        msg = build_na(name) if (name in N_A or name in ("cal_k55", "cal_k80")) else build_street(name)
        print(f"{name:<13} {time.time() - started:5.1f} s  {msg}", flush=True)


# ------------------------------------------------------------------ discharge at speeds campaign_b.DISCHARGE lacks

def speeds_needed():
    """Speed buckets (km/h, rounded to 10 as campaign_b.discharge does) of Stage-2 networks that DISCHARGE lacks"""
    import campaign_b as b
    need = {}
    for name in stage2_names():
        kmh = options_design(na_options(name))["kmh"] if name in N_A else design(name)["kmh"]
        bucket = int(round(kmh_speed(kmh) * 3.6 / 10) * 10)
        if bucket not in b.DISCHARGE:
            need.setdefault(bucket, []).append((name, kmh))
    return need


def _discharge_job(job):
    register_calibration()
    import measure_discharge
    return measure_discharge.one(job)


def measure_discharge(streets=("cal_k55", "cal_k80"), workers=6, out_file=None):
    """measure_discharge.py's method on the calibration streets; writes calibration/discharge.json (or out_file)"""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    import numpy as np
    jobs = [(s, k) for s in streets for k in CALIBRATION_SEEDS]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        res = list(pool.map(_discharge_job, jobs))
    out = {}
    for street in streets:
        part = [r for r in res if r[0] == street]
        green, yellow = part[0][1], part[0][2]
        x = np.array([c for r in part for kind in r[3].values() for c in kind])
        m = x.mean(0)
        cum = np.cumsum(m)
        rate = (cum[green - 3] - cum[14]) / (green - 3 - 14)
        lost = 15 - cum[14] / rate
        used = m[green:].sum() / rate
        kmh = options_design(CALIBRATION[street]["options"])["kmh"]
        out[street] = {"kmh": kmh, "bucket": int(round(kmh_speed(kmh) * 3.6 / 10) * 10), "cycles": len(x), "green": green, "yellow": yellow,
                       "rate_per_lane": float(rate), "startup_loss": float(lost), "yellow_used": float(used), "by_second": m.round(3).tolist()}
        print(f"{street}: DISCHARGE[{out[street]['bucket']}] = ({rate:.3f}, {lost:.2f}, {used:.2f})   # measured at {kmh:g} km/h, {len(x)} cycles")
    with open(out_file or os.path.join(CALIBRATION_DIR, "discharge.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def install_discharge():
    """Add the calibration measurements to campaign_b.DISCHARGE in this process (runner hook; campaign_b.py is not changed)"""
    import campaign_b as b
    path = os.path.join(CALIBRATION_DIR, "discharge.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path}: run c_networks.py --discharge on the machine first")
    for row in json.load(open(path)).values():
        b.DISCHARGE.setdefault(row["bucket"], (round(row["rate_per_lane"], 3), round(row["startup_loss"], 2), round(row["yellow_used"], 2)))
    return b.DISCHARGE


# ------------------------------------------------------------------ vehicle route files: a manifest of SHA-256 instead of stored files

ROUTES = os.path.join(STAGE2_DIR, "ROUTES.txt")


def route_manifest(names, scenarios, seeds, pedestrian_capacity=False, out=ROUTES):
    """
    SHA-256 of every vehicle route file of Stage 2, generated as the runs will generate them (c_routes.routes_for: explicit
    vehicles, seeded; deterministic) and then deleted: storing them all would take about 1 GB. Run on the machine after
    --build and --discharge, once CAMPAIGN_C has fixed the levels and seeds; the runner checks each run's file with
    route_matches(). pedestrian_capacity: N-p demand levels with the all-red counted (c_pedestrians.capacity_plan).
    """
    import campaign_b as b
    import c_routes
    install_discharge()
    original = b.capacity_plan
    if pedestrian_capacity:
        b.capacity_plan = cp.capacity_plan
    rows = []
    try:
        for name in names:
            net = c_routes.load_network_json(folder(name))
            for sc in scenarios:
                for seed in seeds:
                    with tempfile.TemporaryDirectory() as tmp:
                        path = c_routes.routes_for(CONDITIONS[name], sc, net, tmp, seed)
                        rows.append(f"{_sha(path)}  {name}|{sc}|{seed}")
    finally:
        b.capacity_plan = original
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# SHA-256 of the Stage-2 vehicle route files (c_networks.route_manifest; pedestrian_capacity={pedestrian_capacity})\n")
        f.write("\n".join(rows) + "\n")
    print(f"wrote {out}: {len(rows)} route files")


def route_matches(name, scenario, seed, path) -> bool:
    """True if a run's vehicle route file is the one in ROUTES.txt"""
    key = f"{name}|{scenario}|{seed}"
    for line in open(ROUTES, encoding="utf-8"):
        if line.strip().endswith("  " + key) or line.strip().split("  ")[-1] == key:
            return line.split()[0] == _sha(path)
    return False


# ------------------------------------------------------------------ command line

def main(argv=None):
    p = argparse.ArgumentParser(description="Stage-2 networks: designs, build, fingerprints")
    p.add_argument("--list", action="store_true", help="print the designs (pure Python)")
    p.add_argument("--inputs", action="store_true", help="write the netconvert inputs of the networks built here (pure Python)")
    p.add_argument("--build", nargs="*", help="build: all, na, np, ni, cal or network names (needs netconvert)")
    p.add_argument("--persons", action="store_true", help="rewrite the person files of the N-p streets (needs their network.json)")
    p.add_argument("--fingerprints", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--discharge", action="store_true", help="measure the discharge on cal_k55 and cal_k80 (SUMO)")
    p.add_argument("--freeze", metavar="CAMPAIGN_C.md")
    p.add_argument("--refreeze", action="store_true", help="with --freeze: replace an existing FROZEN.txt (kept as FROZEN.<time>.txt); needs a deviation")
    p.add_argument("--routes", nargs=2, metavar=("SCENARIOS", "SEEDS"),
                   help="route manifest, e.g. x40ed,x55ed,x70ed,x85ed,x100ed 301-320 (after the protocol fixes them)")
    p.add_argument("--pedestrian-capacity", action="store_true", help="with --routes: N-p levels with the all-red counted")
    a = p.parse_args(argv)
    if a.list:
        for name in stage2_names() + list(CALIBRATION):
            print(f"{name:<13} {json.dumps(metadata(name))}")
        print("speed buckets campaign_b.DISCHARGE lacks:", speeds_needed())
    if a.inputs:
        for name in list(N_P) + list(N_I) + ["cal_ped", "cal_feeder"]:
            write_inputs(name)
        print("inputs written")
    if a.build is not None:
        groups = {"na": list(N_A), "np": list(N_P), "ni": list(N_I), "cal": list(CALIBRATION)}
        names = []
        for x in a.build or ["all"]:
            names += stage2_names() + list(CALIBRATION) if x == "all" else groups.get(x, [x])
        build(list(dict.fromkeys(names)))
    if a.persons:
        for name in list(N_P) + ["cal_ped"]:
            print(name, write_person_files(name), "persons")
    if a.fingerprints:
        write_fingerprints()
    if a.verify:
        verify()
    if a.discharge:
        measure_discharge()
    if a.routes:
        lo, _, hi = a.routes[1].partition("-")
        route_manifest(stage2_names(), a.routes[0].split(","), list(range(int(lo), int(hi or lo) + 1)), a.pedestrian_capacity)
    if a.freeze:
        freeze(a.freeze, refreeze=a.refreeze)


if __name__ == "__main__":
    main()

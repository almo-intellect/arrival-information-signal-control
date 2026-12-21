"""
The rollout oracle (Stage 1, item 1a): the arrivals at every stop-line zone in the next 60 s, found by running the simulation ahead.

At every closed 5-s bin (when every other forecast is issued), from the 24th bin on:
  1. copy the running simulation;
  2. run the copy for 60 s, every signal carrying out the plan its controller holds at that moment (campaign_b's RunB.plans:
     the time of the plan, the green group, and the times of all planned changes of light);
  3. count the vehicles entering each approach's stop-line zone (the advance loops adv_<edge>_<lane>, i.e. the forecasts' target
     `arrivals`) in 12 bins of 5 s;
  4. throw the copy away. The measured simulation never runs ahead, so it continues exactly as without the oracle.
The counts go to the controller as the forecast, through the same channel as every other forecast (predict_network).

Two ways to copy the simulation:

  fork  (arms `rollout`, `rollout-min`; the default). The worker process is forked: the child holds a copy-on-write copy of the whole
        in-process (libsumo) simulation, runs it 60 s ahead and sends the counts back through a pipe; the parent waits. The copy is
        exact (every vehicle, random-number generator, lane-change state, detector and signal), so with the same signal actions the
        rollout IS the future. The child cannot touch the parent's simulation (separate memory); its open files are re-pointed before
        it runs (written files and pipes to /dev/null, files being read to private copies at the same offset, so the route file the
        parent still reads keeps its offset). Needs Linux and libsumo (LIBSUMO_AS_TRACI=1): over a TraCI socket the child would
        drive the parent's SUMO, so that is refused.
  state (arm `rollout-state`; fallback). simulation.saveState in the measured run, simulation.loadState in a second SUMO (a helper
        process, `python c_oracle.py --serve`) that runs the rollout. Exact only as far as SUMO's state files are (see below); needs
        the measured run started with STATE_ARGS (sumo_args()).

What SUMO 1.24 saves (documentation Simulation/SaveAndLoad and source v1_24_0: MSFrame.cpp, MSStateHandler.cpp, MSNet.cpp,
MSVehicleControl.cpp, MSInsertionControl.cpp, MSRouteHandler.cpp), relevant to the state route:
  - random-number generators only with --save-state.rng true (default false); without it the reloaded run "behaves differently";
  - values with --save-state.precision decimals, default 2 (positions to 1 cm, speeds to 0.01 m/s): set 17 here;
  - not saved: the internal state of the lane-change model (and of car-following models that have one); RNG states are platform
    dependent;
  - signals: program, phase and time spent in the phase; the phase's end is recomputed from its programmed length (a green held by
    setPhaseDuration is re-held at the rollout's first second, as the controller does every second);
  - every vehicle in the vehicle dictionary is saved, including vehicles loaded from the route file but not yet departed (SUMO loads
    --route-steps = 200 s ahead), so the helper needs no route file;
  - loadState clears the detectors (their per-vehicle state is restored, their interval counts are not); the helper therefore counts
    entries by vehicle id;
  - loadState in the measured run itself is not usable: vehicles arriving during the rollout would write tripinfo records into the
    measured run's output, and the detectors' interval counts would be lost.

The rollout's signals (control "plans"), second by second as network_sim.NetworkRun.step and _execute do:
  - a green is held (hold_green_phase, 2 s, never past the maximum green) while the plan wants it, ended (setPhase to the next phase)
    when the plan's next change is due and the minimum green has passed, and ended at the maximum green in any case;
  - yellow and clearance phases run their programmed length (_keep_transition);
  - beyond the plan (after its last change, or once the maximum green ended a green the plan wanted to keep), each green runs to the
    maximum green ("max", arm `rollout`) or to the minimum green ("min", arm `rollout-min`). The planner itself assumes the green it ends
    with stays; the maximum green is the longest that can be.
  - a signal without a plan (controller options without levels, e.g. aydt) is beyond its plan from the start; bind() refuses such arms.
  - on streets with pedestrian crossings (N-p), a green running at the rollout's start that serves a pedestrian call is not ended
    before its pedestrian minimum (c_pedestrians.CallBook.need, passed as settings["running_min"]); calls made during the rollout
    are not foreseen (review finding 13, 2026-12-18; untested).
Control "program" leaves the signals alone (their programme runs; used by the fidelity test).

Rollouts per run: 696 in a one-hour scenario (at the bins closing at 120, 125, ..., 3595 s; none at 3600 s, after which no decision
follows), 720 in the measured hour of a two-hour one (the first hour gets no forecast). Rollouts near the end run past the run's
--end: libsumo's simulation.step does not check --end (source v1_24_0, libsumo/Simulation.cpp); a rollout cut short would be counted
in stats()['truncated'].

Cost (UNTESTED estimate, to be measured by the timing pilot in c_tests_info.py): each rollout is 60 simulated seconds with light
control plus a fork; with a normal one-hour run at about 12 s (11,000 runs per hour on 38 workers) and a rollout step of about
0.4-1.5 ms plus 2-10 ms per fork, about 2-7 times a normal run in total (fork mode). State mode adds a save and a load (about 0.5-1 MB
of XML each, most of it the 64 generators' states) per rollout.
"""
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SECONDS, BIN = 60, 5            # rollout length and bin (s): 12 bins, as every forecast
HISTORY = 24                    # bins before the first forecast, as every other forecast (extra_forecasters.SEQ)
HOLD = 2.0                      # network_sim.HOLD_SECONDS
STATE_ARGS = ["--save-state.rng", "true", "--save-state.precision", "17"]
KINDS = {"rollout": {"mode": "fork", "after": "max"},
         "rollout-min": {"mode": "fork", "after": "min"},
         "rollout-state": {"mode": "state", "after": "max"}}


def make(kind):
    """The forecaster of an arm whose forecast part is `kind` (rollout, rollout-min, rollout-state)"""
    if kind not in KINDS:
        raise ValueError(f"unknown rollout oracle {kind!r}; one of {sorted(KINDS)}")
    return Oracle(**KINDS[kind])


def is_rollout(kind):
    return kind in KINDS


# ---------------------------------------------------------------- what the rollout needs to know about the signals

def light_specs(lights, traci, min_green, default_min_green):
    """Per signal: approaches, groups, the green group of every phase of the running programme (None for yellow and clearance phases,
    as network_sim.Light.green_group and TrafficLightActuator.is_green_phase see them), the programmed phase lengths of network.json (for
    _keep_transition), the advance loops of every approach and the minimum green"""
    out = []
    for light in lights:
        program = traci.trafficlight.getProgram(light.tl)
        logic = next(l for l in traci.trafficlight.getAllProgramLogics(light.tl) if l.programID == program)
        phase_groups = []
        for phase in logic.phases:
            state = phase.state
            colors = {}
            for a in light.approaches:
                signals = [c for c, owner in zip(state, light.link_approach) if owner == a]
                colors[a] = "green" if any(c in "Gg" for c in signals) else "yellow" if any(c in "yY" for c in signals) else "red"
            greens = [g for g, members in light.groups.items() if any(colors[a] == "green" for a in members)]
            is_green = any(c in "Gg" for c in state) and not any(c in "yY" for c in state)
            phase_groups.append(greens[0] if len(greens) == 1 and is_green else None)
        out.append({"tl": light.tl, "approaches": list(light.approaches), "groups": {g: list(m) for g, m in light.groups.items()},
                    "phase_groups": phase_groups, "phases": len(logic.phases), "nominal": [float(p[0]) for p in light.spec["phases"]],
                    "loops": {a: [f"adv_{light.edges[a]}_{i}" for i in range(light.lane_counts[a])] for a in light.approaches},
                    "min_green": float(min_green.get(light.tl) or default_min_green)})
    return out


def plans_now(plans):
    """RunB.plans -> what the rollout needs: {tl: {'time': s, 'green': group, 'changes': [s after 'time', ...]}}"""
    return {tl: {"time": float(p["time"]), "green": p["green"], "changes": [int(c) for c in p["changes"]]}
            for tl, p in (plans or {}).items() if p and p.get("green") is not None}


class _Follower:
    """One signal carrying out its plan during a rollout (see the module docstring)"""

    def __init__(self, spec, plan, settings):
        self.spec, self.tl = spec, spec["tl"]
        names = list(spec["groups"])
        self.other = {names[0]: names[1], names[1]: names[0]}
        self.min_green, self.max_green, self.after = spec["min_green"], float(settings["max_green"]), settings["after"]
        # N-p streets (review finding 13): the green running at the rollout's start serves a pedestrian call and must last at least
        # this long (c_pedestrians.CallBook.need); None elsewhere, so the Study-1 streets are unchanged
        self.running_min = (settings.get("running_min") or {}).get(self.tl)
        self.start_phase = None
        self.on = plan is not None
        if self.on:
            self.first, self.times = plan["green"], [plan["time"] + c for c in plan["changes"]]

    def _min_green(self, phase):
        """The minimum green of this phase: raised by a pedestrian call for the green running at the start, until it ends"""
        if self.running_min is not None:
            if self.start_phase is None:
                self.start_phase = phase
            if phase == self.start_phase:
                return max(self.min_green, float(self.running_min))
            self.running_min = None
        return self.min_green

    def planned(self, tau):
        """The group the plan gives the green at time tau (yellow ignored)"""
        j = sum(1 for T in self.times if T <= tau + 1e-6)
        return self.first if j % 2 == 0 else self.other[self.first]

    def next_green(self, phase):
        groups = self.spec["phase_groups"]
        for i in range(1, len(groups) + 1):
            g = groups[(phase + i) % len(groups)]
            if g is not None:
                return g
        return None

    def _switch(self, tls, phase):
        tls.setPhase(self.tl, (phase + 1) % self.spec["phases"])

    def act(self, traci, tau):
        tls, tl = traci.trafficlight, self.tl
        phase = tls.getPhase(tl)
        groups = self.spec["phase_groups"]
        group = groups[phase] if phase < len(groups) else None
        spent = tls.getSpentDuration(tl)
        if group is None:                                   # yellow or clearance
            if self.running_min is not None and self.start_phase is not None:
                self.running_min = None                     # the called green has ended
            if self.on and self.planned(tau) != self.next_green(phase):
                self.on = False                             # the maximum green ended a green the plan wanted to keep
            nominal = self.spec["nominal"]
            if phase < len(nominal):                        # network_sim.NetworkRun._keep_transition
                remaining = tls.getNextSwitch(tl) - tau
                if remaining < nominal[phase] - spent - 0.5:
                    tls.setPhaseDuration(tl, max(nominal[phase] - spent, 0.0))
            return
        if spent >= self.max_green:                         # planners.decide: FORCE_SWITCH at the maximum green
            if self.on and self.planned(tau) == group:
                self.on = False
            self._switch(tls, phase)
            return
        min_green = self._min_green(phase)
        if self.on:
            due = self.planned(tau) != group
        else:
            due = spent >= (self.max_green if self.after == "max" else min_green)
        if due:
            if spent >= min_green:                          # TrafficLightActuator.terminate_green_phase
                self._switch(tls, phase)
            return                                          # refused: no other command this second (NetworkRun._execute)
        remaining = tls.getNextSwitch(tl) - tau             # TrafficLightActuator.hold_green_phase(tl, 2 s)
        target = max(min(max(remaining, HOLD), self.max_green - spent), 0.0)
        if abs(target - remaining) > 1e-6:
            tls.setPhaseDuration(tl, target)


def rollout(traci, start, specs, plans, settings, count="intervals"):
    """
    Run the simulation `settings['seconds']` s ahead from time `start` and return {tl: {approach: [vehicles per bin]}}.
    count 'intervals': the advance loops' own 5-s counts (getLastIntervalVehicleNumber, as network_sim.Light.measure_bin; exact copy only);
    count 'ids': new vehicle ids on each loop, second by second; vehicles already over a loop at the start are not counted (after loadState).
    """
    seconds, bin_s = int(settings["seconds"]), int(settings["bin"])
    n_bins = seconds // bin_s
    followers = [_Follower(s, plans.get(s["tl"]), settings) for s in specs] if settings["control"] == "plans" else []
    counts = {s["tl"]: {a: [0] * n_bins for a in s["approaches"]} for s in specs}
    loops = [(s["tl"], a, loop) for s in specs for a, ls in s["loops"].items() for loop in ls]
    seen = {}
    if count == "ids":
        il = traci.inductionloop
        for _, _, loop in loops:
            lane, pos, over = il.getLaneID(loop), il.getPosition(loop), set()
            for v in traci.lane.getLastStepVehicleIDs(lane):
                front = traci.vehicle.getLanePosition(v)
                if front >= pos and front - traci.vehicle.getLength(v) <= pos:
                    over.add(v)
            seen[loop] = over
    truncated = 0
    for k in range(seconds):
        tau = start + k
        for f in followers:
            f.act(traci, tau)
        try:
            traci.simulationStep()
        except Exception:                                   # past the simulation's end: the remaining bins stay 0
            truncated = seconds - k
            break
        if count == "intervals":
            if (k + 1) % bin_s == 0:
                j = (k + 1) // bin_s - 1
                for tl, a, loop in loops:
                    counts[tl][a][j] += traci.inductionloop.getLastIntervalVehicleNumber(loop)
        else:
            j = k // bin_s
            for tl, a, loop in loops:
                for v in traci.inductionloop.getLastStepVehicleIDs(loop):
                    if v not in seen[loop]:
                        seen[loop].add(v)
                        counts[tl][a][j] += 1
    return counts, truncated


# ---------------------------------------------------------------- fork mode

def _isolate_files(keep):
    """In the forked child: written files, pipes and sockets -> /dev/null; files open for reading -> a private copy at the same offset
    (the offset of a shared descriptor is shared with the parent). Standard input, output and error are left alone."""
    import fcntl
    devnull = os.open(os.devnull, os.O_RDWR)
    for name in os.listdir("/proc/self/fd"):
        fd = int(name)
        if fd < 3 or fd in keep or fd == devnull:
            continue
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
            flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        except OSError:
            continue
        try:
            if target.startswith("/") and os.path.isfile(target) and (flags & os.O_ACCMODE) == os.O_RDONLY:
                offset = os.lseek(fd, 0, os.SEEK_CUR)
                private = os.open(target, os.O_RDONLY)
                os.lseek(private, offset, os.SEEK_SET)
                os.dup2(private, fd)
                os.close(private)
            else:
                os.dup2(devnull, fd)
        except OSError:
            os.dup2(devnull, fd)


def fork_rollout(traci, start, specs, plans, settings, timeout=300.0):
    """The rollout in a forked copy of this process; returns (counts, truncated)"""
    r, w = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)   # Python 3.12 warns about fork() in a process with threads
        pid = os.fork()
    if pid == 0:                                              # the child: never returns
        try:
            os.close(r)
            _isolate_files({w})
            counts, truncated = rollout(traci, start, specs, plans, settings, "intervals")
            out = {"counts": counts, "truncated": truncated}
        except BaseException as error:                        # noqa: B902 - everything goes back to the parent
            import traceback
            out = {"error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc()}
        try:
            view = memoryview(json.dumps(out).encode())
            while view:
                view = view[os.write(w, view):]
        finally:
            os._exit(0)
    os.close(w)
    chunks, deadline = [], time.time() + timeout
    try:
        while True:
            left = deadline - time.time()
            if left <= 0 or not select.select([r], [], [], left)[0]:
                os.kill(pid, signal.SIGKILL)
                raise TimeoutError(f"rollout at {start} s took more than {timeout} s")
            data = os.read(r, 1 << 16)
            if not data:
                break
            chunks.append(data)
    finally:
        os.close(r)
        _, status = os.waitpid(pid, 0)
    out = json.loads(b"".join(chunks).decode()) if chunks else {"error": f"the rollout process sent nothing (wait status {status})"}
    if "error" in out:
        raise RuntimeError(f"rollout at {start} s failed: {out['error']}\n{out.get('trace', '')}")
    return out["counts"], out["truncated"]


# ---------------------------------------------------------------- state mode

class Shadow:
    """A helper process with its own SUMO that loads the measured run's saved state and runs the rollout"""

    def __init__(self, sumo_cmd, specs, timeout=300.0):
        base = "/dev/shm" if os.path.isdir("/dev/shm") else None
        self.folder, self.timeout = tempfile.mkdtemp(prefix="rollout_state_", dir=base), timeout
        self.path = os.path.join(self.folder, "state.xml")
        self.proc = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     cwd=self.folder, env=dict(os.environ))
        self.call({"cmd": "start", "sumo": sumo_cmd, "specs": specs})

    def call(self, message):
        self.proc.stdin.write((json.dumps(message) + "\n").encode())
        self.proc.stdin.flush()
        if not select.select([self.proc.stdout], [], [], self.timeout)[0]:
            self.proc.kill()
            raise TimeoutError(f"the rollout helper did not answer within {self.timeout} s")
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"the rollout helper stopped (exit code {self.proc.poll()})")
        out = json.loads(line.decode())
        if "error" in out:
            raise RuntimeError(f"rollout helper: {out['error']}\n{out.get('trace', '')}")
        return out

    def roll(self, traci, start, plans, settings):
        traci.simulation.saveState(self.path)
        out = self.call({"cmd": "roll", "state": self.path, "start": start, "plans": plans, "settings": settings})
        return out["counts"], out["truncated"]

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write(b'{"cmd": "stop"}\n')
                self.proc.stdin.flush()
                self.proc.wait(10)
        except Exception:
            self.proc.kill()
        shutil.rmtree(self.folder, ignore_errors=True)


def serve():
    """The helper's loop (state mode): one JSON line in, one JSON line out; SUMO's own messages go to /dev/null"""
    reply_to = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    traci, specs = None, None
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        message = json.loads(line)
        try:
            if message["cmd"] == "start":
                import traci as _traci
                traci, specs = _traci, message["specs"]
                traci.start(message["sumo"])
                reply = {"ok": True}
            elif message["cmd"] == "roll":
                traci.simulation.loadState(message["state"])
                counts, truncated = rollout(traci, message["start"], specs, message["plans"], message["settings"], "ids")
                reply = {"counts": counts, "truncated": truncated}
            else:
                if traci is not None:
                    traci.close()
                reply_to.write(json.dumps({"ok": True}) + "\n")
                break
        except Exception as error:
            import traceback
            reply = {"error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc()}
        reply_to.write(json.dumps(reply) + "\n")


def shadow_command(run):
    """The helper's SUMO: the measured run's network, detectors and programmes, no route file (the vehicles come with the state)"""
    import sumolib
    additional = [run.det_file]
    if run.base_program == "actuated" or run.network.get("uncontrolled"):
        additional.append(os.path.join(run.network["folder"], "actuated.add.xml"))
    return [sumolib.checkBinary("sumo"), "-n", run.net_file, "--additional-files", ",".join(additional), "--seed", str(run.seed),
            "--begin", "0", "--end", str(int(run.end) + 10 * SECONDS), "--step-length", "1.0", "--no-step-log", "true", "--no-warnings", "true",
            "--tripinfo-output", os.devnull, "--tripinfo-output.write-unfinished", "true"]


# ---------------------------------------------------------------- the forecaster

def uses_libsumo(traci):
    return "libsumo" in getattr(traci.simulation.getTime, "__module__", "") or ("LIBSUMO_AS_TRACI" in os.environ and not hasattr(traci, "main"))


class Oracle:
    """
    The rollout oracle as a forecaster: bind(run) after the run's setup (campaign.make_run_class does this for every forecaster with a
    bind method), then predict_network(lights) at every closed bin. stats() gives the cost; close() ends the helper (state mode).
    """

    seq_length = HISTORY

    def __init__(self, mode="fork", after="max", control="plans", timeout=300.0):
        if mode not in ("fork", "state") or after not in ("max", "min") or control not in ("plans", "program"):
            raise ValueError("mode fork|state, after max|min, control plans|program")
        self.mode, self.after, self.control, self.timeout = mode, after, control, timeout
        self.name = {"fork": "rollout", "state": "rollout-state"}[mode] + ("-min" if after == "min" else "")
        self.run, self.shadow, self.specs = None, None, None
        self.rollouts, self.seconds, self.slowest, self.truncated = 0, 0.0, 0.0, 0

    def sumo_args(self):
        """Extra options for the measured run's SUMO (campaign_b's RunB.start_sumo adds them when the forecaster has this method)"""
        return list(STATE_ARGS) if self.mode == "state" else []

    def bind(self, run):
        import network_sim as ns
        self.run, traci = run, ns.traci
        options = getattr(run, "options", "")
        if self.control == "plans" and not (any(ch.isdigit() for ch in options) or "S" in options or "Q" in options):
            raise ValueError("the rollout oracle needs a controller that keeps plans: options with a number of changes (e.g. aydt3) or S/Q")
        # the run made a vehicle table because this forecaster has bind(); nothing here reads it, so its subscriptions are not made
        if getattr(run, "vehicles", None) is not None and "p" not in options and run.controller not in ("tracked", "teacher") \
                and not getattr(run, "pressure_rule", None) and not getattr(run, "record_policy", False):
            run.vehicles = None
        self.attach(traci, run.lights, {l.tl: l.min_green for l in run.lights}, run.rules.min_green, run.rules.max_green,
                    shadow_command(run) if self.mode == "state" else None)

    def attach(self, traci, lights, min_green, default_min_green, max_green, sumo_cmd=None, end=None):
        """What bind() does without a campaign run (used by the fidelity test): the signals' rollout data and, in state mode, the helper"""
        if self.mode == "fork":
            if not hasattr(os, "fork") or not os.path.isdir("/proc/self/fd"):
                raise RuntimeError("fork mode needs Linux")
            if not uses_libsumo(traci):
                raise RuntimeError("fork mode needs libsumo (LIBSUMO_AS_TRACI=1): over a TraCI socket the copy would drive the measured SUMO")
        self.traci, self.max_green, self.end = traci, float(max_green), end
        self.specs = light_specs(lights, traci, min_green, default_min_green)
        if self.mode == "state":
            try:
                if str(traci.simulation.getOption("save-state.rng")).lower() not in ("true", "1"):
                    raise RuntimeError("state mode needs the measured run started with " + " ".join(STATE_ARGS))
            except AttributeError:
                warnings.warn("cannot check --save-state.rng (simulation.getOption missing); make sure STATE_ARGS are given")
            self.shadow = Shadow(sumo_cmd, self.specs, self.timeout)

    def settings(self):
        return {"seconds": SECONDS, "bin": BIN, "max_green": self.max_green, "after": self.after, "control": self.control}

    def forecast_at(self, start, plans, running_min=None):
        """{tl: {approach: counts [12]}} from a rollout starting now (time `start`). running_min: {tl: s} minimum length of the green
        running now where it serves a pedestrian call (N-p streets; review finding 13)"""
        began = time.time()
        settings = self.settings()
        if running_min:
            settings["running_min"] = {tl: float(v) for tl, v in running_min.items()}
        if self.mode == "fork":
            counts, truncated = fork_rollout(self.traci, start, self.specs, plans, settings, self.timeout)
        else:
            counts, truncated = self.shadow.roll(self.traci, start, plans, settings)
        took = time.time() - began
        self.rollouts += 1; self.seconds += took; self.slowest = max(self.slowest, took); self.truncated += bool(truncated)
        return counts

    def predict_network(self, lights):
        out = {light.tl: None for light in lights}
        if any(len(light.bins[light.approaches[0]]) < self.seq_length for light in lights):
            return out
        start = self.traci.simulation.getTime()
        end = self.run.end if self.run is not None else self.end
        if end is not None and start >= end:                  # no decision follows the last bin
            return out
        counts = self.forecast_at(start, plans_now(getattr(self.run, "plans", {}) if self.run is not None else {}), self.pedestrian_minima(lights))
        return {light.tl: {a: np.asarray(counts[light.tl][a], dtype=np.float32) for a in light.approaches} for light in lights}

    def pedestrian_minima(self, lights):
        """{tl: required length of the running green} where it serves a pedestrian call (c_pedestrians.PedestrianRun.ped_book)"""
        book = getattr(self.run, "ped_book", None) if self.run is not None else None
        if book is None:
            return {}
        out = {}
        for light in lights:
            need = book.need(light.tl, light.green_group())
            if need is not None:
                out[light.tl] = need
        return out

    def stats(self):
        return {"mode": self.mode, "after": self.after, "rollouts": self.rollouts, "seconds": round(self.seconds, 2),
                "ms_per_rollout": round(1000 * self.seconds / max(self.rollouts, 1), 2), "slowest_ms": round(1000 * self.slowest, 1),
                "truncated": self.truncated}

    def close(self):
        if self.shadow is not None:
            self.shadow.close()
            self.shadow = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


if __name__ == "__main__":
    if "--serve" in sys.argv:
        serve()
    else:
        print(__doc__)

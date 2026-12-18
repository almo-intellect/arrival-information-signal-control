"""
Schedule-driven signal control (SchIC, the core of SURTRAC) for the two-group lights of this study, after the sources named in schic.c.

Where the sources leave something open (noted in experiments/CAMPAIGN_B.md): forecasts are fractions of vehicles per 5 s, so there is no
threshold clustering (variant F1 of the source), each 5-s step is a cluster; two approaches of a phase with unequal queues are served until the longer one is empty;
with nobody waiting or coming the light rests in its green; a decision is taken every second with an extension of 1 s.
"""
import ctypes
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_lib = None
MAX_CHANGES = 16
EPS = 0.01  # vehicles: smaller clusters are left out


def library():
    global _lib
    if _lib is None:
        from planners import compiled
        path, source = compiled("schic.c"), os.path.join(HERE, "schic.c")
        if not os.path.exists(path):
            tmp = f"{path}.{os.getpid()}"
            subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", tmp, source, "-lm"], check=True)
            os.replace(tmp, path)
        _lib = ctypes.CDLL(path)
        d, i, a = ctypes.c_double, ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        _lib.schic.argtypes = [i, a, a, a, a, i, a, a, a, a, i, d, d, d, d, d, i, a, a, i, a]
        _lib.schic.restype = i
    return _lib


def clusters(queues, arrivals, rates, window=5):
    """Clusters [vehicles, first arrival, last arrival, shortest service time] of one phase: the queue, joined by the arrivals it meets
    ("anticipated queue"), then the arrivals in steps of `window` seconds (the forecast's bins). The approaches of the phase are served side by
    side, so a cluster takes as long as its fuller approach. queues [approaches], arrivals [approaches, seconds], rates [approaches]: vehicles/s"""
    q, r, x = np.asarray(queues, float), np.asarray(rates, float), np.asarray(arrivals, float)
    steps = int(np.ceil(x.shape[1] / window))
    n = np.stack([x[:, h * window:(h + 1) * window].sum(axis=1) for h in range(steps)], axis=1)
    out, h = [], 0
    if q.sum() > EPS:
        dur = float(np.max(q / r))
        while h < steps and h * window <= dur:
            come, arr = n[:, h], float(h * window); h += 1
            if come.sum() <= EPS:
                continue
            grown = float(np.max((q + come) / r))
            if grown >= arr + window or come.sum() / window >= q.sum() / dur:   # the queue still stands when the last vehicle arrives
                q = q + come; dur = max(dur, grown)
                continue
            clear = max([arr, dur] + [(qa - na * arr / window) / (ra - na / window) for qa, na, ra in zip(q, come, r) if ra > na / window])
            part = min(max((clear - arr) / window, 0.0), 1.0)                  # this share of the cluster still meets the queue
            q = q + part * come; dur = max(dur, float(np.max(q / r)))
            rest = (1 - part) * come
            out.append([q.sum(), 0.0, dur, dur])
            if rest.sum() > EPS:
                out.append([rest.sum(), max(arr + part * window, dur), arr + window, float(np.max(rest / r))])
                out[-1][2] = max(out[-1][2], out[-1][1] + out[-1][3])
            break
        if not out:
            out.append([q.sum(), 0.0, dur, dur])
    for k in range(h, steps):
        come = n[:, k]
        if come.sum() > EPS:
            service = float(np.max(come / r)); out.append([come.sum(), float(k * window), k * window + max(float(window), service), service])
    return np.asarray(out, dtype=np.float64).reshape(-1, 4)


def schedule(green, spent, queues, arrivals, saturations, groups, gmin, gmax, yellow, startup, dynamics=True):
    """(phase of the first job or None, its arrival, its planned start, times of the planned changes, delay)"""
    names = [green, next(g for g in groups if g != green)]
    c = [clusters([queues[a] for a in groups[g]], np.vstack([arrivals[a] for a in groups[g]]), [saturations[a] for a in groups[g]]) for g in names]
    first, changes, delay = np.zeros(2), np.zeros(MAX_CHANGES), np.zeros(1)
    col = lambda x, k: np.ascontiguousarray(x[:, k]) if len(x) else np.zeros(1)
    job = library().schic(len(c[0]), col(c[0], 0), col(c[0], 1), col(c[0], 2), col(c[0], 3), len(c[1]), col(c[1], 0), col(c[1], 1), col(c[1], 2), col(c[1], 3), 0, float(spent), float(gmin), float(yellow), float(startup),
                          2 * yellow + gmin, int(dynamics), first, changes, MAX_CHANGES, delay)
    return job, first[0], first[1], [float(x) for x in changes if x >= 0], float(delay[0]), (len(c[0]), len(c[1]))


def decide(green, spent, queues, arrivals, cfg, saturations, groups, yellow, plan=None, dynamics=True):
    """The extension decision, every second: go on if the first job belongs to the running phase and comes before the light could serve the other phase and return"""
    from pressure_controller import Decision
    if green is None:
        return Decision("MAINTAIN", "yellow clearance in progress", "none")
    job, arrival, start, changes, _, n = schedule(green, spent, queues, arrivals, saturations, groups, cfg.min_green, cfg.max_green, yellow, cfg.startup, dynamics)
    if plan is not None:
        plan[:] = [min(changes[0], max(cfg.max_green - spent, 0.0))] + changes[1:] if changes else ([max(cfg.max_green - spent, 0.0)] if spent + cfg.horizon > cfg.max_green and n[1] else [])
    if spent < cfg.min_green:
        return Decision("EXTEND", "minimum green", "none", k1=int(cfg.min_green - spent))
    if spent >= cfg.max_green and n[1]:
        return Decision("FORCE_SWITCH", "maximum green reached", "safety", k1=0)
    if job == 1 or (job == 0 and n[1] and arrival >= 2 * yellow + cfg.min_green):
        return Decision("SWITCH", "the schedule starts with the other phase", "switch", k1=0)
    return Decision("EXTEND", "the schedule starts with the running phase", "none", k1=int(changes[0]) if changes else int(cfg.horizon))

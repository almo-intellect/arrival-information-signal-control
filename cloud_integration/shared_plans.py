"""
Forecasts without any training for campaign B.

    dispersed   upstream loop counts after the platoon dispersion formula of Robertson (1969): travel time t spreads with the smoothing
                factor F = 1 / (1 + 0.35 * 0.8 t), first arrivals after 0.8 t; beyond the known counts, the recent average
    shared      upstream loop counts shifted by the travel time; beyond that, the departures the upstream light plans for itself (its queue,
                its own arrivals and its planned changes of light), as neighbouring lights share them in schedule-driven control
    sharedflat  as shared, but the upstream light's plan ends with its next change (what a light without a long plan could tell)
"""
import math

import numpy as np

from extra_forecasters import PRED, HistoryForecaster
from traffic_features import BIN_SECONDS

JUNCTION = 20.0  # m between the upstream stop line and the start of the link


class Dispersed(HistoryForecaster):
    name = "dispersed"

    def predict_batch(self, histories):
        h = np.asarray(histories, dtype=np.float64)
        recent, T = h[:, -6:, self.arrivals].mean(axis=1), h.shape[1]
        out = np.zeros((len(h), PRED))
        for b in range(len(h)):
            t = h[b, -1, self.travel]; first = 0.8 * t; F = 1.0 / (1.0 + 0.35 * first)
            far = np.concatenate([np.repeat(h[b, :, self.far] / BIN_SECONDS, BIN_SECONDS), np.full(PRED * BIN_SECONDS, h[b, -6:, self.far].mean() / BIN_SECONDS)])
            q, y = recent[b] / BIN_SECONDS, np.zeros(len(far))
            lag = int(round(first))
            for s in range(len(far)):
                q = F * (far[s - lag] if s >= lag else far[0]) + (1 - F) * q; y[s] = q
            out[b] = y[T * BIN_SECONDS:].reshape(PRED, BIN_SECONDS).sum(axis=1)
        return out.astype(np.float32)


class Shared(HistoryForecaster):
    name, flat = "shared", False

    def bind(self, run):
        self.run, self.last = run, {}

    def predict_network(self, lights):
        import planners as pl
        out = {light.tl: None for light in lights}
        histories = [light.history(self.seq_length) for light in lights]
        if any(h is None for h in histories):
            return out
        run, seconds, sent = self.run, (PRED + 1) * BIN_SECONDS, {}
        now = run.now
        for light in lights:                                   # what every light plans to send
            plan = run.plans.get(light.tl)
            if plan is None:
                continue
            old = self.last.get(light.tl)
            shift = now - plan["time"]
            changes = [c - shift for c in plan["changes"]]
            if self.flat:
                changes = changes[:1]
            for a in light.approaches:
                sent[(light.tl, a)] = pl.departures(light, a, plan["green"], plan["spent"] + shift, changes, run.zones[light.tl], old, BIN_SECONDS, run.corrected,
                                                    run.saturations[light.tl][a], run.yellow, seconds, run.queue_behind(light, a) if "q" in run.options else 0.0)
        for light, h in zip(lights, histories):
            h = np.asarray(h, dtype=np.float64); out[light.tl] = {}
            for i, a in enumerate(light.approaches):
                travel, speed = h[i, -1, self.travel], run.network["speed"]
                recent = h[i, -6:, self.arrivals].mean() / BIN_SECONDS
                lag, total = int(round(travel)), PRED * BIN_SECONDS
                far = np.repeat(h[i, :, self.far] / BIN_SECONDS, BIN_SECONDS)
                x = np.full(total, recent)
                x[:min(lag, total)] = far[len(far) - lag:][:total] if lag else 0
                up = light.upstream[a]
                if up is not None and (up["tl"], up["approach"]) in sent:
                    gap = int(round((JUNCTION + run.network["far_pos"]) / speed))   # stop line to upstream loop
                    upstream = next(l for l in lights if l.tl == up["tl"])
                    side = up.get("side") or [b for members in upstream.groups.values() if up["approach"] not in members for b in members]
                    turn = run.turn_share                            # known from a turning count: arterial vehicles turn at one of the lights
                    flow = (1 - turn / len(lights)) * sent[(up["tl"], up["approach"])] + sum(turn / 2 * sent[(up["tl"], b)] for b in side)
                    begin = lag
                    later = np.concatenate([np.full(gap, flow[0]), flow])
                    n = max(0, total - begin); x[begin:begin + n] = later[:n]
                out[light.tl][a] = x.reshape(PRED, BIN_SECONDS).sum(axis=1).astype(np.float32)
        self.last = out
        return out


class SharedFlat(Shared):
    name, flat = "sharedflat", True


class Projection1s(Shared):
    """Added after the review of the paper, to separate the two differences between the projection and the shared plans: as the shared
    plans (upstream counts moved forward by the travel time rounded to the second), but beyond the travel time the recent average instead of
    the upstream signal's plan. Approaches without an upstream signal get exactly what the shared plans give them."""
    name = "projection1s"

    def predict_network(self, lights):
        out = {light.tl: None for light in lights}
        histories = [light.history(self.seq_length) for light in lights]
        if any(h is None for h in histories):
            return out
        for light, h in zip(lights, histories):
            h = np.asarray(h, dtype=np.float64); out[light.tl] = {}
            for i, a in enumerate(light.approaches):
                travel = h[i, -1, self.travel]
                recent = h[i, -6:, self.arrivals].mean() / BIN_SECONDS
                lag, total = int(round(travel)), PRED * BIN_SECONDS
                far = np.repeat(h[i, :, self.far] / BIN_SECONDS, BIN_SECONDS)
                x = np.full(total, recent)
                x[:min(lag, total)] = far[len(far) - lag:][:total] if lag else 0
                out[light.tl][a] = x.reshape(PRED, BIN_SECONDS).sum(axis=1).astype(np.float32)
        self.last = out
        return out

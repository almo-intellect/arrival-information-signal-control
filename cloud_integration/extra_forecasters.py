"""
Forecasts that take the compact forecaster's place in the look-ahead controller.

They enter through the same channel as forecasters.VisuArterialForecaster (predict_network) and
start after the same 24 bins of history, so only the forecast differs between two arms.

    projection  cars counted at the upstream loop arrive one free-flow travel time later; beyond
                that, the average of the last 6 bins (the reference of network_sim.ForecastCheck)
    balance     cars between the two loops (counted in minus counted out over 24 bins) arrive
                evenly over the travel time; beyond that, the recent average
    recent      every bin = the average of the last 6 bins
    stock       as balance, but with the cars between the loops counted over the whole run; replaces
                balance, which only sees how that number changed within 24 bins (found in review)
    ridge       linear model on the compact forecaster's inputs (fit_ridge.py)
    oracle-*    arrivals projected from the true positions and speeds of the cars (simulation
                only), exact or with a fixed error; it needs the running simulation (bind)
    replay-*    a closer oracle: arrivals at the network's entries are replayed from a run of the same
                traffic, and cars crossing or queueing at a green upstream light are included
"""

import zlib
from typing import Dict, Optional

import numpy as np

from traffic_features import BIN_SECONDS

SEQ, PRED = 24, 12
RECENT_BINS = 6
MIN_SPEED = 7.0  # m/s: a moving car is projected at least this fast (as in network_sim.tracked_profile)
# name -> error added to the exact projection; fixed before any run (experiments/CAMPAIGN_A.md)
ORACLE_VARIANTS = {
    "exact": {}, "noise025": {"sigma": 0.25}, "noise05": {"sigma": 0.5}, "noise10": {"sigma": 1.0},
    "noise20": {"sigma": 2.0}, "bias08": {"factor": 0.8}, "bias12": {"factor": 1.2},
    "late1": {"shift": 1}, "late2": {"shift": 2}, "early1": {"shift": -1},
}


class HistoryForecaster:
    """A forecast computed from each approach's recorded bins"""

    name = "history"
    seq_length = SEQ

    def __init__(self):
        from network_sim import APPROACH_FEATURES
        self.arrivals, self.far, self.travel = (APPROACH_FEATURES.index(n) for n in ("arrivals", "far", "travel_time"))

    def predict_batch(self, histories: np.ndarray) -> np.ndarray:
        """histories [B, T, recorded features] -> forecast arrivals [B, PRED]"""
        raise NotImplementedError

    def predict_network(self, lights) -> Dict[str, Optional[Dict[str, np.ndarray]]]:
        out: Dict[str, Optional[Dict[str, np.ndarray]]] = {light.tl: None for light in lights}
        histories = [light.history(self.seq_length) for light in lights]
        if any(h is None for h in histories):
            return out
        pred, offset = self.predict_batch(np.concatenate(histories)), 0
        for light in lights:
            out[light.tl] = {a: pred[offset + i] for i, a in enumerate(light.approaches)}
            offset += len(light.approaches)
        return out

    def _recent(self, h: np.ndarray) -> np.ndarray:
        return np.repeat(h[:, -RECENT_BINS:, self.arrivals].mean(axis=1, keepdims=True), PRED, axis=1)

    def _lags(self, h: np.ndarray) -> np.ndarray:
        return np.maximum(1, np.ceil(h[:, -1, self.travel] / BIN_SECONDS)).astype(int)


class Projection(HistoryForecaster):
    name = "projection"

    def predict_batch(self, histories):
        h = np.asarray(histories, dtype=np.float64)
        out = self._recent(h)
        for b, lag in enumerate(self._lags(h)):
            n = min(lag, PRED)
            first = h.shape[1] - lag  # bin j ahead = the upstream count of `lag` bins before it
            out[b, :n] = h[b, first:first + n, self.far]
        return out.astype(np.float32)


class Balance(HistoryForecaster):
    name = "balance"

    def predict_batch(self, histories):
        h = np.asarray(histories, dtype=np.float64)
        out = self._recent(h)
        stock = np.maximum(h[..., self.far].sum(axis=1) - h[..., self.arrivals].sum(axis=1), 0.0)
        for b, lag in enumerate(self._lags(h)):
            out[b, :min(lag, PRED)] = stock[b] / lag
        return out.astype(np.float32)


def stock_forecast(entered, left, recent, lags):
    """Cars between the loops (counted in minus counted out since the start) spread over the travel time"""
    out = np.repeat(np.asarray(recent, dtype=np.float64)[:, None], PRED, axis=1)
    stock = np.maximum(np.asarray(entered, dtype=np.float64) - np.asarray(left, dtype=np.float64), 0.0)
    for b, lag in enumerate(lags):
        out[b, :min(lag, PRED)] = stock[b] / lag
    return out.astype(np.float32)


class Stock(HistoryForecaster):
    name = "stock"

    def predict_network(self, lights):
        if any(len(light.bins[light.approaches[0]]) < self.seq_length for light in lights):
            return {light.tl: None for light in lights}
        rows = [np.asarray(light.bins[a], dtype=np.float64) for light in lights for a in light.approaches]
        pred, k, out = stock_forecast([r[:, self.far].sum() for r in rows], [r[:, self.arrivals].sum() for r in rows],
                                      [r[-RECENT_BINS:, self.arrivals].mean() for r in rows],
                                      [max(1, int(np.ceil(r[-1, self.travel] / BIN_SECONDS))) for r in rows]), 0, {}
        for light in lights:
            out[light.tl] = {a: pred[k + i] for i, a in enumerate(light.approaches)}
            k += len(light.approaches)
        return out


class Recent(HistoryForecaster):
    name = "recent"

    def predict_batch(self, histories):
        return self._recent(np.asarray(histories, dtype=np.float64)).astype(np.float32)


class Ridge(HistoryForecaster):
    """Linear model written by fit_ridge.py: standardised inputs of the last 24 bins -> 12 bins"""

    name = "ridge"

    def __init__(self, path: str):
        super().__init__()
        from network_sim import APPROACH_FEATURES
        data = np.load(path)
        self.columns = [APPROACH_FEATURES.index(str(n)) for n in data["feature_names"]]
        self.mean, self.std, self.coef, self.intercept = data["mean"], data["std"], data["coef"], data["intercept"]

    def predict_batch(self, histories):
        x = (np.asarray(histories, dtype=np.float64)[..., self.columns] - self.mean) / self.std
        return np.clip(x.reshape(len(x), -1) @ self.coef + self.intercept, 0.0, None).astype(np.float32)


class PositionOracle:
    """
    Arrivals at each stop-line zone projected from the cars' true positions: the cars on the
    approach before the zone, and the moving cars on the link that feeds it while the upstream
    light shows them green, each at max(speed, 7 m/s). Cars standing at the upstream light count
    only once they move. Streets without turning traffic only.
    """

    seq_length = SEQ

    def __init__(self, variant: str, key: str):
        self.name = f"oracle-{variant}"
        self.error = ORACLE_VARIANTS[variant]
        self.rng = np.random.default_rng(zlib.crc32(f"{variant}|{key}".encode()))
        self.run = None
        self.junction: Dict[tuple, float] = {}

    def bind(self, run):
        """Called by the run after setup: gives access to the car positions and the lights"""
        import sumolib
        self.run = run
        net = sumolib.net.readNet(run.net_file, withInternal=True)
        for light in run.lights:
            for a in light.approaches:
                up = light.upstream[a]
                if up is None:
                    continue
                source = net.getEdge(run.by_tl[up["tl"]].edges[up["approach"]])
                target = net.getEdge(light.edges[a])
                inside = [net.getLane(c.getViaLaneID()).getLength() for c in source.getConnections(target)
                          if c.getViaLaneID()]
                self.junction[(light.tl, a)] = min(inside) if inside else 0.0

    def _exact(self, light, a) -> np.ndarray:
        bins = np.zeros(PRED)
        by_edge, entrance = self.run.vehicles.by_edge, light.lengths[a] - light.zone_lengths[a]

        def add(distance, speed):
            k = int(distance / max(speed, MIN_SPEED) // BIN_SECONDS)
            if k < PRED:
                bins[k] += 1.0

        for pos, speed in by_edge.get(light.edges[a], ()):
            if pos < entrance:
                add(entrance - pos, speed)
        up = light.upstream[a]
        if up is not None:
            source = self.run.by_tl[up["tl"]]
            if source.colors[up["approach"]] == "green":
                gap = self.junction[(light.tl, a)] + entrance
                for pos, speed in by_edge.get(source.edges[up["approach"]], ()):
                    if speed >= 0.1:
                        add(source.lengths[up["approach"]] - pos + gap, speed)
        return bins

    def _with_error(self, bins: np.ndarray) -> np.ndarray:
        e = self.error
        if "factor" in e:
            bins = bins * e["factor"]
        if "shift" in e:
            k, moved = e["shift"], np.zeros(PRED)
            if k > 0:
                moved[k:] = bins[:-k]
            else:
                moved[:k] = bins[-k:]
            bins = moved
        if "sigma" in e:
            bins = np.maximum(bins + self.rng.normal(0.0, e["sigma"], PRED), 0.0)
        return bins.astype(np.float32)

    def predict_network(self, lights):
        if any(len(light.bins[light.approaches[0]]) < self.seq_length for light in lights):
            return {light.tl: None for light in lights}
        return {light.tl: {a: self._with_error(self._exact(light, a)) for a in light.approaches} for light in lights}


# name -> error added to the replay oracle; only the two bias variants change the expected number of cars
REPLAY_VARIANTS = {
    "exact": {}, "jitter5": {"jitter": 5.0}, "jitter10": {"jitter": 10.0}, "jitter20": {"jitter": 20.0}, "swap25": {"swap": 0.25},
    "swap50": {"swap": 0.5}, "bias08": {"factor": 0.8}, "bias12": {"factor": 1.2}, "late1": {"shift": 1}, "early1": {"shift": -1},
}


class ReplayOracle(PositionOracle):
    """
    Closer to the true arrivals than PositionOracle. Approaches at the edge of the network: the arrivals recorded on
    the same street, demand and seed by the controller without a forecast (they do not depend on the signals). Links
    between lights: the cars on the link, those crossing the upstream junction, and, while the upstream light shows
    green, the moving cars on its approach and its queue, released two at a time every 2 s. Errors are added without
    moving the average: jitter moves each car in time, swap drops a share of the cars and adds as many at random times.
    """

    def __init__(self, variant: str, key: str, recorded):
        super().__init__("exact", key)
        self.name, self.error = f"replay-{variant}", REPLAY_VARIANTS[variant]
        self.rng = np.random.default_rng(zlib.crc32(f"replay-{variant}|{key}".encode()))
        self.recorded = recorded  # [approaches of all lights in order, bins]: arrivals

    def bind(self, run):
        super().bind(run)
        import sumolib
        net = sumolib.net.readNet(run.net_file, withInternal=True)
        self.row = {(light.tl, a): i for i, (light, a) in enumerate((light, a) for light in run.lights for a in light.approaches)}
        self.inside = {}
        for light in run.lights:
            for a in light.approaches:
                up = light.upstream[a]
                if up is not None:
                    source, target = net.getEdge(run.by_tl[up["tl"]].edges[up["approach"]]), net.getEdge(light.edges[a])
                    lanes = [net.getLane(c.getViaLaneID()) for c in source.getConnections(target) if c.getViaLaneID()]
                    self.inside[(light.tl, a)] = {lane.getEdge().getID(): lane.getLength() for lane in lanes}

    def _times(self, light, a) -> list:
        """Seconds until each known car reaches the stop-line zone of an approach between two lights"""
        by_edge, entrance = self.run.vehicles.by_edge, light.lengths[a] - light.zone_lengths[a]
        limit = (entrance - 15.0) / light.travel_time[a] if light.travel_time[a] > 0 else 13.89  # the link's speed limit
        times = []
        times += [(entrance - pos) / max(v, MIN_SPEED) for pos, v in by_edge.get(light.edges[a], ()) if pos < entrance]
        for edge, length in self.inside[(light.tl, a)].items():
            times += [(length - pos + entrance) / max(v, MIN_SPEED) for pos, v in by_edge.get(edge, ())]
        up = light.upstream[a]
        source = self.run.by_tl[up["tl"]]
        if source.colors[up["approach"]] == "green":
            cars = by_edge.get(source.edges[up["approach"]], ())
            gap, length = self.junction[(light.tl, a)] + entrance, source.lengths[up["approach"]]
            times += [(length - pos + gap) / max(v, MIN_SPEED) for pos, v in cars if v >= 0.1]
            queue = sorted(length - pos for pos, v in cars if v < 0.1)
            lanes = source.lane_counts[up["approach"]]
            times += [2.0 + 2.0 * (rank // lanes) + (distance + gap) / limit for rank, distance in enumerate(queue)]
        return times

    def _with_error(self, times: list, bins) -> np.ndarray:
        """times: arrival seconds of single cars; bins: whole bins of a replayed approach"""
        e = self.error
        if bins is not None:  # spread each recorded car inside its bin, so that the same errors can be applied
            times = [BIN_SECONDS * (k + (i + 0.5) / n) for k, n in enumerate(np.rint(bins).astype(int)) for i in range(n)]
        times = np.asarray(times, dtype=float)
        if "jitter" in e:
            times = np.maximum(times + self.rng.normal(0.0, e["jitter"], len(times)), 0.0)
        if "shift" in e:
            times = times + e["shift"] * BIN_SECONDS
            times = times[times >= 0]
        if "swap" in e:
            times = times[self.rng.random(len(times)) >= e["swap"]]
            times = np.concatenate([times, self.rng.uniform(0, PRED * BIN_SECONDS, self.rng.poisson(e["swap"] * self.mean_count))])
        counts = np.bincount((times[times < PRED * BIN_SECONDS] // BIN_SECONDS).astype(int), minlength=PRED).astype(np.float32)
        return counts * e.get("factor", 1.0)

    def predict_network(self, lights):
        n = len(lights[0].bins[lights[0].approaches[0]])
        if n < self.seq_length:
            return {light.tl: None for light in lights}
        out = {}
        for light in lights:
            out[light.tl] = {}
            for a in light.approaches:
                recorded = self.recorded[self.row[(light.tl, a)]]
                self.mean_count = float(recorded.mean()) * PRED  # expected cars in the next 60 s, for swap
                if light.upstream[a] is None:
                    bins = np.zeros(PRED)
                    known = recorded[n:n + PRED]
                    bins[:len(known)] = known
                    out[light.tl][a] = self._with_error([], bins)
                else:
                    out[light.tl][a] = self._with_error(self._times(light, a), None)
        return out


# model versions used in October 2026 (never "latest")
TIMESTRAL_REVISIONS = {"5M": "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f", "28M": "49b26409ac87b5935539a5d8ffe7f397b720db47",
                       "123M": "5a147287addda85f6acd8da3fb8858fe9af7e8f7", "209M": "9874d252ab0aae16f7f7c999f98f98d6ad7d8365"}


def make_timestral(size: str, covariates=("far",), context: int = 720, point: str = "mean", device: str = "cuda"):
    """forecasters.TimestralForecaster with a fixed model version and a stopwatch on its forecasts"""
    import time
    from timestral import TimestralForecaster as Model

    from forecasters import TimestralForecaster
    model = Model.from_pretrained(f"mistralai/Timestral-{size}", device=device, revision=TIMESTRAL_REVISIONS[size])
    forecaster = TimestralForecaster(size, covariates, context, point=point, model=model)
    plain, forecaster.seconds = forecaster.quantiles, 0.0

    def timed(histories):
        start = time.perf_counter()
        out = plain(histories)  # returns numpy arrays, so the GPU work is finished here
        forecaster.seconds += time.perf_counter() - start
        return out

    forecaster.quantiles = timed
    return forecaster


def make_forecaster(kind: str, key: str, ridge_file: Optional[str] = None):
    """kind: projection, balance, recent, ridge or oracle-<variant>; key seeds the oracle's noise"""
    if kind.startswith("oracle-"):
        return PositionOracle(kind[len("oracle-"):], key)
    if kind.startswith("replay-"):
        import os
        street, scenario, seed = key.split("|")
        data = np.load(os.path.join(os.path.dirname(ridge_file), "features", f"{street}.npz"))
        run = ["moderate", "heavy", "rush"].index(scenario) * 5 + int(seed) - 1
        return ReplayOracle(kind[len("replay-"):], key, data["features"][run, :, :, 0])
    if kind == "ridge":
        return Ridge(ridge_file)
    return {"projection": Projection, "balance": Balance, "stock": Stock, "recent": Recent}[kind]()

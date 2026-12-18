"""
Chronos-2 (Amazon, Apache 2.0) in the place of the trained forecaster, zero-shot, with the same inputs and point-forecast rule as Timestral:
an approach's arrivals per 5-s bin are the target, the upstream-loop counts a past covariate, up to 720 bins of history; the point forecast is
the probability-weighted mean of the model's 21 quantiles (its own "mean" output is the median). Runs in the separate environment
/workspace/chronosenv (chronos-forecasting 3.0.0); weights pinned to revision 915ec4364a8c2ad819c5cbfaf17fb092943969b0.
"""
import time
from typing import Dict, Optional

import numpy as np

REVISION = "915ec4364a8c2ad819c5cbfaf17fb092943969b0"
PRED, SEQ = 12, 24


class Chronos2Forecaster:
    name = "Chronos-2"

    def __init__(self, context: int = 720, device: str = "cuda", pipeline=None):
        from chronos import Chronos2Pipeline
        from network_sim import APPROACH_FEATURES
        self.pipeline = pipeline or Chronos2Pipeline.from_pretrained("amazon/chronos-2", revision=REVISION, device_map=device)
        self.context, self.seq_length, self.seconds = int(context), SEQ, 0.0
        self.target, self.far = APPROACH_FEATURES.index("arrivals"), APPROACH_FEATURES.index("far")
        self.levels = list(self.pipeline.quantiles)
        lv = np.asarray(self.levels, dtype=np.float64)
        self.weights = np.diff(np.concatenate([[0.0], (lv[1:] + lv[:-1]) / 2, [1.0]]))   # each quantile stands for the mass halfway to its neighbours

    def predict_batch(self, histories: np.ndarray) -> np.ndarray:
        """histories [B, T, recorded features] -> forecast arrivals [B, 12]"""
        start = time.perf_counter()
        h = np.asarray(histories, dtype=np.float64)[:, -self.context:]
        inputs = [{"target": row[:, self.target], "past_covariates": {"far": row[:, self.far]}} for row in h]
        q, _ = self.pipeline.predict_quantiles(inputs, prediction_length=PRED, quantile_levels=self.levels)
        out = np.stack([x[0].float().cpu().numpy() for x in q]) @ self.weights
        self.seconds += time.perf_counter() - start
        return np.clip(out, 0.0, None).astype(np.float32)

    def predict_network(self, lights) -> Dict[str, Optional[Dict[str, np.ndarray]]]:
        out = {light.tl: None for light in lights}
        available = min((len(light.bins[light.approaches[0]]) for light in lights), default=0)
        if available < self.seq_length:
            return out
        histories = [light.history(min(available, self.context)) for light in lights]
        pred, k = self.predict_batch(np.concatenate(histories)), 0
        for light in lights:
            out[light.tl] = {a: pred[k + i] for i, a in enumerate(light.approaches)}
            k += len(light.approaches)
        return out

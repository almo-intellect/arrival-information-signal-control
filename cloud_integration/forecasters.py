"""
Forecasters of arrivals at each approach's stop-line zone, per 5 s bin, for the next 60 s.

All take the last SEQ_LENGTH feature bins from traffic_features.FeatureRecorder and return
an array [PRED_LENGTH, 4] (approaches n, s, e, w).

    VisuForecaster          the VISU transformer trained on corridor data (train_visu_intersection.py)
    UpstreamShiftForecaster physics baseline: cars seen at the far detector arrive `lag` bins later
    RecentAverageForecaster the recent average arrival rate
"""

import os
import sys
from typing import Dict, Optional

import numpy as np

from traffic_features import APPROACHES, ARRIVALS, FEATURES, N_FEATURES

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)  # for src.model.architecture

SEQ_LENGTH = 24  # bins of history (2 min)
PRED_LENGTH = 12  # bins forecast (60 s)
FAR = [i * len(FEATURES) + FEATURES.index("far") for i in range(len(APPROACHES))]

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "visu_intersection.pth")


def build_model(config: dict):
    """The VISU transformer for arrivals; used for training and for loading"""
    from src.model.architecture import TrafficTransformer
    return TrafficTransformer(
        input_dim=config["n_features"], hidden_dim=config["hidden_dim"], num_layers=config["num_layers"],
        num_heads=config["num_heads"], num_features=config.get("n_outputs", len(APPROACHES)),
        dropout=config.get("dropout", 0.1), decoder_type="linear", pred_len=config["pred_length"],
        feature_dims={"traffic": config["n_features"]}, max_seq_length=config.get("max_seq_length", 64),
        batch_first=True,
    )


# The arterial model used by default: trained on 48 random layouts (generalization_arterial.py)
ARTERIAL_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "visu_arterial_general.pth")
# The first arterial model, trained on the demo's arterial only (250 m, 50 km/h)
SINGLE_ARTERIAL_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "visu_arterial.pth")


class VisuArterialForecaster:
    """
    VISU for several lights: one model shared by every approach of every light. From an
    approach's last 2 minutes (its own detectors plus the upstream light's queue and green
    toward it) it forecasts the cars reaching its stop-line zone in each of the next 12 bins.
    """

    name = "VISU"

    def __init__(self, model_path: str = ARTERIAL_MODEL_PATH, device: Optional[str] = None):
        import torch

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"VISU arterial model not found at {model_path}\n"
                                    f"Train it with: python cloud_integration/train_visu_arterial.py")
        self.torch = torch
        self.device = torch.device(device or "cpu")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.config = checkpoint["config"]
        self.model = build_model(self.config)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
        self.std = np.asarray(checkpoint["feature_std"], dtype=np.float32)
        self.target_scale = float(checkpoint["target_scale"])
        self.seq_length = self.config["seq_length"]
        self.metrics = checkpoint.get("metrics", {})
        # The model reads some of the recorded features (network_sim.APPROACH_FEATURES), by name
        from network_sim import APPROACH_FEATURES
        self.feature_names = list(checkpoint.get("feature_names") or APPROACH_FEATURES[:self.config["n_features"]])
        self.columns = [APPROACH_FEATURES.index(name) for name in self.feature_names]

    def predict_batch(self, histories: np.ndarray) -> np.ndarray:
        """histories [B, seq, recorded features] -> forecast arrivals [B, pred_len]"""
        x = (np.asarray(histories, dtype=np.float32)[..., self.columns] - self.mean) / self.std
        with self.torch.no_grad():
            out = self.model(self.torch.from_numpy(x).to(self.device))
        return np.clip(out[..., 0].cpu().numpy() * self.target_scale, 0.0, None)

    def predict_network(self, lights) -> Dict[str, Optional[Dict[str, np.ndarray]]]:
        """Forecast for every approach of every light (network_sim.Light objects), one batch"""
        histories, owners = [], []
        for light in lights:
            h = light.history(self.seq_length)
            if h is not None:
                histories.append(h)
                owners.append(light)
        out: Dict[str, Optional[Dict[str, np.ndarray]]] = {light.tl: None for light in lights}
        if not histories:
            return out
        pred = self.predict_batch(np.concatenate(histories))
        offset = 0
        for light in owners:
            out[light.tl] = {a: pred[offset + i] for i, a in enumerate(light.approaches)}
            offset += len(light.approaches)
        return out


TIMESTRAL_SIZES = ("5M", "28M", "123M", "209M")
# What the 'timestral' controller uses unless told otherwise (chosen on the validation hours, compare_forecasters.py)
TIMESTRAL_DEFAULTS = {"size": "123M", "covariates": ("far",), "context": 720}


class TimestralForecaster:
    """
    Mistral's Timestral (pretrained general-purpose time-series models, 5M-209M parameters)
    in VISU's place, zero-shot: an approach's arrivals per 5 s bin are the target, chosen
    recorded features (network_sim.APPROACH_FEATURES) its past covariates. Timestral reads
    32-bin patches, so it gets up to `context` bins of history instead of VISU's 24.
    Point forecast: the mean of its 21 quantiles ("mean"; the median is 0 in most 5 s bins)
    or the median. Install: pip install git+https://github.com/mistralai/timestral.git
    """

    name = "Timestral"

    def __init__(self, size: Optional[str] = None, covariates=None, context: Optional[int] = None,
                 device: Optional[str] = None, symmetric: bool = True, point: str = "mean", model=None):
        """size / covariates / context default to TIMESTRAL_DEFAULTS; model: an already loaded
        timestral.TimestralForecaster (tests)"""
        from network_sim import APPROACH_FEATURES
        size = size or TIMESTRAL_DEFAULTS["size"]
        covariates = TIMESTRAL_DEFAULTS["covariates"] if covariates is None else covariates
        context = context or TIMESTRAL_DEFAULTS["context"]
        if size not in TIMESTRAL_SIZES:
            raise ValueError(f"Timestral size must be one of {TIMESTRAL_SIZES}")
        if model is None:
            try:
                from timestral import TimestralForecaster as Timestral
            except ImportError as e:
                raise ImportError("Timestral is not installed: "
                                  "pip install git+https://github.com/mistralai/timestral.git") from e
            model = Timestral.from_pretrained(f"mistralai/Timestral-{size}", device=device or "cpu")
        self.model = model
        self.size, self.context, self.symmetric, self.point = size, int(context), symmetric, point
        self.covariates = tuple(covariates)
        self.target = APPROACH_FEATURES.index("arrivals")
        self.columns = [APPROACH_FEATURES.index(name) for name in self.covariates]
        self.seq_length = SEQ_LENGTH  # forecasts start after 2 minutes, like VISU's
        levels = np.asarray(self.model.quantile_levels, dtype=np.float64)
        # Each quantile stands for the probability mass halfway to its neighbours: the mean of the forecast
        self.mean_weights = np.diff(np.concatenate([[0.0], (levels[1:] + levels[:-1]) / 2, [1.0]]))
        self.median_index = list(self.model.quantile_levels).index(0.5)

    @property
    def tag(self) -> str:
        """Short description, e.g. 'timestral-28M+far@256'"""
        return f"timestral-{self.size}" + (f"+{'+'.join(self.covariates)}" if self.covariates else "") + \
            f"@{self.context}" + ("" if self.point == "mean" else f"-{self.point}")

    def quantiles(self, histories: np.ndarray) -> np.ndarray:
        """histories [B, T, recorded features] (NaN where the run had not started) -> quantiles [B, PRED_LENGTH, 21]"""
        h = np.asarray(histories, dtype=np.float32)[:, -self.context:]
        target = h[..., self.target]
        past = np.ascontiguousarray(np.transpose(h[..., self.columns], (0, 2, 1))) if self.columns else None
        forecast = self.model.forecast(target, PRED_LENGTH, past_covariates=past, symmetric_averaging=self.symmetric)
        return forecast.quantiles[:, 0].float().cpu().numpy()

    def point_forecast(self, quantiles: np.ndarray) -> np.ndarray:
        out = quantiles @ self.mean_weights if self.point == "mean" else quantiles[..., self.median_index]
        return np.clip(out, 0.0, None).astype(np.float32)

    def predict_batch(self, histories: np.ndarray) -> np.ndarray:
        """histories [B, T, recorded features] -> forecast arrivals [B, PRED_LENGTH]"""
        return self.point_forecast(self.quantiles(histories))

    def predict_network(self, lights) -> Dict[str, Optional[Dict[str, np.ndarray]]]:
        """Forecast for every approach of every light (network_sim.Light objects), one batch"""
        out: Dict[str, Optional[Dict[str, np.ndarray]]] = {light.tl: None for light in lights}
        available = min((len(light.bins[light.approaches[0]]) for light in lights), default=0)
        if available < self.seq_length:
            return out
        histories = [light.history(min(available, self.context)) for light in lights]
        pred = self.predict_batch(np.concatenate(histories))
        offset = 0
        for light in lights:
            out[light.tl] = {a: pred[offset + i] for i, a in enumerate(light.approaches)}
            offset += len(light.approaches)
        return out


class RecentAverageForecaster:
    """Every future bin = the average arrivals of the last `bins` bins"""

    name = "recent average"

    def __init__(self, bins: int = 6):
        self.bins = bins

    def predict(self, history: np.ndarray) -> np.ndarray:
        mean = history[-self.bins:, ARRIVALS].mean(axis=0)
        return np.tile(mean, (PRED_LENGTH, 1))


class UpstreamShiftForecaster:
    """
    Cars counted at the far detector reach the advance detector about `lag` bins later;
    past that, the recent average
    """

    name = "upstream shift"

    def __init__(self, lag: int = 4, bins: int = 6):
        self.lag = lag
        self.average = RecentAverageForecaster(bins)

    def predict(self, history: np.ndarray) -> np.ndarray:
        out = self.average.predict(history)
        far = history[:, FAR]
        for k in range(min(self.lag, PRED_LENGTH)):
            out[k] = far[-(self.lag - k)]
        return out


class VisuForecaster:
    """The VISU transformer, trained on corridor detector data"""

    name = "VISU"

    def __init__(self, model_path: str = MODEL_PATH, device: Optional[str] = None):
        import torch

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"VISU intersection model not found at {model_path}\n"
                                    f"Train it with: python cloud_integration/train_visu_intersection.py")
        self.torch = torch
        self.device = torch.device(device or "cpu")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        config = checkpoint["config"]
        if config["n_features"] != N_FEATURES or config["seq_length"] != SEQ_LENGTH:
            raise ValueError("Checkpoint was trained with a different feature layout; retrain the model")
        self.model = build_model(config)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
        self.std = np.asarray(checkpoint["feature_std"], dtype=np.float32)
        self.target_scale = float(checkpoint["target_scale"])
        self.metrics = checkpoint.get("metrics", {})

    def predict(self, history: np.ndarray) -> np.ndarray:
        x = (np.asarray(history, dtype=np.float32) - self.mean) / self.std
        with self.torch.no_grad():
            out = self.model(self.torch.from_numpy(x).unsqueeze(0).to(self.device))
        return np.clip(out[0].cpu().numpy() * self.target_scale, 0.0, None)

    def predict_batch(self, histories: np.ndarray) -> np.ndarray:
        x = (np.asarray(histories, dtype=np.float32) - self.mean) / self.std
        with self.torch.no_grad():
            out = self.model(self.torch.from_numpy(x).to(self.device))
        return np.clip(out.cpu().numpy() * self.target_scale, 0.0, None)

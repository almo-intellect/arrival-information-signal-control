"""
Detector features of the corridor's center intersection, shared by data generation,
model training and the live demo so that all three see exactly the same inputs.

Every 5 s (one "bin") and for each approach (n, s, e, w) the recorder stores:

    arrivals        cars that crossed the advance detector (80 m before the stop line) in the bin
    far             cars that crossed the far detector (15 m after the upstream node) in the bin
    zone_cars       cars in the last 80 m before the stop line at the end of the bin
    zone_queue      stopped cars in that zone at the end of the bin
    upstream_queue  stopped cars in the last 100 m before the upstream node (mid-block light)
    green           share of the bin the approach had green at the center

VISU forecasts `arrivals` for the next 12 bins (60 s).
"""

from typing import Dict, List, Optional

import numpy as np
import traci

TL_ID = "center"
APPROACHES = ("n", "s", "e", "w")
APPROACH_NAMES = {"n": "N", "s": "S", "e": "E", "w": "W"}
APPROACH_EDGES = {a: f"{a}_to_c" for a in APPROACHES}
GROUPS = {"NS": ("n", "s"), "EW": ("e", "w")}
GROUP_OF = {a: g for g, members in GROUPS.items() for a in members}
GROUP_NAMES = {"NS": "N-S", "EW": "E-W"}
LANES = 2
BIN_SECONDS = 5
FEATURES = ("arrivals", "far", "zone_cars", "zone_queue", "upstream_queue", "green")
N_FEATURES = len(FEATURES) * len(APPROACHES)
ARRIVALS = [i * len(FEATURES) for i in range(len(APPROACHES))]  # column of each approach's arrivals


def feature_names() -> List[str]:
    return [f"{a}_{f}" for a in APPROACHES for f in FEATURES]


def approach_of_lane(lane_id: str) -> Optional[str]:
    """'n', 's', 'e' or 'w' for a lane on an approach into the center, else None"""
    edge = lane_id.rsplit("_", 1)[0]
    for a, approach_edge in APPROACH_EDGES.items():
        if edge == approach_edge:
            return a
    return None


class CenterSignal:
    """Reads the center light's state per approach and per direction group"""

    def __init__(self):
        lanes = traci.trafficlight.getControlledLanes(TL_ID)
        self.link_approach = [approach_of_lane(lane) for lane in lanes]

    def approach_colors(self, state: str) -> Dict[str, str]:
        colors = {}
        for a in APPROACHES:
            signals = [c for c, owner in zip(state, self.link_approach) if owner == a]
            if any(c in "Gg" for c in signals):
                colors[a] = "green"
            elif any(c in "yY" for c in signals):
                colors[a] = "yellow"
            else:
                colors[a] = "red"
        return colors

    @staticmethod
    def group_colors(approach_colors: Dict[str, str]) -> Dict[str, str]:
        out = {}
        for group, members in GROUPS.items():
            colors = [approach_colors[a] for a in members]
            out[group] = "green" if "green" in colors else "yellow" if "yellow" in colors else "red"
        return out

    @staticmethod
    def green_group(group_colors: Dict[str, str]) -> Optional[str]:
        greens = [g for g, color in group_colors.items() if color == "green"]
        return greens[0] if len(greens) == 1 else None


def zone_state() -> Dict[str, Dict[str, int]]:
    """Cars and stopped cars in each approach's stop-line zone right now"""
    state = {}
    for a in APPROACHES:
        cars = queue = 0
        for i in range(LANES):
            cars += traci.lanearea.getLastStepVehicleNumber(f"zone_{a}_{i}")
            queue += traci.lanearea.getLastStepHaltingNumber(f"zone_{a}_{i}")
        state[a] = {"cars": cars, "queue": queue, "moving": cars - queue}
    return state


class FeatureRecorder:
    """Builds one feature vector per 5 s bin; call step() after every simulation step"""

    def __init__(self, signal: CenterSignal):
        self.signal = signal
        self.bins: List[List[float]] = []
        self.bin_times: List[float] = []
        self._green_steps = dict.fromkeys(APPROACHES, 0)
        self._steps = 0

    def step(self, t: float, approach_colors: Dict[str, str]) -> bool:
        """Record one step; returns True when a bin was completed"""
        self._steps += 1
        for a in APPROACHES:
            if approach_colors[a] == "green":
                self._green_steps[a] += 1
        if int(round(t)) % BIN_SECONDS != 0:
            return False

        row = []
        for a in APPROACHES:
            arrivals = sum(traci.inductionloop.getLastIntervalVehicleNumber(f"adv_{a}_{i}") for i in range(LANES))
            far = sum(traci.inductionloop.getLastIntervalVehicleNumber(f"far_{a}_{i}") for i in range(LANES))
            zone_cars = sum(traci.lanearea.getLastStepVehicleNumber(f"zone_{a}_{i}") for i in range(LANES))
            zone_queue = sum(traci.lanearea.getLastStepHaltingNumber(f"zone_{a}_{i}") for i in range(LANES))
            upstream_queue = sum(traci.lanearea.getLastStepHaltingNumber(f"upz_{a}_{i}") for i in range(LANES))
            green = self._green_steps[a] / self._steps
            row += [arrivals, far, zone_cars, zone_queue, upstream_queue, green]
        self.bins.append(row)
        self.bin_times.append(t)
        self._green_steps = dict.fromkeys(APPROACHES, 0)
        self._steps = 0
        return True

    def history(self, n: int) -> Optional[np.ndarray]:
        """The last n bins as an [n, N_FEATURES] array, or None if not enough yet"""
        if len(self.bins) < n:
            return None
        return np.asarray(self.bins[-n:], dtype=np.float32)

    def arrivals_history(self, n: int) -> np.ndarray:
        """Arrivals per approach for up to the last n bins: [k, 4]"""
        if not self.bins:
            return np.zeros((0, len(APPROACHES)), dtype=np.float32)
        rows = np.asarray(self.bins[-n:], dtype=np.float32)
        return rows[:, ARRIVALS]

"""
Predictive pressure controller for the center light, following
SIGNAL_TIMING_ALGORITHM_FLOWCHART.md.

A direction's pressure = cars expected at its stop line soon: stopped cars in the
stop-line zone (last 80 m) plus the moving cars in it.

Every second, with green on one direction group (N-S or E-W) and red on the other:
  1. Safety: before min green, keep green. At max green, switch if anyone is waiting.
  2. Busy green (a car is due at the stop line within `gap` s): keep green, unless the red
     side's pressure leads by `margin` cars; then switch.
  3. Idle green: keep green if nobody is waiting on red; otherwise switch.

With a forecast of the cars about to enter each zone, two predictive moves can override that:
  - Hold for a platoon: instead of switching away, keep green when at least `platoon_cars`
    cars are predicted on the green road within `platoon_window` s and at most
    `hold_max_queue` cars wait on red.
  - Switch early to meet a platoon: when at least `platoon_cars` cars are predicted on the
    red road within `platoon_window` s and at most `early_switch_max_cars` are due at the
    green stop line, switch now so they arrive on green.

What the experiments showed (tuning seeds 101-103, see README):
  - Without any forecast this rule beats SUMO's actuated control by about a quarter.
  - Counting predicted cars as if they were already waiting made it worse, so they never are.
  - Even a near-perfect forecast barely helps here (about 1% with a 30 m zone, none with
    80 m): with stop-line detection and a 3 s yellow the rule already reacts in time.
    A look-ahead planner that simulated switch times did worse and was removed.
"""

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

from traffic_features import BIN_SECONDS, GROUP_NAMES, GROUPS


@dataclass
class PressureRules:
    """Thresholds and safety limits; min/max green match the actuated baseline"""
    min_green: float = 10.0
    max_green: float = 50.0
    gap: float = 2.0  # s: a car due at the stop line within this keeps the green busy
    margin: float = 2.0  # cars: how far the red side's pressure must lead to take over
    zone_travel: float = 5.8  # s for a moving car to cross the 80 m stop-line zone
    horizon: float = 20.0  # s: window for the "cars due" shown on the dashboard
    use_forecast: bool = True
    # Predictive moves, tuned with the VISU forecast on seeds 101-103 (tune_controller.py)
    platoon_window: float = 5.0  # s: how far ahead to look for predicted cars
    platoon_cars: float = 5.0  # predicted cars that make a platoon worth acting on
    hold_max_queue: float = 2.0  # hold for a platoon only if at most this many wait on red
    early_switch_max_cars: float = 1.0  # switch early only if at most this many are due on green


@dataclass
class Decision:
    """One controller decision"""
    action: str  # MAINTAIN, EXTEND, SWITCH, HOLD, FORCE_SWITCH
    reason: str
    kind: str  # none, extend (holding for predicted cars), switch, safety
    forecast_driven: bool = False  # the forecast changed the outcome
    k1: Optional[int] = None  # look-ahead optimizer: seconds until the planned switch (0 = now, horizon = keep)


def cars_due(queue: float, moving: float, inflow: Sequence[float], window: float, zone_travel: float) -> float:
    """
    Cars expected at one approach's stop line within `window` seconds

    Args:
        queue: Stopped cars in the zone
        moving: Moving cars in the zone
        inflow: Forecast cars entering the zone per 5 s bin, starting now
        window: Time window in seconds
        zone_travel: Seconds for a moving car to cross the zone
    """
    due = queue + moving * min(1.0, window / zone_travel)
    remaining = window - zone_travel
    for cars in inflow:
        if remaining <= 0:
            break
        due += cars * min(1.0, remaining / BIN_SECONDS)
        remaining -= BIN_SECONDS
    return due


def pressures(zone: Dict[str, dict], inflow: Optional[Dict[str, Sequence[float]]], window: float,
              rules: PressureRules, groups: Optional[Dict[str, Sequence[str]]] = None) -> Dict[str, float]:
    """Cars due at each direction group's stop lines within a window (forecast included if given)"""
    return {
        group: sum(cars_due(zone[a]["queue"], zone[a]["moving"], inflow[a] if inflow else (),
                            window, rules.zone_travel) for a in members)
        for group, members in (groups or GROUPS).items()
    }


def predicted_cars(inflow: Dict[str, Sequence[float]], window: float,
                   groups: Optional[Dict[str, Sequence[str]]] = None) -> Dict[str, float]:
    """Forecast cars entering each direction group's zones within `window` seconds"""
    bins = window / BIN_SECONDS
    out = {}
    for group, members in (groups or GROUPS).items():
        total = 0.0
        for a in members:
            for k, cars in enumerate(inflow[a][:math.ceil(bins)]):
                total += cars * min(1.0, bins - k)
        out[group] = total
    return out


def decide(green: Optional[str], time_in_phase: float, zone: Dict[str, dict],
           inflow: Optional[Dict[str, Sequence[float]]], rules: PressureRules,
           groups: Optional[Dict[str, Sequence[str]]] = None) -> Decision:
    """
    One decision for one light

    Args:
        green: the group with green now ('NS' or 'EW' on the arterial), None during yellow
        time_in_phase: Seconds the current phase has been running
        zone: Per approach {'queue', 'moving'} cars in the stop-line zone
        inflow: Per approach forecast cars entering the zone per 5 s bin (None = no forecast)
        rules: Thresholds and limits
        groups: the light's two phase groups, group -> approaches (default: the arterial's NS/EW)
    """
    if green is None:
        return Decision("MAINTAIN", "yellow clearance in progress", "none")
    groups = groups or GROUPS
    red = next(g for g in groups if g != green)
    base = _pressure_rule(green, red, time_in_phase, zone, rules, groups)
    if rules.use_forecast and inflow is not None:
        predictive = _predictive_move(base, green, red, time_in_phase, zone, inflow, rules, groups)
        if predictive is not None:
            return predictive
    return base


def _pressure_rule(green: str, red: str, spent: float, zone: Dict[str, dict], rules: PressureRules,
                   groups=None) -> Decision:
    g_name, r_name = GROUP_NAMES.get(green, green), GROUP_NAMES.get(red, red)
    soon = pressures(zone, None, rules.gap, rules, groups)
    now = pressures(zone, None, rules.zone_travel, rules, groups)
    p_green, p_red = now[green], now[red]

    if spent < rules.min_green:
        if p_red >= p_green + rules.margin:
            return Decision("HOLD", f"{r_name} is busier ({p_red:.0f} vs {p_green:.0f} cars), but min green "
                                    f"({rules.min_green:.0f} s) comes first", "safety")
        return Decision("MAINTAIN", f"min green ({rules.min_green:.0f} s)", "none")
    if spent >= rules.max_green and p_red >= 0.5:
        return Decision("FORCE_SWITCH", f"max green ({rules.max_green:.0f} s) reached", "safety")

    if soon[green] >= 0.5:
        if p_red >= p_green + rules.margin:
            return Decision("SWITCH", f"{r_name} is busier: {p_red:.0f} vs {p_green:.0f} cars at the stop lines",
                            "switch")
        return Decision("EXTEND", f"{g_name} cars still arriving ({p_green:.0f} near the stop line)", "none")
    if p_red < 0.5:
        return Decision("EXTEND", f"nobody waiting on {r_name}", "none")
    return Decision("SWITCH", f"{g_name} green is idle; {p_red:.0f} cars waiting on {r_name}", "switch")


def _predictive_move(base: Decision, green: str, red: str, spent: float, zone: Dict[str, dict],
                     inflow: Dict[str, Sequence[float]], rules: PressureRules, groups=None) -> Optional[Decision]:
    groups = groups or GROUPS
    g_name, r_name = GROUP_NAMES.get(green, green), GROUP_NAMES.get(red, red)
    coming = predicted_cars(inflow, rules.platoon_window, groups)
    window = f"{rules.platoon_window:.0f} s"

    if base.action == "SWITCH" and spent < rules.max_green:
        red_queue = sum(zone[a]["queue"] for a in groups[red])
        if coming[green] >= rules.platoon_cars and red_queue <= rules.hold_max_queue:
            return Decision("EXTEND", f"holding for {coming[green]:.0f} {g_name} cars predicted within {window}",
                            "extend", forecast_driven=True)

    if base.action == "EXTEND" and spent >= rules.min_green:
        due_on_green = pressures(zone, None, rules.gap, rules, groups)[green]
        if coming[red] >= rules.platoon_cars and due_on_green <= rules.early_switch_max_cars:
            return Decision("SWITCH", f"switching early: {coming[red]:.0f} {r_name} cars predicted within {window}",
                            "switch", forecast_driven=True)
    return None

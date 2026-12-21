"""
Connected-vehicle arms (Stage 1, item 1b): a share of the vehicles report their true positions; the rest are seen only by the loops.

Arms cv<percent> (cv10, cv25, cv50; cv0 and cv100 for checks), e.g. cv25/h40/w1/aydt3, run the look-ahead controller exactly as the
arm truth does (forecast: shared_plans.Shared, option p), except that only equipped vehicles are tracked:

  equipped vehicles   true positions and speeds on the whole approach link ("the block"), as planners.arrivals_from_positions uses
                      them in the arm truth: standing vehicles (< 0.1 m/s) are queued, moving ones arrive at their computed second;
  unequipped vehicles in the stop-line zone
                      from the zone detectors minus the equipped vehicles in the zone: the zone detectors list the vehicles in the
                      zone, of which those not equipped are counted (cars_u, never more than the detectors' count, which the
                      blocked-exit rule may have set to 0); of these, queue_u = min(cars_u, max(zone queue - equipped standing in the
                      zone, 0)) are queued and the others arrive spread evenly over the zone's travel time, as
                      planners.arrivals_from_zone spreads the zone's moving vehicles;
  unequipped vehicles on the link before the zone
                      not seen one by one: the shared-plans forecast for the seconds within the link's travel time (vehicles already
                      on the link) counts with weight (1 - share), the expected unequipped part of it;
  later arrivals      the shared-plans forecast beyond the link's travel time, in full, exactly as the arm truth adds it.

Equipped set: a vehicle is equipped when u(seed, id) < share, u a uniform number from a hash of the run's seed and the vehicle's id, so
the set is fixed for a seed (the same in every arm and at every demand level) and nested (the 10% are among the 25%, ...).

Exact properties (tested in c_tests_info.py; the pure-Python parts also on the workstation):
  share 1.0 (cv100) gives the arm truth's queues and arrivals bit for bit (no unequipped vehicle, (1 - share) = 0);
  share 0.0 (cv0) gives the shared-plans arm's queues and arrivals bit for bit when the arm's weight is 1 (shared/h40/w1/aydt3).
The arm's weight w is not used, as in the arm truth.

Deviation 1 (experiments/CAMPAIGN_C_DEVIATIONS.md, 2026-12-20): "the link's travel time" above is link_seconds(), from the start of the
approach link to the stop-line zone at the speed limit, counted from now (the forecast's age is already cut off). Before, the split lay at
the far loop's travel time minus the forecast's age, so the equipped vehicles reaching the zone between that time and the link's travel
time were counted twice (from their positions and from the forecast in full); the arm truth had the same fault (campaign_b.RunB._decide).
"""
import hashlib
import math
import re

import numpy as np

BIN_SECONDS = 5
STANDING = 0.1   # m/s: planners.arrivals_from_positions counts a vehicle below this as queued
PATTERN = re.compile(r"^cv(\d{1,3})$")


def share(kind):
    """'cv25' -> 0.25; None for any other forecast name"""
    m = PATTERN.match(str(kind))
    if not m or int(m.group(1)) > 100:
        return None
    return int(m.group(1)) / 100.0


def uniform(seed, vehicle_id):
    """A number in [0, 1) fixed by the seed and the vehicle id"""
    digest = hashlib.blake2b(f"{seed}|{vehicle_id}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2.0 ** 64


def is_equipped(vehicle_id, share_, seed):
    return share_ >= 1.0 or (share_ > 0.0 and uniform(seed, vehicle_id) < share_)


class ConnectedTable:
    """
    As network_sim.VehicleTable (position and speed per edge, one subscription call per step), but for equipped vehicles only:
    by_edge {edge: [(position, speed), ...]} and speed {vehicle id: speed}. With share 1 it holds what VehicleTable holds, in the same order.
    """

    def __init__(self, share_, seed, traci=None):
        self.share, self.seed, self._traci = float(share_), seed, traci
        self.by_edge, self.speed, self._known = {}, {}, {}

    @property
    def traci(self):
        if self._traci is None:
            import network_sim as ns
            self._traci = ns.traci
        return self._traci

    def equipped(self, vehicle_id):
        e = self._known.get(vehicle_id)
        if e is None:
            e = self._known[vehicle_id] = is_equipped(vehicle_id, self.share, self.seed)
        return e

    def update(self):
        import network_sim as ns
        tc, traci = ns.tc, self.traci
        for vid in traci.simulation.getDepartedIDList():
            if self.equipped(vid):
                traci.vehicle.subscribe(vid, ns.VehicleTable.VARS)
        self.by_edge, self.speed = {}, {}
        for vid, values in traci.vehicle.getAllSubscriptionResults().items():
            self.by_edge.setdefault(values[tc.VAR_ROAD_ID], []).append((values[tc.VAR_LANEPOSITION], values[tc.VAR_SPEED]))
            self.speed[vid] = values[tc.VAR_SPEED]

    def zone_ids(self, light, a):
        """Ids of the vehicles in an approach's stop-line zone detectors (all lanes), as network_sim.Light.zone counts them"""
        edge = light.edges[a]
        return [v for i in range(light.lane_counts[a]) for v in self.traci.lanearea.getLastStepVehicleIDs(f"zone_{edge}_{i}")]


def link_seconds(light, a, speed):
    """Whole seconds a vehicle needs at `speed` from the start of approach a's link to its stop-line zone, as the arm truth computes it
    in campaign_b.RunB._decide and campaign_c.RunC._decide: the forecast's zone entries sooner than this are vehicles already on the link
    (deviation 1, experiments/CAMPAIGN_C_DEVIATIONS.md, 2026-12-20)"""
    return int(round(max(light.lengths[a] - light.zone_lengths[a], 0.0) / speed))


def profile(run, light, zone, horizon, forecast, positions=None):
    """
    Queues and arrivals per second at each stop line for campaign_b's RunB._decide (in place of the arm truth's block): run.vehicles is a
    ConnectedTable, run.equipped_share the share, run._age the forecast's age, zone the (possibly blocked-adjusted) zone values,
    forecast the shared-plans forecast or None. positions: planners.arrivals_from_positions (for tests).
    """
    if positions is None:
        import planners as pl
        positions = pl.arrivals_from_positions
    table, share_, age = run.vehicles, float(run.equipped_share), run._age
    queues, arrivals = positions(light, table, horizon, run.network["speed"])
    for a in arrivals:
        if share_ < 1.0:
            ids = table.zone_ids(light, a)
            cars = min(sum(1 for v in ids if not table.equipped(v)), zone[a]["cars"])
            if cars > 0:
                standing = sum(1 for v in ids if table.equipped(v) and table.speed.get(v, STANDING) < STANDING)
                queued = min(cars, max(zone[a]["queue"] - standing, 0))
                moving = cars - queued
                queues[a] += queued
                span = max(1, math.ceil(light.zone_travel[a]))
                arrivals[a][:min(span, horizon)] += moving / span
        if forecast is not None:
            rate = np.repeat(np.asarray(forecast[a], float) / BIN_SECONDS, BIN_SECONDS)[age:]
            start = int(round(light.zone_travel[a]))
            first = start + link_seconds(light, a, run.network["speed"])   # deviation 1: was start + max(travel_time - age, 0)
            if share_ < 1.0:
                for s in range(start, min(horizon, first, start + len(rate))):
                    arrivals[a][s] += (1.0 - share_) * rate[s - start]
            for s in range(first, min(horizon, start + len(rate))):
                arrivals[a][s] += rate[s - start]
    return queues, arrivals

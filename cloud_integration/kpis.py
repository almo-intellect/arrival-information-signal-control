"""
Traffic KPIs for the VISU demo.

Main number: average wait at the center intersection per car,

    vehicle-seconds spent halting (speed < 0.1 m/s) on the approaches to the center
    / cars that have entered those approaches

Waits at the mid-block lights are left out, since no controller at the center affects
them. The live run (TraCI) and the baseline runs (plain SUMO + edgeData output) use
the same definition, so their curves can be drawn on the same chart.
"""

import os
import subprocess
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional

import numpy as np
import sumolib
import traci
import traci.constants as tc

KPI_PERIOD = 5  # s between points of the baseline curves


class KPITracker:
    """Per-step KPIs for the live run, read through TraCI"""

    def __init__(self, approach_edges: Dict[str, str], step_length: float = 1.0):
        """
        Args:
            approach_edges: Approach name -> edge leading into the center, e.g. {'N': 'n_to_c'}
            step_length: Simulation step length in seconds
        """
        self.approach_edges = approach_edges
        self.step_length = step_length
        self.halting_seconds = 0.0
        self.entered = set()
        self.arrived = 0
        self.times: List[float] = []
        self.avg_wait: List[float] = []
        self.queues = {name: 0 for name in approach_edges}

    def update(self, t: float) -> Dict[str, dict]:
        """
        Record one simulation step

        Returns:
            Per-vehicle subscription results (speed and waiting time)
        """
        for vid in traci.simulation.getDepartedIDList():
            traci.vehicle.subscribe(vid, [tc.VAR_SPEED, tc.VAR_WAITING_TIME])
        self.arrived += traci.simulation.getArrivedNumber()

        halting = 0
        for name, edge in self.approach_edges.items():
            queue = traci.edge.getLastStepHaltingNumber(edge)
            self.queues[name] = queue
            halting += queue
            self.entered.update(traci.edge.getLastStepVehicleIDs(edge))
        self.halting_seconds += halting * self.step_length

        self.times.append(t)
        self.avg_wait.append(self.halting_seconds / len(self.entered) if self.entered else 0.0)
        return traci.vehicle.getAllSubscriptionResults()

    @property
    def current_avg_wait(self) -> float:
        return self.avg_wait[-1] if self.avg_wait else 0.0


def start_sumo_run(
    name: str,
    net_file: str,
    route_file: str,
    seed: int,
    end: float,
    out_dir: str,
    kpi_edges: List[str],
    additional_files: Optional[List[str]] = None,
    step_length: float = 1.0
) -> dict:
    """
    Start a plain (no TraCI) SUMO run in the background, writing per-edge KPI data for
    the approach edges and trip statistics

    Returns:
        A handle for finish_sumo_run()
    """
    edge_data = os.path.join(out_dir, f"{name}_edges.xml")
    kpi_file = os.path.join(out_dir, f"{name}_kpi.add.xml")
    with open(kpi_file, "w") as f:
        f.write(f'<additional>\n    <edgeData id="kpi_{name}" file="{edge_data}" period="{KPI_PERIOD}" '
                f'edges="{" ".join(kpi_edges)}"/>\n</additional>\n')
    stats = os.path.join(out_dir, f"{name}_stats.xml")
    cmd = [
        sumolib.checkBinary("sumo"),
        "-n", net_file,
        "-r", route_file,
        "--additional-files", ",".join((additional_files or []) + [kpi_file]),
        "--seed", str(seed),
        "--begin", "0",
        "--end", str(end),
        "--step-length", str(step_length),
        "--statistic-output", stats,
        "--duration-log.statistics", "true",
        "--no-step-log", "true",
        "--no-warnings", "true",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return {"name": name, "proc": proc, "edge_data": edge_data, "stats": stats}


def finish_sumo_run(handle: dict, timeout: float = 600) -> dict:
    """
    Wait for a run started with start_sumo_run() and read its results

    Returns:
        {'name', 'times', 'avg_wait', 'center_wait', 'stats'}
    """
    _, err = handle["proc"].communicate(timeout=timeout)
    if handle["proc"].returncode != 0:
        message = err.decode(errors="replace").strip()[-500:]
        raise RuntimeError(f"SUMO run '{handle['name']}' failed: {message}")
    times, avg_wait = read_edgedata_curve(handle["edge_data"])
    return {"name": handle["name"], "times": times, "avg_wait": avg_wait,
            "center_wait": float(avg_wait[-1]) if len(avg_wait) else 0.0,
            "stats": read_trip_stats(handle["stats"])}


def read_edgedata_curve(path: str):
    """
    Average-wait-so-far curve from a SUMO edgeData file restricted to the approach edges

    Returns:
        (times at interval ends, avg_wait) as numpy arrays
    """
    times, avg_wait = [], []
    waiting = entered = 0.0
    for _, elem in ET.iterparse(path):
        if elem.tag == "interval":
            for edge in elem.findall("edge"):
                waiting += float(edge.get("waitingTime", 0))
                # cars that start on an approach (network entries) are "departed", not "entered"
                entered += float(edge.get("entered", 0)) + float(edge.get("departed", 0))
            times.append(float(elem.get("end")))
            avg_wait.append(waiting / entered if entered else 0.0)
            elem.clear()
    return np.array(times), np.array(avg_wait)


def read_trip_stats(path: str) -> dict:
    """
    Per-vehicle averages from a SUMO --statistic-output file (completed trips, whole trip)
    """
    root = ET.parse(path).getroot()
    trips = root.find("vehicleTripStatistics").attrib
    vehicles = root.find("vehicles").attrib
    teleports = root.find("teleports")
    persons = root.find("pedestrianStatistics")
    return {
        # walking persons (with pedestrians): how many finished and their mean time lost, mostly at crossings
        "persons": int(persons.attrib.get("number", 0)) if persons is not None else 0,
        "person_time_loss": float(persons.attrib.get("timeLoss", 0.0)) if persons is not None else None,
        "trip_wait": float(trips["waitingTime"]),
        "trip_time_loss": float(trips["timeLoss"]),
        "avg_depart_delay": float(trips["departDelay"]),
        "trips": int(trips["count"]),
        "never_inserted": int(vehicles["loaded"]) - int(vehicles["inserted"]),
        # cars SUMO moved on after waiting 300 s (a jam a controller caused, e.g. blocked left turns)
        "teleports": int(teleports.attrib["total"]) if teleports is not None else 0,
    }

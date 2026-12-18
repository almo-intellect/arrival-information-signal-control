"""
Traffic Light Actuator

Controls traffic lights in SUMO based on predictions and control decisions.

Phase timing is read from SUMO itself (getSpentDuration / getNextSwitch), so the
min/max-green checks stay correct across normal phase changes, not only across
changes made by this class.
"""

import traci
from typing import List, Dict, Optional
import numpy as np


class TrafficLightActuator:
    """Controls traffic lights in SUMO simulation"""

    def __init__(
        self,
        traffic_light_ids: Optional[List[str]] = None,
        min_green_time: float = 5.0,
        max_green_time: float = 60.0,
        yellow_time: float = 3.0,
        verbose: bool = True
    ):
        """
        Initialize traffic light actuator

        Args:
            traffic_light_ids: List of traffic light IDs to control
            min_green_time: Minimum green phase duration (seconds)
            max_green_time: Maximum green phase duration (seconds)
            yellow_time: Yellow phase duration (seconds)
            verbose: Print a line for every change made to a light
        """
        self.traffic_light_ids = traffic_light_ids or []
        self.min_green_time = min_green_time
        self.max_green_time = max_green_time
        self.yellow_time = yellow_time
        self.verbose = verbose
        self.min_green_by_tl: Dict[str, float] = {}  # lights whose crossings need a longer minimum green

    def min_green(self, tl_id: str) -> float:
        return self.min_green_by_tl.get(tl_id, self.min_green_time)

        # Store traffic light programs
        self.tl_programs = {}

    def _log(self, message: str):
        if self.verbose:
            print(message)

    def initialize(self):
        """Initialize actuator and discover traffic lights"""
        if not self.traffic_light_ids:
            self.traffic_light_ids = traci.trafficlight.getIDList()
            self._log(f"Auto-discovered {len(self.traffic_light_ids)} traffic lights")

        self._log(f"TrafficLightActuator initialized with {len(self.traffic_light_ids)} traffic lights")

    def time_in_phase(self, tl_id: str) -> float:
        """Seconds since the current phase started (whatever caused the change)"""
        return traci.trafficlight.getSpentDuration(tl_id)

    def time_remaining(self, tl_id: str) -> float:
        """Seconds until SUMO switches to the next phase"""
        return traci.trafficlight.getNextSwitch(tl_id) - traci.simulation.getTime()

    def is_green_phase(self, tl_id: str) -> bool:
        """True if the current phase gives green to some movement and has no yellow"""
        state = traci.trafficlight.getRedYellowGreenState(tl_id)
        return any(c in 'Gg' for c in state) and not any(c in 'yY' for c in state)

    def _num_phases(self, tl_id: str) -> int:
        """Number of phases in the currently running program"""
        program_id = traci.trafficlight.getProgram(tl_id)
        logics = traci.trafficlight.getAllProgramLogics(tl_id)
        for logic in logics:
            if logic.programID == program_id:
                return len(logic.phases)
        return len(logics[0].phases)

    def set_phase(self, tl_id: str, phase_index: int, force: bool = False) -> bool:
        """
        Set traffic light to specific phase

        Refuses (unless forced) to cut a green phase shorter than min_green_time,
        or to interrupt a yellow/clearance phase.

        Args:
            tl_id: Traffic light ID
            phase_index: Phase index to set
            force: Skip the safety checks

        Returns:
            True if the phase was changed
        """
        if not force:
            if not self.is_green_phase(tl_id):
                self._log(f"Cannot change {tl_id}: clearance (yellow) phase in progress")
                return False
            time_in_phase = self.time_in_phase(tl_id)
            if time_in_phase < self.min_green(tl_id):
                self._log(f"Cannot change {tl_id}: minimum green time not met "
                          f"({time_in_phase:.1f}s < {self.min_green(tl_id)}s)")
                return False

        traci.trafficlight.setPhase(tl_id, phase_index)
        self._log(f"Changed {tl_id} to phase {phase_index}")
        return True

    def set_phase_duration(self, tl_id: str, duration: float):
        """
        Set the total duration of the current green phase

        SUMO's setPhaseDuration sets the *remaining* time, so the time already
        spent in the phase is subtracted. The total is clipped to
        [min_green_time, max_green_time]. Clearance phases are left alone.

        Args:
            tl_id: Traffic light ID
            duration: Desired total phase duration in seconds
        """
        if not self.is_green_phase(tl_id):
            return

        total = float(np.clip(duration, self.min_green(tl_id), self.max_green_time))
        remaining = max(total - self.time_in_phase(tl_id), 0.0)

        traci.trafficlight.setPhaseDuration(tl_id, remaining)
        self._log(f"Set {tl_id} phase duration to {total}s ({remaining:.0f}s remaining)")

    def set_program(self, tl_id: str, program_id: str):
        """
        Set traffic light program

        Args:
            tl_id: Traffic light ID
            program_id: Program ID
        """
        traci.trafficlight.setProgram(tl_id, program_id)
        self._log(f"Set {tl_id} to program {program_id}")

    def set_state(self, tl_id: str, state: str):
        """
        Set traffic light state directly

        Args:
            tl_id: Traffic light ID
            state: State string (e.g., 'GrGr', 'rrGr')
        """
        if self.is_green_phase(tl_id) and self.time_in_phase(tl_id) < self.min_green(tl_id):
            return

        traci.trafficlight.setRedYellowGreenState(tl_id, state)

    def extend_green_phase(self, tl_id: str, extension: float) -> float:
        """
        Extend the current green phase, never past max_green_time in total

        Args:
            tl_id: Traffic light ID
            extension: Extension duration in seconds

        Returns:
            Seconds actually added (0 if the phase is not green or is already at max green)
        """
        if not self.is_green_phase(tl_id):
            return 0.0

        time_in_phase = self.time_in_phase(tl_id)
        remaining = self.time_remaining(tl_id)
        new_remaining = min(remaining + extension, self.max_green_time - time_in_phase)
        if new_remaining <= remaining:
            self._log(f"Not extending {tl_id}: maximum green time ({self.max_green_time:.0f}s) reached")
            return 0.0

        traci.trafficlight.setPhaseDuration(tl_id, new_remaining)
        added = new_remaining - remaining
        self._log(f"Extended {tl_id} green phase by {added:.1f}s to {time_in_phase + new_remaining:.0f}s total")
        return added

    def hold_green_phase(self, tl_id: str, seconds: float) -> float:
        """
        Keep the current green running for at least `seconds` more, never past max_green_time

        For controllers that decide every step: the phase then ends only when they switch
        (or at max green).

        Returns:
            Seconds of green remaining after the call (0 if the phase is not green)
        """
        if not self.is_green_phase(tl_id):
            return 0.0

        remaining = self.time_remaining(tl_id)
        target = min(max(remaining, seconds), self.max_green_time - self.time_in_phase(tl_id))
        target = max(target, 0.0)
        if abs(target - remaining) > 1e-6:
            traci.trafficlight.setPhaseDuration(tl_id, target)
        return target

    def terminate_green_phase(self, tl_id: str, force: bool = False) -> bool:
        """
        Terminate current green phase and switch to next

        Args:
            tl_id: Traffic light ID
            force: Force termination ignoring minimum green time

        Returns:
            True if the green phase was ended
        """
        if not self.is_green_phase(tl_id):
            return False

        if not force and self.time_in_phase(tl_id) < self.min_green(tl_id):
            self._log(f"Cannot terminate {tl_id}: minimum green time not met")
            return False

        next_phase = (traci.trafficlight.getPhase(tl_id) + 1) % self._num_phases(tl_id)
        return self.set_phase(tl_id, next_phase, force=True)

    def set_adaptive_timing(
        self,
        tl_id: str,
        predicted_demand: Dict[str, float],
        lane_mapping: Dict[str, int]
    ):
        """
        Set adaptive timing based on predicted traffic demand

        Args:
            tl_id: Traffic light ID
            predicted_demand: Dictionary mapping lanes to predicted vehicle counts
            lane_mapping: Dictionary mapping lanes to phase indices
        """
        # Calculate demand for each phase
        phase_demands = {}
        for lane, demand in predicted_demand.items():
            if lane in lane_mapping:
                phase_idx = lane_mapping[lane]
                phase_demands[phase_idx] = phase_demands.get(phase_idx, 0) + demand

        # Normalize demands to get phase durations
        total_demand = sum(phase_demands.values())
        if total_demand == 0:
            return

        # Get current phase
        current_phase = traci.trafficlight.getPhase(tl_id)

        # Calculate optimal duration for current phase
        if current_phase in phase_demands:
            demand_ratio = phase_demands[current_phase] / total_demand
            optimal_duration = self.min_green_time + (self.max_green_time - self.min_green_time) * demand_ratio

            self.set_phase_duration(tl_id, optimal_duration)

    def apply_control_action(
        self,
        tl_id: str,
        action: str,
        value: Optional[float] = None
    ):
        """
        Apply a control action to traffic light

        Args:
            tl_id: Traffic light ID
            action: Action type ('extend', 'terminate', 'set_duration', 'next_phase')
            value: Optional value for the action
        """
        if action == 'extend':
            extension = value if value is not None else 5.0
            self.extend_green_phase(tl_id, extension)

        elif action == 'terminate':
            self.terminate_green_phase(tl_id)

        elif action == 'set_duration':
            if value is not None:
                self.set_phase_duration(tl_id, value)

        elif action == 'next_phase':
            next_phase = (traci.trafficlight.getPhase(tl_id) + 1) % self._num_phases(tl_id)
            self.set_phase(tl_id, next_phase)

        else:
            print(f"Unknown action: {action}")

    def get_controllable_lanes(self, tl_id: str) -> List[str]:
        """
        Get list of lanes controlled by traffic light

        Args:
            tl_id: Traffic light ID

        Returns:
            List of lane IDs
        """
        return traci.trafficlight.getControlledLanes(tl_id)

    def get_phase_info(self, tl_id: str) -> Dict[str, any]:
        """
        Get information about current phase

        Args:
            tl_id: Traffic light ID

        Returns:
            Dictionary with phase information. 'time_since_change' is the time
            since the last phase change of any kind; 'time_remaining' is the
            time until SUMO's next scheduled switch.
        """
        return {
            'current_phase': traci.trafficlight.getPhase(tl_id),
            'phase_duration': traci.trafficlight.getPhaseDuration(tl_id),
            'state': traci.trafficlight.getRedYellowGreenState(tl_id),
            'is_green': self.is_green_phase(tl_id),
            'time_since_change': self.time_in_phase(tl_id),
            'time_remaining': self.time_remaining(tl_id)
        }

    def reset_to_default_program(self, tl_id: str):
        """
        Reset traffic light to default program

        Args:
            tl_id: Traffic light ID
        """
        traci.trafficlight.setProgram(tl_id, '0')
        self._log(f"Reset {tl_id} to default program")

    def can_change_phase(self, tl_id: str) -> bool:
        """
        Check if phase can be changed (green phase that has met the minimum green time)

        Args:
            tl_id: Traffic light ID

        Returns:
            True if phase can be changed
        """
        return self.is_green_phase(tl_id) and self.time_in_phase(tl_id) >= self.min_green(tl_id)

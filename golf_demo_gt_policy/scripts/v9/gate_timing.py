"""V9 timing on the simulation clock. Geometry and door phase are privileged."""
from dataclasses import dataclass
import math

import numpy as np


def route_crossing(path, gate, width):
    """Distance along a polyline to a crossing of the door's center plane."""
    center = np.asarray(gate['translation_xy_m'])
    normal = np.asarray(gate['entry_direction_xy'])
    local = np.asarray(path) - center
    along = local @ normal
    lateral = local @ np.array([-normal[1], normal[0]])
    distance = 0.
    for i, length in enumerate(np.linalg.norm(np.diff(local, axis=0), axis=1)):
        delta = along[i+1]-along[i]
        if abs(delta) > 1e-9:
            fraction = -along[i]/delta
            cross = lateral[i]+fraction*(lateral[i+1]-lateral[i])
            if 0 <= fraction <= 1 and abs(cross) < width/2:
                return distance+fraction*length, abs(delta)/length
        distance += length
    return None


def travel_time(distance, launch_speed, deceleration):
    speed_squared = launch_speed**2 - 2*deceleration*distance
    if speed_squared <= 0:
        raise RuntimeError('Estimated ball speed is insufficient to clear the gate')
    return 2*distance/(launch_speed+math.sqrt(speed_squared))


@dataclass
class GatePass:
    id: str
    period: float
    phase_offset: float
    open_duration: float
    earliest_arrival: float
    latest_departure: float
    margin: float
    kind: str = "gate"

    def release_windows(self, now, deadline):
        cycle = math.floor((now+self.earliest_arrival+self.phase_offset)/self.period)
        while True:
            opening = cycle*self.period-self.phase_offset
            first = opening+self.margin-self.earliest_arrival
            last = opening+self.open_duration-self.margin-self.latest_departure
            if first > deadline:
                return
            if last >= max(first, now):
                yield max(first, now), last, opening
            cycle += 1


def schedule(now, deadline, gates, minimum_window=.04):
    """Earliest common release window. Target its midpoint for timing margin."""
    candidates = [(now, deadline, [])]
    for gate in gates:
        intersections = []
        for start, end, opening in gate.release_windows(now, deadline):
            for lo, hi, windows in candidates:
                first, last = max(lo, start), min(hi, end)
                if first+minimum_window <= last:
                    intersections.append((first, last, windows+[{
                        gate.kind:gate.id, 'opens_s':opening, 'closes_s':opening+gate.open_duration
                    }]))
        candidates = intersections
    if not candidates:
        raise RuntimeError('No common release window fits the stationary ball and gate timing')
    first, last, windows = min(candidates, key=lambda interval:interval[0])
    return {'release_s':(first+last)/2, 'latest_release_s':last, 'windows':windows}

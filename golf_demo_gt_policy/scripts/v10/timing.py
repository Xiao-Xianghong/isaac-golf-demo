"""Estimate local phase from timestamped measurements and authorize motion."""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from golf_demo_gt_policy.scripts.v9.ball_cycle import AMPLITUDE, PERIOD, sample
from golf_demo_gt_policy.scripts.v9.gate_timing import travel_time

PHASE_STEP = .005
MAX_FRAME_AGE = .085


def door_curve(phase, params):
    period = params['period_s']
    t = np.asarray(phase) % period
    opened = period * params['open_fraction']
    ramp = period * (1 - params['open_fraction'] - params['closed_fraction']) / 2
    opening = np.clip((t - (period - ramp)) / ramp, 0., 1.)
    closing = np.clip((t - opened) / ramp, 0., 1.)
    smooth = lambda u: u*u*(3 - 2*u)
    return params['closed_gap_m'] + params['lift_m'] * (1 - smooth(closing) + smooth(opening))


@dataclass
class Measurement:
    stamp: float
    value: float
    box: tuple
    world: tuple


class PhaseTracker:
    """Fit position history against the known curve, retaining ambiguous phases."""

    def __init__(self, period, curve, tolerance, history):
        self.period = period
        self.curve = curve
        self.tolerance = tolerance
        self.history = history
        self.samples = deque()
        self.candidates = np.empty(0)
        self.direction = 0
        self.measurement = None
        self.grid = np.arange(0., period, PHASE_STEP)

    def update(self, measurement):
        if measurement is None:
            self.samples.clear()
            self.candidates = np.empty(0)
            self.measurement = None
            self.direction = 0
            return
        t = measurement.stamp
        if self.samples and t <= self.samples[-1][0]:
            return
        if self.samples and t - self.samples[-1][0] > .25:
            self.samples.clear()
        self.measurement = measurement
        self.samples.append((t, measurement.value))
        while self.samples[0][0] < t - self.history:
            self.samples.popleft()
        stamp, value = np.asarray(self.samples).T
        recent = stamp >= t - .10
        delta = value[-1] - value[recent][0]
        self.direction = int(np.sign(delta)) if abs(delta) > self.tolerance else 0
        self.candidates = np.empty(0)
        if len(stamp) < 3:
            return
        # The newest measurement must agree. Older samples constrain the
        # direction and the elapsed time since entering a stationary segment.
        error = np.abs(self.curve(self.grid[:,None] + (stamp-t)) - value)
        rms = np.sqrt(np.mean(error**2, axis=1))
        keep = (rms <= self.tolerance) & (error[:,-1] <= self.tolerance)
        self.candidates = self.grid[keep]

    def current(self, now):
        if self.measurement is None:
            return np.empty(0)
        age = now - self.measurement.stamp
        if not -.004 <= age <= MAX_FRAME_AGE:
            return np.empty(0)
        return (self.candidates + age) % self.period


def safe_preparation(controller):
    """Build the clearance mask once for this trajectory, across possible start phases."""
    duration = controller.strike_start
    times = np.linspace(0., duration, math.ceil(duration/.01)+1)
    frames = np.array([controller.kin.fk(controller.desired(t)[0])[1] for t in times])
    # Only poses near the ball's swept volume can intersect it. The bounding
    # sphere here encloses the existing club-head collision box.
    head = np.array([-.0032,.04355,.58035])
    world_head = frames[:,:3,:3] @ head + frames[:,:3,3]
    offset = world_head - controller.ball_start
    offset[:,1] = np.maximum(np.abs(offset[:,1])-AMPLITUDE, 0.)
    relevant = np.linalg.norm(offset, axis=1) < .063 + controller.radius + .008
    frames, times = frames[relevant], times[relevant]
    grid = np.arange(0., PERIOD, PHASE_STEP)
    y = sample(grid[:,None]+times, 0.)[0]
    positions = np.broadcast_to(controller.ball_start, (*y.shape,3)).copy()
    positions[:,:,1] += y
    local = np.einsum('bti,tij->btj', positions-frames[None,:,:3,3], frames[:,:3,:3]) - head
    gap = np.linalg.norm(np.maximum(np.abs(local)-[.013,.057,.012], 0.), axis=-1)
    return np.all(gap > controller.radius + .008, axis=1)


def passage_bounds(distance, inclination, radius, params, impact, speed, settings):
    half = (radius + params['door_thickness_m']/2) / max(.1, inclination)
    arrive = travel_time(max(0.,distance-half),speed,settings['equivalent_deceleration_m_s2'])
    depart = travel_time(distance+half,speed,settings['equivalent_deceleration_m_s2'])
    uncertainty = settings['travel_uncertainty_fraction']
    return impact+arrive*(1-uncertainty), impact+depart*(1+uncertainty)


def gate_window_wait_reason(gate_phase, passage, gate, settings, radius):
    if passage is None:
        return None
    if not len(gate_phase):
        return 'Gate phase unavailable'
    before, after = passage
    margin = settings['window_margin_s']
    rel = np.linspace(before-margin, after+margin, 17)
    height = door_curve(gate_phase[:,None]+rel, gate)
    clear = min(gate['clear_height_m'], float(height.min()))
    if clear < 2*radius + settings['clearance_margin_m']:
        return 'Waiting for door clearance during passage'
    return None

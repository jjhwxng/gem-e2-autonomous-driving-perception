"""Pure Pursuit steering from lane waypoints.

Works in the vehicle frame: origin under the rear axle, x forward, y left.
The steering angle is the front-wheel angle in radians, left positive.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class PurePursuitConfig:
    wheelbase: float = 1.75  # metres, from the vehicle model
    lookahead_base: float = 3.0  # metres at standstill
    lookahead_gain: float = 0.35  # extra metres of lookahead per m/s
    lookahead_min: float = 5.0  # stay inside the road region observed by the camera, including at turn-in
    lookahead_max: float = 5.5  # shorter on curves so paint stays in view longer
    max_steer: float = 0.61  # rad, about 35 deg at the front wheels
    steer_rate: float = 0.40  # rad/s, slightly slower so turns do not yank out of the lane image
    steer_tau: float = 0.12  # s, smoothing time constant of the command


def lookahead_distance(speed, cfg):
    return float(np.clip(cfg.lookahead_base + cfg.lookahead_gain * speed, cfg.lookahead_min, cfg.lookahead_max))


def target_on_path(path, lookahead):
    """First point of a polyline (N,2) that is `lookahead` away from the rear axle.

    Returns None if the path does not reach that far.
    """
    path = np.asarray(path, dtype=np.float64)
    dist = np.hypot(path[:, 0], path[:, 1])
    ahead = path[:, 0] > 0
    beyond = np.flatnonzero((dist >= lookahead) & ahead)
    if beyond.size == 0:
        return None
    k = int(beyond[0])
    if k == 0:
        return path[0]
    # Interpolate between the points on either side of the lookahead circle.
    d0, d1 = dist[k - 1], dist[k]
    t = 0.0 if d1 == d0 else (lookahead - d0) / (d1 - d0)
    return path[k - 1] + np.clip(t, 0.0, 1.0) * (path[k] - path[k - 1])


def steering_to_point(target, cfg):
    """Front-wheel angle that drives the rear axle on a circle through `target`."""
    x, y = float(target[0]), float(target[1])
    ld = math.hypot(x, y)
    if ld < 1e-6:
        return 0.0
    alpha = math.atan2(y, x)
    steer = math.atan2(2.0 * cfg.wheelbase * math.sin(alpha), ld)
    return float(np.clip(steer, -cfg.max_steer, cfg.max_steer))


def pure_pursuit(path, speed, cfg=None):
    """Returns (steering angle, target point, lookahead) or (None, None, lookahead)."""
    cfg = cfg or PurePursuitConfig()
    lookahead = lookahead_distance(speed, cfg)
    target = target_on_path(path, lookahead)
    if target is None:
        return None, None, lookahead
    return steering_to_point(target, cfg), target, lookahead


class SteeringFilter:
    """Smooths the steering command and limits how fast it changes.

    One bad camera frame then moves the command by a degree or two at most.
    When there is no new steering angle the last command is kept.
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or PurePursuitConfig()
        self.value = None

    def reset(self):
        self.value = None

    def update(self, steer, dt=None):
        if steer is None:
            return self.value
        if self.value is None or dt is None or dt <= 0:
            self.value = float(steer)
            return self.value
        alpha = 1.0 - math.exp(-dt / self.cfg.steer_tau)
        step = alpha * (steer - self.value)
        limit = self.cfg.steer_rate * dt
        self.value = float(self.value + min(max(step, -limit), limit))
        return self.value


def curvature_to_steering(curvature, wheelbase=1.75):
    """Front-wheel angle of a bicycle model driving a path of this curvature."""
    return math.atan(wheelbase * curvature)

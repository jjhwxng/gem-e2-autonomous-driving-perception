"""Generate delayed sensor samples from the simulation plant for map qualification."""

from collections import deque
import math

import numpy as np

from map_preview.preview import MAX_AGE


class SimulatedCourseSensors:
    def __init__(self, assist, *, position_noise, yaw_noise_deg, latency, dropout=None):
        self.assist = assist
        self.position_noise = position_noise / math.sqrt(2)
        self.yaw_noise = math.radians(yaw_noise_deg)
        self.sigma = max(0.001, position_noise / 2)
        self.latency = latency
        self.dropout = dropout
        self.samples = deque()
        self.start = None
        self.sample_age = None

    def record(self, stamp, position, yaw, speed):
        if self.start is None:
            self.start = stamp
        if self.samples and stamp <= self.samples[-1][0]:
            return
        elapsed = stamp - self.start
        if self.dropout is not None and self.dropout[0] <= elapsed < self.dropout[1]:
            return
        error = self.position_noise * np.array([math.sin(0.75 * elapsed), math.sin(0.91 * elapsed + 2.6)])
        heading = yaw + self.yaw_noise * math.sin(0.59 * elapsed + 0.21)
        self.samples.append((stamp, self.assist.fix_from_enu(stamp, np.asarray(position) + error, self.sigma),
                             (stamp, heading), (stamp, speed)))
        while len(self.samples) > 1 and stamp - self.samples[0][0] > MAX_AGE + self.latency + 0.5:
            self.samples.popleft()

    def read(self, stamp):
        self.sample_age = None
        if self.start is None or (self.dropout is not None
                                  and self.dropout[0] <= stamp - self.start < self.dropout[1]):
            return None, (), None
        available_through = stamp - self.latency + 1e-9
        available = [sample for sample in self.samples if sample[0] <= available_through and sample[0] <= stamp]
        if not available:
            return None, (), None
        sample_time, fix, _, speed = available[-1]
        self.sample_age = stamp - sample_time
        return fix, [sample[2] for sample in available], speed

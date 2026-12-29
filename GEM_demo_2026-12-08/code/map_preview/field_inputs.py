"""Read the explicit sensor-frame calibration for guarded course steering."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

@dataclass(frozen=True)
class FieldCourseCalibration:
    fix_frame_id: str
    imu_frame_id: str
    gnss_forward_m: float
    gnss_left_m: float
    yaw_bias_deg: float
    steering_preview_s: float = 0.0

    @classmethod
    def load(cls, path):
        with Path(path).expanduser().open(encoding="utf-8") as data:
            calibration = cls(**json.load(data))
        frames = (calibration.fix_frame_id, calibration.imu_frame_id)
        if not all(isinstance(frame, str) and frame.strip() == frame and frame for frame in frames):
            raise ValueError("course calibration requires explicit GNSS and IMU frame IDs")
        geometry = (calibration.gnss_forward_m, calibration.gnss_left_m, calibration.yaw_bias_deg,
                    calibration.steering_preview_s)
        if not all(type(value) in (int, float) and math.isfinite(value) for value in geometry):
            raise ValueError("course calibration geometry must contain finite numbers")
        if calibration.steering_preview_s < 0:
            raise ValueError("steering preview time cannot be negative")
        return calibration


@dataclass(frozen=True)
class CourseTrafficContext:
    """Add a possible-occupancy check to the camera evidence from this exposure."""

    lane: object
    path: np.ndarray
    uncertainty: float

    def covers(self, detection, radius):
        steps = np.diff(self.path, axis=0)
        norm_sq = np.einsum("ij,ij->i", steps, steps)
        delta = np.array((detection.x, detection.y)) - self.path[:-1]
        fraction = np.clip(np.einsum("ij,ij->i", delta, steps) / np.maximum(norm_sq, 1e-12), 0.0, 1.0)
        distance = np.linalg.norm(delta - fraction[:, None] * steps, axis=1)
        return bool(np.any(distance <= radius + self.uncertainty))

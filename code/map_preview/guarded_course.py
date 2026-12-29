"""Matched-course localization and bounded guidance from timestamped sensor data."""

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from lane_detector import DetectorConfig
from map_guidance import MapGuidance
from map_lane_assist import CurvatureMapConfig, SUSTAINED_BEND_CURVATURE, in_vehicle_frame
from pure_pursuit import PurePursuitConfig
from simulation.paint_profile import PaintProfile
from simulation.visual_route import curve_speed_profile, route_curvature

from .preview import MapPreview, PAIR_TOLERANCE


HERE = Path(__file__).resolve().parent
EARTH_RADIUS = 6378137.0  # same datum and projection as the course atlas


@dataclass(frozen=True)
class CourseDecision:
    status: str
    station_m: float | None = None
    lateral_m: float | None = None
    heading_error_deg: float | None = None
    angle: float | None = None
    speed_scale: float = 0.0
    source: str = "none"
    left_paint_m: float = 0.0
    right_paint_m: float = 0.0
    used_paint_history: bool = False
    pose_ready: bool = False


class GuardedCourse:
    """Share geometry, localization and paint gates between Gazebo and sensor preview.

    This evaluator has no ROS publishers and cannot actuate the vehicle.
    Headings are supplied in ENU radians. The yaw bias corrects the measured
    orientation and the signed offsets identify the reported GNSS point.
    """

    def __init__(self, wheelbase, *, forward=0.0, left=0.0, yaw_bias_deg=0.0, steer_preview_s=0.0):
        if not all(math.isfinite(x) for x in (wheelbase, forward, left, yaw_bias_deg, steer_preview_s)) or wheelbase <= 0:
            raise ValueError("invalid course calibration")
        self.matcher = MapPreview(HERE / "course.npz", wheelbase, 4.0, forward, left)
        self.matcher.lane_width = 2 * self.matcher.half_lane
        self.config = DetectorConfig(lane_width=self.matcher.lane_width)
        self.guidance = MapGuidance(self.matcher.lane_width, self.config, PurePursuitConfig(wheelbase=wheelbase),
                                    curvature_config=CurvatureMapConfig(preview_time_s=steer_preview_s))
        self.paint = PaintProfile(HERE / "paint_profile.npz", self.matcher)
        self.yaw_bias = math.radians(yaw_bias_deg)
        with np.load(HERE / "steering_route.npz") as data:
            self.targets = data["route"]
            station = data["station"]
        if (not np.array_equal(station, self.matcher.station[:-1]) or self.targets.shape != self.matcher.route.shape
                or not np.isfinite(self.targets).all()):
            raise ValueError("steering targets do not match the course stations")
        target_steps = np.roll(self.targets, -1, axis=0) - self.targets
        route_steps = np.roll(self.matcher.route, -1, axis=0) - self.matcher.route
        if np.any(np.sum(target_steps * route_steps, axis=1) <= 0):
            raise ValueError("steering target reverses or skips a route station")
        target_tangent = np.roll(self.targets, -1, axis=0) - np.roll(self.targets, 1, axis=0)
        target_tangent /= np.linalg.norm(target_tangent, axis=1, keepdims=True)
        self.target_tangent = target_tangent
        self.target_curvature = route_curvature(self.matcher, 0.75, tangent=target_tangent)
        count = math.ceil(14.0 * len(self.targets) / self.matcher.length)
        self.path_offsets = np.arange(-3, count + 1)
        self.last_stamp = None
        self.path = None

    def fix_from_enu(self, stamp, position, sigma):
        """Encode a virtual GNSS point so simulation exercises the same datum conversion."""
        east, north = position
        lat = self.matcher.lat + math.degrees(north / EARTH_RADIUS)
        lon = self.matcher.lon + math.degrees(east / (EARTH_RADIUS * math.cos(math.radians(self.matcher.lat))))
        return stamp, lat, lon, sigma

    def speed_profile(self, cruise_speed):
        return np.minimum(curve_speed_profile(self.matcher, cruise_speed),
                          curve_speed_profile(self.matcher, cruise_speed, tangent=self.target_tangent))

    def reset(self):
        self.matcher.last_match = None
        self.matcher.reference = None
        self.matcher.matched_pose = None
        self.guidance.reset()
        self.paint.history.clear()
        self.last_stamp = None
        self.path = None

    def update(self, stamp, fix, headings, speed, lane, points, *, speed_history=(), weak_paint=None):
        self.path = None
        if not math.isfinite(stamp) or stamp < 0 or (self.last_stamp is not None and stamp <= self.last_stamp):
            self.reset()
            return CourseDecision("invalid camera sequence")
        self.last_stamp = stamp
        if fix is not None:
            _, lat, lon, sigma = fix
            if (not (-90 <= lat <= 90 and -180 <= lon <= 180)
                    or sigma is None or not math.isfinite(sigma) or sigma <= 0):
                fix = None
        corrected = ([(t, yaw + self.yaw_bias if yaw is not None else None) for t, yaw in headings]
                     if self.yaw_bias else headings)
        row = self.matcher.estimate(stamp, fix, corrected, speed, speed_history=speed_history)
        location = dict(station_m=row.get("station_m"), lateral_m=row.get("offset_m"),
                        heading_error_deg=row.get("heading_error_deg"))
        match = self.matcher.matched_pose
        speed_is_valid = (speed is not None and speed[1] is not None and math.isfinite(speed[1])
                          and speed[1] >= 0 and 0 <= stamp - speed[0] <= PAIR_TOLERANCE)
        if match is None or not speed_is_valid:
            self.guidance.reset()
            self.paint.history.clear()
            status = row["status"]
            if match is not None:
                status = "no synchronized speed"
            elif status == "matched":
                status = ("pose not synchronized to camera" if row.get("pose_alignment") != "aligned"
                          else "pose uncertainty exceeds modeled corridor")
            return CourseDecision(status, **location)

        index, position, yaw = match
        indices = (index + self.path_offsets) % len(self.targets)
        reference = in_vehicle_frame(self.targets[indices], position, yaw)
        self.path = reference
        sustained_bend = abs(self.target_curvature[index]) >= SUSTAINED_BEND_CURVATURE
        weak_recovery = sustained_bend and weak_paint is not None
        evidence = self.paint.temporal_evidence(stamp, reference, (indices, position, yaw), points, self.config,
                                                speed=speed[1], allow_fragmented=True,
                                                allow_anchored_history=sustained_bend,
                                                allow_weak_history=weak_recovery)
        measured = evidence.contiguous
        used_history = max(measured) >= self.config.min_extent > max(evidence.instant)
        used_fragments = max(evidence.fragmented) >= self.config.min_extent > max(measured)
        if used_fragments:
            measured = evidence.fragmented
        recovered = evidence.recovered if sustained_bend else None
        if weak_recovery and max(measured) < self.config.min_extent and max(evidence.recovered) < self.config.min_extent:
            recovered = self.paint.recover_weak_support(reference, (indices, position, yaw), evidence, *weak_paint)
        uncertainty = 2 * fix[3]
        result = self.guidance.update(stamp, reference, lane, points, speed[1], edge_support=measured,
                                      uncertainty=dict(along_m=max(0.5, uncertainty), lateral_m=max(0.3, uncertainty)),
                                      recovered_support=recovered)
        scale = min(result.speed_scale, self.guidance.one_edge_speed_scale) if used_history else result.speed_scale
        status = result.status
        if used_fragments and result.angle is not None:
            scale = min(scale, self.guidance.hold_speed_scale)
            if status in ("one mapped edge", "two mapped edges"):
                status = "fragmented mapped paint"
        return CourseDecision(status, angle=result.angle, speed_scale=scale, source=result.source,
                              left_paint_m=result.left_paint_m, right_paint_m=result.right_paint_m,
                              used_paint_history=used_history, pose_ready=True, **location)

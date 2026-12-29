"""Map-based Pure Pursuit with a bounded correction from corroborating camera paint."""

from dataclasses import dataclass
from itertools import product
import math

import numpy as np
from scipy.spatial import cKDTree

from lane_detector import arc_offset
from pure_pursuit import curvature_to_steering, steering_to_point, target_on_path


NEAR_MAP_LOOKAHEAD_M = 3.0
TURN_DIRECTION_DEADBAND = math.radians(4.0)
SUSTAINED_BEND_CURVATURE = 0.075  # inverse metres, near the curve-segment threshold in the course model


@dataclass(frozen=True)
class MapTurnAssessment:
    angle: float | None
    target: np.ndarray | None
    source: str
    status: str
    minimum_angle: float | None
    maximum_angle: float | None
    speed_scale: float


@dataclass(frozen=True)
class CurvatureMapConfig:
    """Profile settings for a previously matched route in metres and seconds."""

    preview_time_s: float = 0.0
    curvature_half_window_m: float = 0.75
    feedback_distance_m: float = 1.8
    curvature_weight: float = 0.25

    def __post_init__(self):
        values = (self.preview_time_s, self.curvature_half_window_m, self.feedback_distance_m, self.curvature_weight)
        if (not all(math.isfinite(value) for value in values) or self.preview_time_s < 0.0
                or min(self.curvature_half_window_m, self.feedback_distance_m) <= 0.0):
            raise ValueError("map preview time must be nonnegative and tracking distances must be positive")
        if not 0.0 <= self.curvature_weight <= 1.0:
            raise ValueError("map curvature weight must be within [0, 1]")


def in_vehicle_frame(path, position, yaw):
    """Transform ordered east/north points to metres forward and left of the rear axle."""
    c, s = math.cos(yaw), math.sin(yaw)
    return (np.asarray(path) - position) @ np.array([[c, -s], [s, c]])


def map_edge_support(reference, points, lane_width, detector_config):
    """Length of continuous visible paint supported near each modeled map edge.

    The signed centerline normals preserve left/right through compound turns.
    Map association uses the paint pixels directly, before the single-arc fit.
    """
    if len(reference) < 3 or len(points) == 0:
        return 0.0, 0.0
    tangent = np.gradient(reference, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-6)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    station = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(reference, axis=0), axis=1))]
    # Require support across the bend rather than letting one bright patch vote.
    bin_width = 0.5
    reach = (reference[:, 0] > 0) & (station <= detector_config.fit_range + lane_width)
    map_station = station[reach]
    if len(map_station) < 3:
        return 0.0, 0.0
    counts = []
    for side in (1, -1):
        edge = (reference + side * (lane_width / 2) * normal)[reach]
        distance, indices = cKDTree(edge).query(points, distance_upper_bound=detector_config.support_gate)
        matched = np.isfinite(distance)
        bins = np.bincount(np.floor(map_station[indices[matched]] / bin_width).astype(int))
        supported = np.flatnonzero(bins >= max(1, detector_config.min_blob // 3))
        # A distant marking that merely intersects the expected edge has a short run.
        runs = np.split(supported, np.flatnonzero(np.diff(supported) != 1) + 1)
        counts.append(bin_width * max(map(len, runs)))
    return tuple(counts)


def _corroborated_map(reference, lane, source):
    if lane is None or not (lane.ok and lane.left > 0 and lane.right > 0):
        return reference, source

    station = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(reference, axis=0), axis=1))]
    visible = reference[(reference[:, 0] >= 3.9) & (station <= min(lane.reach, 7.0))]
    if len(visible) < 3:
        return reference, source

    error = arc_offset(visible, *lane.state)
    if not (np.max(np.abs(error)) <= 0.45 and np.ptp(error) <= 0.30):
        return reference, source

    shift = float(np.clip(-0.5 * np.median(error), -0.18, 0.18))
    tangent = np.gradient(reference, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-6)
    return reference + shift * np.column_stack((-tangent[:, 1], tangent[:, 0])), source + "+lane"


def follow_map(reference, lane, speed, cfg):
    """Return (front-wheel angle, target, source) for a previously matched map branch.

    Fresh, agreeing two-edge fits can move the map path slightly in the lateral
    direction. They never replace the sequence of road bends with a fitted arc.
    This helper makes no localization, obstacle-clearance, or actuation decisions.
    """
    reference = np.asarray(reference, dtype=float)
    if len(reference) < 2 or not np.isfinite(reference).all():
        return None, None, "no map target"
    near = target_on_path(reference, NEAR_MAP_LOOKAHEAD_M)
    if near is None:
        return None, None, "no map target"
    bend = abs(steering_to_point(near, cfg))
    lookahead = float(np.clip(4.0 + 0.35 * max(speed, 0.0) - 3.0 * bend, 3.0, 4.8))
    reference, source = _corroborated_map(reference, lane, "map")
    target = target_on_path(reference, lookahead)
    if target is None:
        return None, None, "no map target"
    return steering_to_point(target, cfg), target, source


def _curvature_tracking(reference, speed, cfg, options):
    """Return local curvature steering and the amount of sustained bend ahead."""
    displacements = np.diff(reference, axis=0)
    reference = reference[np.r_[True, np.linalg.norm(displacements, axis=1) > 1e-6]]
    if len(reference) < 3:
        return None, 0.0
    displacements = np.diff(reference, axis=0)
    lengths = np.linalg.norm(displacements, axis=1)
    station = np.r_[0.0, np.cumsum(lengths)]
    midpoints = station[:-1] + lengths / 2
    heading = np.unwrap(np.arctan2(displacements[:, 1], displacements[:, 0]))

    # The supplied branch starts near the matched station. Limit projection to
    # its nearby segments so the outgoing arm of a hairpin cannot steal the fit.
    near = np.flatnonzero(station[:-1] <= NEAR_MAP_LOOKAHEAD_M)
    fraction = np.clip(-np.einsum("ij,ij->i", reference[near], displacements[near]) / lengths[near]**2, 0.0, 1.0)
    feet = reference[near] + fraction[:, None] * displacements[near]
    best = int(np.argmin(np.linalg.norm(feet, axis=1)))
    if np.linalg.norm(feet[best]) > NEAR_MAP_LOOKAHEAD_M:
        return None, 0.0

    index = near[best]
    progress = station[index] + fraction[best] * lengths[index]
    if progress < midpoints[0]:
        # Segment headings are measured at chord midpoints. Estimate the
        # heading at the first mapped vertex from the first two chords.
        slope = (heading[1] - heading[0]) / (midpoints[1] - midpoints[0])
        route_heading = heading[0] + slope * (progress - midpoints[0])
    else:
        route_heading = float(np.interp(progress, midpoints, heading))
    heading_error = math.remainder(route_heading, 2 * math.pi)
    if abs(heading_error) > math.pi / 3:
        return None, 0.0
    lateral_error = math.sin(heading_error) * feet[best, 0] - math.cos(heading_error) * feet[best, 1]

    preview = progress + speed * options.preview_time_s
    horizon_start = max(midpoints[0], progress)
    horizon_end = progress + NEAR_MAP_LOOKAHEAD_M
    if max(preview, horizon_end) > midpoints[-1]:
        return None, 0.0

    half_window = options.curvature_half_window_m
    window_start = max(midpoints[0], preview - half_window)
    window_end = min(midpoints[-1], preview + half_window)
    if window_end - window_start < half_window / 2:
        return None, 0.0
    before, after = np.interp([window_start, window_end], midpoints, heading)
    curvature = (after - before) / (window_end - window_start)

    # A one-sided local arc can be valid even as the next arc turns the other
    # way. Check successive heading changes before letting it alter steering.
    samples = np.linspace(horizon_start, horizon_end, 5)
    upcoming = np.diff(np.interp(samples, midpoints, heading)) / np.diff(samples)
    # The correction must also vanish when the local curvature crosses zero,
    # even if all the segments further ahead are already turning the other way.
    support = max(0.0, min(abs(curvature), float(np.min(np.sign(curvature) * upcoming))))
    if support == 0.0:
        return None, 0.0

    # The gains are the existing visual route feedback expressed in metres.
    distance = options.feedback_distance_m
    desired = curvature + 1.5 * heading_error / distance - lateral_error / distance**2
    angle = float(np.clip(curvature_to_steering(desired, cfg.wheelbase), -cfg.max_steer, cfg.max_steer))
    return angle, min(1.0, support / SUSTAINED_BEND_CURVATURE)


def follow_curvature_map(reference, lane, speed, cfg, *, curvature_config=None):
    """Add a bounded curvature and feedback correction on sustained map bends.

    Pure Pursuit follows the upcoming path through straight or opposing bends.
    The curvature correction uses a physical arc-length window and has a
    configurable time preview which defaults to no time-based advance.
    """
    options = CurvatureMapConfig() if curvature_config is None else curvature_config
    reference = np.asarray(reference, dtype=float)
    if (reference.ndim != 2 or reference.shape[1] != 2 or len(reference) < 2
            or not np.isfinite(reference).all() or not math.isfinite(speed) or speed < 0.0):
        return None, None, "no map target"

    baseline, target, source = follow_map(reference, lane, speed, cfg)
    if baseline is None or options.curvature_weight == 0.0:
        return baseline, target, source

    corrected, curvature_source = _corroborated_map(reference, lane, "map curvature")
    local, strength = _curvature_tracking(corrected, speed, cfg, options)
    if local is None:
        return baseline, target, source

    correction = options.curvature_weight * strength * (local - baseline)
    correction = float(np.clip(correction, -TURN_DIRECTION_DEADBAND, TURN_DIRECTION_DEADBAND))
    return baseline + correction, target, curvature_source


def _bends_near_vehicle(reference):
    """Check route shape independently of a pose's steering correction."""
    segments = np.diff(reference, axis=0)
    centers = (reference[1:] + reference[:-1]) / 2
    nearby = (centers[:, 0] >= -0.5) & (np.linalg.norm(centers, axis=1) <= 5.0)
    nearby &= np.linalg.norm(segments, axis=1) > 1e-6
    segments = segments[nearby]
    if len(segments) < 2:
        return False
    headings = np.unwrap(np.arctan2(segments[:, 1], segments[:, 0]))
    return float(np.ptp(headings)) >= math.radians(5.0)


def evaluate_map_turn(reference, lane, speed, cfg, *, along_m=0.5, lateral_m=0.3, yaw_rad=math.radians(3.0),
                      curvature_config=None):
    """Sample steering sensitivity on the matched branch, without authorizing motion.

    Pose deviations are in vehicle coordinates. The angle interval is the
    sampled envelope, not a covariance or a proof over all possible poses.
    Independent camera evidence and obstacle checks are left to the caller.
    """
    unavailable = MapTurnAssessment(None, None, "no map target", "unavailable", None, None, 0.0)
    reference = np.asarray(reference, dtype=float)
    if (reference.ndim != 2 or reference.shape[1] != 2 or len(reference) < 2
            or not np.isfinite(reference).all()):
        return unavailable
    bounds = (along_m, lateral_m, yaw_rad)
    if not all(math.isfinite(value) and value >= 0.0 for value in (*bounds, speed)):
        return unavailable
    if curvature_config is None:
        follow = follow_map
        options = {}
    else:
        follow = follow_curvature_map
        options = {"curvature_config": curvature_config}

    angle, target, source = follow(reference, lane, speed, cfg, **options)
    if angle is None:
        return unavailable

    # Include the actual candidate in the envelope. Pose perturbations use
    # the same map branch without re-fitting a camera lane in another pose.
    angles = [angle]
    levels = [(-bound, 0.0, bound) if bound else (0.0,) for bound in bounds]
    for along, lateral, yaw_error in product(*levels):
        displaced = in_vehicle_frame(reference, (along, lateral), yaw_error)
        # Pure Pursuit can target the first point of a sparse path when it is
        # already beyond the lookahead. Require local route coverage here.
        if not np.any(np.linalg.norm(displaced, axis=1) <= NEAR_MAP_LOOKAHEAD_M):
            return unavailable
        candidate, _, _ = follow(displaced, None, speed, cfg, **options)
        if candidate is None:
            return unavailable
        angles.append(candidate)

    lower, upper = min(angles), max(angles)
    deadband = TURN_DIRECTION_DEADBAND
    speed_scale = 1.0
    opposite = lower <= -deadband and upper >= deadband
    if opposite and (abs(angle) >= deadband or _bends_near_vehicle(reference)):
        status = "ambiguous"
        # At a confirmed path transition allow the caller to creep without
        # turning hard on evidence that also supports the opposite direction.
        speed_scale = 0.5
        angle = float(np.clip(angle, -deadband, deadband))
    elif angle >= deadband and lower > -deadband:
        status = "left"
    elif angle <= -deadband and upper < deadband:
        status = "right"
    else:
        status = "near straight"
    return MapTurnAssessment(angle, target, source, status, lower, upper, speed_scale)

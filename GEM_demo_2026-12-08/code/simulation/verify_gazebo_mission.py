"""Independently check a two-lap Gazebo traffic trace against the vehicle model."""

import argparse
from collections import Counter
import csv
import itertools
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

from run_course import BODY_LENGTH_M, BODY_WIDTH_M, CODE, Course
from traffic_control import TrafficControl
from verify_photo_mission import body_grid, segment_distance_upper_bound


def add_odometry(path, time, station, position, heading, speed):
    """Align independently recorded poses to their matching command-log poses."""
    keys = np.array(["stamp_s", "x_m", "y_m", "heading_rad", "speed_mps"])
    with path.open(newline="") as stream:
        dense = np.array([[float(row[key]) for key in keys] for row in csv.DictReader(stream)])
    if len(dense) < 20 or not np.isfinite(dense).all() or np.any(np.diff(dense[:, 0]) <= 0):
        raise ValueError("independent odometry must contain timestamped, ordered finite poses")
    scales = np.array([1e4, 1e4, 1e5])

    def pose_keys(pose):
        return np.rint(pose * scales).astype(np.int64)

    original = np.column_stack((position, heading, speed))
    command_stamps = np.rint(time * 1000).astype(np.int64)
    matched = {tuple(key): stamp for key, stamp, moving in zip(pose_keys(original[:, :3]), command_stamps, speed > 0.2) if moving}
    dense_stamps = np.rint(dense[:, 0] * 1000).astype(np.int64)
    offsets = Counter(stamp - matched[tuple(key)] for key, stamp in zip(pose_keys(dense[:, 1:4]), dense_stamps)
                      if tuple(key) in matched)
    if not offsets:
        raise ValueError("independent odometry and command log have no shared poses")
    offset, matches = offsets.most_common(1)[0]
    if matches < 20 or matches < 0.95 * offsets.total():
        raise ValueError("independent odometry and command log timestamps failed alignment")

    dense_stamps -= offset
    inside = (dense_stamps >= command_stamps[0]) & (dense_stamps <= command_stamps[-1])
    merged = dict(zip(command_stamps, original))
    merged.update(zip(dense_stamps[inside], dense[inside, 1:]))
    stamps = np.array(sorted(merged))
    poses = np.array([merged[stamp] for stamp in stamps])
    route_station = np.interp(stamps, command_stamps, station)
    return route_station, poses[:, :2], poses[:, 2], poses[:, 3], np.diff(stamps) / 1000, len(merged) - len(set(command_stamps))


def chord_margins(lane_width, route, tree, before, after, radius):
    """Certify a tube around each logged body point's endpoint chord."""
    closest = tree.query((before + after) / 2)[1]
    bounds = []
    for index in (closest - 1, closest):
        segment = np.clip(index, 0, len(route) - 2)
        start = route[segment]
        step = route[segment + 1] - start
        squared_length = np.sum(step ** 2, axis=1)
        distances = []
        for points in (before, after):
            delta = points - start
            fraction = np.clip(np.sum(delta * step, axis=1) / squared_length, 0, 1)
            distances.append(np.linalg.norm(delta - fraction[:, None] * step, axis=1))
        # Distance to a fixed segment is convex along the chord. A nearby
        # centerline segment can therefore certify both ends with one bound.
        bounds.append(np.maximum(*distances))
    return lane_width / 2 - np.minimum(*bounds) - radius


def body_chord_tube(points, before, after, travel, curvature, center_error, heading_error):
    point_radii = np.linalg.norm(points, axis=1)
    tube = center_error + point_radii * heading_error if np.isfinite(heading_error) else np.inf
    # The endpoint-to-endpoint length bound gives a second tube.
    point_travel = (travel + 0.0015) * (1 + point_radii * curvature)
    slack = point_travel**2 - np.sum((after - before)**2, axis=1)
    return np.minimum(tube, np.where(slack >= 0, 0.5 * np.sqrt(np.maximum(0, slack)), np.inf))


def refine_body_chords(lane_width, route, position, rotation, center, travel, curvature, center_error, heading_error):
    """Subdivide only the part of the rectangular body whose clearance is unresolved."""
    half_extent = np.array([BODY_LENGTH_M, BODY_WIDTH_M]) / 2
    signs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    centers = np.array([[center, 0]])
    tree = cKDTree(route)
    certified = math.inf
    for _ in range(13):
        before = centers @ rotation[0] + position[0]
        after = centers @ rotation[1] + position[1]
        tube = body_chord_tube(centers, before, after, travel, curvature, center_error, heading_error)
        # A tile's points stay within its half-diagonal of the tile center
        # throughout rigid-body motion, so the center bound certifies the tile.
        margins = chord_margins(lane_width, route, tree, before, after, tube) - np.linalg.norm(half_extent) - 0.001
        unresolved = margins <= 0
        certified = min(certified, np.min(margins[~unresolved], initial=math.inf))
        if not unresolved.any():
            return certified
        if unresolved.sum() > 10_000:
            break
        half_extent /= 2
        centers = (centers[unresolved, None] + signs * half_extent).reshape(-1, 2)
    return min(certified, float(np.min(margins)))


def ackermann_chord_radius(gaps, heading, speed, acceleration, curvature):
    """Bound a planar Ackermann body's error from endpoint interpolation.

    The rear axle follows its heading. Its turn adds at most v² times
    curvature to its acceleration. Heading interpolation uses only a bounded
    yaw rate and the heading change measured across the same interval.
    """
    duration = gaps + 0.001  # allow for millisecond timestamps in the logs
    v0, v1 = speed[:-1], speed[1:]
    peak = np.maximum(np.maximum(v0, v1), (v0 + v1 + acceleration * duration) / 2) + 0.001
    position_error = np.hypot(acceleration, curvature * peak**2) * duration**2 / 8
    turn_limit = curvature * peak * duration
    change = np.abs(np.diff(np.unwrap(heading)))
    lower_change = np.maximum(0, change - 0.00002)
    valid = (lower_change <= turn_limit) & (turn_limit > 0)
    yaw_error = np.full_like(turn_limit, np.inf)
    # Intersect the forward/backward yaw-rate bounds around the linear yaw.
    # Rotating a point through that linear yaw traces an arc, which also has
    # a bounded departure from the chord between the rotated endpoints.
    yaw_error[valid] = ((turn_limit[valid] ** 2 - lower_change[valid] ** 2) / (2 * turn_limit[valid])
                        + (change[valid] + 0.00002) ** 2 / 8)
    return position_error, yaw_error


def gazebo_swept_clearance(course, station, position, heading, speed, gap, center, accel, curvature_bound):
    """Bound all intermediate poses without assuming a particular integration scheme."""
    stations = np.searchsorted(course.station[:-1], station % course.length)
    local = (stations[:, None] + np.arange(-30, 41)) % len(course.route)
    radius = math.hypot(center + BODY_LENGTH_M / 2, BODY_WIDTH_M / 2)
    cosine, sine = np.cos(heading), np.sin(heading)
    rotation = np.stack((cosine, sine, -sine, cosine), axis=-1).reshape(-1, 2, 2)

    def sampled_margin(i, grid, grid_radius):
        points = grid @ rotation[i] + position[i]
        route = course.route[local[i]]
        return course.lane_width / 2 - segment_distance_upper_bound(points, route, cKDTree(route)) - grid_radius

    grid, grid_radius = body_grid(center, 0.08)
    sampled = np.array([sampled_margin(i, grid, grid_radius) for i in range(len(station))])
    # Integrate the velocity envelope permitted by the two endpoint speeds and acceleration.
    travel = (0.5 * (speed[:-1] + speed[1:]) + 0.25 * accel * gap) * gap
    half_sweep = 0.5 * travel * (1 + radius * curvature_bound)
    swept = np.minimum(sampled[:-1], sampled[1:]) - half_sweep - 0.001
    center_error, heading_error = ackermann_chord_radius(gap, heading, speed, accel, curvature_bound)
    for spacing, resolve_below in ((0.012, 0.02), (0.006, 0.0)):
        refine = np.flatnonzero(swept <= resolve_below)
        if not len(refine):
            break
        fine_grid, fine_radius = body_grid(center, spacing)
        for i in np.unique(np.r_[refine, refine + 1]):
            sampled[i] = max(sampled[i], sampled_margin(i, fine_grid, fine_radius))
        swept = np.maximum(swept, np.minimum(sampled[:-1], sampled[1:]) - half_sweep - 0.001)
        for i in refine:
            if swept[i] > resolve_below:
                continue
            first = fine_grid @ rotation[i] + position[i]
            last = fine_grid @ rotation[i + 1] + position[i + 1]
            tube = body_chord_tube(fine_grid, first, last, travel[i], curvature_bound, center_error[i], heading_error[i])
            route = course.route[local[i]]
            chord = chord_margins(course.lane_width, route, cKDTree(route), first, last, tube)
            swept[i] = max(swept[i], float(chord.min()) - fine_radius - 0.001)
    for i in np.flatnonzero(swept <= 0):
        margin = refine_body_chords(course.lane_width, course.route[local[i]], position[i:i+2], rotation[i:i+2],
                                    center, travel[i], curvature_bound, center_error[i], heading_error[i])
        swept[i] = max(swept[i], margin)
    return float(np.min(swept))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dense-odometry", type=Path, help="additional independently recorded simulator poses")
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text())
    with (args.run / "trajectory.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 2 or "traffic_status" not in rows[0] or summary.get("laps_requested") != 2:
        parser.error("expected a Gazebo two-lap traffic trace")

    def column(key):
        return np.array([float(row[key]) for row in rows])

    time, station, progress, speed, heading, target = map(
        column, ("sim_s", "station_m", "progress_m", "speed_mps", "heading_rad", "target_speed_mps"),
    )
    position = np.column_stack((column("x_m"), column("y_m")))
    if not all(np.isfinite(a).all() for a in (time, station, progress, speed, heading, target, position)):
        parser.error("non-finite vehicle trace")
    gap = np.diff(time)
    if np.any(gap < 0):
        parser.error("simulation timestamps went backwards")

    course = Course(args.track, "photo")
    vehicle = json.loads((CODE / "calibration.json").read_text())["vehicle"]
    center = -vehicle["rear_axle_x_in_base_link"]
    radius = math.hypot(BODY_LENGTH_M / 2 + center, BODY_WIDTH_M / 2)
    plugin = next(node for node in ET.parse(args.run / "course.sdf").iter("plugin")
                  if node.get("name", "").endswith("AckermannSteering"))
    accel = max(abs(float(plugin.findtext(tag))) for tag in ("min_acceleration", "max_acceleration"))
    curvature_bound = math.tan(float(plugin.findtext("steering_limit"))) / vehicle["wheelbase"]
    envelope_trace = (station, position, heading, speed, gap)
    extra_samples = 0
    if args.dense_odometry is not None:
        try:
            *envelope_trace, extra_samples = add_odometry(args.dense_odometry, time, *envelope_trace[:-1])
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
    margin = gazebo_swept_clearance(course, *envelope_trace, center, accel, curvature_bound)

    start = int(np.argmin(np.abs(course.station[:-1] - station[0] % course.length)))
    sign, crossing = (i % len(course.route) for i in course.scene_locations(start))
    before_sign = (course.route[sign] - position) @ course.tangent[sign] - radius
    before_crossing = (course.route[crossing] - position) @ course.tangent[crossing] - radius
    holds = [np.array(list(group)) for status, group in itertools.groupby(
        range(len(rows)), key=lambda i: rows[i]["traffic_status"],
    ) if status == "holding at stop sign"]
    complete_holds = [indices for indices in holds if indices[-1] < len(rows) - 1]
    durations = [float(time[indices[-1] + 1] - time[indices[0]]) for indices in complete_holds]
    sign_gaps = [float(np.min(before_sign[indices])) for indices in complete_holds]
    crossings = column("crossings_cleared").astype(int)
    stop = column("traffic_stop") == 1
    waiting = crossings == 1
    yielding = np.array(["pedestrian" in row["traffic_status"] or "crossing" in row["traffic_status"] for row in rows])
    east = (station % course.length >= 150) & (station % course.length <= 175)
    east_laps = np.unique(np.floor(station[east] / course.length))
    tests = {
        "two_laps_in_one_run": bool(summary.get("laps_completed") == 2 and progress[-1] >= round(2 * course.length, 3)),
        "standstill_lane_available": bool(summary["standstill_frames"] > 0 and summary["standstill_frames"] == summary["standstill_usable"]),
        "east_turn_both_laps_without_guidance_fault": bool(len(east_laps) == 2 and not any(rows[i]["fault"] for i in np.flatnonzero(east))),
        "swept_body_inside_assumed_corridor": bool(margin > 0),
        "two_continuous_3s_stops": bool(len(holds) == len(complete_holds) == 2 and all(
            seconds >= 3 and np.all(speed[indices] <= TrafficControl.standstill_speed) and np.all(target[indices] == 0)
            for seconds, indices in zip(durations, complete_holds))),
        "body_held_before_sign_both_laps": len(sign_gaps) == 2 and min(sign_gaps) > 0,
        "two_distinct_crossings": [int(n) for n, _ in itertools.groupby(crossings)] == [0, 1, 2],
        "no_speed_request_during_traffic_stop_or_between_crossings": bool(stop.any() and waiting.any() and np.all(target[stop | waiting] == 0)),
        "body_clear_of_crosswalk_through_yield": bool(yielding.any() and np.min(before_crossing[yielding]) > 0),
        "resumed_after_second_crossing": bool(np.any(target[crossings == 2] > 0)),
    }
    report = dict(passed=all(tests.values()), tests=tests, progress_m=summary["progress_m"], elapsed_sim_s=summary["elapsed_sim_s"],
                  min_swept_body_clearance_lower_bound_m=round(margin, 4),
                  max_trace_gap_s=round(float(envelope_trace[-1].max()), 3), additional_pose_samples=extra_samples,
                  stop_durations_s=[round(s, 3) for s in durations], min_sign_clearance_m=[round(m, 3) for m in sign_gaps],
                  min_crosswalk_clearance_during_yield_m=round(float(before_crossing[yielding].min()), 3) if yielding.any() else None,
                  east_turn_min_modeled_corner_clearance_m=round(float(column("corner_clearance_m")[east].min()), 3) if east.any() else None,
                  scope="Gazebo rendered camera localization, scripted detections and the historical-centerline corridor. "
                        "The swept bound assumes the SDF acceleration and planar Ackermann steering limits. "
                        "Observed paint is audited independently.")
    (args.run / "strict_checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

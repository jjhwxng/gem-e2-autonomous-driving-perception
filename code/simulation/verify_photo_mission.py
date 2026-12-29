"""Independently check traffic actions and the swept body in a metric course run."""

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from run_course import BODY_LENGTH_M, BODY_WIDTH_M, CODE, Course
from traffic_control import TrafficControl


def body_grid(body_center, spacing):
    x_min, x_max = body_center - BODY_LENGTH_M / 2, body_center + BODY_LENGTH_M / 2
    xs = np.linspace(x_min, x_max, math.ceil(BODY_LENGTH_M / spacing) + 1)
    ys = np.linspace(-BODY_WIDTH_M / 2, BODY_WIDTH_M / 2, math.ceil(BODY_WIDTH_M / spacing) + 1)
    grid = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    return grid, 0.5 * math.hypot(xs[1] - xs[0], ys[1] - ys[0])


def segment_distances(points, route, index):
    """Evaluate exact point-to-segment distances on both sides of a near vertex."""
    i = index.query(points)[1]
    distances = []
    for candidate in (i - 1, i):
        first = np.clip(candidate, 0, len(route) - 2)
        start, end = route[first], route[first + 1]
        step, relative = end - start, points - start
        fraction = np.clip(np.sum(relative * step, axis=1) / np.sum(step * step, axis=1), 0.0, 1.0)
        residual = relative - fraction[:, None] * step
        distances.append(np.sum(residual * residual, axis=1))
    # Minimizing over any subset of centerline segments upper-bounds the true distance.
    return np.sqrt(np.minimum(*distances))


def segment_distance_upper_bound(points, route, index):
    return float(np.max(segment_distances(points, route, index)))


def refine_interval(course, route, tree, center, heading, travel, turn, body_motion, grid, radius, spacing):
    steps = max(1, math.ceil(body_motion / spacing))
    margin = math.inf
    for fraction in np.linspace(0.0, 1.0, steps + 1):
        yaw = heading + fraction * turn
        direction = heading + 0.5 * fraction * turn
        # The midpoint integrator's fraction-of-step interpolation matches the
        # logged poses at both endpoints, including under delayed steering.
        origin = center + fraction * travel * np.array([math.cos(direction), math.sin(direction)])
        c, s = math.cos(yaw), math.sin(yaw)
        points = grid @ np.array([[c, s], [-s, c]]) + origin
        distance = segment_distance_upper_bound(points, route, tree)
        margin = min(margin, course.lane_width / 2 - distance)
    return margin - radius - 0.5 * body_motion / steps


def adaptive_interval_bound(course, route, tree, center, heading, travel, turn, body_motion, body_center):
    """Certify a near-wall interval by subdividing body coordinates and interpolation time."""
    half = np.array([BODY_LENGTH_M / 2, BODY_WIDTH_M / 2, 0.5])
    cells = np.array([[body_center, 0.0, 0.5]])
    scales = np.array([1.0, 1.0, body_motion])
    established = math.inf
    for _ in range(45):
        body_x, body_y, fraction = cells.T
        yaw = heading + fraction * turn
        direction = heading + 0.5 * fraction * turn
        translation = center + (fraction * travel)[:, None] * np.column_stack((np.cos(direction), np.sin(direction)))
        c, s = np.cos(yaw), np.sin(yaw)
        points = translation + np.column_stack((c * body_x - s * body_y, s * body_x + c * body_y))
        # The distance to the centerline is 1-Lipschitz. The farthest point in
        # each cell can move by its spatial radius plus its time radius.
        radius = math.hypot(*half[:2]) + body_motion * half[2]
        margin = course.lane_width / 2 - segment_distances(points, route, tree) - radius
        resolved = margin >= 0.0002
        if np.any(resolved):
            established = min(established, float(np.min(margin[resolved])))
        if np.all(resolved):
            return established

        cells = cells[~resolved]
        if len(cells) > 50_000:
            break
        axis = int(np.argmax(half * scales))
        half[axis] *= 0.5
        step = np.zeros(3)
        step[axis] = half[axis]
        cells = np.vstack((cells - step, cells + step))
    return -math.inf


def swept_clearance(course, progress, position, yaw, speed, elapsed, *, refine=True, adaptive=False):
    """Conservatively bound clearance in the modeled lane tube between log frames."""
    vehicle = json.loads((CODE / "calibration.json").read_text())["vehicle"]
    body_center = -vehicle["rear_axle_x_in_base_link"]
    grid, grid_radius = body_grid(body_center, 0.08)
    body_radius = max(np.linalg.norm(grid, axis=1))
    closest = np.searchsorted(course.station[:-1], progress % course.length)
    cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
    rotation = np.stack([cos_yaw, sin_yaw, -sin_yaw, cos_yaw], axis=-1).reshape(-1, 2, 2)
    sampled = np.empty(len(progress))
    for index in np.unique(closest):
        frames = np.flatnonzero(closest == index)
        # Index only the current route branch, even when the opposite arm is close.
        nearby = (index + np.arange(-30, 41)) % len(course.route)
        tree = cKDTree(course.route[nearby])
        for begin in range(0, len(frames), 64):
            frame = frames[begin:begin + 64]
            points = grid @ rotation[frame] + position[frame, None, :]
            distances = tree.query(points.reshape(-1, 2))[0].reshape(len(frame), len(grid))
            # Distance to a sampled vertex upper-bounds distance to the centerline.
            sampled[frame] = course.lane_width / 2 - distances.max(axis=-1)
    travel = 0.5 * (speed[1:] + speed[:-1]) * np.diff(elapsed)
    turn = np.diff(np.unwrap(yaw))
    rotation_travel = body_radius * np.abs(turn)
    # Distance to the centerline is 1-Lipschitz. Between frames the nearest
    # endpoint is at most half the constant-curvature body travel away.
    original = np.minimum(sampled[:-1], sampled[1:]) - grid_radius - 0.5 * (travel + rotation_travel)
    if not refine:
        worst = int(np.argmin(original))
        bound = float(original[worst])
        return bound, bound, 0, float(progress[worst] % course.length)
    # For midpoint interpolation over a whole frame, the derivative magnitude
    # of the rear-axle position is bounded by travel * hypot(1, turn / 2).
    body_motion = travel * np.hypot(1.0, 0.5 * turn) + rotation_travel
    swept = np.minimum(sampled[:-1], sampled[1:]) - grid_radius - 0.5 * body_motion
    # Refine near-wall intervals far enough to report a resolved margin instead
    # of stopping at the first tiny positive lower bound.
    refine_below = 0.5 * grid_radius
    refined = np.flatnonzero(swept < refine_below)
    grids = [(spacing, *body_grid(body_center, spacing)) for spacing in (0.035, 0.018, 0.009)] if len(refined) else ()
    for frame in refined:
        nearby = (closest[frame] + np.arange(-30, 41)) % len(course.route)
        route = course.route[nearby]
        tree = cKDTree(route)
        for spacing, local_grid, radius in grids:
            bound = refine_interval(course, route, tree, position[frame], yaw[frame], travel[frame], turn[frame],
                                    body_motion[frame], local_grid, radius, spacing)
            swept[frame] = max(swept[frame], bound)
            if swept[frame] >= refine_below:
                break
        if adaptive and swept[frame] <= 0:
            bound = adaptive_interval_bound(course, route, tree, position[frame], yaw[frame], travel[frame],
                                            turn[frame], body_motion[frame], body_center)
            swept[frame] = max(swept[frame], bound)
    worst = int(np.argmin(swept))
    return float(swept[worst]), float(np.min(original)), len(refined), float(progress[worst] % course.length)


def load_plant_trace(directory, plant_hz, trace_hz, elapsed, progress, position, yaw, speed):
    """Validate the finer plant trajectory against the logged controller poses."""
    if type(trace_hz) not in (int, float) or not math.isfinite(trace_hz) or trace_hz <= 0:
        raise ValueError("recorded control frequency must be finite and positive")
    if type(plant_hz) is not int or plant_hz < trace_hz or plant_hz % trace_hz != 0:
        raise ValueError("plant frequency is not a multiple of the recorded control frequency")
    keys = ("time_s", "progress_m", "x_m", "y_m", "yaw_rad", "speed_mps")
    with (directory / "plant.csv").open(newline="") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames is None or not set(keys).issubset(rows.fieldnames):
            raise ValueError("plant.csv is missing pose, time or speed columns")
        samples = np.array([[float(row[key]) for key in keys] for row in rows])
    if samples.ndim != 2 or len(samples) < 2 or not np.isfinite(samples).all():
        raise ValueError("plant.csv has missing or non-finite pose samples")
    if not np.allclose(samples[:, 0], np.arange(len(samples)) / plant_hz, rtol=0.0, atol=1e-8):
        raise ValueError("plant.csv has missing or misaligned physics timestamps")
    ratio = int(plant_hz / trace_hz)
    controls = np.column_stack((elapsed, progress, position, yaw, speed))
    sampled_controls = samples[::ratio]
    if sampled_controls.shape != controls.shape or not np.allclose(sampled_controls, controls, rtol=0.0, atol=1e-8):
        raise ValueError("plant.csv disagrees with the corresponding control poses in frames.csv")
    return samples[:, 1], samples[:, 2:4], samples[:, 4], samples[:, 5], samples[:, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--adaptive-clearance", action="store_true",
                        help="subdivide under-resolved body intervals and write a separate strict report")
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text())
    with (args.run / "frames.csv").open(newline="") as lines:
        rows = list(csv.DictReader(lines))
    surface = summary.get("surface")
    map_assist = bool(summary.get("map_assist"))
    required = {"traffic_status", "yaw_rad", "traffic_stop", "lane_seen", "lane_held"}
    if map_assist:
        required |= {"map_pose_valid", "guidance_requested_steer_deg"}
    if len(rows) < 2 or surface not in ("ideal", "photo") or not required.issubset(rows[0]):
        parser.error("expected a course run with a traffic trace and recorded poses")

    course = Course(args.track, surface)
    fps = summary["camera_fps"]
    origin = summary["initial_reference_station_m"]
    elapsed, progress, speed, yaw, target = (
        np.array([float(row[key]) for row in rows])
        for key in ("time_s", "progress_m", "speed_mps", "yaw_rad", "target_speed_mps")
    )
    position = np.array([(float(row["x_m"]), float(row["y_m"])) for row in rows])
    if not all(np.isfinite(values).all() for values in (elapsed, progress, speed, yaw, target, position)):
        parser.error("non-finite vehicle trace")

    plant_hz = summary.get("plant_hz")
    sweep_progress, sweep_position, sweep_yaw, sweep_speed, sweep_elapsed = progress, position, yaw, speed, elapsed
    if plant_hz is not None:
        try:
            sweep_progress, sweep_position, sweep_yaw, sweep_speed, sweep_elapsed = load_plant_trace(
                args.run, plant_hz, fps, elapsed, progress, position, yaw, speed,
            )
        except (OSError, ValueError) as error:
            parser.error(str(error))
    margin, original_margin, refined_intervals, worst_station = swept_clearance(
        course, origin + sweep_progress, sweep_position, sweep_yaw, sweep_speed, sweep_elapsed,
        adaptive=args.adaptive_clearance,
    )
    layout_start = summary.get("traffic_layout_start_m")
    initially = int(np.argmin(np.abs(course.station[:-1] - origin)))
    if layout_start is not None:
        initially = int(np.searchsorted(course.station[:-1], layout_start % course.length)) % len(course.route)
    sign_index, crossing_index = course.scene_locations(initially)
    sign_location = sign_index % len(course.route)
    forward = course.tangent[sign_location]
    sign_station = course.route[sign_location]
    model = json.loads((CODE / "calibration.json").read_text())["vehicle"]
    front_corner_bound = math.hypot(BODY_LENGTH_M / 2 - model["rear_axle_x_in_base_link"], BODY_WIDTH_M / 2)
    crossing_location = crossing_index % len(course.route)
    crossing_distance = ((course.route[crossing_location] - position) @ course.tangent[crossing_location]
                         - front_corner_bound)
    holds = [np.array(list(indices)) for status, indices in itertools.groupby(range(len(rows)), key=lambda i: rows[i]["traffic_status"])
             if status == "holding at stop sign"]
    hold_durations = [len(indices) / fps for indices in holds]
    sign_clearances = [float(np.min((sign_station - position[indices]) @ forward - front_corner_bound)) for indices in holds]
    crossings = np.array([int(row["crossings_cleared"]) for row in rows])
    first = crossings == 1
    second = crossings == 2
    brake = np.array([row["traffic_stop"] == "1" for row in rows])
    yielding = np.array(["pedestrian" in row["traffic_status"] or "crossing" in row["traffic_status"] for row in rows])
    transitions = [int(n) for n, _ in itertools.groupby(crossings)]

    tests = {
        "two_laps_in_one_run": bool(summary["laps_completed"] == 2 and progress[-1] >= 2 * course.length - 1e-6),
        "swept_body_in_modeled_corridor": margin > 0,
        "two_continuous_sign_holds": summary["stop_sign_holds_completed"] == 2 and len(holds) == 2
            and all(duration >= 3.0 and np.all(speed[i] <= TrafficControl.standstill_speed) and np.all(target[i] == 0)
                    for duration, i in zip(hold_durations, holds)),
        "body_stopped_before_each_sign": len(sign_clearances) == 2 and min(sign_clearances) > 0,
        "two_distinct_crossing_completions": transitions == [0, 1, 2],
        "held_after_first_crossing": bool(first.any()) and bool(np.all(target[first] == 0)),
        "stationary_between_crossings": bool(first.any() and np.all(speed[first] <= TrafficControl.standstill_speed)),
        "body_clear_of_crosswalk_through_yield": bool(yielding.any() and np.min(crossing_distance[yielding]) > 0),
        "resumed_after_second_crossing": bool(np.any(target[second] > 0)),
        "zero_target_speed_during_traffic_stop": bool(brake.any()) and bool(np.all(target[brake] == 0)),
    }
    if map_assist:
        no_pose = np.array([row["map_pose_valid"] == "0" for row in rows])
        unavailable = np.flatnonzero(no_pose)
        tests["no_speed_or_steering_request_without_pose"] = all(
            target[i] == 0 and not rows[i]["guidance_requested_steer_deg"] for i in unavailable
        )
        if summary["map_dropout_s"] is not None:
            begin, end = summary["map_dropout_s"]
            dropout = (elapsed >= begin) & (elapsed < end)
            tests["pose_outage_applied_and_recovered"] = bool(dropout.any() and np.all(no_pose[dropout])
                                                              and np.any(target[elapsed >= end] > 0))
    else:
        fresh = np.array([row["lane_seen"] == "1" for row in rows])
        lane_usable = fresh | np.array([row["lane_held"] == "1" for row in rows])
        standstill = (elapsed < 1.0) & (speed <= TrafficControl.standstill_speed)
        tests["standstill_lane_detected"] = bool(np.any(fresh & standstill) and np.all(lane_usable[standstill]))
        tests["zero_target_speed_without_lane"] = bool(np.all(target[~lane_usable] == 0))
    rgb = summary.get("object_detector") == "packaged YOLOv8n and RGB RangeFinder"
    if rgb:
        tests["packaged_detector_observed_both_classes"] = summary["detected_labels"] == ["person", "stop sign"]
        tests["no_modeled_pedestrian_contact"] = all(row["modeled_pedestrian_contact"] == "0" for row in rows)

    report = {
        "passed": bool(all(tests.values())),
        "tests": tests,
        "elapsed_sim_s": summary["simulated_seconds"],
        "min_swept_body_clearance_lower_bound_m": round(margin, 6 if args.adaptive_clearance else 4),
        "original_coarse_swept_clearance_lower_bound_m": round(original_margin, 4),
        "locally_refined_intervals": refined_intervals,
        "min_swept_clearance_reference_station_m": round(worst_station, 3),
        "sign_hold_durations_s": hold_durations,
        "min_sign_body_clearances_m": [round(clearance, 3) for clearance in sign_clearances],
        "scope": ({"ideal": "Ideal-painted metric course closed loop. ",
                   "photo": "Reprojected recorded camera and photo-atlas closed loop. " if summary.get("archive_camera")
                   else "Photo-atlas closed loop. "}[surface])
                 + ("Archived RGB traffic sprites are processed by packaged YOLO and RGB ranging. " if rgb
                    else "Traffic detections are scripted. ")
                 + ("Noisy, delayed pose is simulated. " if map_assist else "Steering uses camera paint. ")
                 + "Clearances are against the assumed-width course corridor.",
    }
    if map_assist:
        report["unavailable_pose_frames"] = len(unavailable)
    if plant_hz is not None:
        report["swept_trace_hz"] = plant_hz
        report["swept_trace_samples"] = len(sweep_elapsed)
    filename = "strict_checks.json"
    if args.adaptive_clearance:
        report["adaptive_clearance_method"] = ("Spatial and temporal subdivisions cover the entire modeled body "
                                               "when the original spatial grid cannot certify positive clearance.")
        filename = "strict_checks_adaptive.json"
    (args.run / filename).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

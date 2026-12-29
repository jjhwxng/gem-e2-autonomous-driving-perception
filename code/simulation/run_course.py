"""Run the project camera and lane code in a deterministic metric course simulation."""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from build_track import CODE, ROOT, directions, meter_pixels

sys.path.insert(0, str(CODE))
from camera_geometry import GroundCamera
from lane_detector import DetectorConfig, LaneTracker, LineExtractor
from lane_view import CYAN, camera_panel, label, mark_detections, side_by_side, top_panel
from map_lane_assist import follow_map, in_vehicle_frame
from object_detector import Detection
from pure_pursuit import PurePursuitConfig, SteeringFilter, pure_pursuit
from run_on_bag import to_h264
from traffic_control import TrafficControl
from visual_route import curve_speed_profile


# GEM e2 nominal envelope. The vehicle model's base_link is used as its midpoint.
BODY_LENGTH_M = 2.62
BODY_WIDTH_M = 1.41


class Course:
    def __init__(self, folder, surface):
        with np.load(folder / "track_geometry.npz") as data:
            self.route = data["route"]
            self.origin = data["origin"]
            self.station = data["station"]
            self.resolution = float(data["resolution"])
            self.lane_width = float(data["lane_width"])
        self.length = float(self.station[-1])
        self.tangent = directions(self.route)
        self.normal = np.column_stack([-self.tangent[:, 1], self.tangent[:, 0]])
        self.texture = cv2.imread(str(folder / f"track_{surface}.png"))
        if self.texture is None:
            raise FileNotFoundError(f"course texture for {surface} is missing from {folder}")

    def nearest(self, position, previous):
        indices = previous + np.arange(-18, 30)
        wrapped = indices % len(self.route)
        k = int(np.argmin(np.sum((self.route[wrapped] - position)**2, axis=1)))
        center = self.route[wrapped[k]]
        lateral = float((position - center) @ self.normal[wrapped[k]])
        return int(indices[k]), lateral

    def meters(self, index):
        lapped, location = divmod(index, len(self.route))
        return lapped * self.length + self.station[location]

    def corner_clearance(self, car, index, corners):
        c, s = math.cos(car.yaw), math.sin(car.yaw)
        positions = corners @ np.array([[c, s], [-s, c]]) + car.position
        return self.lane_width / 2 - max(abs(self.nearest(point, index)[1]) for point in positions)

    def scene_locations(self, start_index):
        # Find a 32 m low-curvature segment of this route for the scripted test.
        count = len(self.route)
        span = int(round(32 / (self.length / count)))
        candidates = np.arange(start_index + 4, start_index + count - span, 5)
        heading = self.tangent[(candidates[:, None] + np.arange(span)) % count]
        straightness = np.linalg.norm(heading.mean(axis=1), axis=1)
        start = int(candidates[np.argmax(straightness)])
        return start + span * 2 // 5, start + span * 4 // 5


class Camera:
    def __init__(self, course, camera):
        self.course = course
        self.camera = camera
        u, v = np.meshgrid(np.arange(camera.width), np.arange(camera.height))
        x, y = camera.pixel_to_ground(u, v)
        self.road = np.isfinite(x) & (x >= 0) & (x < 35)
        self.x = np.where(self.road, x, 0).astype(np.float32)
        self.y = np.where(self.road, y, 0).astype(np.float32)

    def frame(self, car):
        c, s = math.cos(car.yaw), math.sin(car.yaw)
        ox, oy = self.course.origin
        meters_per_pixel = self.course.resolution
        u = (c*self.x - s*self.y + car.x - ox) / meters_per_pixel
        v = (oy - s*self.x - c*self.y - car.y) / meters_per_pixel
        bgr = cv2.remap(self.course.texture, u, v, cv2.INTER_LINEAR, borderValue=(92, 92, 92))
        bgr[~self.road] = (171, 168, 153)
        return bgr

    def detection(self, car, position, kind):
        dx, dy = position - car.position
        c, s = math.cos(car.yaw), math.sin(car.yaw)
        x, y = c*dx + s*dy, -s*dx + c*dy
        if not 2.5 < x <= 24:
            return None
        height = 1.75 if kind == "person" else 1.65
        low = 0.0 if kind == "person" else 0.9
        half_width = 0.25 if kind == "person" else 0.375
        u, v, z = self.camera.ground_to_pixel([x, x], [y + half_width, y - half_width], [height, low])
        if np.min(z) <= 0 or not 5 < u.mean() < self.camera.width - 5 or np.min(v) >= self.camera.height:
            return None
        return Detection(kind, 1.0, (float(u[0]), float(v[0]), float(u[1]), float(v[1])),
                         x=x, y=y, source="simulation")


@dataclass
class Car:
    x: float
    y: float
    yaw: float
    speed: float = 0.0

    @property
    def position(self):
        return np.array([self.x, self.y])

    def advance(self, steer, target_speed, dt, wheelbase):
        start_speed = self.speed
        acceleration = float(np.clip((target_speed - self.speed) / 0.45, -1.7, 0.8))
        self.speed = max(0.0, self.speed + acceleration * dt)
        distance = 0.5 * (start_speed + self.speed) * dt
        turn = distance * math.tan(steer) / wheelbase
        self.x += distance * math.cos(self.yaw + 0.5 * turn)
        self.y += distance * math.sin(self.yaw + 0.5 * turn)
        self.yaw += turn


def load_reference_path(path, course):
    """Load target points while preserving the original reference stationing."""
    with np.load(path) as data:
        stations, targets = data["station"], data["route"]
    if not np.array_equal(stations, course.station[:-1]):
        raise ValueError("steering reference must match the original course stations")
    if targets.shape != course.route.shape or not np.isfinite(targets).all():
        raise ValueError("steering reference must contain finite XY targets at each course station")
    segments = np.roll(targets, -1, axis=0) - targets
    original_segments = np.roll(course.route, -1, axis=0) - course.route
    if np.any(np.sum(original_segments * segments, axis=1) <= 0):
        raise ValueError("steering reference stalls or reverses original course station order")
    return targets


class MapReference:
    """Produce a local route from a simulated pose measurement and a known start."""

    def __init__(self, course, start, cruise_speed, position_noise, yaw_noise, dropout, latency=0.0,
                 *, reference_path=None):
        self.course = course
        self.index = start
        self.reference_path = course.route if reference_path is None else reference_path
        self.speed_profile = curve_speed_profile(course, cruise_speed)
        if reference_path is not None:
            path_speed = curve_speed_profile(course, cruise_speed, tangent=directions(reference_path))
            self.speed_profile = np.minimum(self.speed_profile, path_speed)
        self.position_noise = position_noise / math.sqrt(2)
        self.yaw_noise = math.radians(yaw_noise)
        self.dropout = dropout
        self.latency = latency
        self.samples = deque()
        self.sample_age = None
        self.matched_pose = None
        samples = math.ceil(14.0 * len(course.route) / course.length)
        self.path_offsets = np.arange(-3, samples + 1)

    @property
    def speed_limit(self):
        return float(self.speed_profile[self.index % len(self.speed_profile)])

    def path(self, car, time):
        self.sample_age = None
        self.matched_pose = None
        if self.dropout is not None and self.dropout[0] <= time < self.dropout[1]:
            self.samples.clear()
            return None
        # Synthesize a pose sensor from the vehicle plant with bounded measurement error.
        # Delivery delay and interruption apply before the map matcher sees a measurement.
        position = car.position + self.position_noise * np.array([math.sin(0.75 * time), math.sin(0.91 * time + 2.6)])
        yaw = car.yaw + self.yaw_noise * math.sin(0.59 * time + 0.21)
        self.samples.append((time, position, yaw))
        available_through = time - self.latency + 1e-9
        while len(self.samples) > 1 and self.samples[1][0] <= available_through:
            self.samples.popleft()
        stamp, position, yaw = self.samples[0]
        if stamp > available_through:
            return None
        self.sample_age = time - stamp
        if self.sample_age > 0.35:
            return None
        course = self.course
        index, _ = course.nearest(position, self.index)
        location = index % len(course.route)
        c, s = math.cos(yaw), math.sin(yaw)
        if np.linalg.norm(course.route[location] - position) >= course.lane_width / 2:
            return None
        if course.tangent[location] @ np.array([c, s]) < 0.75:
            return None

        self.index = index
        indices = (index + self.path_offsets) % len(course.route)
        self.matched_pose = (indices, position, yaw)
        world_path = self.reference_path[indices]
        return in_vehicle_frame(world_path, position, yaw)


class EdgeObstruction:
    """Remove projected paint observations near one modeled stripe in an interval."""

    def __init__(self, course, side, start, stop, paint_profile=None):
        self.side, self.start, self.stop = side, start, stop
        if paint_profile is None:
            direction = 1 if side == "left" else -1
            stripe = course.route + direction * (course.lane_width / 2) * course.normal
        else:
            stripe = paint_profile.observed_edge(side)
        self.stripe = cKDTree(stripe)

    def apply(self, points, mask, car, progress):
        if not self.start <= progress < self.stop:
            return points, mask, "", 0
        c, s = math.cos(car.yaw), math.sin(car.yaw)
        world = points @ np.array([[c, s], [-s, c]]) + car.position
        distance, _ = self.stripe.query(world, distance_upper_bound=0.50)
        keep = ~np.isfinite(distance)
        pixel_rows, pixel_columns = np.nonzero(mask)
        mask[pixel_rows[~keep], pixel_columns[~keep]] = 0
        return points[keep], mask, self.side, int(np.count_nonzero(~keep))


class TrafficScene:
    def __init__(self, course, index, crossing_gap):
        sign_index, self.crossing_index = course.scene_locations(index)
        count = len(course.route)
        self.crossing_station = course.meters(self.crossing_index)
        ox = sign_index % count
        self.sign = course.route[ox] - 2.2 * course.normal[ox]
        self.crossing = course.route[self.crossing_index % count]
        self.crossing_normal = course.normal[self.crossing_index % count]
        self.crossing_gap = crossing_gap
        self.start = None

    def detections(self, camera, car, time, progress, sign_served):
        return tuple(actor for _, actor in self.actor_projections(camera, car, time, progress, sign_served))

    def actor_projections(self, camera, car, time, progress, sign_served):
        if self.start is None and sign_served:
            distance = self.crossing_station - progress
            approach_range = TrafficControl.pedestrian_range
            if 0 < distance <= approach_range:
                dx, dy = self.crossing - car.position
                ahead = dx * math.cos(car.yaw) + dy * math.sin(car.yaw)
                # Start the fixed walking schedule at the simulated crossing
                # approach. A slow vehicle must see the first entry in braking
                # range, and a pose already at the crossing must not start it.
                if BODY_LENGTH_M < ahead <= approach_range:
                    self.start = time
        sign = camera.detection(car, self.sign, "stop sign")
        if sign is not None:
            yield "stop_sign", sign
        for number, position in self.pedestrians(time):
            person = camera.detection(car, position, "person")
            if person is not None:
                yield f"person_{number}", person

    def pedestrians(self, time):
        if self.start is not None:
            for number in range(2):
                elapsed = time - self.start - (1.0 + self.crossing_gap * number)
                if 0 <= elapsed <= 6.5:
                    lateral = (-3.4 + 1.25 * min(elapsed, 5.45)) * (1 if number == 0 else -1)
                    yield number, self.crossing + lateral * self.crossing_normal


def video_frame(image, cam, fit, top, mask, extractor, target, time, car, error, status, detections, reference=None):
    paths = ((reference, CYAN),) if reference is not None else ()
    view = mark_detections(camera_panel(image, cam, fit, extra_paths=paths), detections, scale=1.5)
    combined = side_by_side(view, top_panel(extractor, top, mask, fit, target=target, extra_paths=paths))
    label(combined, [f"SIM {time:.1f}s | {car.speed:.2f} m/s | cross-track {error:+.2f} m", status])
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    local_track = ROOT / "results/simulation"
    default_track = local_track if local_track.is_dir() else ROOT.parent / "results/simulation"
    parser.add_argument("--track", type=Path, default=default_track)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--surface", choices=("ideal", "photo"), default="ideal")
    parser.add_argument("--speed", type=float, default=1.5)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--max-seconds", type=float, default=250.0)
    goal = parser.add_mutually_exclusive_group()
    goal.add_argument("--laps", type=int, default=1, help="number of uninterrupted laps to check")
    goal.add_argument("--distance-m", type=float, help="target distance for a focused segment test")
    parser.add_argument("--start-m", type=float, default=0.0)
    parser.add_argument("--offset", type=float, default=0.15)
    parser.add_argument("--traffic", action="store_true", help="script one stop sign and two separate crossings")
    parser.add_argument("--rgb-actors", type=Path, help="detect rendered traffic actors using packaged YOLO and RGB ranging")
    parser.add_argument("--archive-camera", type=Path, help="reproject recorded camera views near the simulated pose")
    parser.add_argument("--crossing-gap", type=float, default=8.5, help="seconds between the two scripted crossing starts")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--map-assist", action="store_true", help="test map steering and curve speed preview with a simulated pose")
    parser.add_argument("--guarded-map", action="store_true", help="test the shared pose and paint guidance guard")
    parser.add_argument("--paint-profile", type=Path,
                        help="use atlas-observed paint edges for corroboration on the guarded photo course")
    parser.add_argument("--paint-history", action="store_true",
                        help="combine recent observed fragments of the same mapped stripe")
    parser.add_argument("--reference-path", type=Path,
                        help="load alternate steering targets on the same course stations for guarded map guidance")
    parser.add_argument("--curvature-map", action="store_true", help="test curvature feedforward inside the map guidance guard")
    parser.add_argument("--steer-preview-s", type=float,
                        help="assumed response time for curvature preview, in simulated seconds (default: 0)")
    parser.add_argument("--map-position-noise-m", type=float, default=0.0, help="bound on deterministic position error in metres")
    parser.add_argument("--map-yaw-noise-deg", type=float, default=0.0, help="bound on deterministic heading error in degrees")
    parser.add_argument("--map-dropout", type=float, nargs=2, metavar=("START", "END"), help="interval without map pose in simulated seconds")
    parser.add_argument("--map-pose-latency-s", type=float, default=0.0, help="delivery delay for simulated pose measurements")
    parser.add_argument("--actuator-steer-delay-s", type=float, default=0.0,
                        help="independent simulated delay from filtered steering command to front wheels")
    parser.add_argument("--hide-edge", nargs=3, metavar=("SIDE", "START_M", "END_M"),
                        help="suppress projected observations near a modeled left/right edge over a progress interval")
    args = parser.parse_args()
    if args.laps < 1:
        parser.error("--laps must be positive")
    for name in ("speed", "fps", "max_seconds", "crossing_gap", "distance_m"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not math.isfinite(args.start_m) or not math.isfinite(args.offset):
        parser.error("--start-m and --offset must be finite")
    for name in ("map_position_noise_m", "map_yaw_noise_deg", "map_pose_latency_s", "actuator_steer_delay_s"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if args.map_dropout is not None:
        begin, end = args.map_dropout
        if not (math.isfinite(begin) and math.isfinite(end) and 0 <= begin < end):
            parser.error("--map-dropout requires finite times with 0 <= START < END")
    if not args.map_assist and (args.guarded_map or args.map_position_noise_m or args.map_yaw_noise_deg
                                or args.map_dropout or args.map_pose_latency_s):
        parser.error("map pose options require --map-assist")
    if args.curvature_map and not args.guarded_map:
        parser.error("--curvature-map requires --guarded-map")
    if args.paint_profile is not None and (args.surface != "photo" or not args.guarded_map):
        parser.error("--paint-profile requires the guarded photo course")
    if args.paint_history and args.paint_profile is None:
        parser.error("--paint-history requires --paint-profile")
    if args.reference_path is not None and (args.surface != "photo" or not args.guarded_map):
        parser.error("--reference-path requires the guarded photo course")
    if args.rgb_actors is not None and not args.traffic:
        parser.error("--rgb-actors requires --traffic")
    if args.archive_camera is not None and args.surface != "photo":
        parser.error("--archive-camera requires --surface photo")
    if args.steer_preview_s is not None:
        if not args.curvature_map:
            parser.error("--steer-preview-s requires --curvature-map")
        if not math.isfinite(args.steer_preview_s) or args.steer_preview_s < 0:
            parser.error("--steer-preview-s must be finite and nonnegative")
    obstruction_range = None
    if args.hide_edge:
        side, start_text, stop_text = args.hide_edge
        try:
            start_hide, stop_hide = float(start_text), float(stop_text)
        except ValueError:
            parser.error("--hide-edge distances must be numbers")
        valid_interval = math.isfinite(start_hide) and math.isfinite(stop_hide) and 0 <= start_hide < stop_hide
        if side not in ("left", "right") or not valid_interval:
            parser.error("--hide-edge requires left or right and 0 <= START_M < END_M")
        obstruction_range = side, start_hide, stop_hide
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    course = Course(args.track, args.surface)
    target_distance = args.distance_m if args.distance_m is not None else args.laps * course.length
    cam = GroundCamera.load(CODE / "calibration.json")
    camera = Camera(course, cam)
    archive_camera = None
    if args.archive_camera is not None:
        from archive_camera import ArchiveCamera

        archive_camera = ArchiveCamera(cam, args.archive_camera)
    cfg = DetectorConfig()
    extractor, tracker = LineExtractor(cam, cfg), LaneTracker(cfg)
    paint_profile = None
    if args.paint_profile is not None:
        from paint_profile import PaintProfile

        paint_profile = PaintProfile(args.paint_profile, course)
    obstruction = EdgeObstruction(course, *obstruction_range, paint_profile=paint_profile) if obstruction_range is not None else None
    vehicle = json.loads((CODE / "calibration.json").read_text())["vehicle"]
    wheelbase = vehicle["wheelbase"]
    body_center_x = -vehicle["rear_axle_x_in_base_link"]
    corners = np.array([(body_center_x + x * BODY_LENGTH_M / 2, y * BODY_WIDTH_M / 2)
                        for x in (-1, 1) for y in (-1, 1)])
    pp = PurePursuitConfig(wheelbase=wheelbase)
    steering = SteeringFilter(pp)
    steer_history = deque() if args.actuator_steer_delay_s else None
    start = int(np.searchsorted(course.station[:-1], args.start_m % course.length)) % len(course.route)
    pose = course.route[start] + args.offset * course.normal[start]
    yaw = float(math.atan2(*course.tangent[start][::-1]))
    car = Car(*pose, yaw)
    map_pose = None
    guidance = None
    if args.map_assist:
        reference_path = None
        if args.reference_path is not None:
            try:
                reference_path = load_reference_path(args.reference_path, course)
            except (OSError, KeyError, ValueError) as error:
                parser.error(str(error))
        map_pose = MapReference(
            course, start, args.speed, args.map_position_noise_m, args.map_yaw_noise_deg, args.map_dropout,
            args.map_pose_latency_s, reference_path=reference_path,
        )
    if args.guarded_map:
        from map_guidance import MapGuidance

        if args.curvature_map:
            from map_lane_assist import CurvatureMapConfig

            curvature_config = CurvatureMapConfig(preview_time_s=args.steer_preview_s or 0.0)
            guidance = MapGuidance(course.lane_width, cfg, pp, curvature_config=curvature_config)
        else:
            guidance = MapGuidance(course.lane_width, cfg, pp)
    scene = TrafficScene(course, start, args.crossing_gap) if args.traffic else None
    traffic = TrafficControl(course.lane_width) if scene else None
    if args.rgb_actors is not None:
        import torch

        from object_detector import ObjectDetector, RangeFinder
        from rendered_actors import draw_scene, load_sprites, pedestrian_contact

        try:
            sprites = load_sprites(args.rgb_actors)
        except ValueError as error:
            parser.error(str(error))
        torch.set_num_threads(1)
        object_detector, range_finder = ObjectDetector(device="cpu"), RangeFinder(cam)
    source_files = ["lane_detector.py", "pure_pursuit.py", "map_lane_assist.py", "map_guidance.py",
                    "object_detector.py", "traffic_control.py", "simulation/run_course.py",
                    "simulation/paint_profile.py", "simulation/archive_camera.py", "simulation/rendered_actors.py"]
    if args.rgb_actors is not None:
        source_files.append("yolov8n.pt")
    source_hashes = {name: hashlib.sha256((CODE / name).read_bytes()).hexdigest() for name in source_files}
    detected_labels = set()
    rgb_observations = 0
    dt = 1.0 / args.fps
    index = start
    origin = float(course.meters(start))
    clear_since = None
    stopped = True
    last_moving = 0.0
    last_observation = -math.inf
    stops_served = 0
    detections = ()
    rows = []
    writer = None
    finish = "simulation time limit"
    for frame in range(math.ceil(args.max_seconds / dt)):
        t = frame * dt
        index, error = course.nearest(car.position, index)
        progress = course.meters(index)
        img = camera.frame(car)
        if archive_camera is not None:
            img = archive_camera.render(car, img)
        if args.rgb_actors is not None:
            draw_scene(img, sprites, scene, camera, car, t, progress, stops_served > 0)
        points, mask, top = extractor.extract(img)
        if obstruction is not None:
            points, mask, hidden_edge, removed = obstruction.apply(points, mask, car, progress-origin)
        fit = tracker.update(points, dt)
        angle, target = None, None
        source = "none"
        reference = None
        scale = 1.0
        paint_history_used = False
        if map_pose is not None:
            reference = map_pose.path(car, t)
            source = "map unavailable"
            if guidance is not None:
                support = None
                if args.paint_history:
                    support, instant = paint_profile.temporal_support(t, reference, map_pose.matched_pose, points, cfg)
                    paint_history_used = max(support) >= cfg.min_extent > max(instant)
                elif paint_profile is not None:
                    support = paint_profile.support(reference, map_pose.matched_pose, points, cfg)
                assessment = guidance.update(t, reference, fit, points, car.speed, edge_support=support)
                angle, target, source = assessment.angle, assessment.target, assessment.source
                scale = assessment.speed_scale
                if paint_history_used:
                    scale = min(scale, guidance.one_edge_speed_scale)
            elif reference is not None:
                angle, target, source = follow_map(reference, fit, car.speed, pp)
        elif fit.usable:
            angle, target, _ = pure_pursuit(fit.path(length=14.0, step=0.1), car.speed, pp)
            source = "camera" if angle is not None else "none"
        commanded_steer = steering.update(angle, dt) or 0.0
        steer = commanded_steer
        if steer_history is not None:
            steer_history.append((t, commanded_steer))
            applied_through = t - args.actuator_steer_delay_s + 1e-9
            while len(steer_history) > 1 and steer_history[1][0] <= applied_through:
                steer_history.popleft()
            stamp, delayed_steer = steer_history[0]
            steer = delayed_steer if stamp <= applied_through else 0.0
        decision = None
        if traffic is not None:
            if t - last_observation >= 1.0 / 6:
                if args.rgb_actors is not None:
                    detections = range_finder.locate(object_detector.detect(img), None)
                    rgb_observations += 1
                    for label_name in {item.label for item in detections if item.valid} - detected_labels:
                        cv2.imwrite(str(args.out / f"{label_name.replace(' ', '_')}.png"),
                                    mark_detections(img.copy(), detections, scale=1.0))
                        detected_labels.add(label_name)
                else:
                    detections = scene.detections(camera, car, t, progress, stops_served > 0)
                traffic.observe(t, detections, fit)
                last_observation = t
            already_served = traffic.sign_served
            decision = traffic.update(t, car.speed, active=True)
            stops_served += int(traffic.sign_served and not already_served)
        fault = angle is None or scale <= 0 or (decision is not None and decision.stop)
        if angle is None:
            status = "no map steering" if map_pose is not None else "no lane"
        else:
            status = decision.status if decision else "following lane"
        if fault:
            stopped = True
            clear_since = None
        elif stopped:
            clear_since = t if clear_since is None else clear_since
            if t - clear_since >= 1.0:
                stopped = False
        route_limit = map_pose.speed_limit if map_pose is not None else args.speed
        traffic_limit = decision.speed_limit if decision and decision.speed_limit is not None else args.speed
        target_speed = 0.0 if stopped else min(route_limit * scale, traffic_limit)
        row = {
            "time_s": t, "x_m": car.x, "y_m": car.y, "progress_m": float(progress-origin),
            "cross_track_m": error, "corner_clearance_m": course.corner_clearance(car, index, corners),
            "speed_mps": car.speed, "front_steer_deg": math.degrees(steer),
            "lane_seen": int(fit.ok), "lane_held": int(fit.usable and not fit.ok), "status": status,
            "target_speed_mps": target_speed, "crossings_cleared": traffic.crossings_counted if traffic else 0,
        }
        if steer_history is not None:
            row["steer_command_deg"] = math.degrees(commanded_steer)
        if map_pose is not None:
            row.update(steering_source=source, map_pose_valid=int(reference is not None),
                       traffic_stop=int(decision is not None and decision.stop))
        if guidance is not None:
            row.update(guidance_status=assessment.status, guidance_speed_scale=scale,
                       map_left_paint_m=assessment.left_paint_m, map_right_paint_m=assessment.right_paint_m,
                       guidance_requested_steer_deg=None if angle is None else math.degrees(angle),
                       map_observation_age_s=map_pose.sample_age)
            if args.paint_history:
                row["map_paint_history_used"] = int(paint_history_used)
        row.update(yaw_rad=car.yaw)
        if traffic is not None:
            row.update(traffic_status=decision.status, traffic_stop=int(decision.stop),
                       stop_sign_holds_completed=stops_served)
        if args.rgb_actors is not None:
            row["modeled_pedestrian_contact"] = int(pedestrian_contact(
                scene, t, car, body_center_x + BODY_LENGTH_M / 2, body_center_x - BODY_LENGTH_M / 2, BODY_WIDTH_M / 2,
            ))
        if archive_camera is not None:
            row.update(archive_source_frame=archive_camera.last_source_frame,
                       archive_image_fraction=archive_camera.last_archive_fraction)
        if obstruction is not None:
            row.update(hidden_edge=hidden_edge, removed_paint_points=removed,
                       fresh_lane_edges=int(fit.ok) * (int(fit.left > 0) + int(fit.right > 0)))
        rows.append(row)
        if args.video and (frame % 2 == 0):
            caption = f"{status} | steering: {source}" if map_pose is not None else status
            view = video_frame(img, cam, fit, top, mask, extractor, target, t, car, error, caption, detections, reference)
            if writer is None:
                writer = cv2.VideoWriter(str(args.out / "raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         args.fps / 2, (view.shape[1], view.shape[0]))
            writer.write(view)
        if abs(error) > course.lane_width / 2:
            finish = "rear axle left modeled lane"
            break
        if row.get("modeled_pedestrian_contact"):
            finish = "contact with a modeled pedestrian"
            break
        if progress - origin >= target_distance:
            if args.distance_m is not None:
                finish = "segment completed"
            else:
                finish = "one lap completed" if args.laps == 1 else f"{args.laps} laps completed"
            break
        if car.speed > 0.1:
            last_moving = t
        if t - last_moving > 15.0:
            finish = "no forward motion for 15 seconds"
            break
        if frame and frame % round(max(1, args.fps * 30)) == 0:
            print(f"{args.surface}: {t:.0f} simulated seconds, {progress-origin:.1f} m", flush=True)
        car.advance(steer, target_speed, dt, wheelbase)

    with (args.out / "frames.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, rows[0].keys())
        table.writeheader()
        table.writerows(rows)
    if writer is not None:
        writer.release()
        to_h264(args.out / "raw.mp4", args.out / "camera.mp4")
    overview = course.texture.copy()
    reference_pixels = meter_pixels(course.route, course.origin, course.resolution).round().astype(np.int32)
    traveled = np.array([(r["x_m"], r["y_m"]) for r in rows])
    driven_pixels = meter_pixels(traveled, course.origin, course.resolution).round().astype(np.int32)
    cv2.polylines(overview, [reference_pixels], True, (0, 155, 235), 2, cv2.LINE_AA)
    cv2.polylines(overview, [driven_pixels], False, (255, 235, 0), 2, cv2.LINE_AA)
    label(overview, ["orange: GNSS reference  |  cyan: simulated rear axle", finish])
    cv2.imwrite(str(args.out / "trajectory.png"), overview)
    errors = [r["cross_track_m"] for r in rows]
    corner_clearances = [r["corner_clearance_m"] for r in rows]
    traffic_complete = not traffic or (stops_served >= args.laps and traffic.crossings_counted >= 2)
    laps_completed = max(0, int(rows[-1]["progress_m"] / course.length))
    passed = finish.endswith("completed") and traffic_complete and min(corner_clearances) >= 0
    report = {
        "passed": passed,
        "surface": args.surface, "result": finish, "scenario": "scripted traffic" if traffic else "lane following",
        "source_sha256": source_hashes,
        "laps_requested": args.laps, "laps_completed": laps_completed,
        "simulated_seconds": round(rows[-1]["time_s"], 2),
        "initial_reference_station_m": origin, "camera_fps": args.fps, "target_speed_mps": args.speed,
        "distance_progress_m": round(rows[-1]["progress_m"], 2),
        "route_length_m": round(course.length, 2),
        "cross_track_rms_m": round(float(np.sqrt(np.mean(np.square(errors)))), 3),
        "cross_track_max_abs_m": round(float(np.max(np.abs(errors))), 3),
        "minimum_corner_clearance_m": round(min(corner_clearances), 3),
        "corner_outside_lane_frames": sum(clearance < 0 for clearance in corner_clearances),
        "fresh_lane_frames": int(sum(r["lane_seen"] for r in rows)),
        "held_lane_frames": int(sum(r["lane_held"] for r in rows)),
        "total_frames": len(rows),
        "stop_sign_served": stops_served > 0,
        "stop_sign_holds_completed": stops_served,
        "stop_sign_hold_s": round(dt * sum(r.get("traffic_status") == "holding at stop sign" for r in rows), 2),
        "pedestrians_confirmed_clear": traffic.crossings_counted if traffic else 0,
    }
    if args.rgb_actors is not None:
        report.update(scenario="rendered RGB traffic", object_detector="packaged YOLOv8n and RGB RangeFinder",
                      detected_labels=sorted(detected_labels), rgb_inference_frames=rgb_observations,
                      modeled_pedestrian_contact_frames=sum(row["modeled_pedestrian_contact"] for row in rows))
    if map_pose is not None:
        report.update({
            "map_assist": True,
            "map_position_noise_bound_m": args.map_position_noise_m,
            "map_yaw_noise_bound_deg": args.map_yaw_noise_deg,
            "map_dropout_s": args.map_dropout,
            "map_pose_unavailable_frames": sum(row["map_pose_valid"] == 0 for row in rows),
            "map_steering_frames": sum(row["steering_source"] in ("map", "map+lane", "map curvature", "map curvature+lane")
                                       for row in rows),
        })
    if args.curvature_map:
        report.update(map_tracking="curvature feedback", steering_preview_s=curvature_config.preview_time_s,
                      curvature_correction_frames=sum(row["steering_source"] in ("map curvature", "map curvature+lane")
                                                      for row in rows))
    if args.distance_m is not None:
        report["distance_requested_m"] = target_distance
    if args.map_pose_latency_s:
        report["simulated_pose_delivery_delay_s"] = args.map_pose_latency_s
    if args.paint_profile is not None:
        report["atlas_paint_profile"] = args.paint_profile.name
    if args.paint_history:
        report["paint_history_frames"] = sum(row["map_paint_history_used"] for row in rows)
    if args.actuator_steer_delay_s:
        report["simulated_actuator_steering_delay_s"] = args.actuator_steer_delay_s
    if args.reference_path is not None:
        report.update(steering_reference=args.reference_path.name,
                      steering_reference_sha256=hashlib.sha256(args.reference_path.read_bytes()).hexdigest())
    if args.archive_camera is not None:
        with args.archive_camera.open("rb") as fixture:
            archive_digest = hashlib.sha256()
            for block in iter(lambda: fixture.read(1024 * 1024), b""):
                archive_digest.update(block)
        report.update(archive_camera=args.archive_camera.name, archive_camera_sha256=archive_digest.hexdigest(),
                      frames_with_archive_view=sum(row["archive_source_frame"] is not None for row in rows),
                      mean_archive_image_fraction=float(np.mean([row["archive_image_fraction"] for row in rows])))
    if guidance is not None:
        report["guided_frames"] = sum(row["guidance_speed_scale"] > 0 for row in rows)
        report["guarded_stop_command_frames"] = sum(row["guidance_speed_scale"] == 0 for row in rows)
        report["guarded_reduced_speed_frames"] = sum(0 < row["guidance_speed_scale"] < 1 for row in rows)
        report["positive_speed_without_pose_frames"] = sum(not row["map_pose_valid"] and row["target_speed_mps"] > 0
                                                           for row in rows)
    if obstruction is not None:
        affected_rows = [row for row in rows if row["removed_paint_points"] > 0]
        report["obstructed_edge"] = obstruction.side
        report["frames_with_suppressed_paint"] = len(affected_rows)
        report["one_fresh_lane_edge_frames_under_obstruction"] = sum(row["fresh_lane_edges"] == 1 for row in affected_rows)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())

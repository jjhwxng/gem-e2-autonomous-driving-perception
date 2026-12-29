"""Drive a virtual plant through the actual field node using a local callback bus.

The vehicle receives the production node's PACMod messages in memory. The
planted GNSS, IMU, camera, joystick and PACMod reports enter the production
callbacks. A synchronous YOLO worker keeps virtual time deterministic and
models a configurable result delay. No ROS control or sensor topic is used.
"""

import argparse
from collections import deque
import csv
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from build_track import CODE, ROOT

sys.path.insert(0, str(CODE))
import lane_follow_node as field
from archive_camera import ArchiveCamera
from camera_geometry import GroundCamera
from map_preview.field_inputs import CourseTrafficContext
from map_preview.guarded_course import GuardedCourse
from object_detector import ObjectResult, offset_from_lane
from rendered_actors import draw_scene, load_sprites, pedestrian_contact
from run_course import BODY_LENGTH_M, BODY_WIDTH_M, Camera, Car, Course, TrafficScene

import rclpy
from builtin_interfaces.msg import Time
from pacmod2_msgs.msg import GlobalRpt, SystemRptFloat, SystemRptInt, VehicleSpeedRpt
from sensor_msgs.msg import CameraInfo, Image, Imu, NavSatFix, NavSatStatus
from std_msgs.msg import Bool, Float32, Header


RATE = 60
TRACE_RATE = 20
FRAME_RATE = 15
EPOCH = 1_796_000_000
FIX_FRAME = "virtual_gnss"
IMU_FRAME = "virtual_imu"
MODEL_DELAY = 0.04


class VirtualClock:
    def __init__(self):
        self.elapsed = 0.0

    def monotonic(self):
        return 100.0 + self.elapsed

    def now(self):
        return SimpleNamespace(nanoseconds=EPOCH * 10**9 + round(self.elapsed * 10**9))

    def header(self, frame):
        sec, nanos = divmod(self.now().nanoseconds, 10**9)
        return Header(stamp=Time(sec=sec, nanosec=nanos), frame_id=frame)


class LocalBus:
    def __init__(self):
        self.last = {}
        self.current = {}

    def publisher(self, _type, topic, _qos):
        # Bind the declared topic name. No DDS publisher is created.
        def publish(message):
            self.last[topic] = self.current[topic] = message

        return SimpleNamespace(publish=publish)

    def begin_tick(self):
        self.current.clear()

    def command(self, name, field_name="command", default=0.0):
        return getattr(self.last.get(f"/pacmod/{name}_cmd"), field_name, default)


class SimulatedObjectWorker:
    def __init__(self, detector, finder, clock, delay):
        self.detector = detector
        self.finder = finder
        self.clock = clock
        self.delay = delay
        self.pending = deque()
        self.labels = set()
        self.drained = []

    def submit(self, image, received, lane):
        try:
            detections = tuple(self.finder.locate(self.detector.detect(image)))
            self.labels.update(item.label for item in detections if item.valid)
            result = ObjectResult(received, lane, detections)
        except Exception as exc:
            result = ObjectResult(received, lane, error=str(exc) or type(exc).__name__)
        self.pending.append((self.clock.monotonic() + self.delay, result))

    def drain(self):
        results = []
        while self.pending and self.pending[0][0] <= self.clock.monotonic() + 1e-9:
            results.append(self.pending.popleft()[1])
        self.drained = results
        return results

    def close(self):
        self.pending.clear()


def trace_traffic(node, scene, stamp, known_tracks):
    """Snapshot actual detections and the tracks after the production control callback."""
    traffic = node.traffic
    results = node.object_worker.drained
    if not results:
        return None
    detections = []
    for result in results:
        context = result.lane if isinstance(result.lane, CourseTrafficContext) else None
        lane = context.lane if context is not None else result.lane
        corridor = traffic.lane_width / 2 + traffic.pedestrian_margin
        for detection in result.detections:
            if detection.label != "person":
                continue
            lateral = offset_from_lane(lane, detection) if detection.valid and lane is not None and lane.usable else detection.y
            entry = asdict(detection)
            entry.update(lateral_m=lateral, mapped_in_lane=context is not None and detection.valid and context.covers(detection, corridor),
                         lane_seen=bool(lane is not None and lane.ok), valid=detection.valid)
            entry = {key: value if not isinstance(value, float) or math.isfinite(value) else None for key, value in entry.items()}
            detections.append(entry)
    tracks = []
    for track in traffic._people:
        _, identifier = known_tracks.setdefault(id(track), (track, len(known_tracks) + 1))
        tracks.append(dict(id=identifier, **asdict(track)))
    truth = [number for number, _ in scene.pedestrians(stamp)]
    if detections or tracks or truth:
        return dict(time_s=stamp, truth=truth, detections=detections, tracks=tracks,
                    crossed=traffic.crossings_counted, status=node.traffic_decision.status)
    return None


class PacmodPlant:
    """Same longitudinal response as the desk fake PACMod, plus Ackermann motion."""

    def __init__(self, car, wheelbase, bus, steering_delay):
        self.car = car
        self.wheelbase = wheelbase
        self.bus = bus
        self.steering_delay = steering_delay
        self.gear = field.NEUTRAL
        self.enabled = False
        self.brake = 0.0
        self.wheel = 0.0
        self.pushing_for = 0.0
        self.delayed_steering = deque()
        self.steering_target = 0.0
        self.steering_rate = 0.0
        self.last_steering_command = None
        self.front_angles = np.linspace(-35.0, 35.0, 1401)
        self.wheel_angles = np.radians([field.front2steer(v) for v in self.front_angles])

    def step(self, elapsed, dt):
        enabled = self.bus.command("global", "enable", False)
        shift = int(self.bus.command("shift"))
        self.brake = float(np.clip(self.bus.command("brake"), 0.0, 1.0)) if enabled else 0.0
        if enabled and self.brake > 0.25 and shift in (field.NEUTRAL, field.FORWARD):
            self.gear = shift
        elif self.enabled and not enabled and shift == field.NEUTRAL:
            self.gear = field.NEUTRAL
        self.enabled = enabled

        steering = self.bus.last.get("/pacmod/steering_cmd")
        if steering is not None and steering is not self.last_steering_command:
            self.delayed_steering.append((elapsed + self.steering_delay,
                                          steering.angular_position, steering.angular_velocity_limit))
            self.last_steering_command = steering
        while self.delayed_steering and self.delayed_steering[0][0] <= elapsed:
            _, self.steering_target, self.steering_rate = self.delayed_steering.popleft()
        if enabled:
            self.wheel += float(np.clip(self.steering_target - self.wheel,
                                        -self.steering_rate * dt, self.steering_rate * dt))
        front = math.radians(float(np.interp(self.wheel, self.wheel_angles, self.front_angles)))
        throttle = float(np.clip(self.bus.command("accel"), 0.0, 1.0)) if enabled and self.gear == field.FORWARD else 0.0
        start = self.car.speed
        if start <= 0.0:
            self.pushing_for = self.pushing_for + dt if throttle >= 0.25 and self.brake < 0.05 else 0.0
            if self.pushing_for >= 0.4:
                self.car.speed = 0.05
        else:
            acceleration = 3.0 * throttle - 0.25 - 0.15 * start - 5.0 * self.brake
            self.car.speed = max(0.0, start + acceleration * dt)
            self.pushing_for = 0.0
        distance = 0.5 * (start + self.car.speed) * dt
        turn = distance * math.tan(front) / self.wheelbase
        self.car.x += distance * math.cos(self.car.yaw + 0.5 * turn)
        self.car.y += distance * math.sin(self.car.yaw + 0.5 * turn)
        self.car.yaw += turn

    def reports(self, node, clock):
        header = clock.header("virtual_pacmod")
        node.on_enabled(Bool(data=self.enabled))
        node.on_global_rpt(GlobalRpt(header=header, enabled=self.enabled))
        node.on_speed(VehicleSpeedRpt(header=header, vehicle_speed=self.car.speed, vehicle_speed_valid=True))
        node.on_brake_rpt(SystemRptFloat(header=header, output=self.brake))
        node.on_shift_rpt(SystemRptInt(header=header, output=self.gear))
        node.on_steering_rpt(SystemRptFloat(header=header, output=self.wheel))
        node.on_joy_brake(Float32(data=0.8 if clock.elapsed < 1.5 else 0.0))


class VirtualLocalization:
    def __init__(self, args, course):
        self.args = args
        self.course = course
        self.pending = deque()

    def update(self, node, car, clock, tick):
        args = self.args
        t = clock.elapsed
        in_outage = args.outage is not None and args.outage[0] <= t < args.outage[1]
        if not in_outage:
            if tick % 6 == 0:
                position = car.position + args.position_noise_m / math.sqrt(2) * np.array([
                    math.sin(0.75 * t), math.sin(0.91 * t + 2.6),
                ])
                sigma = max(0.04, args.position_noise_m / 2)
                _, lat, lon, _ = self.course.fix_from_enu(t, position, sigma)
                fix = NavSatFix(header=clock.header(FIX_FRAME), status=NavSatStatus(status=0),
                                latitude=lat, longitude=lon, altitude=0.0, position_covariance_type=2,
                                position_covariance=[sigma**2, 0., 0., 0., sigma**2, 0., 0., 0., sigma**2])
                self.pending.append((t + args.sensor_delay_s, node.on_course_fix, fix))
            if tick % 2 == 0:
                yaw = car.yaw + math.radians(args.yaw_noise_deg) * math.sin(0.59 * t + 0.21)
                heading = math.pi / 2 - yaw
                imu = Imu(header=clock.header(IMU_FRAME))
                imu.orientation.z = math.sin(heading/2)
                imu.orientation.w = math.cos(heading/2)
                yaw_variance = math.radians(0.3)**2
                imu.orientation_covariance = [yaw_variance, 0., 0., 0., yaw_variance, 0., 0., 0., yaw_variance]
                self.pending.append((t + args.sensor_delay_s, node.on_course_imu, imu))
        while self.pending and self.pending[0][0] <= t + 1e-9:
            _, callback, message = self.pending.popleft()
            callback(message)


def validate_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--track", type=Path, default=ROOT.parent / "results/simulation")
    parser.add_argument("--archive-camera", type=Path)
    parser.add_argument("--actors", type=Path)
    parser.add_argument("--traffic-layout-start-m", type=float,
                        help="reuse actor locations from a longer virtual test starting at this station")
    parser.add_argument("--trace-traffic", action="store_true", help="save virtual pedestrian detector and tracker states")
    parser.add_argument("--course-assist", action="store_true")
    parser.add_argument("--recover-weak-paint", action="store_true", help="verify map-guided faint-paint recovery on the virtual vehicle")
    parser.add_argument("--surface", choices=("ideal", "photo"), default="photo")
    parser.add_argument("--start-m", type=float, default=0.0)
    parser.add_argument("--distance-m", type=float)
    parser.add_argument("--laps", type=int, default=2)
    parser.add_argument("--speed", type=float, default=0.85)
    parser.add_argument("--time-limit-s", type=float, default=820.0)
    parser.add_argument("--lateral-m", type=float, default=0.15)
    parser.add_argument("--sensor-delay-s", type=float, default=0.05)
    parser.add_argument("--detection-delay-s", type=float, default=MODEL_DELAY)
    parser.add_argument("--steer-delay-s", type=float, default=0.2)
    parser.add_argument("--steering-preview-s", type=float, default=0.2)
    parser.add_argument("--position-noise-m", type=float, default=0.12)
    parser.add_argument("--yaw-noise-deg", type=float, default=1.0)
    parser.add_argument("--outage", nargs=2, metavar=("START", "END"), type=float)
    args = parser.parse_args(argv)
    positives = (args.speed, args.time_limit_s) + (() if args.distance_m is None else (args.distance_m,))
    bounded = (args.sensor_delay_s, args.detection_delay_s, args.steer_delay_s, args.steering_preview_s,
               args.position_noise_m, args.yaw_noise_deg)
    if (any(not math.isfinite(v) or v <= 0 for v in positives) or args.laps < 1
            or any(not math.isfinite(v) or v < 0 for v in bounded)
            or not math.isfinite(args.start_m) or not math.isfinite(args.lateral_m)):
        parser.error("invalid course, timing, or speed parameters")
    if args.outage is not None and (not args.course_assist or not 0 <= args.outage[0] < args.outage[1] < args.time_limit_s):
        parser.error("--outage requires course assistance and a valid interval within the run")
    if args.recover_weak_paint and not args.course_assist:
        parser.error("--recover-weak-paint requires --course-assist")
    if args.trace_traffic and args.actors is None:
        parser.error("--trace-traffic requires --actors")
    if args.traffic_layout_start_m is not None and (args.actors is None or not math.isfinite(args.traffic_layout_start_m)):
        parser.error("--traffic-layout-start-m requires --actors and a finite station")
    return args


def run(args):
    files = ("calibration.json", "camera_geometry.py", "lane_follow_node.py", "lane_detector.py",
             "map_lane_assist.py", "object_detector.py", "pure_pursuit.py", "traffic_control.py",
             "map_preview/guarded_course.py", "map_preview/field_inputs.py", "map_guidance.py",
             "map_preview/preview.py", "map_preview/paint_recovery.py", "map_preview/course.npz", "map_preview/paint_profile.npz",
             "map_preview/steering_route.npz", "simulation/archive_camera.py", "simulation/paint_profile.py",
             "simulation/rendered_actors.py", "simulation/run_course.py", "simulation/verify_field_loop.py",
             "simulation/visual_route.py")
    if args.actors is not None:
        files += ("yolov8n.pt",)
    source = {name: hashlib.sha256((CODE / name).read_bytes()).hexdigest() for name in files}
    cv2.setNumThreads(1)
    if args.actors is not None:
        import torch
        import ultralytics.utils.torch_utils as yolo_threads

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        yolo_threads.NUM_THREADS = 1

    course = Course(args.track, args.surface)
    calibration = json.loads((CODE / "calibration.json").read_text(encoding="utf-8"))
    camera_calibration = GroundCamera.load(CODE / "calibration.json")
    camera = Camera(course, camera_calibration)
    archive = ArchiveCamera(camera_calibration, args.archive_camera) if args.archive_camera else None
    wheelbase = calibration["vehicle"]["wheelbase"]
    center = -calibration["vehicle"]["rear_axle_x_in_base_link"]
    corners = np.array([(center + x * BODY_LENGTH_M / 2, y * BODY_WIDTH_M / 2) for x in (-1, 1) for y in (-1, 1)])
    index = int(np.searchsorted(course.station[:-1], args.start_m % course.length)) % len(course.route)
    origin = course.meters(index)
    position = course.route[index] + args.lateral_m * course.normal[index]
    car = Car(*position, math.atan2(course.tangent[index, 1], course.tangent[index, 0]))
    layout_index = index
    if args.traffic_layout_start_m is not None:
        layout_index = int(np.searchsorted(course.station[:-1], args.traffic_layout_start_m % course.length)) % len(course.route)
    scene = TrafficScene(course, layout_index, 8.5) if args.actors else None
    sprites = load_sprites(args.actors) if scene else None
    bus = LocalBus()
    clock = VirtualClock()
    plant = PacmodPlant(car, wheelbase, bus, args.steer_delay_s)
    localization = VirtualLocalization(args, GuardedCourse(wheelbase)) if args.course_assist else None
    node_arguments = ["--drive", "--no-window", "--log-dir", "", "--speed", str(args.speed)]
    if args.actors:
        node_arguments.extend(["--objects", "--object-device", "cpu"])
    if args.course_assist:
        calibration_path = args.out / "virtual_course_calibration.json"
        calibration_path.write_text(json.dumps(dict(fix_frame_id=FIX_FRAME, imu_frame_id=IMU_FRAME,
                                                    gnss_forward_m=0.0, gnss_left_m=0.0, yaw_bias_deg=0.0,
                                                    steering_preview_s=args.steering_preview_s), indent=2) + "\n",
                                    encoding="utf-8")
        node_arguments.extend(["--course-assist", "--course-calibration", str(calibration_path)])
    time_adapter = SimpleNamespace(monotonic=clock.monotonic, perf_counter=time.perf_counter)

    def local_subscription(*_unused, **_kwargs):
        # The controller's event handlers are called directly, including report timestamp checks.
        return object()

    with (patch.object(field, "time", time_adapter),
          patch.object(field, "Gamepad", lambda _: SimpleNamespace(read=lambda: 1 if 0.5 <= clock.elapsed < 0.8 else 2)),
          patch.object(field, "ObjectWorker", lambda d, f: SimulatedObjectWorker(d, f, clock, args.detection_delay_s)),
          patch.object(field.LaneFollower, "create_publisher", bus.publisher),
          patch.object(field.LaneFollower, "create_subscription", local_subscription),
          patch.object(field.LaneFollower, "create_timer", local_subscription)):
        node_args = field.parse_args(node_arguments)
        # This runner replaces every actuator publisher with its in-memory bus.
        node_args.recover_weak_paint = args.recover_weak_paint
        node = field.LaneFollower(node_args)
        node.sensor_clock = clock
        try:
            node.on_camera_info(CameraInfo(width=node.cam.width, height=node.cam.height,
                                           k=[node.cam.fx, 0.0, node.cam.cx, 0.0, node.cam.fy, node.cam.cy, 0.0, 0.0, 1.0]))
            return run_ticks(args, node, clock, bus, plant, localization, course, camera, archive, scene, sprites,
                             origin, index, corners, center, source)
        finally:
            if node.object_worker is not None:
                node.object_worker.close()
            node.destroy_node()


def run_ticks(args, node, clock, bus, plant, localization, course, camera, archive, scene, sprites,
              origin, index, corners, center, source):
    distance = args.distance_m if args.distance_m is not None else args.laps * course.length
    exit_reason = "simulated time limit"
    passed_signs = 0
    seen_sign = False
    rows = []
    plant_trace = []
    traffic_rows, known_tracks = [], {}
    last_motion = 0.0
    for tick in range(math.ceil(args.time_limit_s * RATE) + 1):
        t = clock.elapsed = tick / RATE
        car = plant.car
        index, lateral = course.nearest(car.position, index)
        progress = course.meters(index)
        plant_trace.append((t, progress - origin, car.x, car.y, car.yaw, car.speed))
        if tick % 2 == 0:
            plant.reports(node, clock)
        if localization is not None:
            localization.update(node, car, clock, tick)
        if tick % (RATE // FRAME_RATE) == 0:
            image = camera.frame(car)
            if archive is not None:
                image = archive.render(car, image)
            if scene is not None:
                draw_scene(image, sprites, scene, camera, car, t, progress, passed_signs > 0)
            node.on_image(Image(header=clock.header("virtual_camera"), width=image.shape[1], height=image.shape[0],
                                encoding="bgr8", step=image.shape[1] * 3, data=image.tobytes()))
        if tick % (RATE // TRACE_RATE) == 0:
            bus.begin_tick()
            node.control_loop()
            if args.trace_traffic:
                traffic_row = trace_traffic(node, scene, t, known_tracks)
                if traffic_row is not None:
                    traffic_rows.append(traffic_row)
            has_traffic = node.traffic is not None
            if has_traffic:
                current = node.traffic.sign_served
                passed_signs += int(current and not seen_sign)
                seen_sign = current
            pose = getattr(node, "course_decision", None)
            speed_limit = getattr(node, "course_speed_limit", None)
            longitudinal = float(bus.command("accel"))
            target = node.desired_speed if speed_limit is None else min(node.desired_speed, speed_limit)
            steer = bus.current.get("/pacmod/steering_cmd")
            status = node.traffic_decision.status
            contact = bool(scene is not None and pedestrian_contact(
                scene, t, car, center + BODY_LENGTH_M / 2, center - BODY_LENGTH_M / 2, BODY_WIDTH_M / 2,
            ))
            rows.append(dict(time_s=t, progress_m=progress-origin, x_m=car.x, y_m=car.y, yaw_rad=car.yaw,
                             speed_mps=car.speed, target_speed_mps=target if longitudinal > 0.0 else 0.0,
                             accel_cmd=longitudinal, brake_cmd=float(bus.command("brake")),
                             gear=plant.gear, state=node.state, status=node.status,
                             corner_clearance_m=course.corner_clearance(car, index, corners),
                             traffic_status=status, traffic_stop=int(node.traffic_decision.stop),
                             crossings_cleared=node.traffic.crossings_counted if has_traffic else 0,
                             stop_sign_holds_completed=passed_signs, modeled_pedestrian_contact=int(contact),
                             lane_seen=int(node.est is not None and node.est.ok),
                             lane_held=int(node.est is not None and node.est.usable and not node.est.ok),
                             map_pose_valid=int(pose is not None and pose.pose_ready),
                             map_status=pose.status if pose is not None else "camera only",
                             map_left_paint_m=pose.left_paint_m if pose is not None else "",
                             map_right_paint_m=pose.right_paint_m if pose is not None else "",
                             map_paint_history=int(pose is not None and pose.used_paint_history),
                             guidance_requested_steer_deg=math.degrees(steer.angular_position) if steer is not None else ""))
            if contact or abs(lateral) >= course.lane_width / 2:
                exit_reason = "modeled pedestrian contact" if contact else "rear axle left reference corridor"
                break
            if progress - origin >= distance - 1e-6:
                exit_reason = "target reached"
                break
            if car.speed > 0.02:
                last_motion = t
            if t - last_motion > 22.0:
                exit_reason = f"no progress for 22 s: {node.status}"
                break
            if tick % (30 * RATE) == 0:
                print(f"{t:.0f} s, {progress-origin:.1f} m, {node.status}", flush=True)
        plant.step(t, 1 / RATE)

    fields = list(rows[0])
    with (args.out / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (args.out / "plant.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time_s", "progress_m", "x_m", "y_m", "yaw_rad", "speed_mps"))
        writer.writerows(plant_trace)
    if args.trace_traffic:
        (args.out / "traffic_trace.json").write_text(json.dumps(traffic_rows, indent=2) + "\n", encoding="utf-8")
    last = rows[-1]
    captured = sum(row["lane_seen"] or row["lane_held"] for row in rows if row["time_s"] <= 1.0)
    checks = dict(target_reached=exit_reason == "target reached", standstill_lane_seen=captured > 0,
                  corner_clearance_nonnegative=all(row["corner_clearance_m"] >= 0 for row in rows),
                  no_pedestrian_contact=all(not row["modeled_pedestrian_contact"] for row in rows),
                  braking_cuts_throttle=all(not row["accel_cmd"] for row in rows if row["traffic_stop"]))
    exposure = [row for row in rows if (args.outage is not None and args.outage[0] + 0.6 <= row["time_s"] < args.outage[1])]
    if args.outage is not None:
        checks["no_commands_after_pose_watchdog"] = bool(exposure) and all(
            not row["accel_cmd"] and row["brake_cmd"] > 0 and row["guidance_requested_steer_deg"] == "" for row in exposure
        )
    if scene is not None:
        checks["sign_stops_and_two_crossings"] = passed_signs >= args.laps and last["crossings_cleared"] >= 2
    summary = dict(passed=all(checks.values()), checks=checks, result=exit_reason, surface=args.surface,
                   simulated_seconds=last["time_s"], distance_progress_m=last["progress_m"],
                   route_length_m=course.length, laps_completed=int((last["progress_m"] + 1e-6) / course.length),
                   initial_reference_station_m=origin, camera_fps=TRACE_RATE, map_assist=args.course_assist,
                   map_dropout_s=None, injected_pose_outage_s=args.outage, archive_camera=bool(archive),
                   source_camera_fps=FRAME_RATE, plant_hz=RATE, steering_preview_s=args.steering_preview_s,
                   steering_delay_s=args.steer_delay_s, detection_delay_s=args.detection_delay_s,
                   sensor_delay_s=args.sensor_delay_s, injected_position_noise_m=args.position_noise_m,
                   injected_yaw_noise_deg=args.yaw_noise_deg, starting_lateral_offset_m=args.lateral_m,
                   traffic_layout_start_m=args.traffic_layout_start_m,
                   stop_sign_holds_completed=passed_signs, crossings_cleared=last["crossings_cleared"],
                   min_sampled_body_clearance_m=min(row["corner_clearance_m"] for row in rows),
                   source_sha256=source,
                   scope="In-memory control and sensor bus, production field controller and simplified kinematic plant. No vehicle connection.")
    if scene is not None:
        summary.update(object_detector="packaged YOLOv8n and RGB RangeFinder", detected_labels=sorted(node.object_worker.labels))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["passed"] else 2


def main():
    args = validate_args(sys.argv[1:])
    args.out.mkdir(parents=True, exist_ok=False)
    # The node itself is required for its production processing and logger. Its
    # simulator-facing I/O methods are replaced even inside this DDS boundary.
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    os.environ.pop("ROS_STATIC_PEERS", None)
    rclpy.init(args=[], domain_id=189)
    try:
        return run(args)
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())

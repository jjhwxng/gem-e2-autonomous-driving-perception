"""Exercise the production lane perception and steering in the local Gazebo course."""

import argparse
from collections import Counter, deque
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import cv2
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType

from build_track import CODE, ROOT
from run_course import BODY_LENGTH_M, BODY_WIDTH_M, Camera, Car, Course, MapReference, TrafficScene, load_reference_path, to_h264
from visual_route import VisualRoute

sys.path.insert(0, str(CODE))
from lane_follow_node import LaneFollower, image_to_bgr, parse_args
from lane_view import CYAN, camera_panel, label
from map_guidance import MapGuidance
from pure_pursuit import SteeringFilter
from traffic_control import TrafficControl


class LapVideo:
    fps = 15

    def __init__(self, out, course):
        self.out = out
        self.raw = out / "camera_raw.mp4"
        self.writer = cv2.VideoWriter(str(self.raw), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (960, 540))
        if not self.writer.isOpened():
            raise RuntimeError(f"cannot record Gazebo camera to {self.raw}")
        route = course.route
        self.origin = np.array([route[:, 0].min(), route[:, 1].max()])
        self.scale = 308 / np.ptp(route[:, 0])
        self.map = np.full((108, 344, 3), (35, 30, 25), dtype=np.uint8)
        cv2.polylines(self.map, [self.pixels(route)], True, (158, 155, 150), 2, cv2.LINE_AA)
        label(self.map, ["Course position"], origin=(14, 22))

    def pixels(self, position):
        return np.rint((position - self.origin) * (self.scale, -self.scale) + (18, 44)).astype(np.int32)

    def write(self, overlay, position, distance, speed, elapsed, completed=False):
        inset = self.map.copy()
        cv2.circle(inset, tuple(self.pixels(position)), 6, (255, 214, 81), -1, cv2.LINE_AA)
        overlay[16:124, -360:-16] = inset
        minutes, seconds = divmod(int(max(0, elapsed)), 60)
        hud = ["Gazebo | GEM e2", f"{minutes:02d}:{seconds:02d}   {distance:6.2f} m   {speed:.2f} m/s"]
        if completed:
            hud.append("LAP COMPLETE")
        label(overlay, hud, origin=(18, 35))
        self.writer.write(overlay)
        if completed:
            cv2.imwrite(str(self.out / "lap_complete.png"), overlay)
            for _ in range(2 * self.fps):
                self.writer.write(overlay)

    def close(self):
        self.writer.release()
        if self.raw.is_file() and self.raw.stat().st_size > 1024:
            to_h264(self.raw, self.out / "camera.mp4")


class GazeboLaneTest(LaneFollower):
    def __init__(self, args, course, writer, video, reference_path=None):
        super().__init__(parse_args([
            "--image-topic", "/gem_sim/image_rect_color", "--no-window", "--log-dir", str(args.out),
            "--speed", str(args.speed),
        ]))
        self.test = args
        if args.lookahead is not None:
            self.pp_cfg.lookahead_min = self.pp_cfg.lookahead_max = args.lookahead
        self.course = course
        self.writer = writer
        self.video = video
        self.visual_route = (VisualRoute(course, self.cam, args.start_m, self.pp_cfg, self.desired_speed,
                                         reference_path=reference_path) if args.visual_route else None)
        self.map_reference = None
        if args.guarded_map:
            start = int(np.searchsorted(course.station[:-1], args.start_m % course.length)) % len(course.route)
            self.map_reference = MapReference(course, start, self.desired_speed, args.map_position_noise_m,
                                              args.map_yaw_noise_deg, None, args.map_pose_latency_s,
                                              reference_path=reference_path)
            curvature_config = None
            if args.curvature_map:
                from map_lane_assist import CurvatureMapConfig

                curvature_config = CurvatureMapConfig(preview_time_s=args.steer_preview_s or 0.0)
            self.guidance = MapGuidance(course.lane_width, self.cfg, self.pp_cfg, curvature_config=curvature_config)
            self.guidance_filter = SteeringFilter(self.pp_cfg)
            self.map_samples = deque(maxlen=80)
            self.map_origin = None
            self.map_command = None
            self.map_speed = 0.0
            self.map_status = "map unavailable"
            self.map_status_counts = Counter()
            self.map_source_counts = Counter()
            self.map_age = None
        self.sensor_course = None
        if args.sensor_map:
            from map_preview.guarded_course import GuardedCourse

            self.sensor_course = GuardedCourse(self.pp_cfg.wheelbase)
            self.sensor_speed_profile = self.sensor_course.speed_profile(self.desired_speed)
            self.sensor_fixes = deque(maxlen=80)
            self.sensor_headings = deque(maxlen=80)
            self.sensor_speeds = deque(maxlen=80)
            self.sensor_epoch = None
            self.map_command = None
            self.map_filter = SteeringFilter(self.pp_cfg)
            self.map_speed = 0.0
            self.map_status = "map unavailable"
            self.map_status_counts = Counter()
            self.map_source_counts = Counter()
            self.map_age = None
            self.map_station = None
        vehicle = json.loads((CODE / "calibration.json").read_text(encoding="utf-8"))["vehicle"]
        body_center_x = -vehicle["rear_axle_x_in_base_link"]
        self.corners = np.array([(body_center_x + x * BODY_LENGTH_M / 2, y * BODY_WIDTH_M / 2)
                                 for x in (-1, 1) for y in (-1, 1)])
        self.min_corner_clearance = math.inf
        self.visual_matches = 0
        self.visual_max_error = 0.0
        self.cmd_pub = self.create_publisher(Twist, "/gem_sim/cmd_vel", 10)
        self.create_subscription(Odometry, "/gem_sim/pose", self.on_pose, 10)
        self.timer.cancel()
        # Keep command publication independent of host wall-clock adjustments.
        self.command_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(0.05, self.step, clock=self.command_clock)
        self.start = None
        self.pose_stamp = None
        self.position = None
        self.heading = None
        self.index = None
        self.distance = 0.0
        self.cross_track = 0.0
        self.corner_clearance = None
        self.max_cross_track = 0.0
        self.last_msg = None
        self.standstill_frames = 0
        self.standstill_usable = 0
        self.stationary_shot = False
        self.lane_missing_since = None
        self.result = None
        self.strict_body = args.traffic or args.reference_path is not None or args.sensor_map
        self.scripted_traffic = TrafficControl(course.lane_width) if args.traffic else None
        if self.scripted_traffic is not None:
            self.traffic_scene = None
            self.traffic_camera = Camera(course, self.cam)
            self.traffic_poses = deque(maxlen=80)
            self.last_traffic_image = -math.inf
            self.stops_served = 0

    def on_pose(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        stamp = msg.header.stamp
        self.pose_stamp = stamp.sec + stamp.nanosec * 1e-9
        self.position = np.array([p.x, p.y])
        self.heading = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
        self.speed = max(0.0, msg.twist.twist.linear.x)
        self.speed_time = time.monotonic()
        if self.index is None:
            self.index = int(np.argmin(np.sum((self.course.route - self.position) ** 2, axis=1)))
            self.start_station = self.course.meters(self.index)
            if self.scripted_traffic is not None:
                self.traffic_scene = TrafficScene(self.course, self.index, self.test.crossing_gap)
        self.index, self.cross_track = self.course.nearest(self.position, self.index)
        self.distance = self.course.meters(self.index) - self.start_station
        car = Car(p.x, p.y, self.heading, self.speed)
        self.corner_clearance = self.course.corner_clearance(car, self.index, self.corners)
        self.min_corner_clearance = min(self.min_corner_clearance, self.corner_clearance)
        if self.scripted_traffic is not None:
            self.traffic_poses.append((self.pose_stamp, car, self.course.meters(self.index)))
        if self.map_reference is not None and (not self.map_samples or self.pose_stamp > self.map_samples[-1][0]):
            if self.map_origin is None:
                self.map_origin = self.pose_stamp
            reference = self.map_reference.path(car, self.pose_stamp - self.map_origin)
            self.map_samples.append((self.pose_stamp, reference, self.map_reference.sample_age,
                                     self.map_reference.speed_limit, self.speed))
        if self.sensor_course is not None:
            self.sample_map_sensors()

    def sample_map_sensors(self):
        """Synthesize timestamped GNSS, heading and speed inputs from Gazebo odometry."""
        stamp = self.pose_stamp
        if self.sensor_headings and stamp <= self.sensor_headings[-1][0]:
            return
        if self.sensor_epoch is None:
            self.sensor_epoch = stamp
        elapsed = stamp - self.sensor_epoch
        sigma = max(0.05, self.test.map_position_noise_m)
        noise = self.test.map_position_noise_m / math.sqrt(2)
        position = self.position + noise * np.array([math.sin(0.75 * elapsed), math.sin(0.91 * elapsed + 2.6)])
        yaw = self.heading + math.radians(self.test.map_yaw_noise_deg) * math.sin(0.59 * elapsed + 0.21)
        self.sensor_headings.append((stamp, yaw))
        self.sensor_speeds.append((stamp, self.speed))
        if not self.sensor_fixes or stamp - self.sensor_fixes[-1][0] >= 1 / self.test.sensor_fix_hz - 1e-9:
            fix = self.sensor_course.fix_from_enu(stamp, position, sigma)
            self.sensor_fixes.append((stamp, fix))

    def on_image(self, msg):
        frames_before = self.frames
        previous_stamp = self.image_stamp_ns
        super().on_image(msg)
        if self.frames == frames_before:
            return
        self.last_msg = msg
        dt = None if previous_stamp is None else (self.image_stamp_ns - previous_stamp) * 1e-9
        if self.visual_route is not None and self.image_error is None:
            command = self.visual_route.update(image_to_bgr(msg), self.lookahead_speed(time.monotonic()), dt)
            if command is not None:
                self.visual_matches += 1
                if self.position is not None:
                    error = float(np.linalg.norm(self.visual_route.position - self.position))
                    self.visual_max_error = max(self.visual_max_error, error)
        if self.map_reference is not None:
            self.update_map_guidance(msg, dt)
        elif self.sensor_course is not None:
            self.update_sensor_course(msg, dt)
        if self.start is not None and self.pose_stamp - self.start < 1.0:
            self.standstill_frames += 1
            self.standstill_usable += int(self.lane_usable)
        if self.video is not None and self.start is not None:
            self.record_image()

    def update_map_guidance(self, msg, dt):
        stamp = self.image_stamp_ns * 1e-9
        sample = next((sample for sample in reversed(self.map_samples) if sample[0] <= stamp), None)
        reference = paint = self.map_age = None
        limit = speed = 0.0
        if sample is not None and sample[2] is not None and self.image_error is None:
            delivery, reference, delay, limit, speed = sample
            self.map_age = stamp - delivery + delay
            if self.map_age <= 0.15 and reference is not None:
                paint, _, _ = self.extractor.extract(image_to_bgr(msg))
            else:
                reference = None
        decision = self.guidance.update(stamp, reference, self.est, paint, speed)
        self.map_status = decision.status
        self.map_status_counts[decision.status] += 1
        self.map_source_counts[decision.source] += 1
        self.map_speed = limit * decision.speed_scale
        if decision.angle is None:
            self.guidance_filter.reset()
            self.map_command = None
        else:
            self.map_command = self.guidance_filter.update(decision.angle, dt)

    def update_sensor_course(self, msg, dt):
        stamp = self.image_stamp_ns * 1e-9
        cutoff = stamp - self.test.map_pose_latency_s
        fix = next((sample for sampled_at, sample in reversed(self.sensor_fixes)
                    if sampled_at <= cutoff), None)
        speed = next((sample for sample in reversed(self.sensor_speeds) if sample[0] <= stamp), None)
        headings = tuple(sample for sample in self.sensor_headings if sample[0] <= stamp)
        paint = self.extractor.extract(image_to_bgr(msg))[0] if self.image_error is None else None
        decision = self.sensor_course.update(stamp, fix, headings, speed, self.est, paint,
                                             speed_history=self.sensor_speeds)
        self.map_status = decision.status
        self.map_status_counts[decision.status] += 1
        self.map_source_counts[decision.source] += 1
        self.map_age = None if fix is None else stamp - fix[0]
        self.map_station = decision.station_m
        match = self.sensor_course.matcher.matched_pose
        self.map_speed = float(self.sensor_speed_profile[match[0]]) * decision.speed_scale if match is not None else 0.0
        if decision.angle is None:
            self.map_filter.reset()
            self.map_command = None
        else:
            self.map_command = self.map_filter.update(decision.angle, dt)

    def camera_overlay(self):
        route = self.visual_route
        paths = [(route.path, CYAN)] if route is not None and route.path is not None else ()
        overlay = camera_panel(image_to_bgr(self.last_msg), self.cam, self.est, extra_paths=paths)
        if route is not None and route.score is not None:
            label(overlay, [f"Cyan: camera-localized route   Match {route.score:.2f}",
                            f"Planned speed   {route.target_speed:.2f} m/s"], origin=(18, 112))
        return overlay

    def record_image(self, completed=False):
        overlay = self.camera_overlay()
        self.video.write(overlay, self.position, self.distance, self.speed, self.pose_stamp - self.start, completed)

    def save_image(self, name):
        if self.last_msg is not None:
            cv2.imwrite(str(self.test.out / f"{name}.png"), self.camera_overlay())

    def update_scripted_traffic(self, now, elapsed):
        traffic = self.scripted_traffic
        image_time = self.image_stamp_ns * 1e-9
        if image_time >= self.start and image_time - self.last_traffic_image >= 1.0 / 6:
            sample = next((item for item in reversed(self.traffic_poses) if item[0] <= image_time), None)
            if sample is not None and 0 <= image_time - sample[0] <= 0.15:
                _, car, station = sample
                detections = self.traffic_scene.detections(
                    self.traffic_camera, car, image_time - self.start, station, self.stops_served > 0,
                )
                traffic.observe(image_time - self.start, detections, self.est)
                self.last_traffic_image = image_time
        speed = self.speed if now - self.speed_time <= self.report_timeout else None
        was_served = traffic.sign_served
        # This simulator stays engaged in forward. A separate localization
        # fault still commands a stop, and does not erase measured standstill.
        decision = traffic.update(elapsed, speed, active=True)
        self.stops_served += int(traffic.sign_served and not was_served)
        return decision

    def step(self):
        if self.pose_stamp is None or self.last_msg is None or self.camera_calibrated is None:
            return
        if self.start is None:
            self.start = self.pose_stamp
        elapsed = self.pose_stamp - self.start
        now = time.monotonic()
        fault = self.fault(now, 2)
        front_command = self.front_cmd
        if self.visual_route is not None:
            front_command = self.visual_route.command
            if fault in (None, "no lane"):
                fault = "no camera map match" if front_command is None else None
        elif self.map_reference is not None or self.sensor_course is not None:
            front_command = self.map_command
            if fault in (None, "no lane"):
                fault = self.map_status if front_command is None else None
        if now - self.speed_time > self.report_timeout:
            fault = "stale Gazebo odometry"
        traffic_decision = None
        if self.scripted_traffic is not None:
            traffic_decision = self.update_scripted_traffic(now, elapsed)
        self.max_cross_track = max(self.max_cross_track, abs(self.cross_track))
        if elapsed >= 1.0 and not self.stationary_shot:
            self.save_image("standstill")
            self.stationary_shot = True

        if not self.camera_calibrated:
            self.result = "camera calibration mismatch"
        elif self.strict_body and self.min_corner_clearance < 0:
            self.result = "body corner left the modeled lane"
        elif abs(self.cross_track) >= self.course.lane_width / 2:
            self.result = "rear axle left the reference corridor"
        elif self.distance >= self.test.distance:
            self.result = "target distance reached"
        elif elapsed >= self.test.duration:
            self.result = "simulation duration expired"
        elif elapsed >= 1.0:
            if fault is None:
                self.lane_missing_since = None
            elif self.lane_missing_since is None:
                self.lane_missing_since = elapsed
            elif elapsed - self.lane_missing_since >= 4.0:
                self.result = fault

        cmd = Twist()
        if (elapsed >= 1.0 and fault is None and self.result is None and front_command is not None
                and (traffic_decision is None or not traffic_decision.stop)):
            if self.visual_route is not None:
                cmd.linear.x = self.visual_route.target_speed
            elif self.map_reference is not None or self.sensor_course is not None:
                cmd.linear.x = self.map_speed
            else:
                cmd.linear.x = self.desired_speed
            if traffic_decision is not None and traffic_decision.speed_limit is not None:
                cmd.linear.x = min(cmd.linear.x, traffic_decision.speed_limit)
            cmd.angular.z = cmd.linear.x * math.tan(front_command) / self.pp_cfg.wheelbase
        self.cmd_pub.publish(cmd)
        row = (
            round(elapsed, 3), round(self.course.meters(self.index), 3), round(self.distance, 3),
            *np.round(self.position, 4), round(self.heading, 5), round(self.speed, 3),
            round(self.cross_track, 4), front_command, cmd.linear.x, fault or "",
        )
        if self.map_reference is not None or self.sensor_course is not None:
            row += (self.map_status, self.map_age)
        if self.sensor_course is not None:
            row += (self.map_station,)
        if traffic_decision is not None:
            row += (round(self.corner_clearance, 4), traffic_decision.status, int(traffic_decision.stop),
                    self.stops_served, self.scripted_traffic.crossings_counted)
        self.writer.writerow(row)

    def report(self):
        report = {
            "control_mode": "visual map" if self.visual_route is not None else "lane markings",
            "target_speed_mps": self.desired_speed,
            "steering_controller": "curvature with tracking feedback" if self.visual_route is not None else "pure pursuit",
            "result": self.result,
            "camera_calibration_matches": None if self.camera_calibrated is None else bool(self.camera_calibrated),
            "standstill_frames": self.standstill_frames,
            "standstill_usable": self.standstill_usable,
            "frames": self.frames,
            "usable_frames": self.frames_usable,
            "start_station_m": round(float(self.start_station), 2) if self.index is not None else None,
            "end_station_m": round(float(self.course.meters(self.index)), 2) if self.index is not None else None,
            "progress_m": round(float(self.distance), 2),
            "elapsed_sim_s": round(self.pose_stamp - self.start, 2) if self.start is not None else None,
            "max_rear_axle_cross_track_m": round(self.max_cross_track, 3),
            "min_modeled_body_corner_clearance_m": round(self.min_corner_clearance, 3) if self.index is not None else None,
        }
        if self.visual_route is not None:
            report["minimum_planned_speed_mps"] = round(float(self.visual_route.speed_profile.min()), 3)
            report["visual_map_matched_frames"] = self.visual_matches
            report["max_visual_pose_xy_error_m"] = round(self.visual_max_error, 3)
        elif self.map_reference is not None:
            report.update(control_mode="guarded map", steering_controller="guarded map pure pursuit",
                          passed=self.result == "target distance reached" and self.min_corner_clearance >= 0.0,
                          simulated_pose_position_error_bound_m=self.test.map_position_noise_m,
                          simulated_pose_heading_error_bound_deg=self.test.map_yaw_noise_deg,
                          simulated_pose_delivery_delay_s=self.test.map_pose_latency_s,
                          guidance_frame_counts=dict(self.map_status_counts))
            if self.test.curvature_map:
                report.update(steering_controller="guarded map curvature feedback",
                              steering_preview_s=self.test.steer_preview_s or 0.0,
                              guidance_source_counts=dict(self.map_source_counts))
        elif self.sensor_course is not None:
            report.update(control_mode="sensor map", steering_controller="shared guarded GNSS + heading + camera",
                          passed=self.result == "target distance reached" and self.min_corner_clearance >= 0.0,
                          simulated_pose_position_error_bound_m=self.test.map_position_noise_m,
                          simulated_pose_heading_error_bound_deg=self.test.map_yaw_noise_deg,
                          simulated_pose_delivery_delay_s=self.test.map_pose_latency_s,
                          requested_simulated_gnss_rate_hz=self.test.sensor_fix_hz,
                          guidance_frame_counts=dict(self.map_status_counts),
                          guidance_source_counts=dict(self.map_source_counts))
        else:
            report["minimum_lookahead_m"] = self.pp_cfg.lookahead_min
        if self.scripted_traffic is not None:
            crossings = self.scripted_traffic.crossings_counted
            required_stops = self.test.laps or 1
            report.update(traffic_input="scripted geometry at rendered camera timestamps",
                          stop_sign_holds_completed=self.stops_served,
                          pedestrians_confirmed_clear=crossings,
                          passed=self.result == "target distance reached" and self.min_corner_clearance >= 0.0
                          and self.stops_served >= required_stops and crossings >= 2)
        if self.test.laps is not None:
            report.update(laps_requested=self.test.laps, laps_completed=max(0, int(self.distance / self.course.length)))
        if self.test.reference_path is not None:
            report.update(steering_reference=self.test.reference_path.name,
                          steering_reference_sha256=hashlib.sha256(self.test.reference_path.read_bytes()).hexdigest())
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", type=Path, default=ROOT / "results/simulation")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--surface", choices=("ideal", "photo"), default="photo")
    parser.add_argument("--start-m", type=float, default=0)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--visual-route", action="store_true", help="steer using camera localization on the recorded course map")
    modes.add_argument("--guarded-map", action="store_true", help="test shared map guidance with simulated pose and camera paint")
    modes.add_argument("--sensor-map", action="store_true", help="test the live guarded-course pipeline with synthetic GNSS and heading")
    parser.add_argument("--sensor-fix-hz", type=float, default=10.0, help="GNSS sampling rate for --sensor-map")
    parser.add_argument("--reference-path", type=Path, help="track the supplied photo-course steering targets")
    parser.add_argument("--curvature-map", action="store_true", help="test mapped curvature and tracking-error feedback")
    parser.add_argument("--steer-preview-s", type=float,
                        help="steering response preview for --curvature-map (zero by default)")
    parser.add_argument("--map-position-noise-m", type=float, default=0.0)
    parser.add_argument("--map-yaw-noise-deg", type=float, default=0.0)
    parser.add_argument("--map-pose-latency-s", type=float, default=0.0)
    parser.add_argument("--video", action="store_true", help="save the rendered camera and lane overlay to camera.mp4")
    parser.add_argument("--distance", type=float, default=25)
    parser.add_argument("--laps", type=int, help="complete this many full laps instead of the distance target")
    parser.add_argument("--traffic", action="store_true", help="exercise stop and crossing logic with scripted geometry")
    parser.add_argument("--crossing-gap", type=float, default=8.5, help="seconds between scripted crossing starts")
    parser.add_argument("--speed", type=float, help="top speed in m/s (map mode defaults to 1.2, lane mode to 1.5)")
    parser.add_argument("--lookahead", type=float, help="fixed lookahead for the lane-marking controller, metres")
    parser.add_argument("--duration", type=float, help="maximum simulation time in seconds")
    parser.add_argument("--wall-timeout", type=float, help="maximum real time in seconds")
    args = parser.parse_args()
    for name in ("distance", "speed", "lookahead", "duration", "wall_timeout", "crossing_gap", "sensor_fix_hz"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"{name} must be positive and finite")
    if not math.isfinite(args.start_m):
        parser.error("start-m must be finite")
    if args.laps is not None and args.laps < 1:
        parser.error("laps must be positive")
    if (args.visual_route or args.guarded_map or args.sensor_map) and args.lookahead is not None:
        parser.error("lookahead applies to the lane-marking controller")
    map_error = (args.map_position_noise_m, args.map_yaw_noise_deg, args.map_pose_latency_s)
    if not all(math.isfinite(value) and value >= 0 for value in map_error):
        parser.error("map error and latency must be finite and nonnegative")
    if any(map_error) and not (args.guarded_map or args.sensor_map):
        parser.error("map error and latency apply to --guarded-map or --sensor-map")
    if args.curvature_map and not args.guarded_map:
        parser.error("--curvature-map requires --guarded-map")
    if args.steer_preview_s is not None:
        if not args.curvature_map or not math.isfinite(args.steer_preview_s) or args.steer_preview_s < 0:
            parser.error("--steer-preview-s requires --curvature-map and a finite nonnegative value")
    if args.speed is None:
        args.speed = 1.0 if args.sensor_map else 1.2 if args.visual_route or args.guarded_map else 1.5
    course = Course(args.track, args.surface)
    reference_path = None
    if args.reference_path is not None:
        if not (args.surface == "photo" and (args.visual_route or args.guarded_map)):
            parser.error("--reference-path requires photo and a map steering mode")
        try:
            reference_path = load_reference_path(args.reference_path, course)
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
    if args.laps is not None:
        args.distance = args.laps * course.length
    args.duration = args.duration or max(60, 10 + 2 * args.distance / min(args.speed, 2.6))
    args.wall_timeout = args.wall_timeout or max(120, 3 * args.duration)

    rclpy.init(args=["--ros-args", "-p", "use_sim_time:=true"])
    with (args.out / "trajectory.csv").open("w", newline="") as logfile:
        writer = csv.writer(logfile)
        columns = ("sim_s", "station_m", "progress_m", "x_m", "y_m", "heading_rad", "speed_mps",
                   "cross_track_m", "steer_rad", "target_speed_mps", "fault")
        if args.guarded_map or args.sensor_map:
            columns += ("map_guidance", "pose_age_at_image_s")
        if args.sensor_map:
            columns += ("matched_station_m",)
        if args.traffic:
            columns += ("corner_clearance_m", "traffic_status", "traffic_stop", "sign_stops", "crossings_cleared")
        writer.writerow(columns)
        video = LapVideo(args.out, course) if args.video else None
        node = GazeboLaneTest(args, course, writer, video, reference_path)
        try:
            deadline = time.monotonic() + args.wall_timeout
            while node.result is None and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.2)
            if node.result is None:
                node.result = "wall-clock timeout"
            node.cmd_pub.publish(Twist())
            node.save_image("finish")
            report = node.report()
            if video is not None and report["result"] == "target distance reached" and node.distance >= course.length:
                node.record_image(completed=True)
            summary = json.dumps(report, indent=2)
            (args.out / "summary.json").write_text(summary + "\n", encoding="utf-8")
            print(summary, flush=True)
        finally:
            node.shutdown_safely()
            node.destroy_node()
            rclpy.try_shutdown()
            if video is not None:
                video.close()
    passed = report.get("passed", report["result"] == "target distance reached")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

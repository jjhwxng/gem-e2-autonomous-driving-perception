#!/usr/bin/env python3
"""Camera lane following on the GEM e2 (ROS 2 node).

    camera image -> lane (lane_detector.py) -> front-wheel angle (pure_pursuit.py)
    -> steering-wheel angle -> /pacmod/steering_cmd, with a speed PID on the throttle.

The PACMod handling follows the course starter code
gem_ws/src/vehicle_drivers/gem_gnss_control/gem_gnss_control/pure_pursuit.py
(joystick enable/disable, gear shift with the joystick brake, E2 kick-start,
speed PID, manual override, disable on exit). The GNSS waypoint target is
replaced by the lane the camera sees.

Two modes:
    python3 lane_follow_node.py            look only: NOTHING is sent to the car
    python3 lane_follow_node.py --drive    drives the car once enabled with the joystick
    Add --objects to run the stop-sign and pedestrian behavior in either mode.

Engagement requires matching camera calibration, a valid speed report, and
fresh PACMod reports showing Neutral and no CAN timeouts. Loss of the lane
triggers a controlled stop. A stale or faulted PACMod report triggers
disengagement.
"""

import argparse
from collections import deque
import csv
from dataclasses import replace
import json
import math
import os
import signal as os_signal
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
import scipy.signal
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import CameraInfo, Image, Imu, NavSatFix
from std_msgs.msg import Bool, Float32

from camera_geometry import GroundCamera
from lane_detector import DetectorConfig, LaneTracker, LineExtractor
from lane_view import camera_panel, label, mark_detections, side_by_side, top_panel
from object_detector import ObjectDetector, ObjectWorker, RangeFinder
from pure_pursuit import PurePursuitConfig, SteeringFilter, pure_pursuit
from traffic_control import TrafficControl, TrafficDecision

try:
    from pacmod2_msgs.msg import GlobalCmd, GlobalRpt, PositionWithSpeed, SystemCmdFloat, SystemCmdInt, SystemRptFloat, SystemRptInt, VehicleSpeedRpt
except ImportError:  # workspace not sourced; only the look-only mode can run
    GlobalCmd = None

HERE = Path(__file__).resolve().parent

NEUTRAL, FORWARD = 2, 3  # pacmod2_msgs/SystemCmdInt SHIFT_*
TURN_NONE, TURN_HAZARDS = 1, 3
STAMP_FUTURE_TOLERANCE = 0.05  # seconds of sensor / ROS clock skew

DISENGAGED, ENGAGING, ENGAGED = "DISENGAGED", "ENGAGING", "ENGAGED"


# ---- taken from the starter code (pure_pursuit.py) ---------------------------------------


class PID:
    def __init__(self, kp, ki, kd, wg=None):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.wg = wg
        self.iterm = 0
        self.last_e = 0
        self.last_t = None

    def reset(self):
        self.iterm = 0
        self.last_e = 0
        self.last_t = None

    def get_control(self, t, e):
        if self.last_t is None:
            dt = 0.0
            de = 0.0
        else:
            dt = t - self.last_t
            de = (e - self.last_e) / dt if dt > 0.0 else 0.0
        self.iterm += e * dt
        if self.wg is not None:
            self.iterm = max(min(self.iterm, self.wg), -self.wg)
        self.last_e = e
        self.last_t = t
        return self.kp * e + self.ki * self.iterm + self.kd * de


class OnlineFilter:
    """Low-pass filter of the speed report. Unlike the starter code it starts at
    the first sample instead of at 1.0, so the speed is right from the start."""

    def __init__(self, cutoff, fs, order):
        self.b, self.a = scipy.signal.butter(order, cutoff / (0.5 * fs), btype="low", analog=False)
        self.z = None

    def get_data(self, data):
        if self.z is None:
            self.z = scipy.signal.lfilter_zi(self.b, self.a) * data
        filtered, self.z = scipy.signal.lfilter(self.b, self.a, [data], zi=self.z)
        return float(filtered[0])


def front2steer(f_angle):
    """Front-wheel angle -> steering-wheel angle, both in degrees, left positive."""
    f_angle = max(min(f_angle, 35), -35)
    angle = abs(f_angle)
    steer_angle = -0.1084 * angle**2 + 21.775 * angle
    return round(steer_angle if f_angle >= 0 else -steer_angle, 2)


# -------------------------------------------------------------------------------------------


def image_to_bgr(msg):
    """sensor_msgs/Image -> BGR array, without cv_bridge."""
    enc = msg.encoding
    if enc not in ("bgra8", "bgr8", "rgb8", "rgba8"):
        raise ValueError(f"unsupported image encoding {enc}")
    ch = 4 if enc.endswith("a8") else 3
    data = np.frombuffer(msg.data, np.uint8, count=msg.height * msg.step)
    img = data.reshape(msg.height, msg.step)[:, : msg.width * ch].reshape(msg.height, msg.width, ch)[:, :, :3]
    if enc.startswith("rgb"):
        img = img[:, :, ::-1]
    return np.ascontiguousarray(img)


def header_stamp_ns(msg):
    stamp = msg.header.stamp
    if stamp.sec < 0 or not 0 <= stamp.nanosec < 1_000_000_000:
        return 0
    return stamp.sec * 1_000_000_000 + stamp.nanosec


class Gamepad:
    """Enable/disable buttons, read with pygame exactly like the starter code:
    both buttons pressed = enable, only the first one = disable."""

    def __init__(self, buttons):
        import pygame

        self.pygame = pygame
        self.buttons = buttons
        pygame.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() == 0:
            raise RuntimeError("No joystick connected")
        self.joystick = pygame.joystick.Joystick(0)
        self.joystick.init()

    def read(self):
        """1 = enable, 0 = disable, 2 = nothing pressed, None = the joystick cannot be read."""
        try:
            self.pygame.event.pump()
            first = self.joystick.get_button(self.buttons[0])
            second = self.joystick.get_button(self.buttons[1])
        except self.pygame.error:
            return None
        if first and second:
            return 1
        if first and not second:
            return 0
        return 2


class LaneFollower(Node):
    def __init__(self, args):
        super().__init__("lane_follow_node")
        self.args = args
        self.drive = args.drive
        log = self.get_logger()

        calibration = json.loads(Path(args.calibration).read_text())
        self.cam = GroundCamera.load(args.calibration)
        self.cfg = DetectorConfig()
        self.pp_cfg = PurePursuitConfig(wheelbase=calibration["vehicle"]["wheelbase"])
        self.extractor = LineExtractor(self.cam, self.cfg)
        self.tracker = LaneTracker(self.cfg)
        self.smooth = SteeringFilter(self.pp_cfg)
        detector = None
        if args.objects:
            try:
                detector = ObjectDetector(device=args.object_device)
            except Exception as exc:
                raise RuntimeError(f"cannot load YOLOv8n: {exc}") from exc
        self.traffic = TrafficControl(self.cfg.lane_width, args.stop_hold, args.crossings) if args.objects else None
        self.traffic_decision = TrafficDecision()
        self.object_worker = None
        self.object_result = None
        self.last_object_submit = -math.inf

        # Values of gem_gnss_control/config/e2_pp.yaml, except the lower speed.
        self.rate_hz = 20
        self.desired_speed = min(args.speed, 2.6)
        self.course = None
        self.course_decision = None
        self.course_speed_limit = None
        self.course_pose_expires = -math.inf
        self.course_anchor = None
        if args.course_assist:
            from map_preview.field_inputs import FieldCourseCalibration
            from map_preview.guarded_course import GuardedCourse

            settings = FieldCourseCalibration.load(args.course_calibration)
            self.course = GuardedCourse(self.pp_cfg.wheelbase, forward=settings.gnss_forward_m,
                                        left=settings.gnss_left_m, yaw_bias_deg=settings.yaw_bias_deg,
                                        steer_preview_s=settings.steering_preview_s)
            self.course_calibration = settings
            self.desired_speed = min(self.desired_speed, 1.0)
            self.course_profile = self.course.speed_profile(self.desired_speed)
            self.course_fixes = deque(maxlen=100)
            self.course_headings = deque(maxlen=100)
            self.course_speeds = deque(maxlen=100)
        self.max_accel = 0.5
        self.kick_start_accel = 0.3
        self.kick_start_duration = 1.0
        self.kick_start_speed_threshold = 0.10
        self.pid_speed = PID(kp=0.6, ki=0.0, kd=0.1, wg=10.0)
        self.speed_filter = OnlineFilter(cutoff=1.2, fs=30.0, order=4)
        self.steer_speed_limit = 4.0  # rad/s at the steering wheel
        self.max_joy_brake = 0.8
        self.max_stop_brake = 0.7  # brake used to stop, reached after ramp_duration
        self.min_stop_brake = 0.35
        self.ramp_duration = 1.5
        # Added for lane following
        self.image_timeout = 0.5  # maximum age of a camera image, seconds
        self.report_timeout = 0.5  # maximum age of vehicle and joystick brake reports
        self.resume_time = 1.0  # s everything must be fine again before the brake is released
        self.engage_timeout = 2.0  # s to wait for PACMod to report enabled

        # Lane, written by the image callback
        self.image_stamp_ns = None
        self.last_image_time = None
        self.image_timestamp_fault = None
        self.image_error = None
        self.lane_usable = False
        self.est = None
        self.front_cmd = None  # rad at the front wheels, left positive
        self.wheel_cmd = 0.0  # rad at the steering wheel
        self.frames = 0
        self.frames_usable = 0
        self.proc_ms = []
        self.compare = []  # (commanded, measured) steering-wheel angle while moving, degrees

        # Vehicle, written by the report callbacks
        self.report_stamps_ns = {}
        self.speed = 0.0
        self.raw_speed = None
        self.speed_time = None
        self.pacmod_enabled = False
        self.pacmod_enable_time = None
        self.global_enabled = False
        self.override_active = False
        self.global_report_time = None
        self.can_timeout_fault = None
        self.current_gear = NEUTRAL
        self.shift_report_time = None
        self.current_brake = 0.0
        self.brake_report_time = None
        self.joy_brake = 0.0
        self.joy_brake_time = None
        self.steer_rpt = None  # rad at the steering wheel

        # Control state
        self.state = DISENGAGED
        self.status = "look only" if not self.drive else "press both enable buttons on the joystick"
        self.engage_since = 0.0
        self.disable_ticks = 0
        self.combo_before = False
        self.stop_since = None
        self.clear_since = None
        self.kick_start_end_time = None
        self.accel_out = 0.0
        self.brake_out = 0.0
        self.last_print = 0.0

        self.image_sub = None
        self.info_sub = None
        self.camera_calibrated = None
        # Live actuator commands always age against the system ROS clock. The
        # node clock can follow a bag or simulator in display mode.
        self.sensor_clock = Clock(clock_type=ClockType.SYSTEM_TIME) if self.drive else self.get_clock()
        self.watchdog_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(1.0, self.find_camera, clock=self.watchdog_clock)
        if self.args.course_assist:
            self.create_subscription(NavSatFix, "/navsatfix", self.on_course_fix, qos_profile_sensor_data)
            self.create_subscription(Imu, "/imu", self.on_course_imu, qos_profile_sensor_data)
            log.info("COURSE ASSIST: GNSS/IMU, measured speed and observed paint are required")

        if GlobalCmd is None:
            if self.drive:
                raise RuntimeError("pacmod2_msgs not found: source ~/gem_ws/install/setup.bash first")
            log.warn("pacmod2_msgs not found (workspace not sourced): speed and steering wheel angle will not be shown")
        else:
            self.create_subscription(Bool, "/pacmod/enabled", self.on_enabled, 10)
            self.create_subscription(VehicleSpeedRpt, "/pacmod/vehicle_speed_rpt", self.on_speed, 10)
            self.create_subscription(SystemRptFloat, "/pacmod/brake_rpt", self.on_brake_rpt, 10)
            self.create_subscription(SystemRptInt, "/pacmod/shift_rpt", self.on_shift_rpt, 10)
            self.create_subscription(SystemRptFloat, "/pacmod/steering_rpt", self.on_steering_rpt, 10)
            self.create_subscription(GlobalRpt, "/pacmod/global_rpt", self.on_global_rpt, 10)
        self.create_subscription(Float32, "/joystick/brake_value", self.on_joy_brake, 10)

        self.gamepad = None
        if self.drive:
            self.gamepad = Gamepad(args.enable_buttons)
            self.global_pub = self.create_publisher(GlobalCmd, "/pacmod/global_cmd", 10)
            self.gear_pub = self.create_publisher(SystemCmdInt, "/pacmod/shift_cmd", 10)
            self.brake_pub = self.create_publisher(SystemCmdFloat, "/pacmod/brake_cmd", 10)
            self.accel_pub = self.create_publisher(SystemCmdFloat, "/pacmod/accel_cmd", 10)
            self.turn_pub = self.create_publisher(SystemCmdInt, "/pacmod/turn_cmd", 10)
            self.steer_pub = self.create_publisher(PositionWithSpeed, "/pacmod/steering_cmd", 10)
            log.warn(f"DRIVE MODE: commands go to /pacmod once enabled with the joystick. Target speed {self.desired_speed:.1f} m/s")
        else:
            log.info("LOOK-ONLY MODE: nothing is sent to the car")

        # The OpenCV window + dual panels is the largest FPS cost on the car PC.
        # Drive mode defaults to no window; look-only keeps the window unless --no-window.
        self.window = bool(args.window) if args.drive else (not args.no_window)
        if args.no_window:
            self.window = False
        if self.window and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            # Without a screen some OpenCV builds end the whole program when a window is opened.
            self.window = False
            log.warn("no screen in this terminal (DISPLAY is not set): running without the picture window")
        if self.drive and not self.window:
            log.info("drive mode: picture window off for FPS (pass --window if you need it)")
        self.log_file = None
        self.log_writer = None
        if args.log_dir:
            folder = Path(args.log_dir).expanduser()
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"lane_follow_{datetime.now():%Y%m%d_%H%M%S}.csv"
            self.log_file = open(path, "w", newline="")
            self.log_writer = csv.writer(self.log_file)
            self.log_writer.writerow(
                [
                    "time", "image_stamp", "mode", "state", "status", "lane_seen", "lane_held", "left_line", "right_line",
                    "lane_offset", "lane_heading_deg", "lane_curvature", "pp_steer_deg", "steer_command_deg",
                    "wheel_command_deg", "wheel_measured_deg", "speed", "accel_cmd", "brake_cmd", "joy_brake", "gear",
                    "pacmod_enabled", "proc_ms", "traffic_status", "stop_sign_m", "crossings_cleared", "yolo_age_ms", "speed_raw",
                    "course_status", "course_station_m", "course_speed_limit_mps",
                ]
            )
            log.info(f"log file: {path}")

        if detector is not None:
            self.object_worker = ObjectWorker(detector, RangeFinder(self.cam, sign_width=args.sign_width))
            log.info(f"YOLO enabled at up to {args.object_rate:g} Hz, holding for {args.crossings} pedestrian crossings")
        self.timer = self.create_timer(1.0 / self.rate_hz, self.control_loop, clock=self.watchdog_clock)

    # ---- camera ---------------------------------------------------------------------------
    def find_camera(self):
        """Subscribes to the camera once it is publishing, with the reliability it offers."""
        if self.image_sub is not None:
            return
        topic = self.args.image_topic
        publishers = self.get_publishers_info_by_topic(topic)
        if not publishers:
            self.get_logger().info(f"waiting for the camera topic {topic}")
            return
        reliable = all(p.qos_profile.reliability == ReliabilityPolicy.RELIABLE for p in publishers)
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,  # always the newest image; older ones are dropped
            reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT,
        )
        self.image_sub = self.create_subscription(Image, topic, self.on_image, qos)
        info_topic = topic.rsplit("/", 1)[0] + "/camera_info"
        info_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.info_sub = self.create_subscription(CameraInfo, info_topic, self.on_camera_info, info_qos)
        self.get_logger().info(f"camera found: {topic} ({'reliable' if reliable else 'best effort'})")

    def on_camera_info(self, msg):
        cam = self.cam
        live = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])
        saved = (cam.fx, cam.fy, cam.cx, cam.cy)
        worst = max(abs(a - b) for a, b in zip(live, saved))
        calibrated = bool((msg.width, msg.height) == (cam.width, cam.height)
                          and all(map(math.isfinite, live)) and worst <= 3.0)
        if calibrated == self.camera_calibrated:
            return
        self.camera_calibrated = calibrated
        if self.drive:
            # Wait for a fresh lane fit whenever the camera calibration changes.
            self.tracker.reset()
            self.smooth.reset()
            self.lane_usable = False
            self.front_cmd = None
        if not calibrated:
            if self.traffic is not None:
                self.traffic.invalidate()
            self.get_logger().error(
                f"camera_info differs from calibration.json: live {msg.width}x{msg.height} fx,fy,cx,cy = "
                + ", ".join(f"{v:.1f}" for v in live)
                + f"; calibrated {cam.width}x{cam.height} "
                + ", ".join(f"{v:.1f}" for v in saved)
                + ". Distances on the road will be wrong."
            )
        else:
            self.get_logger().info(f"camera_info matches calibration.json (largest difference {worst:.2f} px)")

    def sensor_age(self, stamp_ns):
        return (self.sensor_clock.now().nanoseconds - stamp_ns) * 1e-9

    def on_image(self, msg):
        received = time.monotonic()
        stamp_ns = header_stamp_ns(msg)
        age = self.sensor_age(stamp_ns)
        if stamp_ns == 0:
            self.image_timestamp_fault = "camera timestamp invalid"
        elif age < -STAMP_FUTURE_TOLERANCE:
            self.image_timestamp_fault = "camera timestamp in the future"
        elif age > self.image_timeout:
            self.image_timestamp_fault = "camera image stale at receipt"
        else:
            self.image_timestamp_fault = None
        if self.image_timestamp_fault is not None:
            self.get_logger().warn(f"{self.image_timestamp_fault} (capture age {age:.3f} s)", throttle_duration_sec=2.0)
            return

        dt = None if self.image_stamp_ns is None else (stamp_ns - self.image_stamp_ns) * 1e-9
        if dt is not None and dt <= 0.0:
            return  # the same image again, or an older one
        capture_time = received - max(0.0, age)
        self.image_stamp_ns = stamp_ns
        self.last_image_time = capture_time
        tic = time.perf_counter()
        steer = target = None
        mask = top = img = None
        route_traffic = None
        try:
            if (msg.width, msg.height) != (self.cam.width, self.cam.height):
                raise ValueError(f"image is {msg.width}x{msg.height}, calibration is for {self.cam.width}x{self.cam.height}")
            img = image_to_bgr(msg)
            if dt is not None and dt > 1.0:
                self.tracker.reset()  # the camera paused; the old lane says nothing about this image
                dt = None
            points, mask, top = self.extractor.extract(img)
            est = self.tracker.update(points, dt)
            if self.args.course_assist:
                steer, route_traffic = self.update_course(stamp_ns * 1e-9, capture_time, est, points, top=top)
            elif est.usable:
                steer, target, _ = pure_pursuit(est.path(length=14.0, step=0.1), self.lookahead_speed(received), self.pp_cfg)
            self.image_error = None
        except Exception as e:  # a bad image must never stop the node: treat it as "no lane"
            est = None
            self.image_error = str(e)
            self.get_logger().error(f"image not usable: {e}", throttle_duration_sec=2.0)
        if self.object_worker is not None and img is not None and received - self.last_object_submit >= 1 / self.args.object_rate:
            # The worker preserves this capture time in its result, so queueing
            # and inference both count against the traffic freshness deadline.
            self.object_worker.submit(img, capture_time, route_traffic if route_traffic is not None else est)
            self.last_object_submit = received
        self.est = est
        self.lane_usable = steer is not None
        # After a pause the command moves on gradually instead of jumping.
        command = self.smooth.update(steer, 0.1 if dt is None and self.smooth.value is not None else dt)
        self.front_cmd = command
        if command is not None:
            self.wheel_cmd = math.radians(front2steer(math.degrees(command)))
        ms = 1000.0 * (time.perf_counter() - tic)
        self.frames += 1
        self.frames_usable += int(self.lane_usable)
        self.proc_ms.append(ms)
        if command is not None and self.steer_rpt is not None and self.speed > 0.5:
            self.compare.append((math.degrees(self.wheel_cmd), math.degrees(self.steer_rpt)))
        self.write_log(received, stamp_ns * 1e-9, est, steer, ms)
        # Draw at most every 5th frame; building the dual panel is expensive.
        if self.window and img is not None and self.frames % 5 == 0:
            self.show_safely(img, est, mask, top, target)

    def lookahead_speed(self, now):
        """Measured speed for the lookahead distance; the target speed when there is no report."""
        if self.speed_time is not None and now - self.speed_time < self.report_timeout:
            return max(self.speed, 0.0)
        return self.desired_speed

    def update_course(self, stamp, capture_time, lane, points, *, top=None):
        from map_lane_assist import in_vehicle_frame
        from map_preview.field_inputs import CourseTrafficContext
        from map_preview.preview import MAX_AGE, sample_at

        fix_entry = sample_at(self.course_fixes, stamp)
        fix = fix_entry[1] if fix_entry is not None else None
        speed = sample_at(self.course_speeds, stamp)
        heading = sample_at(self.course_headings, stamp)
        previous_match = self.course.matcher.last_match
        weak_paint = (self.extractor, top) if (self.args.recover_weak_paint and top is not None
                                               and self.camera_calibrated is True) else None
        decision = self.course.update(stamp, fix, self.course_headings, speed, lane, points,
                                      speed_history=self.course_speeds, weak_paint=weak_paint)
        self.course_speed_limit = None
        self.course_pose_expires = -math.inf
        if decision.pose_ready and self.course_anchor is not None:
            previous_stamp, previous_station = self.course_anchor
            length = self.course.matcher.length
            delta = (decision.station_m - previous_station + length / 2) % length - length / 2
            if not -0.65 <= delta <= 1.0 + min(1.5, stamp - previous_stamp) * self.desired_speed:
                self.course.matcher.last_match = previous_match
                self.course.guidance.reset()
                self.course.paint.history.clear()
                decision = replace(decision, status="course station jump", angle=None, speed_scale=0, pose_ready=False)
        if decision.pose_ready and (self.course_fixes[-1][1] is None or self.course_headings[-1][1] is None):
            decision = replace(decision, status="course sensor reported invalid data", angle=None, speed_scale=0, pose_ready=False)
        self.course_decision = decision
        if decision.angle is None or decision.speed_scale <= 0:
            return None, None

        index, position, yaw = self.course.matcher.matched_pose
        self.course_anchor = (stamp, float(self.course.matcher.station[index]))
        self.course_speed_limit = float(self.course_profile[index]) * decision.speed_scale
        # Speed must be synchronized at exposure, then checked separately for
        # freshness when commanding motion. A newer wheel report can arrive in
        # the time it takes for the captured image to reach us.
        deadline = min(fix[0], heading[0]) + MAX_AGE
        self.course_pose_expires = capture_time + deadline - stamp
        # Use the baseline lane center for additional traffic occupancy checks.
        # Steering targets can be offset inside that lane to increase body clearance.
        course = self.course.matcher
        count = math.ceil((TrafficControl.pedestrian_tracking_range + 2) * len(course.route) / course.length)
        indices = (index + np.arange(-3, count + 1)) % len(course.route)
        path = in_vehicle_frame(course.route[indices], position, yaw)
        context = CourseTrafficContext(lane, path, max(0.3, 2 * fix[3]))
        return decision.angle, context

    def accept_course_stamp(self, msg, samples):
        from map_preview.preview import MAX_AGE

        stamp_ns = header_stamp_ns(msg)
        if not stamp_ns or not -STAMP_FUTURE_TOLERANCE <= self.sensor_age(stamp_ns) <= MAX_AGE:
            return None
        stamp = stamp_ns * 1e-9
        return stamp if not samples or stamp > samples[-1][0] else None

    def on_course_fix(self, msg):
        from map_preview.preview import fix_sample

        stamp = self.accept_course_stamp(msg, self.course_fixes)
        if stamp is None:
            return
        fix = None
        if msg.header.frame_id == self.course_calibration.fix_frame_id:
            covariance = msg.position_covariance if msg.position_covariance_type else None
            fix = fix_sample(stamp, msg.status.status, msg.latitude, msg.longitude, covariance)
            if fix is not None and fix[3] is None:
                fix = None
        self.course_fixes.append((stamp, fix))
        if fix is None:
            self.course_pose_expires = -math.inf
            self.course.reset()

    def on_course_imu(self, msg):
        from map_preview.preview import compass_yaw

        stamp = self.accept_course_stamp(msg, self.course_headings)
        if stamp is None:
            return
        orientation = msg.orientation
        yaw = None
        yaw_variance = msg.orientation_covariance[8]
        # The guarded steering estimate perturbs heading by up to three degrees.
        yaw_is_bounded = msg.orientation_covariance[0] != -1 and 0 < yaw_variance <= math.radians(1.5) ** 2
        if msg.header.frame_id == self.course_calibration.imu_frame_id and yaw_is_bounded:
            yaw = compass_yaw((orientation.x, orientation.y, orientation.z, orientation.w))
        self.course_headings.append((stamp, yaw))
        if yaw is None:
            self.course_pose_expires = -math.inf
            self.course.reset()

    def show(self, img, est, mask, top, target):
        camera = camera_panel(img, self.cam, est)
        result = self.object_result
        if result is not None and time.monotonic() - result.received <= 0.4:
            mark_detections(camera, result.detections, scale=1.5)
        view = side_by_side(camera, top_panel(self.extractor, top, mask, est, target=target))
        mode = f"{self.state}: {self.status}" if self.drive else "LOOK ONLY - nothing is sent to the car"
        text = [mode]
        if self.front_cmd is not None:
            line = f"steering wheel command {math.degrees(self.wheel_cmd):+6.0f} deg  (front wheels {math.degrees(self.front_cmd):+5.1f} deg)"
            if self.steer_rpt is not None:
                line += f"   measured {math.degrees(self.steer_rpt):+6.0f} deg"
            text.append(line)
        if self.course_decision is not None and self.course_decision.status == "recovered mapped edge":
            lane_label = "recovered mapped edge"
        else:
            lane_label = "lane seen" if est is not None and est.ok else "lane held" if self.lane_usable else "NO LANE"
        text.append(lane_label + f"   speed {self.speed:.2f} m/s")
        if self.traffic is not None:
            text.append(self.traffic_decision.status)
        label(view, text)
        cv2.imshow("lane following", view)
        cv2.waitKey(1)

    def show_safely(self, img, est, mask, top, target):
        """The picture is only for watching: whatever goes wrong with it must not stop the driving."""
        try:
            self.show(img, est, mask, top, target)
        except Exception as e:
            self.window = False
            reason = (str(e).strip().splitlines() or [type(e).__name__])[0]
            self.get_logger().warn(f"the picture window does not work, continuing without it ({reason})")

    def write_log(self, now, stamp, est, steer, ms):
        if self.log_writer is None:
            return
        usable = est is not None and est.usable
        sign = self.traffic.sign_distance if self.traffic is not None else None
        decision = self.course_decision
        row = [
            f"{now:.3f}", f"{stamp:.3f}", "drive" if self.drive else "look", self.state, self.status,
            int(est is not None and est.ok), int(usable and not est.ok),
            int(est is not None and est.left > 0), int(est is not None and est.right > 0),
            f"{est.d:.3f}" if usable else "", f"{math.degrees(est.psi):.2f}" if usable else "", f"{est.kappa:.4f}" if usable else "",
            f"{math.degrees(steer):.2f}" if steer is not None else "",
            f"{math.degrees(self.front_cmd):.2f}" if self.front_cmd is not None else "",
            f"{math.degrees(self.wheel_cmd):.1f}" if self.front_cmd is not None else "",
            f"{math.degrees(self.steer_rpt):.1f}" if self.steer_rpt is not None else "",
            f"{self.speed:.3f}", f"{self.accel_out:.3f}", f"{self.brake_out:.3f}", f"{self.joy_brake:.3f}",
            self.current_gear, int(self.pacmod_enabled), f"{ms:.1f}",
            self.traffic_decision.status if self.traffic is not None else "",
            f"{sign:.2f}" if sign is not None else "",
            self.traffic.crossings_counted if self.traffic is not None else "",
            f"{1000 * (now - self.object_result.received):.0f}" if self.object_result is not None else "",
            f"{self.raw_speed:.3f}" if self.raw_speed is not None and self.speed_time is not None and now - self.speed_time <= self.report_timeout else "",
            decision.status if decision is not None else "",
            f"{decision.station_m:.3f}" if decision is not None and decision.station_m is not None else "",
            f"{self.course_speed_limit:.3f}" if self.course_speed_limit is not None else "",
        ]
        try:
            self.log_writer.writerow(row)
        except (OSError, ValueError) as e:  # disk full, file gone: the log is not worth stopping for
            self.log_writer = None
            self.get_logger().warn(f"cannot write the log file, continuing without it ({e})")

    # ---- vehicle reports ------------------------------------------------------------------
    def on_enabled(self, msg):
        self.pacmod_enabled = msg.data
        self.pacmod_enable_time = time.monotonic()

    def accept_report(self, name, msg):
        received = time.monotonic()
        stamp_ns = header_stamp_ns(msg)
        if stamp_ns <= self.report_stamps_ns.get(name, 0):
            return None
        age = self.sensor_age(stamp_ns)
        if not -STAMP_FUTURE_TOLERANCE <= age <= self.report_timeout:
            return None
        self.report_stamps_ns[name] = stamp_ns
        return received - max(0.0, age)

    def on_speed(self, msg):
        reported = self.accept_report("speed", msg)
        if reported is None:
            return
        speed = float(msg.vehicle_speed)
        self.raw_speed = speed if msg.vehicle_speed_valid and math.isfinite(speed) else None
        if self.args.course_assist:
            self.course_speeds.append((header_stamp_ns(msg) * 1e-9, self.raw_speed))
        if self.raw_speed is None:
            self.speed_time = None
            return
        self.speed = self.speed_filter.get_data(speed)
        self.speed_time = reported

    def on_brake_rpt(self, msg):
        reported = self.accept_report("brake", msg)
        if reported is None:
            return
        self.current_brake = msg.output
        self.brake_report_time = reported if math.isfinite(msg.output) else None

    def on_shift_rpt(self, msg):
        reported = self.accept_report("shift", msg)
        if reported is None:
            return
        self.current_gear = msg.output
        self.shift_report_time = reported

    def on_steering_rpt(self, msg):
        self.steer_rpt = msg.output

    def on_global_rpt(self, msg):
        reported = self.accept_report("global", msg)
        if reported is None:
            return
        self.global_report_time = reported
        self.global_enabled = msg.enabled
        timeout_flags = ("veh_can_timeout", "str_can_timeout", "brk_can_timeout", "usr_can_timeout")
        active_flags = [name for name in timeout_flags if getattr(msg, name)]
        self.can_timeout_fault = f"PACMod CAN timeout ({', '.join(active_flags)})" if active_flags else None
        self.override_active = msg.override_active
        if self.drive and self.state == ENGAGED and msg.override_active:
            # The operator took the steering wheel, brake or accelerator.
            self.disengage("manual override")

    def on_joy_brake(self, msg):
        if 0.0 <= msg.data <= 1.0:
            self.joy_brake = msg.data
            self.joy_brake_time = time.monotonic()
        else:
            self.joy_brake_time = None

    # ---- control --------------------------------------------------------------------------
    def update_traffic(self, now):
        for result in self.object_worker.drain():
            self.object_result = result
            if result.error is not None:
                self.traffic.invalidate()
                self.get_logger().error(f"YOLO inference failed: {result.error}", throttle_duration_sec=2.0)
            elif self.camera_calibrated is not False and now - result.received <= self.traffic.result_timeout:
                self.traffic.observe(result.received, result.detections, result.lane)
        speed = self.raw_speed if self.speed_time is not None and now - self.speed_time <= self.report_timeout else None
        active = not self.drive or (self.state == ENGAGED and self.current_gear == FORWARD)
        self.traffic_decision = self.traffic.update(now, speed, active=active)

    def pacmod_fault(self, now):
        if self.can_timeout_fault is not None:
            return self.can_timeout_fault
        if self.global_report_time is None or now - self.global_report_time > self.report_timeout:
            return "no fresh PACMod global report"
        if self.pacmod_enable_time is None or now - self.pacmod_enable_time > self.report_timeout:
            return "no fresh PACMod enabled report"
        if self.shift_report_time is None or now - self.shift_report_time > self.report_timeout:
            return "no fresh PACMod shift report"
        return None

    def drive_input_fault(self, now):
        if self.camera_calibrated is None:
            return "waiting for camera calibration"
        if not self.camera_calibrated:
            return "camera calibration mismatch"
        if self.speed_time is None or now - self.speed_time > self.report_timeout:
            return "no valid speed report"
        if self.brake_report_time is None or now - self.brake_report_time > self.report_timeout:
            return "no fresh PACMod brake report"
        if self.joy_brake_time is None or now - self.joy_brake_time > self.report_timeout:
            return "no fresh joystick brake report"
        return None

    def fault(self, now, joy):
        """Reason the car must not drive right now, or None."""
        if self.drive:
            input_fault = self.drive_input_fault(now)
            if input_fault is not None:
                return input_fault
            if joy is None:
                return "joystick cannot be read"
        elif self.camera_calibrated is False:
            return "camera calibration mismatch"
        if self.image_stamp_ns is None:
            return self.image_timestamp_fault or "no camera image"
        capture_age = self.sensor_age(self.image_stamp_ns)
        ros_age_ok = -STAMP_FUTURE_TOLERANCE <= capture_age <= self.image_timeout
        if not ros_age_ok or now - self.last_image_time > self.image_timeout:
            return self.image_timestamp_fault or "no fresh camera image"
        if self.image_error is not None:
            return "camera image not usable"
        if self.args.course_assist:
            if self.course_decision is None:
                return "course assist waiting for synchronized sensors"
            if not self.lane_usable:
                return f"course assist: {self.course_decision.status}"
            if now > self.course_pose_expires:
                return "course assist pose evidence expired"
            from map_preview.preview import PAIR_TOLERANCE

            if self.speed_time is None or now - self.speed_time > PAIR_TOLERANCE:
                return "course assist speed evidence expired"
        if not self.lane_usable:
            return "no lane"
        if self.traffic is not None and self.traffic_decision.stop:
            return self.traffic_decision.status
        return None

    def control_loop(self):
        now = time.monotonic()
        joy = self.gamepad.read() if self.gamepad is not None else 2
        if self.traffic is not None:
            self.update_traffic(now)
        fault = self.fault(now, joy)
        if not self.drive:
            self.status = fault or (self.traffic_decision.status if self.traffic_decision.speed_limit is not None else "lane ok")
            self.print_status(now)
            return

        combo = joy == 1
        pressed = combo and not self.combo_before  # the buttons must be pressed anew for every enable
        self.combo_before = combo
        input_fault = self.drive_input_fault(now)
        pacmod_fault = self.pacmod_fault(now)

        if self.state != DISENGAGED:
            if joy == 0:
                self.disengage("joystick disable")
            elif pacmod_fault is not None:
                self.disengage(pacmod_fault)
            elif self.state == ENGAGED and self.override_active:
                self.disengage("manual override")
            elif self.state == ENGAGED and self.pacmod_enabled != self.global_enabled:
                self.disengage("PACMod enabled reports disagree")
            elif self.state == ENGAGED and not self.pacmod_enabled:
                self.disengage("PACMod reports disabled")
            elif self.state == ENGAGING and self.current_gear != NEUTRAL:
                self.disengage("PACMod no longer reports Neutral")
            elif self.state == ENGAGING and joy is None:
                self.disengage("joystick cannot be read")
            elif self.state == ENGAGING and input_fault is not None:
                self.disengage(input_fault)
            elif self.state == ENGAGING and now - self.engage_since > self.engage_timeout:
                self.disengage("PACMod did not enable (driver running? emergency stop released?)")

        if self.state == DISENGAGED:
            if self.disable_ticks > 0:
                self.disable_ticks -= 1
                self.send_disable()
            if pressed:
                if pacmod_fault is not None:
                    self.get_logger().warn(f"not enabling: {pacmod_fault}")
                elif self.pacmod_enabled != self.global_enabled:
                    self.get_logger().warn("not enabling: PACMod enabled reports disagree")
                elif self.pacmod_enabled:
                    self.get_logger().warn("PACMod is already enabled by another program - not taking over")
                elif self.current_gear != NEUTRAL:
                    self.get_logger().warn("not enabling: PACMod does not report Neutral")
                elif input_fault is not None:
                    self.get_logger().warn(f"not enabling: {input_fault}")
                elif abs(self.raw_speed) > 0.3:
                    self.get_logger().warn(f"not enabling while the car is moving ({self.raw_speed:.1f} m/s): stop first")
                else:
                    self.state = ENGAGING
                    self.engage_since = now
                    self.disable_ticks = 0
                    self.stop_since = None
                    self.clear_since = None
                    self.kick_start_end_time = None
                    self.pid_speed.reset()
                    self.get_logger().warn("Joystick enable pressed, enabling PACMod")

        if self.state == ENGAGING:
            # Same messages as the starter code sends when the joystick enables.
            self.status = "enabling PACMod"
            self.publish_global(True, clear_override=True)
            self.publish_longitudinal(0.0, self.joy_brake_cmd())
            self.turn_pub.publish(SystemCmdInt(command=TURN_HAZARDS))
            # The two ROS topics may arrive in either order during engagement.
            # Wait for both to confirm before permitting steering or shifting.
            if self.pacmod_enabled and self.global_enabled and not self.override_active:
                self.state = ENGAGED
                self.get_logger().warn("PACMod enabled. Press the joystick brake above 50% to shift to FORWARD.")

        if self.state == ENGAGED:
            self.drive_step(now, fault)

        self.print_status(now)

    def drive_step(self, now, fault):
        # Keep a fresh lane command while approaching a traffic stop. Sensor
        # faults brake without republishing an obsolete steering command.
        traffic_stop = self.traffic_decision.stop and fault == self.traffic_decision.status
        if self.front_cmd is not None and (fault is None or traffic_stop):
            self.steer_pub.publish(PositionWithSpeed(angular_position=self.wheel_cmd, angular_velocity_limit=self.steer_speed_limit))

        # Stop while something is wrong; release once all has been fine again for resume_time.
        if fault is not None:
            if self.stop_since is None:
                self.stop_since = now
                self.get_logger().warn(f"STOPPING: {fault}")
            self.clear_since = None
        elif self.stop_since is not None:
            if self.clear_since is None:
                self.clear_since = now
            if now - self.clear_since >= self.resume_time:
                self.stop_since = None
                self.clear_since = None
                self.get_logger().warn("all fine again, releasing the brake")
        auto_brake = 0.0
        if self.stop_since is not None:
            ramp_brake = self.max_stop_brake * (now - self.stop_since) / self.ramp_duration
            auto_brake = max(self.min_stop_brake, min(self.max_stop_brake, ramp_brake))

        joy_brake = self.joy_brake_cmd()
        in_forward = self.current_gear == FORWARD
        if self.current_gear == NEUTRAL and self.stop_since is None:
            # No shift while stopped for a fault or confirming recovery. Both
            # brake reports must be fresh (checked by fault()) and above 50%.
            if self.joy_brake > 0.5 and 0.5 < self.current_brake <= 1.0:
                self.gear_pub.publish(SystemCmdInt(command=FORWARD))

        accel = 0.0
        controlling_speed = False
        if self.stop_since is not None:
            self.status = f"STOPPED: {fault}" if fault else "waiting to resume"
        elif not in_forward:
            self.status = "press the joystick brake above 50% to shift to FORWARD"
        elif joy_brake > 0.05:
            self.status = "joystick brake pressed"
        else:
            traffic_limit = self.traffic_decision.speed_limit
            limits = [limit for limit in (traffic_limit, self.course_speed_limit) if limit is not None]
            target_speed = min(self.desired_speed, *limits) if limits else self.desired_speed
            if limits and self.speed > target_speed + 0.15:
                self.status = "slowing for stop sign" if target_speed == traffic_limit else "slowing for mapped curve"
                auto_brake = 0.15
            else:
                self.status = self.traffic_decision.status if traffic_limit is not None else "following the lane"
                accel = self.speed_control(now, target_speed)
                controlling_speed = True
        if not controlling_speed:
            # No throttle against a brake; the kick-start and the PID start afresh afterwards.
            self.kick_start_end_time = None
            self.pid_speed.reset()

        self.publish_longitudinal(accel, max(joy_brake, auto_brake))
        self.publish_global(True, clear_override=False)

    def speed_control(self, now, target_speed):
        """Throttle from the starter code: PID on the speed, with the E2 kick-start."""
        speed_error = target_speed - self.speed
        if abs(speed_error) < 0.05:
            speed_error = 0.0
        pid_throttle_cmd = self.pid_speed.get_control(now, speed_error)
        pid_throttle_cmd = max(0.0, min(pid_throttle_cmd, self.max_accel))
        if self.speed >= self.kick_start_speed_threshold:
            self.kick_start_end_time = None
            return pid_throttle_cmd

        # Hold the E2 startup throttle once. Keep the expired deadline so the
        # PID can take over even when speed is still below the threshold.
        if self.kick_start_end_time is None:
            self.kick_start_end_time = now + self.kick_start_duration
            self.get_logger().info(f"Kick-start: holding accel={self.kick_start_accel:.2f} for up to {self.kick_start_duration:.1f}s")
        if now < self.kick_start_end_time:
            return self.kick_start_accel
        return pid_throttle_cmd

    def joy_brake_cmd(self):
        return max(0.0, min(self.joy_brake, self.max_joy_brake))

    def publish_global(self, enable, clear_override):
        self.global_pub.publish(GlobalCmd(enable=enable, clear_override=clear_override, ignore_override=False))

    def publish_longitudinal(self, accel, brake):
        self.accel_out = max(0.0, min(float(accel), self.max_accel))  # never negative: the CAN value is unsigned
        self.brake_out = max(0.0, min(float(brake), 1.0))
        self.accel_pub.publish(SystemCmdFloat(command=self.accel_out))
        self.brake_pub.publish(SystemCmdFloat(command=self.brake_out))

    def send_disable(self):
        """Throttle off, turn signal off, NEUTRAL, PACMod disabled (order of the starter code)."""
        self.accel_out = 0.0
        self.accel_pub.publish(SystemCmdFloat(command=0.0))
        self.turn_pub.publish(SystemCmdInt(command=TURN_NONE))
        self.gear_pub.publish(SystemCmdInt(command=NEUTRAL))
        self.publish_global(False, clear_override=False)

    def disengage(self, reason):
        if self.state == DISENGAGED:
            return
        self.state = DISENGAGED
        self.status = f"disengaged ({reason}); press both enable buttons to engage again"
        self.stop_since = None
        self.clear_since = None
        self.kick_start_end_time = None
        if self.args.course_assist:
            self.course.reset()
            self.course_anchor = None
            self.course_pose_expires = -math.inf
            self.course_decision = None
        self.send_disable()
        self.disable_ticks = 5  # repeated for the next ticks
        self.get_logger().warn(f"DISENGAGED: {reason}")

    def print_status(self, now):
        if now - self.last_print < 0.5:
            return
        self.last_print = now
        if self.log_writer is not None:
            try:
                self.log_file.flush()
            except (OSError, ValueError) as e:
                self.log_writer = None
                self.get_logger().warn(f"cannot write the log file, continuing without it ({e})")
        steer = f"{math.degrees(self.wheel_cmd):+.0f}" if self.front_cmd is not None else "--"
        measured = f"{math.degrees(self.steer_rpt):+.0f}" if self.steer_rpt is not None else "--"
        mode = self.state if self.drive else "LOOK ONLY"
        self.get_logger().info(
            f"[{mode}] {self.status} | steering wheel cmd {steer} deg, measured {measured} deg | speed {self.speed:.2f} m/s | "
            f"accel {self.accel_out:.2f} brake {self.brake_out:.2f} joystick brake {self.joy_brake:.2f} gear {self.current_gear}"
        )

    # ---- exit -----------------------------------------------------------------------------
    def summary(self):
        lines = [f"{self.frames} camera images processed"]
        if self.frames:
            ms = np.array(self.proc_ms)
            lines.append(f"lane usable in {100.0 * self.frames_usable / self.frames:.1f}% of them")
            lines.append(f"processing time: mean {ms.mean():.1f} ms, 95% below {np.percentile(ms, 95):.1f} ms")
        if len(self.compare) >= 50:
            cmd, real = np.array(self.compare).T
            line = f"steering wheel, computed minus measured while moving ({len(cmd)} images): mean {np.mean(cmd - real):+.1f} deg, rms {np.sqrt(np.mean((cmd - real) ** 2)):.1f} deg"
            if cmd.std() > 1.0 and real.std() > 1.0:
                line += f", correlation {np.corrcoef(cmd, real)[0, 1]:+.2f}"
            lines.append(line)
        return lines

    def shutdown_safely(self):
        """Stops the control loop, then sends the last disable command (as in the starter code)."""
        self.timer.cancel()
        self.destroy_timer(self.timer)
        if self.drive:
            self.get_logger().info("Publishing final disable command...")
            self.state = DISENGAGED
            for _ in range(3):
                self.send_disable()
                rclpy.spin_once(self, timeout_sec=0.05)
        if self.object_worker is not None:
            self.object_worker.close()
        for line in self.summary():
            self.get_logger().info(line)
        if self.log_file is not None:
            try:
                self.log_file.close()
            except (OSError, ValueError):
                pass
            self.log_file = None
        if self.window:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drive", action="store_true", help="send commands to the car (without it nothing is sent)")
    parser.add_argument("--speed", type=float, default=1.5, help="target speed in m/s (at most 2.6)")
    parser.add_argument("--image-topic", default="/zed/zed_node/rgb/image_rect_color")
    parser.add_argument("--calibration", default=str(HERE / "calibration.json"))
    parser.add_argument("--objects", action="store_true", help="enable YOLO stop-sign and pedestrian behavior")
    parser.add_argument("--course-assist", action="store_true", help="use guarded GNSS/IMU and paint on the recorded course")
    parser.add_argument("--course-calibration", type=Path, help="measured GNSS/IMU frame and geometry calibration for --course-assist")
    parser.add_argument("--recover-weak-paint", action="store_true",
                        help="look for a weak painted stripe on the matched course in Look Only")
    parser.add_argument("--object-device", default=None, help="YOLO device such as cpu or 0 (default: automatic)")
    parser.add_argument("--object-rate", type=float, default=6.0, help="maximum YOLO inference requests per second")
    parser.add_argument("--sign-width", type=float, default=0.75, help="measured stop sign width, metres")
    parser.add_argument("--stop-hold", type=float, default=3.0, help="seconds to hold at the sign after reaching standstill")
    parser.add_argument("--crossings", type=int, default=2, help="number of separate pedestrians to wait for per encounter")
    parser.add_argument("--no-window", action="store_true", help="do not open the picture window")
    parser.add_argument(
        "--window",
        action="store_true",
        help="show the picture window even in --drive mode (off by default because it hurts FPS on the car)",
    )
    parser.add_argument("--log-dir", default="~/lane_follow_logs", help="folder for the CSV log ('' = no log)")
    parser.add_argument(
        "--enable-buttons", default="6,7", help="pygame numbers of the two joystick enable buttons (starter code: 6,7)"
    )
    args = parser.parse_args(argv)
    args.enable_buttons = tuple(int(v) for v in args.enable_buttons.split(","))
    if len(args.enable_buttons) != 2:
        parser.error("--enable-buttons needs two numbers, for example 6,7")
    if args.course_assist != (args.course_calibration is not None):
        parser.error("--course-assist and --course-calibration must be supplied together")
    if args.recover_weak_paint and (args.drive or not args.course_assist):
        parser.error("--recover-weak-paint requires --course-assist in Look Only")
    for name in ("speed", "object_rate", "sign_width", "stop_hold"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    if args.crossings < 1:
        parser.error("--crossings must be at least 1")
    if args.objects and args.drive and args.object_rate * TrafficControl.result_timeout <= 1:
        parser.error("--object-rate is too low to keep YOLO results fresh in drive mode")
    return args


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main():
    args = parse_args(remove_ros_args(sys.argv)[1:])
    # No rclpy signal handler, as in the starter code: Ctrl+C then arrives as a
    # KeyboardInterrupt while the ROS context is still alive, so the final
    # disable command can be published.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    for sig in (os_signal.SIGINT, os_signal.SIGTERM, os_signal.SIGHUP):  # Ctrl+C, kill, terminal window closed
        os_signal.signal(sig, _interrupt)
    try:
        node = LaneFollower(args)
    except RuntimeError as e:  # no joystick, or the workspace is not sourced
        print(f"cannot start: {e}", file=sys.stderr)
        rclpy.shutdown()
        sys.exit(1)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        os_signal.signal(os_signal.SIGINT, os_signal.SIG_IGN)  # a second Ctrl+C must not cut the disable short
        node.shutdown_safely()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

"""Read-only GNSS/IMU map preview for the GEM course. Steering angles are estimates."""

import argparse
from collections import deque
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))
from map_guidance import MapGuidance
from map_lane_assist import follow_map, in_vehicle_frame
from pure_pursuit import PurePursuitConfig, SteeringFilter, curvature_to_steering, pure_pursuit
from simulation.visual_route import route_curvature


MAX_AGE = 0.35
PAIR_TOLERANCE = 0.15
FIELDS = (
    "stamp", "status", "source", "fix_stamp", "imu_stamp", "station_m", "offset_m", "heading_error_deg",
    "front_deg_here", "front_deg_ahead", "fix_sigma_m", "pose_alignment", "speed_stamp",
)
ASSIST_FIELDS = ("camera_stamp", "camera_age_s", "camera_lane", "camera_pp_deg", "assist_source", "assist_raw_deg",
                 "assist_front_deg", "target_x_m", "target_y_m", "map_left_paint_m", "map_right_paint_m",
                 "map_paint", "camera_map_turn_disagreement", "guidance_status", "guidance_turn",
                 "guidance_front_deg", "guidance_low_deg", "guidance_high_deg", "guidance_speed_scale")
CURVATURE_FIELDS = ("guidance_controller", "guidance_source", "steer_preview_s", "baseline_guidance_status", "baseline_guidance_turn",
                    "baseline_guidance_front_deg", "baseline_guidance_speed_scale")


def compass_yaw(quaternion):
    """Convert the GEM's archived compass orientation to ENU yaw."""
    q = np.asarray(quaternion, dtype=float)
    norm = np.linalg.norm(q)
    if not math.isfinite(norm) or norm < 1e-6:
        return None
    x, y, z, w = q / norm
    return math.pi / 2 - math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def direction(yaw):
    return np.array([math.cos(yaw), math.sin(yaw)])


def sample_at(samples, stamp):
    """Select the most recent sample at or before the requested time."""
    return next((sample for sample in reversed(samples) if sample[0] <= stamp), None)


def aligned_heading(samples, stamp, available_at):
    """Interpolate yaw at a position fix using samples available at exposure."""
    if stamp > available_at:
        return None
    previous = sample_at(samples, stamp)
    if previous is not None and previous[0] == stamp:
        yaw = previous[1]
        return yaw if yaw is not None and math.isfinite(yaw) else None
    following = next((sample for sample in samples if stamp < sample[0] <= available_at), None)
    nearby = [sample for sample in (previous, following)
              if sample is not None and abs(sample[0] - stamp) <= PAIR_TOLERANCE]
    if not nearby or any(yaw is None or not math.isfinite(yaw) for _, yaw in nearby):
        return None
    if len(nearby) == 1:
        return nearby[0][1]
    (t0, yaw0), (t1, yaw1) = nearby
    return yaw0 + (stamp - t0) / (t1 - t0) * math.remainder(yaw1 - yaw0, 2 * math.pi)


def live_sample_is_recent(stamp, now, limit=MAX_AGE):
    return stamp > 0 and 0 <= now - stamp <= limit


class MapPreview:
    def __init__(self, path, wheelbase, look_ahead, forward, left):
        with np.load(path) as data:
            self.route = data["route"]
            self.station = data["station"]
            self.length = float(self.station[-1])
            self.half_lane = float(data["lane_width"]) / 2
            self.lat, self.lon = map(float, data["datum_lat_lon_deg"])
        tangent = np.roll(self.route, -1, axis=0) - np.roll(self.route, 1, axis=0)
        self.tangent = tangent / np.linalg.norm(tangent, axis=1, keepdims=True)
        self.curvature = route_curvature(self, 0.75)
        self.forward_samples = min(len(self.route) - 1, math.ceil(12.0 * len(self.route) / self.length))
        self.wheelbase = wheelbase
        self.look_ahead = look_ahead
        self.forward = forward
        self.left = left
        self.last_match = None
        self.reference = None
        self.matched_pose = None

    def estimate(self, stamp, fix, headings, speed=None, *, speed_history=()):
        self.reference = None
        self.matched_pose = None
        result = {"stamp": stamp, "status": "waiting for GNSS and IMU"}
        heading = sample_at(headings, stamp)
        if fix is None or heading is None or heading[1] is None or not math.isfinite(heading[1]):
            return result
        fix_stamp, lat, lon, sigma = fix
        heading_stamp, yaw = heading
        result.update(fix_stamp=fix_stamp, imu_stamp=heading_stamp)
        fix_yaw = aligned_heading(headings, fix_stamp, stamp)
        ages = (stamp - fix_stamp, stamp - heading_stamp)
        if any(age < 0 or age > MAX_AGE for age in ages) or fix_yaw is None:
            return {**result, "status": "stale or unsynchronized pose"}

        if sigma is not None:
            result["fix_sigma_m"] = round(sigma, 3)
            if sigma >= self.half_lane:
                return {**result, "status": "GNSS uncertainty exceeds half the modeled lane width"}
        dlon, dlat = np.radians([lon - self.lon, lat - self.lat])
        position = 6378137.0 * np.array([dlon * math.cos(math.radians(self.lat)), dlat])
        position -= self.forward * direction(fix_yaw) + self.left * direction(fix_yaw + math.pi / 2)
        result["source"] = "GNSS + IMU"
        speed_is_fresh = speed is not None and speed[1] is not None and 0 <= stamp - speed[0] <= PAIR_TOLERANCE
        if speed_is_fresh:
            result["speed_stamp"] = speed[0]
        if speed_is_fresh and speed[1] < 0:
            return {**result, "status": "reverse speed reported"}
        motion_dt = stamp - fix_stamp
        prior_speed = sample_at(speed_history, fix_stamp) if speed_history else None
        projection_speed = None
        if speed_is_fresh and ages[1] <= PAIR_TOLERANCE:
            invalid_motion = any(v is None or not math.isfinite(v) or v < 0 for t, v in speed_history
                                 if fix_stamp <= t <= stamp)
            if (not invalid_motion and prior_speed is not None and 0 <= fix_stamp - prior_speed[0] <= PAIR_TOLERANCE
                    and prior_speed[1] is not None and math.isfinite(prior_speed[1]) and prior_speed[1] >= 0):
                projection_speed = 0.5 * (prior_speed[1] + speed[1])
            elif not invalid_motion and abs(speed[0] - fix_stamp) <= PAIR_TOLERANCE:
                projection_speed = speed[1]
        can_project = projection_speed is not None
        if can_project and motion_dt > 0:
            mid_yaw = fix_yaw + 0.5 * math.remainder(yaw - fix_yaw, 2 * math.pi)
            position += projection_speed * motion_dt * direction(mid_yaw)
            result["source"] = "GNSS + IMU + measured motion"
        aligned = (max(ages) <= PAIR_TOLERANCE) or can_project
        result["pose_alignment"] = "aligned" if aligned else "pose too old for steering preview"

        distance = np.linalg.norm(self.route - position, axis=1)
        eligible = (distance < self.half_lane) & ((self.tangent @ direction(yaw)) > math.cos(math.pi / 4))
        wrap = self.length / 2
        if self.last_match is not None:
            previous_stamp, previous_station = self.last_match
            elapsed = stamp - previous_stamp
            if 0 <= elapsed <= MAX_AGE:
                delta = (self.station[:-1] - previous_station + wrap) % self.length - wrap
                eligible &= (delta >= -0.65) & (delta <= 1.0 + 3.0 * elapsed)
        candidates = np.flatnonzero(eligible)
        if not candidates.size:
            return {**result, "status": "no nearby direction-consistent route"}
        best = candidates[np.argmin(distance[candidates])]
        station = float(self.station[best])
        separation = np.abs((self.station[candidates] - station + wrap) % self.length - wrap)
        if np.any((separation > 4.0) & (distance[candidates] <= distance[best] + 0.20)):
            return {**result, "status": "ambiguous route"}
        east, north = self.tangent[best]
        offset = (position - self.route[best]) @ np.array([-north, east])
        if aligned and sigma is not None and distance[best] + 2 * sigma < self.half_lane:
            # A stale or uncertain pose remains useful for the CSV, but must not move the route anchor.
            self.last_match = stamp, station
            indices = (best + np.arange(self.forward_samples + 1)) % len(self.route)
            self.reference = in_vehicle_frame(self.route[indices], position, yaw)
            self.matched_pose = (int(best), position, yaw)
        ahead = (station + self.look_ahead) % self.length
        future_curvature = np.interp(ahead, self.station, np.r_[self.curvature, self.curvature[0]])
        return {
            **result, "status": "matched" if sigma is not None else "matched; fix covariance unknown",
            "station_m": round(station, 2), "offset_m": round(float(offset), 3),
            "heading_error_deg": round(math.degrees(math.remainder(math.atan2(north, east) - yaw, 2 * math.pi)), 2),
            "front_deg_here": round(math.degrees(curvature_to_steering(self.curvature[best], self.wheelbase)), 2),
            "front_deg_ahead": round(math.degrees(curvature_to_steering(future_curvature, self.wheelbase)), 2),
        }


class AssistPreview:
    """Track RGB paint and log a candidate steering angle without publishing it."""

    def __init__(self, wheelbase, lane_width=None, *, curvature_config=None):
        from camera_geometry import GroundCamera
        from lane_detector import LaneTracker, LineExtractor

        self.camera = GroundCamera.load(CODE / "calibration.json")
        self.extractor = LineExtractor(self.camera)
        self.lane_width = self.extractor.cfg.lane_width if lane_width is None else lane_width
        self.tracker = LaneTracker()
        self.cfg = PurePursuitConfig(wheelbase=wheelbase)
        self.curvature_config = curvature_config
        self.guidance = MapGuidance(self.lane_width, self.extractor.cfg, self.cfg,
                                    curvature_config=curvature_config)
        self.baseline_guidance = MapGuidance(self.lane_width, self.extractor.cfg, self.cfg) if curvature_config is not None else None
        self.filter = SteeringFilter(self.cfg)
        self.calibrated = False
        self.stamp = None
        self.lane = None
        self.paint = None
        self.last_preview = None

    def camera_info(self, width, height, k):
        expected = (self.camera.fx, self.camera.fy, self.camera.cx, self.camera.cy)
        actual = np.asarray(k).reshape(3, 3)[[0, 1, 0, 1], [0, 1, 2, 2]]
        matched = (width, height) == (self.camera.width, self.camera.height) and bool(np.all(np.abs(actual - expected) <= 3.0))
        if matched != self.calibrated:
            self.tracker.reset()
            self.filter.reset()
            self.guidance.reset()
            if self.baseline_guidance is not None:
                self.baseline_guidance.reset()
            self.last_preview = None
            self.lane = None
            self.paint = None
        self.calibrated = matched

    def observe(self, stamp, image):
        dt = None if self.stamp is None else stamp - self.stamp
        if stamp <= 0 or (dt is not None and dt <= 0):
            return
        self.stamp = stamp
        if image is None or image.shape[:2] != (self.camera.height, self.camera.width):
            self.lane = None
            self.paint = None
            return
        if dt is not None and dt > 1.0:
            self.tracker.reset()
            dt = None
        self.paint, _, _ = self.extractor.extract(image)
        self.lane = self.tracker.update(self.paint, dt)

    def add_result(self, row, reference, speed, now=None):
        stamp = row["stamp"]
        if self.curvature_config is not None:
            row.update(guidance_controller="map curvature feedback", steer_preview_s=self.curvature_config.preview_time_s)
        age = None if self.stamp is None else (stamp if now is None else now) - self.stamp
        if age is not None:
            row.update(camera_stamp=self.stamp, camera_age_s=round(age, 4))
        if (not self.calibrated or stamp != self.stamp or age is None
                or not 0 <= age <= PAIR_TOLERANCE or self.lane is None):
            self.filter.reset()
            self.guidance.reset()
            if self.baseline_guidance is not None:
                self.baseline_guidance.reset()
                row.update(baseline_guidance_status="camera unavailable", baseline_guidance_speed_scale=0.0)
            self.last_preview = None
            row["assist_source"] = "waiting for fresh calibrated camera"
            row.update(guidance_status="camera unavailable", guidance_speed_scale=0.0)
            return
        lane = self.lane
        # Floor values are the pose perturbations exercised in the course tests.
        # Reported GNSS uncertainty may expand them, but cannot shrink them.
        gnss_margin = 2 * row.get("fix_sigma_m", 0.0)
        uncertainty = dict(along_m=max(0.5, gnss_margin), lateral_m=max(0.3, gnss_margin))
        guidance = self.guidance.update(stamp, reference, lane, self.paint, speed, uncertainty=uncertainty)
        row.update(guidance_status=guidance.status, guidance_turn=guidance.turn_status,
                   guidance_speed_scale=round(guidance.speed_scale, 3))
        if self.baseline_guidance is not None:
            baseline = self.baseline_guidance.update(stamp, reference, lane, self.paint, speed, uncertainty=uncertainty)
            row.update(guidance_source=guidance.source, baseline_guidance_status=baseline.status, baseline_guidance_turn=baseline.turn_status,
                       baseline_guidance_speed_scale=round(baseline.speed_scale, 3))
            if baseline.angle is not None:
                row["baseline_guidance_front_deg"] = round(math.degrees(baseline.angle), 2)
        for key, angle in (("guidance_front_deg", guidance.angle), ("guidance_low_deg", guidance.minimum_angle),
                           ("guidance_high_deg", guidance.maximum_angle)):
            if angle is not None:
                row[key] = round(math.degrees(angle), 2)
        row["camera_lane"] = "fresh" if lane.ok else "held" if lane.usable else "no lane"
        camera_angle = None
        if lane.usable and speed >= 0:
            camera_angle, _, _ = pure_pursuit(lane.path(14.0, 0.1), speed, self.cfg)
            if camera_angle is not None:
                row["camera_pp_deg"] = round(math.degrees(camera_angle), 2)
        angle, target, source = None, None, "map unavailable"
        if reference is not None and speed >= 0:
            angle, target, source = follow_map(reference, lane, speed, self.cfg)
            if self.paint is not None:
                config = self.extractor.cfg
                left, right = guidance.left_paint_m, guidance.right_paint_m
                sides = [name for name, length in (("left", left), ("right", right)) if length >= config.min_extent]
                row.update(map_left_paint_m=left, map_right_paint_m=right, map_paint="+".join(sides) or "unconfirmed")
            if camera_angle is not None and angle is not None:
                # Small corrections around zero are not disagreements about turn direction.
                deadband = math.radians(4.0)
                row["camera_map_turn_disagreement"] = int(min(abs(camera_angle), abs(angle)) >= deadband
                                                           and camera_angle * angle < 0)
        row["assist_source"] = source
        if angle is None:
            self.filter.reset()
            self.last_preview = None
            return
        dt = None if self.last_preview is None else stamp - self.last_preview
        if dt is not None and dt > 1.0:
            self.filter.reset()
        self.last_preview = stamp
        command = self.filter.value if dt == 0 else self.filter.update(angle, dt)
        row.update(assist_raw_deg=round(math.degrees(angle), 2), assist_front_deg=round(math.degrees(command), 2),
                   target_x_m=round(float(target[0]), 2), target_y_m=round(float(target[1]), 2))


def fix_sample(stamp, status, lat, lon, covariance):
    if stamp <= 0 or status < 0 or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    sigma = None
    if covariance is not None:
        east, north = covariance[0], covariance[4]
        cross = 0.5 * (covariance[1] + covariance[3])
        if (all(math.isfinite(value) for value in (east, north, cross)) and min(east, north) > 0
                and cross * cross <= east * north):
            # Largest horizontal variance bounds any projected axis in the map frame.
            sigma = math.sqrt(0.5 * (east + north + math.hypot(east - north, 2 * cross)))
    return stamp, lat, lon, sigma


def replay(args, preview, output, assist):
    from rosbag_reader import Bag, parse_camera_info, parse_image, parse_imu, parse_navsatfix

    bag = Bag(args.bag)
    for topic in (args.fix_topic, args.imu_topic, args.image_topic):
        if not bag.count(topic):
            print(f"Preview unavailable: no recorded messages on {topic}")
            return 1
    fixes = sorted((parse_navsatfix(bag.raw(args.fix_topic, i), include_covariance_type=True)
                    for i in range(bag.count(args.fix_topic))), key=lambda v: v[0])
    imus = sorted((parse_imu(bag.raw(args.imu_topic, i), include_orientation_covariance=True)
                   for i in range(bag.count(args.imu_topic))), key=lambda v: v[0])
    fix_times = np.array([f[0] for f in fixes])
    imu_times = np.array([m[0] for m in imus])
    stamps = bag.header_stamps(args.image_topic)
    info_topic = args.image_topic.rsplit("/", 1)[0] + "/camera_info"
    info_stamps = bag.header_stamps(info_topic) if assist and bag.count(info_topic) else np.empty(0)
    last_info = -1
    count = 0
    for frame, stamp in enumerate(stamps):
        i = np.searchsorted(fix_times, stamp, side="right") - 1
        j = np.searchsorted(imu_times, stamp, side="right")
        fix = None
        if i >= 0:
            t, status, lat, lon, _, covariance, covariance_type = fixes[i]
            fix = fix_sample(t, status, lat, lon, covariance if covariance_type else None)
        headings = [(imu[0], compass_yaw(imu[2]) if imu[5][0] != -1 else None) for imu in imus[max(0, j - 100):j]]
        row = preview.estimate(stamp, fix, headings)
        if assist is not None:
            info_index = np.searchsorted(info_stamps, stamp, side="right") - 1
            if info_index >= 0 and info_index != last_info:
                info = parse_camera_info(bag.raw(info_topic, info_index))
                assist.camera_info(info["width"], info["height"], info["K"])
                last_info = info_index
            image, _ = parse_image(bag.raw(args.image_topic, frame))
            assist.observe(stamp, image)
            assist.add_result(row, preview.reference, args.replay_speed)
        output.writerow(row)
        count += "station_m" in row
    print(f"Map preview matched {count}/{len(stamps)} camera timestamps")
    return 0


def live(args, preview, output, assist):
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image, Imu, NavSatFix

    def stamp(msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    class PreviewNode(Node):
        def __init__(self):
            super().__init__("gem_map_preview")
            self.fixes = deque(maxlen=100)
            self.speeds = deque(maxlen=100)
            self.fix_frame = None
            self.headings = deque(maxlen=100)
            self.create_subscription(NavSatFix, args.fix_topic, self.on_fix, qos_profile_sensor_data)
            self.create_subscription(Imu, args.imu_topic, self.on_imu, qos_profile_sensor_data)
            try:
                from pacmod2_msgs.msg import VehicleSpeedRpt
            except ImportError:
                self.get_logger().info("PACMod speed message unavailable; preview uses GNSS and IMU")
            else:
                self.create_subscription(VehicleSpeedRpt, args.speed_topic, self.on_speed, qos_profile_sensor_data)
            if assist is not None:
                from lane_follow_node import image_to_bgr

                self.image_to_bgr = image_to_bgr
                info_topic = args.image_topic.rsplit("/", 1)[0] + "/camera_info"
                self.create_subscription(CameraInfo, info_topic, self.on_camera_info, qos_profile_sensor_data)
                self.create_subscription(Image, args.image_topic, self.on_image, qos_profile_sensor_data)
            self.create_timer(0.1, self.tick)
            self.last_print = -math.inf

        def on_fix(self, msg):
            fix_stamp = stamp(msg)
            if not self.sample_is_recent(fix_stamp) or (self.fixes and fix_stamp <= self.fixes[-1][0]):
                return
            if msg.header.frame_id != self.fix_frame:
                self.fix_frame = msg.header.frame_id
                self.get_logger().info(f"GNSS frame {self.fix_frame}; configured rear-axle offsets: forward={preview.forward:g} m, left={preview.left:g} m")
            covariance = msg.position_covariance if msg.position_covariance_type else None
            fix = fix_sample(fix_stamp, msg.status.status, msg.latitude, msg.longitude, covariance)
            self.fixes.append((fix_stamp, fix))

        def on_imu(self, msg):
            stamp_s = stamp(msg)
            q = msg.orientation
            yaw = compass_yaw((q.x, q.y, q.z, q.w)) if msg.orientation_covariance[0] != -1 else None
            if self.sample_is_recent(stamp_s) and (not self.headings or stamp_s > self.headings[-1][0]):
                self.headings.append((stamp_s, yaw))

        def on_speed(self, msg):
            speed = float(msg.vehicle_speed)
            stamp_s = stamp(msg)
            if self.sample_is_recent(stamp_s) and (not self.speeds or stamp_s > self.speeds[-1][0]):
                self.speeds.append((stamp_s, speed if msg.vehicle_speed_valid and math.isfinite(speed) else None))

        def on_camera_info(self, msg):
            assist.camera_info(msg.width, msg.height, msg.k)

        def on_image(self, msg):
            exposure = stamp(msg)
            if not self.sample_is_recent(exposure, PAIR_TOLERANCE):
                return
            try:
                image = self.image_to_bgr(msg)
            except (ValueError, TypeError):
                image = None
            assist.observe(exposure, image)

        def sample_is_recent(self, stamp_s, limit=MAX_AGE):
            return live_sample_is_recent(stamp_s, self.get_clock().now().nanoseconds * 1e-9, limit)

        def tick(self):
            now = self.get_clock().now().nanoseconds * 1e-9
            image_stamp = assist.stamp if assist is not None else None
            exposure = image_stamp if image_stamp is not None and 0 <= now - image_stamp <= PAIR_TOLERANCE else now
            fix = sample_at(self.fixes, exposure)
            speed = sample_at(self.speeds, exposure)
            row = preview.estimate(exposure, fix[1] if fix is not None else None, self.headings, speed)
            if assist is not None:
                speed_mps = speed[1] if "speed_stamp" in row else 0.0
                assist.add_result(row, preview.reference, speed_mps, now)
            output.writerow(row)
            monotonic = time.monotonic()
            if monotonic - self.last_print >= 1.0:
                self.last_print = monotonic
                self.get_logger().info(" | ".join(f"{key}={value}" for key, value in row.items() if not key.endswith("stamp")))

    rclpy.init(args=[])
    node = PreviewNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, help="replay archived fixes and IMU at each camera timestamp")
    parser.add_argument("--assist", action="store_true", help="also log read-only map and camera guidance")
    parser.add_argument("--curvature-map", action="store_true", help="evaluate steering from mapped curvature and tracking error")
    parser.add_argument("--steer-preview-s", type=float,
                        help="steering response preview for --curvature-map (zero by default)")
    parser.add_argument("--replay-speed", type=float, default=1.0, help="assumed speed during archived steering preview, m/s")
    parser.add_argument("--out", type=Path, default=Path.home() / f"gem_map_preview_{datetime.now():%Y%m%d_%H%M%S}.csv")
    parser.add_argument("--fix-topic", default="/navsatfix")
    parser.add_argument("--imu-topic", default="/imu")
    parser.add_argument("--speed-topic", default="/pacmod/vehicle_speed_rpt")
    parser.add_argument("--image-topic", default="/zed/zed_node/rgb/image_rect_color")
    parser.add_argument("--look-ahead-m", type=float, default=4.0)
    parser.add_argument("--fix-forward-m", type=float, default=0.0, help="measured GNSS reference forward of rear axle")
    parser.add_argument("--fix-left-m", type=float, default=0.0, help="measured GNSS reference left of rear axle")
    args = parser.parse_args()
    if not all(map(math.isfinite, (args.look_ahead_m, args.fix_forward_m, args.fix_left_m))) or args.look_ahead_m <= 0:
        parser.error("distances must be finite and look-ahead must be positive")
    if not math.isfinite(args.replay_speed) or args.replay_speed < 0:
        parser.error("replay speed must be finite and nonnegative")
    if args.curvature_map and not args.assist:
        parser.error("--curvature-map requires --assist")
    if args.steer_preview_s is not None:
        if not args.curvature_map or not math.isfinite(args.steer_preview_s) or args.steer_preview_s < 0:
            parser.error("--steer-preview-s requires --curvature-map and a finite nonnegative value")
    curvature_config = None
    if args.curvature_map:
        from map_lane_assist import CurvatureMapConfig

        curvature_config = CurvatureMapConfig(preview_time_s=args.steer_preview_s or 0.0)
    wheelbase = json.loads((CODE / "calibration.json").read_text())["vehicle"]["wheelbase"]
    preview = MapPreview(HERE / "course.npz", wheelbase, args.look_ahead_m, args.fix_forward_m, args.fix_left_m)
    assist = AssistPreview(wheelbase, lane_width=2 * preview.half_lane,
                           curvature_config=curvature_config) if args.assist else None
    destination = args.out.expanduser()
    try:
        file = destination.open("x", newline="", buffering=1)
    except OSError as error:
        parser.error(f"cannot create preview CSV {destination}: {error.strerror}")
    with file:
        fields = FIELDS + ASSIST_FIELDS if assist else FIELDS
        if curvature_config is not None:
            fields += CURVATURE_FIELDS
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        print(f"Read-only map preview CSV: {file.name}", flush=True)
        return replay(args, preview, writer, assist) if args.bag else live(args, preview, writer, assist)


if __name__ == "__main__":
    raise SystemExit(main())

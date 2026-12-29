"""Exercise arrival, capture and control timing without a vehicle or a DDS peer."""

import sys
import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import rclpy
from pacmod2_msgs.msg import GlobalRpt, SystemRptFloat, SystemRptInt, VehicleSpeedRpt
from rclpy.clock import ClockType
from rclpy.parameter import Parameter
from rclpy.time import Time
from sensor_msgs.msg import Image, Imu, NavSatFix, NavSatStatus
from std_msgs.msg import Bool, Header

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lane_follow_node import DISENGAGED, ENGAGED, ENGAGING, FORWARD, NEUTRAL, LaneFollower, parse_args
from object_detector import ObjectResult


class LiveInputGuardsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init(args=[])

    @classmethod
    def tearDownClass(cls):
        rclpy.try_shutdown()

    def setUp(self):
        self.now = 100.0
        self.ros_ns = 1_796_000_000_000_000_000
        fake_time = Mock(wraps=time)
        fake_time.monotonic.side_effect = lambda: self.now
        patcher = patch("lane_follow_node.time", fake_time)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.node = LaneFollower(parse_args(["--no-window", "--log-dir", ""]))
        self.addCleanup(self.node.destroy_node)
        self.node.sensor_clock = Mock()
        self.node.sensor_clock.now.side_effect = lambda: SimpleNamespace(nanoseconds=self.ros_ns)
        self.node.camera_calibrated = True
        self.node.extractor = Mock()
        self.node.extractor.extract.return_value = ((), None, None)
        self.node.tracker = Mock()
        self.node.tracker.update.return_value = Mock(usable=True, ok=True)
        pursuit = patch("lane_follow_node.pure_pursuit", return_value=(0.15, None, None))
        pursuit.start()
        self.addCleanup(pursuit.stop)

    def step_time(self, seconds):
        self.now += seconds
        self.ros_ns += round(seconds * 1e9)

    def image(self, age=0.0):
        width, height = self.node.cam.width, self.node.cam.height
        return Image(header=self.header(age), width=width, height=height,
                     encoding="bgr8", step=width * 3, data=bytes(width * height * 3))

    def header(self, age=0.0):
        stamp = Time(nanoseconds=self.ros_ns - round(age * 1e9))
        return Header(stamp=stamp.to_msg())

    def global_report(self, enabled, **fields):
        return GlobalRpt(header=self.header(), enabled=enabled, **fields)

    def test_stale_frames_cannot_keep_lane_alive(self):
        n = self.node
        n.on_image(self.image(age=0.35))
        self.assertTrue(n.lane_usable)
        self.assertAlmostEqual(n.last_image_time, self.now - 0.35)
        self.assertIsNone(n.fault(self.now, 2))
        original_stamp = n.image_stamp_ns
        for _ in range(5):
            self.step_time(0.20)
            n.on_image(self.image(age=0.75))
            self.assertEqual(n.frames, 1)
            self.assertEqual(n.image_stamp_ns, original_stamp)
            self.assertEqual(n.fault(self.now, 2), "camera image stale at receipt")

    def test_simulator_course_data_does_not_enable_field_assist(self):
        self.node.course = SimpleNamespace()  # The Gazebo subclass uses this for geometry.
        self.node.on_image(self.image())
        self.assertTrue(self.node.lane_usable)
        self.assertIsNone(self.node.fault(self.now, 2))

    def test_zero_and_future_timestamps_are_not_processed(self):
        old = self.image()
        old.header.stamp = Time().to_msg()
        self.node.on_image(old)
        self.assertEqual(self.node.fault(self.now, 2), "camera timestamp invalid")
        self.node.on_image(self.image(age=-0.20))
        self.assertEqual(self.node.fault(self.now, 2), "camera timestamp in the future")
        self.assertEqual(self.node.frames, 0)
        self.node.on_image(self.image())
        self.assertIsNone(self.node.fault(self.now, 2))

    def test_duplicate_and_paused_ros_clock_do_not_extend_watchdog(self):
        image = self.image()
        self.node.on_image(image)
        self.now += 0.2  # bag /clock stops while the steady-time watchdog runs
        self.node.on_image(image)
        self.assertEqual(self.node.frames, 1)
        self.now += 0.4
        self.assertEqual(self.node.fault(self.now, 2), "no fresh camera image")

    def test_course_rejects_wrong_sensor_frames_and_unknown_heading_accuracy(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "course.json"
            path.write_text(json.dumps(dict(fix_frame_id="expected_fix", imu_frame_id="expected_imu",
                                            gnss_forward_m=0.0, gnss_left_m=0.0, yaw_bias_deg=0.0)))
            node = LaneFollower(parse_args(["--no-window", "--log-dir", "", "--course-assist",
                                            "--course-calibration", str(path)]))
        self.addCleanup(node.destroy_node)
        node.sensor_clock = self.node.sensor_clock
        fix = NavSatFix(header=self.header(), status=NavSatStatus(status=2), latitude=40.0, longitude=-88.0,
                        position_covariance=[.01, 0., 0., 0., .01, 0., 0., 0., .01], position_covariance_type=2)
        fix.header.frame_id = "expected_fix"
        node.on_course_fix(fix)
        self.assertIsNotNone(node.course_fixes[-1][1])
        self.step_time(0.02)
        fix.header = self.header()
        fix.header.frame_id = "different_fix"
        node.course_pose_expires = self.now + 0.1
        node.on_course_fix(fix)
        self.assertIsNone(node.course_fixes[-1][1])
        self.assertLess(node.course_pose_expires, self.now)

        imu = Imu(header=self.header())
        imu.header.frame_id = "expected_imu"
        imu.orientation.w = 1.0
        node.on_course_imu(imu)
        self.assertIsNone(node.course_headings[-1][1])
        self.step_time(0.02)
        imu.header = self.header()
        imu.header.frame_id = "expected_imu"
        imu.orientation_covariance[8] = math.radians(0.3) ** 2
        node.on_course_imu(imu)
        self.assertAlmostEqual(node.course_headings[-1][1], math.pi / 2)

    def test_yolo_result_age_starts_at_capture(self):
        n = self.node
        n.object_worker = Mock()
        n.traffic = Mock(result_timeout=0.8)
        n.on_image(self.image(age=0.45))
        img, capture, lane = n.object_worker.submit.call_args.args
        self.assertAlmostEqual(capture, self.now - 0.45)
        n.object_worker.drain.return_value = [ObjectResult(capture, lane)]
        self.step_time(0.4)
        n.update_traffic(self.now)
        n.traffic.observe.assert_not_called()

    def test_drive_capture_check_stays_on_system_clock_with_sim_setting(self):
        with patch("lane_follow_node.Gamepad"):
            live = LaneFollower(parse_args(["--drive", "--no-window", "--log-dir", ""]))
        self.addCleanup(live.destroy_node)
        result, = live.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self.assertTrue(result.successful)
        self.assertTrue(live.get_clock().ros_time_is_active)
        self.assertEqual(live.sensor_clock.clock_type, ClockType.SYSTEM_TIME)
        self.assertEqual(live.watchdog_clock.clock_type, ClockType.STEADY_TIME)

    def start_drive_fixture(self):
        n = self.node
        n.drive = True
        n.gamepad = Mock()
        n.gamepad.read.return_value = 2
        n.drive_input_fault = Mock(return_value=None)
        n.raw_speed = 0.0
        for name in ("global", "gear", "brake", "accel", "turn", "steer"):
            setattr(n, f"{name}_pub", Mock())
        n.on_image(self.image())
        n.shift_report_time = self.now

    def set_pacmod_enabled(self, enabled):
        self.node.on_enabled(Bool(data=enabled))
        self.node.on_global_rpt(self.global_report(enabled))

    def test_engagement_waits_for_both_reports_in_either_order(self):
        self.start_drive_fixture()
        n = self.node
        for first, second in (("bool", "global"), ("global", "bool")):
            with self.subTest(first=first):
                self.step_time(0.02)
                n.state = DISENGAGED
                n.combo_before = False
                n.gamepad.read.return_value = 1
                n.accel_pub.reset_mock()
                n.steer_pub.reset_mock()
                n.gear_pub.reset_mock()
                self.set_pacmod_enabled(False)
                n.control_loop()
                self.assertEqual(n.state, ENGAGING)
                self.step_time(0.02)
                send = {"bool": lambda: n.on_enabled(Bool(data=True)),
                        "global": lambda: n.on_global_rpt(self.global_report(True))}
                send[first]()
                n.control_loop()
                self.assertEqual(n.state, ENGAGING)
                self.assertEqual(n.accel_pub.publish.call_args.args[0].command, 0)
                n.steer_pub.publish.assert_not_called()
                n.gear_pub.publish.assert_not_called()
                send[second]()
                n.control_loop()
                self.assertEqual(n.state, ENGAGED)

    def test_missing_or_contradictory_enable_reports_prevent_engagement(self):
        self.start_drive_fixture()
        n = self.node
        n.on_global_rpt(self.global_report(False))
        n.gamepad.read.return_value = 1
        n.control_loop()
        self.assertEqual(n.state, DISENGAGED)
        n.global_pub.publish.assert_not_called()
        n.gamepad.read.return_value = 2
        n.control_loop()
        n.on_enabled(Bool(data=True))
        n.gamepad.read.return_value = 1
        n.control_loop()
        self.assertEqual(n.state, DISENGAGED)
        n.global_pub.publish.assert_not_called()

    def test_disagreement_disables_motion(self):
        self.start_drive_fixture()
        n = self.node
        n.state = ENGAGED
        n.current_gear = FORWARD
        self.set_pacmod_enabled(True)
        n.control_loop()
        self.assertGreater(n.accel_pub.publish.call_args.args[0].command, 0)
        self.step_time(0.02)
        n.on_global_rpt(self.global_report(False))
        n.control_loop()
        self.assertEqual(n.state, DISENGAGED)
        self.assertFalse(n.global_pub.publish.call_args.args[0].enable)
        self.assertEqual(n.accel_pub.publish.call_args.args[0].command, 0)
        self.assertEqual(n.gear_pub.publish.call_args.args[0].command, NEUTRAL)

    def test_stale_bool_disables_even_when_global_report_remains_fresh(self):
        self.start_drive_fixture()
        n = self.node
        n.state = ENGAGED
        n.current_gear = FORWARD
        self.set_pacmod_enabled(True)
        self.step_time(0.55)
        n.shift_report_time = self.now
        n.on_global_rpt(self.global_report(True))
        n.on_image(self.image())
        n.control_loop()
        self.assertEqual(n.state, DISENGAGED)
        self.assertFalse(n.global_pub.publish.call_args.args[0].enable)
        self.assertEqual(n.accel_pub.publish.call_args.args[0].command, 0)

    def test_manual_override_hands_off_immediately(self):
        self.start_drive_fixture()
        n = self.node
        n.state = ENGAGED
        n.current_gear = FORWARD
        self.set_pacmod_enabled(True)
        n.control_loop()
        self.assertGreater(n.accel_pub.publish.call_args.args[0].command, 0)
        self.step_time(0.02)
        n.on_global_rpt(self.global_report(True, override_active=True))
        self.assertEqual(n.state, DISENGAGED)
        command = n.global_pub.publish.call_args.args[0]
        self.assertFalse(command.enable)
        self.assertFalse(command.clear_override)
        self.assertFalse(command.ignore_override)
        self.assertEqual(n.accel_pub.publish.call_args.args[0].command, 0)
        self.assertEqual(n.gear_pub.publish.call_args.args[0].command, NEUTRAL)

    def test_repeated_global_stamp_cannot_corroborate_fresh_bool(self):
        self.start_drive_fixture()
        n = self.node
        n.state = ENGAGED
        n.current_gear = FORWARD
        report = self.global_report(True)
        n.on_global_rpt(report)
        self.step_time(0.55)
        n.shift_report_time = self.now
        n.on_enabled(Bool(data=True))
        n.on_global_rpt(report)
        n.on_image(self.image())
        n.control_loop()
        self.assertEqual(n.state, DISENGAGED)
        self.assertFalse(n.global_pub.publish.call_args.args[0].enable)
        self.assertIn("no fresh PACMod global report", n.status)

    def test_late_speed_brake_and_gear_reports_do_not_extend_freshness(self):
        n = self.node
        self.start_drive_fixture()
        for age in (0.4, 0.7):
            n.on_speed(VehicleSpeedRpt(header=self.header(age), vehicle_speed=1.0, vehicle_speed_valid=True))
            n.on_brake_rpt(SystemRptFloat(header=self.header(age), output=0.8))
            n.on_shift_rpt(SystemRptInt(header=self.header(age), output=FORWARD))
            if age == 0.4:
                self.assertAlmostEqual(n.speed_time, self.now - age)
                self.assertAlmostEqual(n.brake_report_time, self.now - age)
                self.assertAlmostEqual(n.shift_report_time, self.now - age)
                self.step_time(0.4)
        self.assertAlmostEqual(n.speed_time, self.now - 0.8)
        self.assertAlmostEqual(n.brake_report_time, self.now - 0.8)
        self.assertAlmostEqual(n.shift_report_time, self.now - 0.8)

    def test_expired_camera_commands_brake_without_resending_old_steer(self):
        self.start_drive_fixture()
        n = self.node
        n.state = ENGAGED
        n.current_gear = FORWARD
        self.set_pacmod_enabled(True)
        n.control_loop()
        self.assertGreater(n.accel_pub.publish.call_args.args[0].command, 0)
        self.assertEqual(n.steer_pub.publish.call_count, 1)
        self.step_time(0.55)
        n.shift_report_time = self.now
        self.set_pacmod_enabled(True)
        n.control_loop()
        self.assertEqual(n.state, ENGAGED)
        self.assertEqual(n.accel_pub.publish.call_args.args[0].command, 0)
        self.assertGreaterEqual(n.brake_pub.publish.call_args.args[0].command, 0.35 - 1e-6)
        self.assertEqual(n.steer_pub.publish.call_count, 1)


if __name__ == "__main__":
    unittest.main()

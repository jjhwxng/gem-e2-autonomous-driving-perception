import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np


PREVIEW = Path(__file__).resolve().parents[1] / "map_preview"
sys.path.insert(0, str(PREVIEW))
from preview import AssistPreview, MapPreview, aligned_heading, fix_sample, live_sample_is_recent, sample_at
from lane_detector import DetectorConfig, LaneEstimate
from map_guidance import MapGuidance
from map_lane_assist import CurvatureMapConfig, map_edge_support
from pure_pursuit import PurePursuitConfig


class MapPreviewTest(unittest.TestCase):
    def setUp(self):
        self.preview = MapPreview(PREVIEW / "course.npz", 1.75, 4.0, 0.0, 0.0)
        index = int(np.argmin(np.abs(self.preview.station[:-1] - 161.0)))
        x, y = self.preview.route[index]
        east, north = self.preview.tangent[index]
        self.yaw = math.atan2(north, east)
        self.lat = self.preview.lat + math.degrees(y / 6378137.0)
        self.lon = self.preview.lon + math.degrees(x / (6378137.0 * math.cos(math.radians(self.preview.lat))))

    def test_pose_older_than_camera_without_motion_is_diagnostic_only(self):
        row = self.preview.estimate(10.0, (9.66, self.lat, self.lon, 0.10), [(9.64, self.yaw), (9.96, self.yaw)])
        self.assertIn("station_m", row)
        self.assertEqual(row["pose_alignment"], "pose too old for steering preview")
        self.assertIsNone(self.preview.reference)

    def test_estimate_uses_sensor_time_at_or_before_camera(self):
        fixes = [(9.87, (9.87, self.lat, self.lon, 0.1)), (10.03, None)]
        headings = [(9.89, self.yaw), (9.97, self.yaw), (10.01, self.yaw + math.pi)]
        row = self.preview.estimate(10.0, sample_at(fixes, 10.0)[1], headings, (9.98, 1.0))
        self.assertEqual(row["imu_stamp"], 9.97)
        self.assertEqual(row["fix_stamp"], 9.87)
        self.assertEqual(row["source"], "GNSS + IMU + measured motion")
        self.assertEqual(row["pose_alignment"], "aligned")
        self.assertIsNotNone(self.preview.reference)
        self.preview.estimate(10.04, sample_at(fixes, 10.04)[1], headings)
        self.assertIsNone(self.preview.reference)

    def test_delayed_fix_can_use_a_speed_sample_from_its_own_epoch(self):
        fix = (9.78, self.lat, self.lon, 0.10)
        headings = [(9.76, self.yaw), (9.97, self.yaw)]
        row = self.preview.estimate(10.0, fix, headings, (9.98, 0.6),
                                    speed_history=[(9.77, 0.3), (9.98, 0.6)])
        self.assertEqual(row["pose_alignment"], "aligned")
        self.assertIsNotNone(self.preview.matched_pose)
        row = self.preview.estimate(10.0, fix, headings, (9.98, 0.6),
                                    speed_history=[(9.77, 0.3), (9.90, None), (9.98, 0.6)])
        self.assertEqual(row["pose_alignment"], "pose too old for steering preview")
        self.assertIsNone(self.preview.matched_pose)

    def test_matching_old_camera_stamp_does_not_make_frame_fresh(self):
        assist = AssistPreview(1.75)
        assist.calibrated = True
        assist.stamp = 10.0
        assist.lane = SimpleNamespace(ok=False, usable=False)
        row = {"stamp": 10.0}
        assist.add_result(row, None, 0.0, now=10.4)
        self.assertEqual(row["camera_age_s"], 0.4)
        self.assertEqual(row["assist_source"], "waiting for fresh calibrated camera")
        fresh_row = {"stamp": 10.0}
        assist.add_result(fresh_row, None, 0.0, now=10.04)
        self.assertEqual(fresh_row["camera_lane"], "no lane")
        self.assertEqual(fresh_row["assist_source"], "map unavailable")

    def test_future_and_old_stamps_cannot_enter_live_history(self):
        now = 10.0
        arrivals = [15.0, 0.0, 9.0, 9.95]
        self.assertEqual([stamp for stamp in arrivals if live_sample_is_recent(stamp, now)], [9.95])

    def test_heading_interpolation_wraps_at_pi_and_does_not_see_future(self):
        samples = [(9.9, math.radians(179)), (10.1, math.radians(-179))]
        self.assertAlmostEqual(aligned_heading(samples, 10.0, 10.12), math.pi)
        self.assertAlmostEqual(aligned_heading(samples, 10.0, 10.0), samples[0][1])
        self.assertIsNone(aligned_heading(samples, 10.0, 9.95))

    def test_gnss_covariance_bounds_any_horizontal_direction(self):
        covariance = [0.04, 0.03, 0.0, 0.03, 0.04, 0.0, 0.0, 0.0, 0.0]
        fix = fix_sample(1.0, 0, self.lat, self.lon, covariance)
        self.assertAlmostEqual(fix[3], math.sqrt(0.07))
        covariance[1] = covariance[3] = 0.1
        self.assertIsNone(fix_sample(1.0, 0, self.lat, self.lon, covariance)[3])

    def test_uncertain_pose_does_not_move_trusted_route_anchor(self):
        heading = [(9.98, self.yaw), (10.03, self.yaw)]
        good = (9.98, self.lat, self.lon, 0.08)
        self.preview.estimate(10.0, good, heading)
        committed = self.preview.last_match
        self.assertIsNotNone(committed)
        row = self.preview.estimate(10.04, (10.03, self.lat, self.lon, None), heading)
        self.assertIn("station_m", row)
        self.assertIsNone(self.preview.reference)
        self.assertEqual(self.preview.last_match, committed)


class MapEdgeTest(unittest.TestCase):
    def setUp(self):
        self.cfg = DetectorConfig()
        ds = 0.04
        s = np.arange(0, 12, ds)
        yaw = np.where(s < 5.0, 0.17 * s, 0.85 - 0.20 * (s - 5.0))
        tangent = np.column_stack((np.cos(yaw), np.sin(yaw)))
        self.path = np.cumsum(tangent * ds, axis=0)
        self.normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        self.visible = (s > 4.6) & (s < 9.0)

    def paint(self, offset):
        return (self.path + offset * self.normal)[self.visible]

    def test_each_single_edge_can_support_the_same_compound_bend(self):
        for side in (1, -1):
            with self.subTest(side=side):
                support = map_edge_support(self.path, self.paint(side * self.cfg.lane_width / 2),
                                           self.cfg.lane_width, self.cfg)
                self.assertGreaterEqual(support[0 if side > 0 else 1], self.cfg.min_extent)
                self.assertLess(support[1 if side > 0 else 0], self.cfg.min_extent)

    def test_adjacent_lane_and_transverse_line_do_not_confirm_a_boundary(self):
        adjacent_edge = self.paint(1.5 * self.cfg.lane_width)
        cross_line = np.array([self.path[160] + y * self.normal[160] for y in np.arange(-2.5, 2.5, 0.04)])
        for paint in (adjacent_edge, cross_line, np.empty((0, 2))):
            self.assertTrue(all(length < self.cfg.min_extent
                                for length in map_edge_support(self.path, paint, self.cfg.lane_width, self.cfg)))

    def test_one_edge_is_logged_separately_from_a_conflicting_camera_turn(self):
        assist = AssistPreview(1.75)
        assist.calibrated = True
        assist.stamp = 10.0
        assist.paint = self.paint(self.cfg.lane_width / 2)
        assist.lane = LaneEstimate(ok=True, kappa=-0.14, right=128, reach=7.0)
        row = {"stamp": 10.0}
        assist.add_result(row, self.path, 1.0)
        self.assertEqual(row["map_paint"], "left")
        self.assertEqual(row["camera_map_turn_disagreement"], 1)
        self.assertGreater(row["assist_front_deg"], 0)
        self.assertLess(row["camera_pp_deg"], 0)

    def test_curvature_preview_proposes_steering_only_with_mapped_evidence(self):
        assist = AssistPreview(1.75, curvature_config=CurvatureMapConfig())
        assist.calibrated = True
        assist.lane = LaneEstimate()
        assist.stamp = 10.0
        assist.paint = self.paint(self.cfg.lane_width / 2)
        row = {"stamp": 10.0}
        assist.add_result(row, self.path, 0.8)
        self.assertEqual(row["guidance_controller"], "map curvature feedback")
        self.assertEqual(row["map_paint"], "left")
        self.assertEqual(row["steer_preview_s"], 0.0)
        self.assertGreater(row["guidance_front_deg"], 0.0)
        self.assertLessEqual(row["guidance_speed_scale"], 0.8)
        self.assertGreater(row["baseline_guidance_front_deg"], 0.0)

        assist.stamp = 10.1
        row = {"stamp": 10.1}
        assist.add_result(row, None, 0.8)
        self.assertEqual(row["guidance_speed_scale"], 0.0)
        self.assertNotIn("guidance_front_deg", row)
        self.assertEqual(row["baseline_guidance_speed_scale"], 0.0)
        self.assertNotIn("baseline_guidance_front_deg", row)

    def test_guidance_holds_a_short_paint_gap_and_expires(self):
        guidance = MapGuidance(self.cfg.lane_width, self.cfg, PurePursuitConfig())
        one_edge = self.paint(self.cfg.lane_width / 2)
        self.assertEqual(guidance.update(1.0, self.path, None, None, 1.0).speed_scale, 0.0)
        confirmed = guidance.update(1.1, self.path, None, one_edge, 1.0)
        self.assertGreater(confirmed.speed_scale, 0.0)
        self.assertEqual(confirmed.status, "one mapped edge")
        gap = guidance.update(1.3, self.path, None, None, 1.0)
        self.assertEqual(gap.status, "short paint gap")
        self.assertLess(gap.speed_scale, confirmed.speed_scale)
        expired = guidance.update(1.5, self.path, None, None, 1.0)
        self.assertIsNone(expired.angle)
        self.assertEqual(expired.speed_scale, 0.0)

    def test_lost_pose_clears_previously_confirmed_paint(self):
        guidance = MapGuidance(self.cfg.lane_width, self.cfg, PurePursuitConfig())
        one_edge = self.paint(self.cfg.lane_width / 2)
        _ = guidance.update(1.0, self.path, None, one_edge, 1.0)
        lost = guidance.update(1.1, None, None, one_edge, 1.0)
        self.assertIsNone(lost.angle)
        self.assertEqual(lost.speed_scale, 0.0)
        self.assertEqual(guidance.update(1.2, self.path, None, None, 1.0).speed_scale, 0.0)


if __name__ == "__main__":
    unittest.main()

import math
from pathlib import Path
import sys
import unittest

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from map_lane_assist import (
    CurvatureMapConfig,
    TURN_DIRECTION_DEADBAND,
    evaluate_map_turn,
    follow_curvature_map,
    follow_map,
    in_vehicle_frame,
)
from pure_pursuit import PurePursuitConfig


class CurvatureMapTest(unittest.TestCase):
    def setUp(self):
        self.cfg = PurePursuitConfig()

    @staticmethod
    def circle(station, curvature):
        heading = station * curvature
        return np.column_stack((np.sin(heading) / curvature, (1.0 - np.cos(heading)) / curvature))

    @staticmethod
    def compound_route(pose_station):
        # A continuous transition from left to right, without an abrupt heading change.
        stations = np.linspace(-5.0, 10.0, 601)
        spacing = stations[1] - stations[0]
        midpoint = stations[:-1] + 0.5 * spacing
        heading = -0.144 * np.log(np.cosh(midpoint / 0.8))
        path = np.vstack(([0.0, 0.0], np.cumsum(spacing * np.column_stack((np.cos(heading), np.sin(heading))), axis=0)))
        position = [np.interp(pose_station, stations, path[:, axis]) for axis in range(2)]
        yaw = -0.144 * math.log(math.cosh(pose_station / 0.8))
        local_arc = (stations >= pose_station - 1.0) & (stations <= pose_station + 9.0)
        return in_vehicle_frame(path[local_arc], position, yaw)

    def test_both_circular_bends_match_bicycle_geometry_at_start_and_with_history(self):
        for start in (0.0, -0.57):
            for curvature in (0.23, -0.23):
                with self.subTest(start=start, curvature=curvature):
                    route = self.circle(np.arange(start, 10.0, 0.05), curvature)
                    angle, _, source = follow_curvature_map(route, None, 1.0, self.cfg)
                    expected = math.atan(self.cfg.wheelbase * curvature)
                    self.assertAlmostEqual(angle, expected, delta=math.radians(0.35))
                    self.assertEqual(source, "map curvature")

    def test_feedback_steers_toward_center_and_matches_route_heading(self):
        station = np.arange(-0.5, 10.0, 0.12)
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                offset = np.column_stack((station, np.full_like(station, sign * 0.35)))
                angle, _, _ = follow_curvature_map(offset, None, 1.0, self.cfg)
                self.assertGreater(sign * angle, 0.0)
                yaw = sign * 0.16
                heading = np.column_stack((station * math.cos(yaw), station * math.sin(yaw)))
                angle, _, _ = follow_curvature_map(heading, None, 1.0, self.cfg)
                self.assertGreater(sign * angle, 0.0)

    def test_compound_turn_changes_sign_smoothly(self):
        routes = [self.compound_route(station) for station in np.linspace(-3.5, 3.5, 71)]
        angles = [follow_curvature_map(route, None, 1.0, self.cfg)[0] for route in routes]
        baseline = [follow_map(route, None, 1.0, self.cfg)[0] for route in routes]
        self.assertGreater(angles[0], math.radians(10))
        self.assertLess(angles[-1], math.radians(-10))
        self.assertEqual(np.count_nonzero(np.diff(np.sign(angles))), 1)
        self.assertAlmostEqual(angles[35], baseline[35], delta=1e-9)
        self.assertLessEqual(max(np.abs(np.diff(angles))), max(np.abs(np.diff(baseline))) + 1e-9)

    def test_configured_time_preview_increases_correction_on_tightening_bend(self):
        stations = np.arange(-0.5, 10.0, 0.025)
        midpoint = stations[:-1] + 0.0125
        heading = 0.12 * midpoint + 0.012 * midpoint**2
        route = np.vstack(([0.0, 0.0], np.cumsum(0.025 * np.column_stack((np.cos(heading), np.sin(heading))), axis=0)))
        route -= route[20]
        nominal, _, _ = follow_curvature_map(route, None, 1.0, self.cfg)
        preview, _, _ = follow_curvature_map(route, None, 1.0, self.cfg,
                                             curvature_config=CurvatureMapConfig(preview_time_s=0.8))
        self.assertGreater(nominal, 0.0)
        self.assertGreater(preview, nominal)
        stationary_nominal, _, _ = follow_curvature_map(route, None, 0.0, self.cfg)
        stopped, _, _ = follow_curvature_map(route, None, 0.0, self.cfg,
                                             curvature_config=CurvatureMapConfig(preview_time_s=0.8))
        self.assertEqual(stopped, stationary_nominal)

    def test_guarded_opt_in_limits_uncertain_turn_and_preserves_baseline(self):
        route = self.compound_route(-1.3)
        legacy = follow_map(route, None, 1.0, self.cfg)
        baseline = evaluate_map_turn(route, None, 1.0, self.cfg, along_m=0.0, lateral_m=0.0, yaw_rad=0.0)
        self.assertEqual(baseline.angle, legacy[0])
        self.assertEqual(baseline.source, legacy[2])

        guarded = evaluate_map_turn(route, None, 1.0, self.cfg, curvature_config=CurvatureMapConfig())
        self.assertEqual(guarded.status, "ambiguous")
        self.assertLess(guarded.minimum_angle, -TURN_DIRECTION_DEADBAND)
        self.assertGreater(guarded.maximum_angle, TURN_DIRECTION_DEADBAND)
        self.assertLessEqual(abs(guarded.angle), TURN_DIRECTION_DEADBAND)
        self.assertEqual(guarded.speed_scale, 0.5)

    def test_compound_horizon_uses_the_same_moving_lookahead(self):
        route = self.compound_route(-0.8)
        nominal, target, source = follow_map(route, None, 1.0, self.cfg)
        improved, improved_target, improved_source = follow_curvature_map(
            route, None, 1.0, self.cfg, curvature_config=CurvatureMapConfig(preview_time_s=0.3),
        )
        self.assertEqual(improved, nominal)
        np.testing.assert_array_equal(improved_target, target)
        self.assertEqual(improved_source, source)

    def test_sustained_bend_correction_is_bounded_even_with_full_configured_weight(self):
        route = self.circle(np.arange(-0.5, 10.0, 0.05), 0.2) + [0.0, 1.0]
        nominal, _, _ = follow_map(route, None, 1.0, self.cfg)
        revised, _, source = follow_curvature_map(
            route, None, 1.0, self.cfg, curvature_config=CurvatureMapConfig(curvature_weight=1.0),
        )
        self.assertEqual(source, "map curvature")
        self.assertNotAlmostEqual(revised, nominal)
        self.assertLessEqual(abs(revised - nominal), TURN_DIRECTION_DEADBAND + 1e-12)

    def test_bounds_and_invalid_path_are_safe(self):
        station = np.arange(-0.5, 9, 0.12)
        offset_route = np.column_stack((station, np.full_like(station, 2.1)))
        angle, _, _ = follow_curvature_map(offset_route, None, 1.0, self.cfg)
        self.assertEqual(angle, self.cfg.max_steer)
        for route in (offset_route[:5], offset_route + [0.0, 3.0], offset_route * [-1.0, 1.0]):
            guarded = evaluate_map_turn(route, None, 1.0, self.cfg, curvature_config=CurvatureMapConfig())
            self.assertIsNone(guarded.angle)
            self.assertEqual(guarded.speed_scale, 0.0)
        self.assertIsNone(follow_curvature_map(offset_route, None, -1.0, self.cfg)[0])
        with self.assertRaises(ValueError):
            CurvatureMapConfig(preview_time_s=-0.1)
        with self.assertRaises(ValueError):
            CurvatureMapConfig(curvature_weight=1.1)


if __name__ == "__main__":
    unittest.main()

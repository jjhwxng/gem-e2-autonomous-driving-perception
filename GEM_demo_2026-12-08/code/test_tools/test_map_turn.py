import math
from pathlib import Path
import sys
import unittest

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from map_lane_assist import TURN_DIRECTION_DEADBAND, evaluate_map_turn, follow_map
from pure_pursuit import PurePursuitConfig


class MapTurnTest(unittest.TestCase):
    def setUp(self):
        self.cfg = PurePursuitConfig()
        self.station = np.linspace(0.0, 12.0, 241)

    def path(self, heading):
        ds = self.station[1] - self.station[0]
        segment_directions = np.column_stack((np.cos(heading[1:]), np.sin(heading[1:])))
        return np.vstack(([0.0, 0.0], np.cumsum(ds * segment_directions, axis=0)))

    def test_one_sided_turn_keeps_the_nominal_controller(self):
        for sign, status in ((1, "left"), (-1, "right")):
            with self.subTest(status=status):
                route = self.path(sign * 0.19 * self.station)
                nominal, target, source = follow_map(route, None, 1.0, self.cfg)
                turn = evaluate_map_turn(route, None, 1.0, self.cfg)
                self.assertEqual(turn.status, status)
                self.assertEqual(turn.angle, nominal)
                self.assertEqual(turn.source, source)
                np.testing.assert_allclose(turn.target, target)
                self.assertEqual(turn.speed_scale, 1.0)
                limiting_angle = turn.minimum_angle if sign > 0 else turn.maximum_angle
                self.assertGreater(sign * limiting_angle, TURN_DIRECTION_DEADBAND)

    def test_compound_bend_with_both_plausible_turns_creeps(self):
        route = self.path(0.28 * np.sin(2 * math.pi * self.station / 3.9))
        turn = evaluate_map_turn(route, None, 1.0, self.cfg)
        self.assertEqual(turn.status, "ambiguous")
        self.assertLess(turn.minimum_angle, -TURN_DIRECTION_DEADBAND)
        self.assertGreater(turn.maximum_angle, TURN_DIRECTION_DEADBAND)
        self.assertLessEqual(abs(turn.angle), TURN_DIRECTION_DEADBAND)
        self.assertGreater(turn.speed_scale, 0.0)
        self.assertLess(turn.speed_scale, 1.0)

    def test_strong_nominal_angle_is_limited_under_ambiguity(self):
        route = self.path(0.28 * np.sin(2 * math.pi * self.station / 3.9)) + [0.0, 0.35]
        nominal, _, _ = follow_map(route, None, 1.0, self.cfg)
        turn = evaluate_map_turn(route, None, 1.0, self.cfg, lateral_m=0.6)
        self.assertGreater(nominal, TURN_DIRECTION_DEADBAND)
        self.assertEqual(turn.status, "ambiguous")
        self.assertEqual(turn.angle, TURN_DIRECTION_DEADBAND)

    def test_pose_correction_on_straight_does_not_look_like_a_turn_switch(self):
        route = self.path(np.zeros_like(self.station))
        turn = evaluate_map_turn(route, None, 1.0, self.cfg)
        self.assertLess(turn.minimum_angle, -TURN_DIRECTION_DEADBAND)
        self.assertGreater(turn.maximum_angle, TURN_DIRECTION_DEADBAND)
        self.assertEqual(turn.status, "near straight")
        self.assertEqual(turn.angle, 0.0)
        self.assertEqual(turn.speed_scale, 1.0)

    def test_missing_target_in_a_pose_hypothesis_does_not_authorize_motion(self):
        route = self.path(np.zeros_like(self.station))[self.station <= 4.5]
        self.assertIsNotNone(follow_map(route, None, 1.0, self.cfg)[0])
        turn = evaluate_map_turn(route, None, 1.0, self.cfg, along_m=2.0)
        self.assertEqual(turn.status, "unavailable")
        self.assertIsNone(turn.angle)
        self.assertEqual(turn.speed_scale, 0.0)

    def test_route_starting_beyond_the_local_lookahead_cannot_validate_pose(self):
        route = self.path(np.zeros_like(self.station))[self.station >= 3.8]
        self.assertIsNotNone(follow_map(route, None, 1.0, self.cfg)[0])
        turn = evaluate_map_turn(route, None, 1.0, self.cfg)
        self.assertEqual(turn.status, "unavailable")
        self.assertIsNone(turn.angle)

    def test_invalid_bounds_and_nonfinite_reference_are_unavailable(self):
        route = self.path(np.zeros_like(self.station))
        turn = evaluate_map_turn(route, None, 1.0, self.cfg, yaw_rad=float("nan"))
        self.assertEqual(turn.status, "unavailable")
        route[3, 0] = float("nan")
        turn = evaluate_map_turn(route, None, 1.0, self.cfg)
        self.assertEqual(turn.status, "unavailable")
        self.assertIsNone(turn.target)


if __name__ == "__main__":
    unittest.main()

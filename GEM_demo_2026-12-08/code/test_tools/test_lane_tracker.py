"""Regression tests for cold-start lane fitting from camera images."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE))
from camera_geometry import GroundCamera
from lane_detector import LaneEstimate, LaneTracker, LineExtractor, arc_points
from pure_pursuit import curvature_to_steering, pure_pursuit


class LaneTrackerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cam = GroundCamera.load(CODE / "calibration.json")
        cls.extractor = LineExtractor(cls.cam)

    def paint_points(self, stripes, start=None):
        image = np.full((self.cam.height, self.cam.width, 3), 75, dtype=np.uint8)
        near = self.extractor.cfg.x_near if start is None else start
        for lateral, brightness, length in stripes:
            x = np.array([near, near + length, near + length, near])
            y = lateral + np.array([-0.065, -0.065, 0.065, 0.065])
            u, v, _ = self.cam.ground_to_pixel(x, y)
            polygon = np.rint(np.column_stack((u, v))).astype(np.int32)
            cv2.fillConvexPoly(image, polygon, (brightness,) * 3, cv2.LINE_AA)
        points, _, _ = self.extractor.extract(image)
        return points

    def test_recovers_straight_lane_with_competing_stripe(self):
        points = self.paint_points([
            (1.0, 240, 12.0),     # ego lane's left boundary
            (-1.95, 91, 12.0),    # faint right boundary
            (3.95, 240, 12.0),    # adjacent lane's far boundary
        ])

        tracker = LaneTracker()
        for _ in range(2):
            fit = tracker.update(points)
            self.assertTrue(fit.ok)
            self.assertGreater(fit.left, 0.0)
            self.assertAlmostEqual(fit.d, -0.475, delta=0.10)
            self.assertAlmostEqual(fit.path(length=6.0)[-1, 1], -0.475, delta=0.10)

    def test_short_markings_are_still_rejected(self):
        points = self.paint_points([(1.475, 240, 1.7), (-1.475, 240, 1.7)])

        self.assertGreater(len(points), 0)
        self.assertFalse(LaneTracker().update(points).usable)

    def test_recovers_straight_lane_from_two_distant_boundaries(self):
        points = self.paint_points([(1.475, 240, 5.0), (-1.475, 240, 5.0)], start=10.0)

        fit = LaneTracker().update(points)
        self.assertTrue(fit.ok)
        self.assertGreater(fit.left, 0.0)
        self.assertGreater(fit.right, 0.0)
        self.assertAlmostEqual(fit.path(length=6.0)[-1, 1], 0.0, delta=0.10)

    def test_one_distant_boundary_is_insufficient(self):
        points = self.paint_points([(1.475, 240, 5.0)], start=10.0)

        self.assertFalse(LaneTracker().update(points).usable)

    def test_distant_straight_does_not_replace_a_tracked_tight_bend(self):
        points = self.paint_points([(1.475, 240, 5.0), (-1.475, 240, 5.0)], start=10.0)
        for curvature in (-0.15, 0.15):
            with self.subTest(curvature=curvature):
                tracker = LaneTracker()
                tracker.est = LaneEstimate(ok=True, kappa=curvature)
                tracker.tracking = True

                held = tracker.update(points, dt=0.1)
                self.assertTrue(held.usable)
                self.assertFalse(held.ok)
                self.assertEqual(held.kappa, curvature)

                lost = tracker.update(points, dt=tracker.cfg.hold_time)
                self.assertFalse(lost.usable)
                straight = tracker.update(points, dt=0.1)
                self.assertTrue(straight.ok)
                self.assertAlmostEqual(straight.kappa, 0.0)

    def test_visible_curve_keeps_distant_parallel_leg_out_after_steering_hold(self):
        tracker = LaneTracker()
        curve = np.array([0.0, 0.0, 0.16])
        edge = arc_points(*curve, np.arange(4.0, 7.0, 0.02), -tracker.cfg.lane_width / 2)
        distant = self.paint_points([(1.475, 240, 5.0), (-1.475, 240, 5.0)], start=10.0)
        tracker._last_observed = (curve, False, True)

        self.assertIsNone(tracker._search_distant_straight(np.vstack((edge, distant))))
        self.assertTrue(tracker._search_distant_straight(distant).ok)

        x = np.arange(4.0, 7.0, 0.02)
        changed_curve = np.column_stack((x, np.full_like(x, -2.7)))
        self.assertFalse(tracker._retains_marking(changed_curve, curve, -1))
        self.assertIsNone(tracker._search_distant_straight(np.vstack((changed_curve, distant))))

    def test_recovery_does_not_relabel_a_continuing_right_stripe(self):
        tracker = LaneTracker()
        curve = np.array([0.0, 0.0, 0.16])
        stripe = arc_points(*curve, np.arange(4.0, 7.0, 0.02), -tracker.cfg.lane_width / 2)
        old = LaneEstimate(ok=True, kappa=curve[2], right=200, right_points=stripe)
        swapped = LaneEstimate(ok=True, left=200, left_points=stripe)
        with patch.object(tracker, "_search", return_value=old):
            self.assertTrue(tracker.update(stripe).ok)
        tracker.update(np.empty((0, 2)), dt=tracker.cfg.hold_time + 0.1)

        self.assertFalse(tracker.est.usable)
        self.assertFalse(tracker._preserves_marking_side(swapped))
        self.assertTrue(tracker._preserves_marking_side(old))
        unsupported_reversal = LaneEstimate(ok=True, kappa=-0.14, left=200)
        self.assertFalse(tracker._preserves_marking_side(unsupported_reversal))

    def test_projected_left_and_right_turns_produce_correct_steering(self):
        stations = np.arange(2.0, 11.0, 0.03)
        for curvature in (-0.22, -0.145, -0.10, 0.10, 0.145, 0.22):
            outer = 1 if curvature < 0 else -1
            edge_cases = ((-1, 1), (outer,))
            if abs(curvature) <= 0.10:
                edge_cases += ((-outer,),)
            for edges in edge_cases:
                with self.subTest(curvature=curvature, edges=edges):
                    image = np.full((self.cam.height, self.cam.width, 3), 75, dtype=np.uint8)
                    for edge in edges:
                        offset = edge * self.extractor.cfg.lane_width / 2
                        stripe = np.vstack((
                            arc_points(0, 0, curvature, stations, offset - 0.065),
                            arc_points(0, 0, curvature, stations[::-1], offset + 0.065),
                        ))
                        u, v, _ = self.cam.ground_to_pixel(*stripe.T)
                        polygon = np.rint(np.column_stack((u, v))).astype(np.int32)
                        cv2.fillPoly(image, [polygon], (235,) * 3, cv2.LINE_AA)
                    points, _, _ = self.extractor.extract(image)
                    tracker = LaneTracker()
                    if abs(curvature) > 0.10:
                        # A previous view established the turn. The current
                        # view can lose the inner boundary at this radius.
                        tracker.est = LaneEstimate(ok=True, kappa=curvature)
                        tracker.tracking = True
                    fit = tracker.update(points)
                    self.assertTrue(fit.ok)
                    angle, target, _ = pure_pursuit(fit.path(length=14.0, step=0.1), speed=1.5)
                    self.assertIsNotNone(target)
                    self.assertGreater(target[0], 0.0)
                    self.assertAlmostEqual(angle, curvature_to_steering(curvature), delta=0.02)

    def test_tight_bend_from_one_edge_requires_consistent_tracking(self):
        tracker = LaneTracker()
        fit = LaneEstimate(ok=True, right=200.0, kappa=0.18)
        self.assertFalse(tracker._supports_reacquisition(fit))

        tracker.tracking = True
        tracker.est = LaneEstimate(ok=True, kappa=-0.18)
        self.assertFalse(tracker._supports_reacquisition(fit))

        tracker.est = LaneEstimate(ok=True, kappa=0.17)
        self.assertTrue(tracker._supports_reacquisition(fit))

    def test_strong_outer_arc_recovery_requires_three_uninterrupted_frames(self):
        for curvature in (-0.21, 0.21):
            with self.subTest(curvature=curvature):
                tracker = LaneTracker()
                outer = np.copysign(tracker.cfg.lane_width / 2, -curvature)
                points = arc_points(0, 0, curvature, np.arange(3.0, 8.5, 0.01), outer)
                points = points[points[:, 0] >= tracker.cfg.x_near]

                self.assertFalse(tracker.update(points).usable)
                self.assertFalse(tracker.update(points).usable)
                self.assertFalse(tracker.update(np.empty((0, 2))).usable)
                self.assertFalse(tracker.update(points).usable)
                self.assertFalse(tracker.update(points).usable)
                fit = tracker.update(points)

                self.assertTrue(fit.ok)
                self.assertAlmostEqual(fit.kappa, curvature, delta=0.02)

    def test_strong_outer_arc_does_not_override_well_fit_boundaries(self):
        tracker = LaneTracker()
        outer = LaneEstimate(ok=True, right=300, kappa=0.21, rms=0.04, score=230)
        both = LaneEstimate(ok=True, left=100, right=120, rms=0.035, score=200)
        points = arc_points(0, 0, outer.kappa, np.arange(3.0, 8.5, 0.01), -outer.width / 2)
        tracker._observe_outer_arc(outer)
        tracker._observe_outer_arc(outer)

        with patch.object(tracker, "_measure", side_effect=[outer, both]):
            fit = tracker._search(points, np.ones(len(points)), retry=True)

        self.assertIs(fit, both)

    def test_missing_frame_breaks_confirmation_of_a_lane_jump(self):
        tracker = LaneTracker()
        initial = LaneEstimate(ok=True)
        jump = LaneEstimate(ok=True, d=0.8, kappa=0.12)
        points = np.empty((0, 2))

        with patch.object(tracker, "_measure", return_value=LaneEstimate()), patch.object(
            tracker, "_search", side_effect=[initial, jump, None, jump, jump]
        ):
            self.assertIs(tracker.update(points), initial)
            self.assertFalse(tracker.update(points).ok)
            self.assertFalse(tracker.update(points).ok)
            self.assertFalse(tracker.update(points).ok)
            self.assertIs(tracker.update(points), jump)

    def test_reacquisition_after_hold_expires_still_requires_confirmation(self):
        tracker = LaneTracker()
        initial = LaneEstimate(ok=True, kappa=-0.13)
        opposite_turn = LaneEstimate(ok=True, kappa=0.14)
        points = np.empty((0, 2))

        with patch.object(tracker, "_measure", return_value=LaneEstimate()), patch.object(
            tracker, "_search", side_effect=[initial, None, opposite_turn, None, opposite_turn, opposite_turn]
        ):
            self.assertIs(tracker.update(points), initial)
            self.assertTrue(tracker.update(points, dt=tracker.cfg.hold_time * 0.9).usable)
            for _ in range(3):
                self.assertFalse(tracker.update(points, dt=tracker.cfg.hold_time * 0.2).usable)
            self.assertIs(tracker.update(points), opposite_turn)

    def test_single_right_stripe_cannot_pull_the_lane_outside_the_car_path(self):
        tracker = LaneTracker()
        state = np.array([1.55, -0.10, 0.145])
        stations = np.arange(4.0, 8.0, 0.04)
        points = arc_points(*state, stations, -tracker.cfg.lane_width / 2)

        fit = tracker._measure(points, np.ones(len(points)), state)

        self.assertGreater(fit.right, 0)
        self.assertFalse(fit.ok)

    def test_single_right_stripe_still_supports_a_centered_curve(self):
        tracker = LaneTracker()
        state = np.array([0.0, 0.0, 0.145])
        stations = np.arange(4.0, 8.0, 0.04)
        points = arc_points(*state, stations, -tracker.cfg.lane_width / 2)

        fit = tracker._measure(points, np.ones(len(points)), state)

        self.assertTrue(fit.ok)
        self.assertGreater(fit.right, 0)

    def test_reacquisition_checks_even_the_highest_scoring_single_stripe(self):
        tracker = LaneTracker()
        state = np.array([-1.37, 0.41, 0.15])
        stations = np.arange(4.0, 7.5, 0.025)
        points = arc_points(*state, stations, -tracker.cfg.lane_width / 2)
        weights = np.ones(len(points))

        local_fit = tracker._measure(points, weights, state)
        self.assertTrue(local_fit.ok)
        self.assertGreater(local_fit.right, 0)
        with patch.object(tracker, "_refine", return_value=state):
            self.assertIsNone(tracker._search(points, weights, retry=True))


if __name__ == "__main__":
    unittest.main()

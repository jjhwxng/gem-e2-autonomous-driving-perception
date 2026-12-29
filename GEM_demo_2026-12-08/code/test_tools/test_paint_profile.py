from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lane_detector import DetectorConfig
from map_guidance import MapGuidance
from map_lane_assist import map_edge_support
from map_preview.paint_recovery import recover_stripe
from pure_pursuit import PurePursuitConfig
from simulation.paint_profile import PaintProfile


class PaintProfileTest(unittest.TestCase):
    def setUp(self):
        self.config = DetectorConfig()
        self.station = np.arange(0.0, 12.0, 0.15)
        self.route = np.c_[self.station, np.zeros_like(self.station)]
        paint_x = np.arange(4.0, 10.0, 0.04)
        self.points = np.c_[paint_x, np.full_like(paint_x, -2.2)]
        self.course = SimpleNamespace(station=np.r_[self.station, 12.0], route=self.route,
                                      lane_width=self.config.lane_width)
        self.sample = (np.arange(len(self.route)), np.zeros(2), 0.0)

    def profile(self, observed):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.npz"
            np.savez(path, station=self.station,
                     left_xy=np.full_like(self.route, np.nan), left_observed=np.zeros_like(observed),
                     right_xy=np.where(observed[:, None], self.route - [0, 2.2], np.nan), right_observed=observed)
            return PaintProfile(path, self.course)

    def test_offset_stripe_is_corroborated_by_observed_geometry(self):
        profile = self.profile(np.ones_like(self.station, dtype=bool))
        self.assertEqual(map_edge_support(self.route, self.points, self.course.lane_width, self.config), (0.0, 0.0))
        left, right = profile.support(self.route, self.sample, self.points, self.config)
        self.assertEqual(left, 0.0)
        self.assertGreater(right, 5.0)
        wrong_pose = (self.sample[0], np.array([0.0, 0.50]), self.sample[2])
        self.assertEqual(profile.support(self.route, wrong_pose, self.points, self.config), (0.0, 0.0))

    def test_unknown_sections_do_not_bridge_unobserved_paint(self):
        known = ((4.0 < self.station) & (self.station < 5.2)) | ((6.8 < self.station) & (self.station < 8.2))
        profile = self.profile(known)
        left, right = profile.support(self.route, self.sample, self.points, self.config)
        self.assertEqual(left, 0.0)
        self.assertLess(right, self.config.min_extent)
        self.assertEqual(profile.support(self.route, None, self.points, self.config), (0.0, 0.0))

    def test_provided_support_never_authorizes_motion_without_pose_or_paint(self):
        guidance = MapGuidance(self.course.lane_width, self.config, PurePursuitConfig())
        no_pose = guidance.update(0.0, None, None, self.points, 0.0, edge_support=(0.0, 5.0))
        no_paint = guidance.update(0.0, self.route, None, None, 0.0, edge_support=(0.0, 5.0))
        invalid = guidance.update(0.0, self.route, None, self.points, 0.0, edge_support=(float("nan"), 5.0))
        for result in (no_pose, no_paint, invalid):
            self.assertIsNone(result.angle)
            self.assertEqual(result.speed_scale, 0.0)

    def test_history_combines_adjacent_fragments_only_with_fresh_corroboration(self):
        profile = self.profile(np.ones_like(self.station, dtype=bool))
        earlier = self.points[(self.points[:, 0] >= 4.0) & (self.points[:, 0] < 5.5)]
        later = self.points[(self.points[:, 0] >= 5.5) & (self.points[:, 0] < 7.0)]
        profile.temporal_support(0.0, self.route, self.sample, earlier, self.config)
        combined, instant = profile.temporal_support(0.25, self.route, self.sample, later, self.config)
        self.assertLess(instant[1], self.config.min_extent)
        self.assertGreaterEqual(combined[1], self.config.min_extent)

        empty = np.empty((0, 2))
        combined, _ = profile.temporal_support(0.5, self.route, self.sample, empty, self.config)
        self.assertEqual(combined, (0.0, 0.0))
        combined, instant = profile.temporal_support(2.0, self.route, self.sample, later, self.config)
        self.assertEqual(combined, instant)

    def test_pose_outage_clears_old_paint_evidence(self):
        profile = self.profile(np.ones_like(self.station, dtype=bool))
        earlier = self.points[(self.points[:, 0] >= 4.0) & (self.points[:, 0] < 5.5)]
        later = self.points[(self.points[:, 0] >= 5.5) & (self.points[:, 0] < 7.0)]
        profile.temporal_support(0.0, self.route, self.sample, earlier, self.config)
        profile.temporal_support(0.25, None, None, later, self.config)
        combined, instant = profile.temporal_support(0.5, self.route, self.sample, later, self.config)
        self.assertEqual(combined, instant)

    def test_crawl_history_is_bounded_by_motion_and_still_requires_a_fresh_edge(self):
        profile = self.profile(np.ones_like(self.station, dtype=bool))
        earlier = self.points[(self.points[:, 0] >= 4.0) & (self.points[:, 0] < 5.5)]
        later = self.points[(self.points[:, 0] >= 5.5) & (self.points[:, 0] < 7.0)]
        profile.temporal_support(0.0, self.route, self.sample, earlier, self.config, speed=0.5)
        moved = np.array([0.8, 0.0])
        sample = (self.sample[0], moved, 0.0)
        combined, instant = profile.temporal_support(1.6, self.route - moved, sample, later - moved,
                                                      self.config, speed=0.5)
        self.assertGreaterEqual(combined[1], self.config.min_extent)
        self.assertLess(instant[1], self.config.min_extent)
        combined, _ = profile.temporal_support(1.7, self.route - moved, sample, None, self.config, speed=0.5)
        self.assertEqual(combined, (0.0, 0.0))
        combined, instant = profile.temporal_support(1.8, self.route - moved, sample, later - moved,
                                                      self.config, speed=0.0)
        self.assertEqual(combined, instant)

    def test_dense_fragments_require_near_current_paint_on_the_same_edge(self):
        observed = np.ones_like(self.station, dtype=bool)
        profile = self.profile(observed)
        x = np.arange(4.0, 10.0, 0.02)
        points = np.c_[x, np.full_like(x, -2.2)]
        fragments = points[(x < 5.0) | ((x >= 7.0) & (x < 8.5))]
        options = dict(speed=0.5, allow_fragmented=True)
        evidence = profile.temporal_evidence(0.0, self.route, self.sample, fragments, self.config, **options)
        self.assertLess(evidence.contiguous[1], self.config.min_extent)
        self.assertGreaterEqual(evidence.fragmented[1], self.config.min_extent)
        self.assertEqual(evidence.fragmented[0], 0.0)

        far = points[((x >= 6.0) & (x < 7.0)) | ((x >= 8.0) & (x < 9.5))]
        sparse = fragments[::10]
        wrong_side = fragments + [0, 4.4]
        for stamp, invalid in enumerate((far, sparse, wrong_side, None), start=1):
            evidence = profile.temporal_evidence(stamp, self.route, self.sample, invalid, self.config, **options)
            self.assertEqual(evidence.fragmented, (0.0, 0.0))

    def test_mapped_ridge_needs_one_continuous_stripe_with_dark_flanks(self):
        resolution = self.config.res
        y = 3 - (np.arange(150) + 0.5) * resolution
        x = 12 - (np.arange(300) + 0.5) * resolution
        extractor = SimpleNamespace(cfg=self.config, valid=np.ones((len(x), len(y)), dtype=bool),
                                    to_cell=lambda forward, left: ((3 - left) / resolution,
                                                                    (12 - forward) / resolution))
        stripe_x = np.arange(4, 10, 0.125)
        stripe = np.c_[stripe_x, np.zeros_like(stripe_x)]
        normal = np.broadcast_to([0.0, 1.0], stripe.shape)
        bins = np.floor(stripe_x / 0.5).astype(int)

        def length(bright):
            luminance = np.where(np.broadcast_to(bright, extractor.valid.shape), 185, 75).astype(np.uint8)
            top = np.repeat(luminance[..., None], 3, axis=2)
            return recover_stripe(top, extractor, stripe, normal, bins, 24, 0.5, self.config.min_extent)

        self.assertGreaterEqual(length(np.abs(y - 0.15) < 0.05), self.config.min_extent)
        self.assertEqual(length(y >= 0), 0.0)  # one-sided shadow step
        self.assertEqual(length(np.abs(x[:, None] - 7) < 0.06), 0.0)  # transverse marking
        self.assertEqual(length(np.abs(y - 0.65) < 0.05), 0.0)  # neighboring stripe
        self.assertEqual(length(False), 0.0)

    def test_recovered_edge_uses_normal_steering_without_renewing_hold(self):
        guidance = MapGuidance(self.course.lane_width, self.config, PurePursuitConfig())
        s = np.linspace(-0.4, 12.0, 125)
        curve = np.column_stack((5 * np.sin(s / 5), 5 * (1 - np.cos(s / 5))))
        ready = guidance.update(0.0, curve, None, self.points, 0.5, edge_support=(0.0, 3.0))
        recovered = guidance.update(0.5, curve, None, self.points, 0.5, edge_support=(0.0, 0.5),
                                    recovered_support=(0.0, 3.0))
        self.assertEqual(recovered.status, "recovered mapped edge")
        self.assertAlmostEqual(recovered.angle, ready.angle)
        self.assertEqual(recovered.speed_scale, guidance.hold_speed_scale)
        missing = guidance.update(0.55, curve, None, None, 0.5, recovered_support=(0.0, 3.0))
        self.assertIsNone(missing.angle)
        self.assertEqual(missing.speed_scale, 0.0)

    def test_short_history_anchor_checks_direction_and_distinct_map_bins(self):
        profile = self.profile(np.ones_like(self.station, dtype=bool))
        existing = self.points[(self.points[:, 0] >= 4.0) & (self.points[:, 0] < 7.2)]
        fragment = self.points[(self.points[:, 0] >= 5.05) & (self.points[:, 0] < 5.49)]
        fragment = np.repeat(fragment, 2, axis=0)
        transverse = np.c_[np.full(30, 5.25), -2.2 + np.linspace(-0.22, 0.22, 30)]
        profile.temporal_evidence(0.0, self.route, self.sample, existing, self.config, allow_weak_history=True)
        checked = profile.temporal_evidence(0.1, self.route, self.sample, fragment, self.config, allow_weak_history=True)
        self.assertLess(checked.contiguous[1], self.config.min_extent)
        self.assertGreaterEqual(checked.recovered[1], self.config.min_extent)
        rejected = profile.temporal_evidence(0.15, self.route, self.sample, transverse, self.config, allow_weak_history=True)
        self.assertEqual(rejected.recovered, (0.0, 0.0))
        profile.history.clear()
        for stamp in (0.2, 0.25, 0.3):
            checked = profile.temporal_evidence(stamp, self.route, self.sample, fragment, self.config, allow_weak_history=True)
            self.assertLess(checked.recovered[1], self.config.min_extent)

    def test_normal_anchor_uses_only_the_short_same_edge_history(self):
        profile = self.profile(np.ones_like(self.station, dtype=bool))
        old = self.points[(self.points[:, 0] >= 4.0) & (self.points[:, 0] < 7.2)]
        fragment = self.points[(self.points[:, 0] >= 5.05) & (self.points[:, 0] < 5.49)]
        fragment = np.repeat(fragment, 2, axis=0)
        options = dict(speed=0.5, allow_anchored_history=True)
        profile.temporal_evidence(0.0, self.route, self.sample, old, self.config, **options)
        anchored = profile.temporal_evidence(0.15, self.route, self.sample, fragment, self.config, **options)
        self.assertLess(anchored.contiguous[1], self.config.min_extent)
        self.assertGreaterEqual(anchored.recovered[1], self.config.min_extent)

        for timestamp, invalid in ((0.16, fragment + [0, 4.4]), (0.17, None), (2.3, fragment)):
            result = profile.temporal_evidence(timestamp, self.route, self.sample, invalid, self.config, **options)
            self.assertEqual(result.recovered, (0.0, 0.0))

    def test_weak_history_expires_at_crawl_without_renewing_old_bins(self):
        profile = self.profile(np.ones_like(self.station, dtype=bool))
        old = self.points[(self.points[:, 0] >= 4.0) & (self.points[:, 0] < 7.2)]
        fragment = self.points[(self.points[:, 0] >= 5.05) & (self.points[:, 0] < 5.49)]
        fragment = np.repeat(fragment, 2, axis=0)
        options = dict(speed=0.34, allow_weak_history=True)
        profile.temporal_evidence(0.0, self.route, self.sample, old, self.config, **options)
        movement = np.array([1.3, 0.0])
        sample = (self.sample[0], movement, 0.0)
        for stamp in (3.7, 3.8):
            evidence = profile.temporal_evidence(stamp, self.route - movement, sample, fragment - movement,
                                                 self.config, **options)
        self.assertLess(evidence.contiguous[1], self.config.min_extent)
        self.assertGreaterEqual(evidence.recovered[1], self.config.min_extent)
        expired = profile.temporal_evidence(5.1, self.route - movement, sample, fragment - movement,
                                            self.config, **options)
        self.assertLess(expired.recovered[1], self.config.min_extent)


if __name__ == "__main__":
    unittest.main()

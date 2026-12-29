"""Stop, pedestrian clearance, and latest-frame inference regressions."""

import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from camera_geometry import GroundCamera
from lane_detector import LaneEstimate, arc_points
from map_preview.field_inputs import CourseTrafficContext
from object_detector import Detection, ObjectWorker, RangeFinder
from traffic_control import TrafficControl


def sign(distance):
    return Detection("stop sign", 0.9, (350, 150, 380, 180), x=distance, y=-2.1, source="size")


def person(y, distance=3.0, *, box_top=140, source="depth"):
    u = 320 - 23 * y
    box = (u - 15, box_top, u + 15, box_top + 80)
    return Detection("person", 0.9, box, x=distance, y=y, source=source)


class TrafficControlTest(unittest.TestCase):
    def setUp(self):
        self.control = TrafficControl(2.95, stop_hold=3, crossings=2)
        self.now = 0

    def frame(self, *detections, speed=0.0, lane_seen=True, lane=None, dt=0.2):
        self.now += dt
        self.control.observe(self.now, detections, lane if lane is not None else LaneEstimate(ok=lane_seen))
        return self.control.update(self.now, speed, active=True)

    def cross(self, direction, *, box_top=140):
        for offset in (-3.2, -2.6, -1.7, -1.0, 0, 1.0, 1.7, 2.3, 2.5):
            decision = self.frame(person(direction * offset, box_top=box_top))
        return decision

    def test_pedestrian_brake_trigger_uses_measured_range(self):
        self.assertFalse(self.frame(person(0, distance=10.01)).stop)
        self.assertTrue(self.frame(person(0, distance=10.0)).stop)

    def test_map_can_add_occupancy_without_replacing_camera_clearance(self):
        lane = LaneEstimate(ok=True)
        observation = person(3.0, distance=7.0)
        self.assertFalse(self.frame(observation, lane=lane).stop)
        context = CourseTrafficContext(lane, np.array([[0.0, 2.8], [10.0, 2.8]]), 0.3)
        self.assertTrue(self.frame(observation, lane=context).stop)
        for _ in range(10):
            self.assertTrue(self.frame(observation, lane=context).stop)
        self.assertEqual(self.control.crossings_counted, 0)

    def test_pedestrian_with_clipped_feet_can_trigger_brake(self):
        self.control.pedestrian_range = 3.5  # Exercise the fallback below the camera's minimum measurable range.
        camera = GroundCamera.load(Path(__file__).resolve().parent.parent / "calibration.json")
        finder = RangeFinder(camera)
        detection = Detection("person", 0.9, (290, 130, 326, 350))
        finder.locate([detection])

        self.assertEqual(detection.source, "near")
        self.assertGreater(detection.x, self.control.pedestrian_range)
        self.assertTrue(self.frame(detection).stop)

    def test_sign_requires_measured_standstill_and_does_not_retrigger_at_same_sign(self):
        self.assertIsNone(self.frame(sign(9), speed=1.5).speed_limit)
        self.assertEqual(self.frame(sign(8), speed=1.5).speed_limit, 0.9)
        self.assertTrue(self.frame(sign(5), speed=1.5).stop)
        for _ in range(18):
            self.assertTrue(self.frame(speed=None).stop)
        for _ in range(12):
            self.assertTrue(self.frame(speed=0.0).stop)
        self.assertTrue(self.frame(speed=0.2).stop)
        for _ in range(15):
            self.assertTrue(self.frame(sign(4), speed=0.0).stop)
        self.frame(sign(4), speed=0.0)
        self.assertFalse(self.frame(sign(4), speed=0.0).stop)
        for _ in range(18):
            self.assertFalse(self.frame(sign(4), speed=0.0).stop)
        for _ in range(35):
            self.frame(speed=1.5)
        self.frame(sign(5), speed=1.5)
        self.assertEqual(self.frame(sign(5), speed=1.5).status, "braking for stop sign")

    def test_waits_for_both_individual_crossings(self):
        self.cross(1)
        self.assertEqual(self.control.crossings_counted, 1)
        for _ in range(12):
            self.assertEqual(self.frame().status, "waiting for crossing 2/2")
        self.cross(-1)
        self.assertEqual(self.control.crossings_counted, 2)
        for _ in range(4):
            self.assertTrue(self.frame().stop)
        for _ in range(3):
            decision = self.frame()
        self.assertFalse(decision.stop)

    def test_contained_low_confidence_box_does_not_create_a_second_blocker(self):
        self.control.crossings = 1
        for lateral in (-2.6, -1.7, -1.0):
            self.frame(person(lateral))
        full = person(0.0)
        fragment = replace(full, confidence=0.36, box=(305, 142, 322, 216), x=3.45, y=0.3)
        self.assertTrue(self.frame(full, fragment).stop)
        for lateral in (1.0, 1.8, 2.2, 2.5):
            self.assertTrue(self.frame(person(lateral)).stop)
        self.assertEqual(self.control.crossings_counted, 1)
        for _ in range(7):
            decision = self.frame()
        self.assertFalse(decision.stop)

    def test_contained_box_does_not_discard_an_established_second_track(self):
        full = person(0.0)
        second = person(1.5, distance=3.45)
        self.assertTrue(self.frame(full, second).stop)
        overlapped = replace(second, confidence=0.36, box=(305, 142, 322, 216))
        self.assertTrue(self.frame(full, overlapped).stop)
        self.assertEqual(len([track for track in self.control._people if track.blocking]), 2)

    def test_contained_box_can_brake_when_the_other_box_is_outside(self):
        full = person(2.0)
        x1, y1, _, y2 = full.box
        fragment = replace(full, confidence=0.36, box=(x1, y1 + 2, x1 + 17, y2 - 4), x=3.45, y=1.8)
        self.assertTrue(self.frame(full, fragment).stop)

    def test_new_person_on_the_exit_side_after_short_observed_gap_counts(self):
        self.cross(1)
        for _ in range(2):
            self.frame(dt=1 / 6)
        self.cross(-1, box_top=255)
        self.assertEqual(self.control.crossings_counted, 2)

    def test_returning_person_after_two_missed_frames_counts_once(self):
        self.cross(1)
        for _ in range(2):
            self.frame()
        self.assertTrue(self.cross(-1).stop)
        self.assertEqual(self.control.crossings_counted, 1)

    def test_completed_person_still_visible_after_one_missed_frame_counts_once(self):
        self.cross(1)
        self.frame()
        self.frame(person(3.2), dt=0.4)
        decision = self.cross(-1)
        self.assertTrue(decision.stop)
        self.assertEqual(self.control.crossings_counted, 1)

    def test_empty_frames_and_stale_yolo_do_not_clear_a_pedestrian(self):
        self.frame(person(-2.6))
        self.assertTrue(self.frame(person(-1.0)).stop)
        for _ in range(12):
            self.assertTrue(self.frame().stop)
        self.assertEqual(self.frame().status, "pedestrian obscured; holding brake")
        self.now += 1
        self.assertEqual(self.control.update(self.now, 0.0, active=True).status, "waiting for fresh YOLO results")
        self.assertTrue(self.frame().stop)

    def test_reacquires_a_briefly_obscured_pedestrian_at_the_visible_exit(self):
        self.control.crossings = 1
        for offset in (-2.6, -1.8, -1.0, 0.0, 1.0, 1.8):
            self.frame(person(offset))
        for _ in range(6):
            self.assertTrue(self.frame().stop)
        self.assertEqual(self.control.crossings_counted, 0)

        self.assertTrue(self.frame(person(2.2)).stop)
        self.assertEqual(self.control.crossings_counted, 0)
        self.assertTrue(self.frame(person(2.5)).stop)
        self.assertEqual(self.control.crossings_counted, 1)
        for _ in range(7):
            decision = self.frame()
        self.assertFalse(decision.stop)

    def test_unrelated_outside_detection_does_not_clear_an_obscured_pedestrian(self):
        self.control.crossings = 1
        self.frame(person(-2.6))
        self.assertTrue(self.frame(person(-1.0)).stop)
        for _ in range(6):
            self.frame()
        for _ in range(8):
            self.assertEqual(self.frame(person(2.3)).status, "pedestrian obscured; holding brake")
        self.assertEqual(self.control.crossings_counted, 0)

    def test_completed_crossing_does_not_release_another_obscured_pedestrian(self):
        self.control.crossings = 1
        self.frame(person(-2.6))
        self.assertTrue(self.frame(person(-1.0)).stop)
        for _ in range(12):
            self.frame()

        self.cross(-1)
        self.assertEqual(self.control.crossings_counted, 1)
        for _ in range(8):
            self.assertEqual(self.frame().status, "pedestrian obscured; holding brake")

    def test_stale_yolo_restarts_the_stop_sign_hold(self):
        self.frame(sign(4), speed=1.0)
        self.frame(sign(4), speed=1.0)
        for _ in range(12):
            self.assertTrue(self.frame().stop)
        self.now += 1
        self.assertTrue(self.control.update(self.now, 0.0, active=True).stop)
        for _ in range(15):
            self.assertTrue(self.frame().stop)
        self.frame()
        self.assertFalse(self.frame().stop)

    def test_moving_out_on_the_entry_side_is_not_a_crossing(self):
        for offset in (-3.0, -2.5, -1.8, -1.0, 0, 0.8, 0, -1.0, -1.7, -2.4, -2.6):
            decision = self.frame(person(offset))
        self.assertTrue(decision.stop)
        self.assertEqual(self.control.crossings_counted, 0)

    def test_person_first_seen_inside_lane_does_not_count_as_crossing(self):
        for offset in (-0.8, -0.4, 0.3, 1.0, 1.7, 2.2, 2.5):
            self.assertTrue(self.frame(person(offset)).stop)
        self.assertEqual(self.control.crossings_counted, 0)
        self.assertEqual(self.frame().status, "waiting for crossing 1/2")

    def test_person_still_in_curved_lane_beyond_eight_and_a_half_metres(self):
        lane = LaneEstimate(ok=True, kappa=0.08)

        def at(centre_x, offset=0.0):
            station = math.asin(lane.kappa * centre_x) / lane.kappa
            (x, y), = arc_points(lane.d, lane.psi, lane.kappa, [station], offset=offset)
            return self.frame(person(y, distance=x), lane=lane)

        self.assertFalse(at(7.1, -2.1).stop)
        for offset in (-1.65, -1.0, -0.3, 0.0):
            self.assertTrue(at(7.1, offset).stop)
        for centre_x in (7.45, 8.0, 8.45, 8.55, 8.65, 9.0):
            self.assertTrue(at(centre_x).stop)
        self.assertEqual(self.control.crossings_counted, 0)
        self.assertEqual(at(9.0).status, "pedestrian in lane (0/2 crossed)")

    def test_clipped_feet_cannot_confirm_a_visible_exit(self):
        for offset in (-3.0, -1.8, -1.0, 0, 1.0, 1.8):
            self.frame(person(offset))
        for offset in (2.2, 2.5, 2.8):
            self.assertTrue(self.frame(person(offset, source="near")).stop)
        self.assertEqual(self.control.crossings_counted, 0)
        self.frame(person(2.8))
        self.frame(person(2.9))
        self.assertEqual(self.control.crossings_counted, 1)

    def test_cannot_confirm_an_exit_during_lane_loss(self):
        for offset in (-3.0, -1.8, -1.0, 0, 1.0, 1.8):
            self.frame(person(offset))
        for offset in (2.2, 2.5, 2.8):
            self.assertTrue(self.frame(person(offset), lane_seen=False).stop)
        self.assertEqual(self.control.crossings_counted, 0)
        self.frame(person(2.8))
        self.frame(person(2.9))
        self.assertEqual(self.control.crossings_counted, 1)


class ObjectWorkerTest(unittest.TestCase):
    def test_busy_inference_only_keeps_the_most_recent_waiting_frame(self):
        started, release = Event(), Event()
        calls = []

        class Detector:
            def detect(self, image):
                calls.append(image)
                if image == 1:
                    started.set()
                    release.wait(timeout=2)
                if image == 3:
                    raise ValueError("simulated failure")
                return []

        class Finder:
            def locate(self, results):
                return results

        worker = ObjectWorker(Detector(), Finder())
        try:
            worker.submit(1, 0.0, None)
            self.assertTrue(started.wait(timeout=1))
            worker.submit(2, 0.2, None)
            worker.submit(3, 0.4, None)
            release.set()
            results = []
            deadline = monotonic() + 1
            while len(results) < 2 and monotonic() < deadline:
                results.extend(worker.drain())
                sleep(0.005)
            self.assertEqual(calls, [1, 3])
            self.assertEqual(len(results), 2)
            self.assertEqual(results[-1].error, "simulated failure")
        finally:
            release.set()
            worker.close()


if __name__ == "__main__":
    unittest.main()

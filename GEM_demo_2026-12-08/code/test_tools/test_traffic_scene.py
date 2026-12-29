"""Regression checks for the simulated pedestrian crossing approach."""

import sys
import unittest
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "simulation"))
from run_course import BODY_LENGTH_M, Camera, Car, TrafficScene
from camera_geometry import GroundCamera
from lane_detector import LaneEstimate
from traffic_control import TrafficControl


class StraightCourse:
    route = np.column_stack((np.arange(40, dtype=float), np.zeros(40)))
    normal = np.tile((0.0, 1.0), (len(route), 1))
    lane_width = 2.95

    def scene_locations(self, index):
        return index + 4, index + 20

    def meters(self, index):
        return self.route[index, 0]


class TrafficSceneTest(unittest.TestCase):
    def setUp(self):
        self.course = StraightCourse()
        self.camera = Camera(self.course, GroundCamera.load(CODE / "calibration.json"))
        self.scene = TrafficScene(self.course, 0, crossing_gap=8.5)

    def test_crossing_requires_a_served_sign_and_an_approach_in_range(self):
        for time, x, progress, sign_served in (
            (0.0, 6.0, 6.0, True),
            (1.0, 9.5, 10.0, True),
            (2.0, 10.0, 10.0, False),
            (3.0, 19.0, 19.0, True),
            (4.0, 21.0, 21.0, True),
        ):
            self.scene.detections(self.camera, Car(x, 0.0, 0.0), time, progress, sign_served)
            self.assertIsNone(self.scene.start)
        self.scene.detections(self.camera, Car(10.0, 0.0, 0.0), 5.0, 10.0, True)
        self.assertEqual(self.scene.start, 5.0)

    def test_slow_vehicle_observes_both_independent_crossings(self):
        traffic = TrafficControl(self.course.lane_width)
        car = Car(6.0, 0.0, 0.0, speed=0.85)
        first_wait = False
        for frame in range(250):
            time = frame / 10
            detections = self.scene.detections(self.camera, car, time, car.x, True)
            traffic.observe(time, detections, LaneEstimate(ok=True))
            decision = traffic.update(time, car.speed, active=True)
            if traffic.crossings_counted == 1:
                first_wait = True
                self.assertTrue(decision.stop)
                self.assertLessEqual(car.speed, traffic.standstill_speed)
            if traffic.crossings_counted == 2 and not decision.stop:
                break
            car.advance(0.0, 0.0 if decision.stop else 0.85, 0.1, 1.75)
        else:
            self.fail("the vehicle did not resume after both independent crossings")
        self.assertTrue(first_wait)
        self.assertLess(car.x, self.scene.crossing_station - BODY_LENGTH_M)


if __name__ == "__main__":
    unittest.main()

"""Check the optical projection and the unsupported-pose fallback."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / "simulation"), str(CODE)]
from archive_camera import ARCHIVE_VERSION, ArchiveCamera, calibration_vector, rotate
from camera_geometry import GroundCamera


class ArchiveCameraTest(unittest.TestCase):
    def setUp(self):
        self.camera = GroundCamera.load(CODE / "calibration.json")
        self.blank = np.zeros((self.camera.height, self.camera.width, 3), dtype=np.uint8)

    def make_archive(self, image):
        fixture = tempfile.TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        path = Path(fixture.name) / "views.npz"
        encoded = cv2.imencode(".png", image)[1].ravel()
        np.savez(path, version=ARCHIVE_VERSION, calibration=calibration_vector(self.camera),
                 encoded=encoded, offsets=[0, len(encoded)], poses=[[0., 0., 0.]],
                 frame_indices=[0])
        return ArchiveCamera(self.camera, path)

    def test_near_ground_parallax_matches_calibrated_world_point(self):
        target = np.array([7.0, 1.0])
        u, v, _ = self.camera.ground_to_pixel(*target)
        source = self.blank.copy()
        cv2.circle(source, (round(float(u)), round(float(v))), 5, (0, 0, 255), -1)
        archive = self.make_archive(source)
        car = SimpleNamespace(position=np.array([0.45, -0.18]), yaw=0.09)
        image = archive.render(car, self.blank)
        rows, columns = np.nonzero(image[:, :, 2] > 100)
        expected = self.camera.ground_to_pixel(*(rotate(-car.yaw) @ (target - car.position)))
        np.testing.assert_allclose([columns.mean(), rows.mean()], expected[:2], atol=1.0)

    def test_same_pose_preserves_original_pixels_in_supported_view(self):
        source = np.random.default_rng(484).integers(0, 256, size=self.blank.shape, dtype=np.uint8)
        archive = self.make_archive(source)
        pose = SimpleNamespace(position=np.zeros(2), yaw=0.)
        np.testing.assert_array_equal(archive.render(pose, self.blank)[20:-20, 20:-20], source[20:-20, 20:-20])

    def test_unsupported_translation_or_yaw_falls_back_to_atlas(self):
        archive = self.make_archive(self.blank)
        atlas = np.full_like(self.blank, 99)
        translated = SimpleNamespace(position=np.array([5.0, 0.0]), yaw=0.)
        turned = SimpleNamespace(position=np.array([0.0, 0.0]), yaw=0.40)
        for car in (translated, turned):
            with self.subTest(car=car):
                self.assertIs(archive.render(car, atlas), atlas)


if __name__ == "__main__":
    unittest.main()

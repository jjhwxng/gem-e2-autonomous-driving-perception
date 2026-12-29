"""Render a simulated pose from calibrated nearby photographs of the course."""

import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree


MAX_BASELINE_M = 1.2
MAX_YAW_CHANGE_RAD = np.deg2rad(12)
NEAR_ROAD_M = 13.0
FAR_SCENE_M = 25.0
IMAGE_BORDER_PX = 12.0
ARCHIVE_VERSION = 1


def calibration_vector(camera):
    return np.array(list(camera.to_dict().values()), dtype=np.float64)


def rotate(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


class ArchiveCamera:
    """Use one raw source view, with an atlas fallback when geometry runs out."""

    def __init__(self, camera, fixture_path):
        self.camera = camera
        self.size = (camera.width, camera.height)
        self.last_source_frame = None
        self.last_archive_fraction = 0.0
        with np.load(fixture_path) as fixture:
            if int(fixture["version"]) != ARCHIVE_VERSION:
                raise ValueError("unsupported archived camera fixture version")
            if not np.array_equal(calibration_vector(camera), fixture["calibration"]):
                raise ValueError("archived camera calibration differs from the simulation's")
            self.poses = fixture["poses"]
            self.frame_indices = fixture["frame_indices"]
            self.encoded = fixture["encoded"]
            self.offsets = fixture["offsets"]
        if (self.poses.ndim != 2 or self.poses.shape[1] != 3 or not len(self.poses)
                or not np.isfinite(self.poses).all()):
            raise ValueError("archived camera poses must be finite [east, north, yaw] rows")
        if (self.frame_indices.shape != (len(self.poses),)
                or self.offsets.shape != (len(self.poses) + 1,)
                or self.offsets[0] != 0 or self.offsets[-1] != len(self.encoded)
                or np.any(np.diff(self.offsets) <= 0)):
            raise ValueError("archived camera frame offsets are invalid")

        self.centers = np.array([pose[:2] + rotate(pose[2]) @ camera.C[:2] for pose in self.poses])
        self.index = cKDTree(self.centers)
        ground_to_vehicle = np.eye(3)
        ground_to_vehicle[:, 2] = -camera.C
        self.ground_to_image = camera.K @ camera.R.T @ ground_to_vehicle
        self.image_to_ground = np.linalg.inv(self.ground_to_image)
        self.vehicle_to_image = camera.K @ camera.R.T
        self.image_to_vehicle = camera.R @ np.linalg.inv(camera.K)
        u, v = np.meshgrid(np.arange(camera.width), np.arange(camera.height))
        ground_x, ground_y = camera.pixel_to_ground(u, v)
        ground_range = np.hypot(ground_x - camera.cam_x, ground_y - camera.cam_y)
        self.near = np.clip((FAR_SCENE_M - ground_range) / (FAR_SCENE_M - NEAR_ROAD_M), 0, 1)
        self.near = np.nan_to_num(self.near).astype(np.float32)
        border = np.minimum.reduce([u, v, camera.width - 1 - u, camera.height - 1 - v])
        self.source_alpha = np.clip(border / IMAGE_BORDER_PX, 0, 1).astype(np.float32)

    def match(self, car):
        center = car.position + rotate(car.yaw) @ self.camera.C[:2]
        indices = np.asarray(self.index.query_ball_point(center, MAX_BASELINE_M), dtype=np.intp)
        if not len(indices):
            return None
        heading_error = self.poses[indices, 2] - car.yaw
        heading_error = np.abs(np.arctan2(np.sin(heading_error), np.cos(heading_error)))
        distance = np.linalg.norm(self.centers[indices] - center, axis=1)
        error = (distance / MAX_BASELINE_M)**2 + (heading_error / MAX_YAW_CHANGE_RAD)**2
        error[heading_error > MAX_YAW_CHANGE_RAD] = np.inf
        best = int(np.argmin(error))
        return int(indices[best]) if np.isfinite(error[best]) else None

    @lru_cache(maxsize=24)
    def _frame(self, index):
        start, end = self.offsets[index:index + 2]
        image = cv2.imdecode(self.encoded[start:end], cv2.IMREAD_COLOR)
        if image is None or image.shape != (self.camera.height, self.camera.width, 3):
            raise ValueError("archived camera frame is unreadable or has the wrong dimensions")
        return np.dstack([image.astype(np.float32) * self.source_alpha[..., None], self.source_alpha])

    def render(self, car, atlas_frame):
        index = self.match(car)
        if index is None:
            self.last_source_frame = None
            self.last_archive_fraction = 0.0
            return atlas_frame
        source = self.poses[index]
        translation = rotate(-source[2]) @ (car.position - source[:2])
        direction = np.eye(3)
        direction[:2, :2] = rotate(car.yaw - source[2])
        transform = direction.copy()
        transform[:2, 2] = translation
        # Ground-plane parallax for nearby pavement. Translation has little
        # effect on the angular locations of far scenery and the sky.
        ground = self.ground_to_image @ transform @ self.image_to_ground
        distant = self.vehicle_to_image @ direction @ self.image_to_vehicle
        image = self._frame(index)
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        near = cv2.warpPerspective(image, ground, self.size, flags=flags)
        far = cv2.warpPerspective(image, distant, self.size, flags=flags)
        warped = self.near[..., None] * near + (1 - self.near[..., None]) * far
        self.last_source_frame = int(self.frame_indices[index])
        self.last_archive_fraction = float(warped[..., 3].mean())
        bgr = warped[..., :3] + (1 - warped[..., 3:]) * atlas_frame
        return np.clip(np.rint(bgr), 0, 255).astype(np.uint8)


def build_fixture(bag_path, calibration_path, output):
    from build_track import IMAGE_TOPIC, Bag, GroundCamera, parse_image, world_rear

    camera = GroundCamera.load(calibration_path)
    bag = Bag(bag_path)
    reference = world_rear(bag)
    frame_indices, poses, stamps, encoded, offsets = [], [], [], [], [0]
    for i in range(bag.count(IMAGE_TOPIC)):
        image, metadata = parse_image(bag.raw(IMAGE_TOPIC, i))
        stamp = metadata["stamp"]
        if not reference.t[0] <= stamp <= reference.t[-1]:
            continue
        if image.shape != (camera.height, camera.width, 3):
            continue
        success, data = cv2.imencode(".png", image)
        if not success:
            raise RuntimeError(f"could not encode archived frame {i}")
        poses.append(reference.pose(stamp))
        frame_indices.append(i)
        stamps.append(stamp)
        encoded.append(data.ravel())
        offsets.append(offsets[-1] + data.size)
    if not encoded:
        raise ValueError("the archive has no calibrated RGB frames with matching INS timestamps")
    with output.open("wb") as fixture:
        np.savez_compressed(fixture, version=ARCHIVE_VERSION, source_bag=bag.path.name,
                            calibration=calibration_vector(camera), poses=poses, stamps=stamps,
                            frame_indices=frame_indices, encoded=np.concatenate(encoded), offsets=offsets)
    print(f"Saved {len(poses)} calibrated RGB views to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, default=Path(__file__).resolve().parents[1] / "calibration.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    build_fixture(args.bag, args.calibration, args.out)


if __name__ == "__main__":
    main()

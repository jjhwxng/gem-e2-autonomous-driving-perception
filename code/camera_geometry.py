"""Flat-ground camera model: image pixels <-> metres in the vehicle frame.

Vehicle frame: origin on the ground under the centre of the rear axle,
x forward, y left, z up. This is the frame Pure Pursuit works in.

Camera optical frame: x right, y down, z forward (ROS convention).
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


def _rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# Camera looking straight ahead and level: optical z -> vehicle x, optical x -> -y, optical y -> -z.
_LEVEL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


@dataclass
class GroundCamera:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    cam_height: float  # optical centre above the road, metres
    pitch_deg: float  # positive = looking down
    roll_deg: float = 0.0  # positive = right side of the image lower in the world
    yaw_deg: float = 0.0  # positive = camera turned to the left
    cam_x: float = 0.0  # optical centre ahead of the rear axle, metres
    cam_y: float = 0.0  # optical centre left of the vehicle centreline, metres

    def __post_init__(self):
        self.K = np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])
        self.R = (
            _rot_z(np.radians(self.yaw_deg))
            @ _rot_y(np.radians(self.pitch_deg))
            @ _rot_x(np.radians(self.roll_deg))
            @ _LEVEL
        )
        self.C = np.array([self.cam_x, self.cam_y, self.cam_height])

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        return cls(**data["camera"])

    def to_dict(self):
        return asdict(self)

    def vanishing_point(self, bearing_deg=0.0):
        """Pixel where road lines heading `bearing_deg` to the left of straight ahead converge."""
        a = np.radians(bearing_deg)
        pc = self.R.T @ np.array([np.cos(a), np.sin(a), 0.0])
        return self.fx * pc[0] / pc[2] + self.cx, self.fy * pc[1] / pc[2] + self.cy

    def pixel_to_ground(self, u, v):
        """Pixels -> (x, y) on the road in the vehicle frame. NaN above the horizon."""
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        rays = np.stack([(u - self.cx) / self.fx, (v - self.cy) / self.fy, np.ones_like(u)], axis=-1)
        rays = rays @ self.R.T
        down = rays[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(down < -1e-6, -self.cam_height / down, np.nan)
        x = self.C[0] + s * rays[..., 0]
        y = self.C[1] + s * rays[..., 1]
        return x, y

    def ground_to_pixel(self, x, y, z=0.0):
        """Vehicle-frame points -> pixels (u, v) and depth along the optical axis."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        p = np.stack([x - self.C[0], y - self.C[1], np.broadcast_to(z - self.C[2], x.shape)], axis=-1)
        pc = p @ self.R
        depth = pc[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.fx * pc[..., 0] / depth + self.cx
            v = self.fy * pc[..., 1] / depth + self.cy
        return u, v, depth

    def camera_to_vehicle(self, pts):
        """(N,3) points in the optical frame -> vehicle frame."""
        return np.asarray(pts) @ self.R.T + self.C

    def bev_maps(self, x_range, y_range, res):
        """Lookup maps for cv2.remap that produce a top view.

        Row 0 is the far edge, column 0 is the left edge (y = y_range[1]).
        Returns (map_u, map_v, valid mask).
        """
        xs = np.arange(x_range[1], x_range[0], -res) - res / 2
        ys = np.arange(y_range[1], y_range[0], -res) - res / 2
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        u, v, depth = self.ground_to_pixel(gx, gy)
        valid = (depth > 0.1) & (u >= 0) & (u <= self.width - 1) & (v >= 0) & (v <= self.height - 1)
        return u.astype(np.float32), v.astype(np.float32), valid

    def warp_bev(self, image, x_range, y_range, res):
        mu, mv, valid = self.bev_maps(x_range, y_range, res)
        out = cv2.remap(image, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return out, valid

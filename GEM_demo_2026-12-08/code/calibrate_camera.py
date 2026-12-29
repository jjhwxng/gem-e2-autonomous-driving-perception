"""Measure how the front camera sits relative to the road.

The pose in /tf_static comes from the vehicle model, not from a measurement,
so it is checked here against the data:

  motion     On straight stretches the road surface seen in one frame must
             land on the same road surface in the next frame once the top view
             is shifted by the distance the INS says the car moved. Only
             texture that changes along the driving direction is compared, so
             lane lines parallel to the motion do not dominate.
  horizon    Straight lane lines must meet on the horizon. This needs no INS
             and is used as an independent cross-check of the pitch.

Usage:
    python3 calibrate_camera.py --bag <bag with camera, camera_info, /navsatfix, /imu, /tf_static>
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

import detect_lanes
from camera_geometry import GroundCamera
from ego_motion import EgoMotion
from rosbag_reader import Bag, TfTree, parse_camera_info, parse_image

IMAGE_TOPIC = "/zed/zed_node/rgb/image_rect_color"
INFO_TOPIC = "/zed/zed_node/rgb/camera_info"
OPTICAL_FRAME = "zed_left_camera_optical_frame"

RES = 0.04  # top-view cell, metres
NEAR, FAR = 3.2, 12.0  # road strip compared, metres ahead of the camera
HALF_WIDTH = 4.0
LAST_ROW = 335  # rows below this show the vehicle itself


class MotionCheck:
    def __init__(self, frames, stamps, ego, intr):
        self.gray = frames
        self.intr = intr
        self.pairs = []
        for i in range(len(frames) - 1):
            t0, t1 = stamps[i], stamps[i + 1]
            dx, dy, dyaw = ego.relative(t0, t1)
            if t1 - t0 > 0.8 or not 0.8 < dx < 2.6 or abs(math.degrees(dyaw)) > 1.0:
                continue
            self.pairs.append((i, dx, dy, dyaw))

    def camera(self, height, pitch, roll=0.0, yaw=0.0):
        return GroundCamera(*self.intr, height, pitch, roll, yaw, 0.0, 0.0)

    def _pair(self, cam, i, dx, dy, dyaw):
        xs = np.arange(FAR, NEAR + dx, -RES)
        ys = np.arange(HALF_WIDTH, -HALF_WIDTH, -RES)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        px, py = gx - dx, gy - dy
        c, s = math.cos(dyaw), math.sin(dyaw)
        u0, v0, d0 = cam.ground_to_pixel(gx, gy)
        u1, v1, d1 = cam.ground_to_pixel(c * px + s * py, -s * px + c * py)
        w = self.intr[4]
        ok = (d0 > 0) & (d1 > 0)
        for u, v in ((u0, v0), (u1, v1)):
            ok &= (u > 2) & (u < w - 3) & (v > 2) & (v < LAST_ROW)
        ok = cv2.erode(ok.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        if ok.sum() < 2000:
            return np.nan
        a = cv2.remap(self.gray[i], u0.astype(np.float32), v0.astype(np.float32), cv2.INTER_LINEAR)
        b = cv2.remap(self.gray[i + 1], u1.astype(np.float32), v1.astype(np.float32), cv2.INTER_LINEAR)
        a = cv2.Sobel(cv2.GaussianBlur(a, (0, 0), 2.5), cv2.CV_32F, 0, 1, ksize=3)[ok]
        b = cv2.Sobel(cv2.GaussianBlur(b, (0, 0), 2.5), cv2.CV_32F, 0, 1, ksize=3)[ok]
        a = a - a.mean()
        b = b - b.mean()
        return float((a * b).sum() / (math.sqrt(float((a * a).sum() * (b * b).sum())) + 1e-9))

    def scores(self, height, pitch, roll=0.0, yaw=0.0):
        cam = self.camera(height, pitch, roll, yaw)
        return np.array([self._pair(cam, *p) for p in self.pairs])

    def fit(self):
        heights = np.arange(1.60, 2.151, 0.05)
        pitches = np.arange(2.5, 6.51, 0.5)
        grid = np.array([[np.nanmean(self.scores(h, p)) for p in pitches] for h in heights])
        a, b = np.unravel_index(np.argmax(grid), grid.shape)
        start = np.array([heights[a], pitches[b], 0.0, 0.0])
        result = minimize(
            lambda x: -np.nanmean(self.scores(*x)),
            start,
            method="Nelder-Mead",
            options={"xatol": 0.005, "fatol": 1e-5, "initial_simplex": start + np.vstack([np.zeros(4), np.diag([0.05, 0.3, 0.5, 0.5])])},
        )
        return result.x, -result.fun


def horizon_from_lane_lines(images):
    """Vanishing points of straight left/right line pairs: array of (u, v)."""
    points = []
    for img in images:
        lines = []
        for chain in detect_lanes.link_chains(detect_lanes.ridge_score(img)):
            xs = np.array([p[0] for p in chain], float)
            ys = np.array([p[1] for p in chain], float)
            if np.ptp(ys) < 70 or len(chain) < 20:
                continue
            line = np.polyfit(ys, xs, 1)
            rms = math.sqrt(float(np.mean((np.polyval(line, ys) - xs) ** 2)))
            bow = abs(np.polyfit(ys, xs, 2)[0]) * (np.ptp(ys) / 2) ** 2
            if rms > 1.2 or bow > 1.5:
                continue
            lines.append((line, float(np.polyval(line, 330))))
        lefts = [l for l in lines if l[1] < 300]
        rights = [l for l in lines if l[1] > 340]
        if not lefts or not rights:
            continue
        (a1, b1), (a2, b2) = max(lefts, key=lambda l: l[1])[0], min(rights, key=lambda l: l[1])[0]
        if abs(a1 - a2) < 0.3:
            continue
        v = (b2 - b1) / (a1 - a2)
        points.append((a1 * v + b1, v))
    return np.array(points)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bag", required=True)
    parser.add_argument("--out", default=str(Path(__file__).with_name("calibration.json")))
    args = parser.parse_args()

    bag = Bag(args.bag)
    info = parse_camera_info(bag.raw(INFO_TOPIC, 0))
    K = info["K"]
    intr = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]), int(info["width"]), int(info["height"]))
    print(f"intrinsics from {INFO_TOPIC}: fx {intr[0]:.3f} fy {intr[1]:.3f} cx {intr[2]:.3f} cy {intr[3]:.3f}, {intr[4]}x{intr[5]}, distortion {info['D'].tolist()}")

    # The wheel joints are published on /tf; one message is enough for their fixed positions.
    tree = TfTree(bag, ("/tf_static", "/tf"), max_messages=5)
    T_base_cam = tree.transform("base_link", OPTICAL_FRAME)
    T_foot_cam = tree.transform("base_footprint", OPTICAL_FRAME)
    rear_x = float(tree.transform("base_link", "rear_left_wheel_link")[0, 3])
    wheelbase = float(tree.transform("base_link", "left_steering_hinge_link")[0, 3] - rear_x)
    nominal_pitch = math.degrees(math.asin(-T_foot_cam[2, 2]))
    nominal_height = float(T_foot_cam[2, 3])
    cam_x = float(T_base_cam[0, 3] - rear_x)
    cam_y = float(T_base_cam[1, 3])
    print(f"vehicle model: wheelbase {wheelbase:.3f} m, camera {cam_x:.3f} m ahead of the rear axle, {cam_y:.3f} m left, {nominal_height:.3f} m high, pitched {nominal_pitch:.2f} deg down")

    ego = EgoMotion(bag)
    images = []
    stamps = []
    for i in range(bag.count(IMAGE_TOPIC)):
        img, meta = parse_image(bag.raw(IMAGE_TOPIC, i))
        images.append(img)
        stamps.append(meta["stamp"])
    gray = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) for img in images]

    check = MotionCheck(gray, np.array(stamps), ego, intr)
    print(f"motion check: {len(check.pairs)} straight frame pairs out of {len(images)} frames")
    (height, pitch, roll, yaw), score = check.fit()
    print(f"  best fit: height {height:.3f} m, pitch {pitch:.2f} deg, roll {roll:.2f} deg, yaw {yaw:.2f} deg, correlation {score:.3f}")
    nominal_score = float(np.nanmean(check.scores(nominal_height, nominal_pitch)))
    print(f"  the vehicle-model pose scores {nominal_score:.3f}")

    per_pair = {k: check.scores(*v) for k, v in {"fit": (height, pitch, roll, yaw), "h+": (height + 0.05, pitch, roll, yaw), "h-": (height - 0.05, pitch, roll, yaw), "p+": (height, pitch + 0.25, roll, yaw), "p-": (height, pitch - 0.25, roll, yaw)}.items()}
    rng = np.random.default_rng(0)
    est = []
    for _ in range(500):
        pick = rng.integers(0, len(check.pairs), len(check.pairs))
        m = {k: np.nanmean(v[pick]) for k, v in per_pair.items()}
        dh = 0.5 * (m["h-"] - m["h+"]) / (m["h-"] - 2 * m["fit"] + m["h+"]) * 0.05
        dp = 0.5 * (m["p-"] - m["p+"]) / (m["p-"] - 2 * m["fit"] + m["p+"]) * 0.25
        est.append((height + dh, pitch + dp))
    est = np.array(est)
    print(f"  spread when resampling the pairs: height +-{est[:, 0].std():.3f} m, pitch +-{est[:, 1].std():.2f} deg")

    vps = horizon_from_lane_lines(images)
    cam = GroundCamera(*intr, height, pitch, roll, yaw, cam_x, cam_y)
    predicted = cam.vanishing_point()
    horizon = None
    if len(vps) >= 10:
        horizon = (float(np.median(vps[:, 0])), float(np.median(vps[:, 1])))
        horizon_pitch = math.degrees(math.atan((intr[3] - horizon[1]) / intr[1]))
        print(f"horizon check: lane lines meet at column {horizon[0]:.1f}, row {horizon[1]:.1f} ({len(vps)} frames) -> pitch {horizon_pitch:.2f} deg")
        print(f"  the fitted pose predicts column {predicted[0]:.1f}, row {predicted[1]:.1f}")

    out = {
        "camera": cam.to_dict(),
        "vehicle": {"wheelbase": wheelbase, "rear_axle_x_in_base_link": rear_x},
        "source": {
            "bag": str(bag.path),
            "intrinsics": INFO_TOPIC,
            "pose": "height, pitch, roll, yaw fitted from road motion on straights (calibrate_camera.py)",
            "position": "cam_x and cam_y from /tf_static (vehicle model, not measured)",
            "motion_pairs": len(check.pairs),
            "motion_correlation": score,
            "vehicle_model_height": nominal_height,
            "vehicle_model_pitch_deg": nominal_pitch,
            "vehicle_model_correlation": nominal_score,
            "lane_line_vanishing_point": horizon,
            "fitted_vanishing_point": [float(predicted[0]), float(predicted[1])],
        },
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()

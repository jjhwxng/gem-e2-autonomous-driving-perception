"""Check lane waypoints and Pure Pursuit steering against how the car was
actually driven, using a bag that has the camera and the INS.

For every camera frame:
  * lane centre waypoints in the vehicle frame (lane_detector)
  * where the car really went during the next few metres (INS), in the same frame
  * the Pure Pursuit steering angle on the waypoints
  * the steering angle the driver must have used (bicycle model: atan(L * yaw_rate / speed))

Usage:
    python3 evaluate_with_ins.py --bag <bag> --out <folder>
"""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from camera_geometry import GroundCamera
from ego_motion import EgoMotion
from lane_detector import DetectorConfig, LaneTracker, LineExtractor, arc_offset
from lane_view import CYAN, camera_panel, label, side_by_side, top_panel
from pure_pursuit import PurePursuitConfig, pure_pursuit
from rosbag_reader import Bag, parse_image
from run_on_bag import to_h264

IMAGE_TOPIC = "/zed/zed_node/rgb/image_rect_color"
HERE = Path(__file__).parent


def ins_lever_arm(ego):
    """How far ahead of the rear axle the INS position is, and the heading offset.

    A point ahead of the rear axle moves sideways in a turn: the angle between
    its direction of travel and the vehicle heading is atan(arm * curvature).
    """
    ve = np.gradient(ego.east, ego.t)
    vn = np.gradient(ego.north, ego.t)
    k = 15
    kernel = np.ones(k) / k
    ve = np.convolve(ve, kernel, mode="same")
    vn = np.convolve(vn, kernel, mode="same")
    speed = np.hypot(ve, vn)
    course = np.arctan2(vn, ve)
    slip = np.angle(np.exp(1j * (course - ego.yaw)))
    curvature = ego.yaw_rate / np.maximum(speed, 0.1)
    use = (speed > 1.5) & (np.abs(slip) < 0.5)
    A = np.stack([np.ones(use.sum()), curvature[use]], axis=1)
    (bias, arm), *_ = np.linalg.lstsq(A, np.tan(slip[use]), rcond=None)
    resid = np.tan(slip[use]) - A @ np.array([bias, arm])
    return float(arm), float(bias), float(np.degrees(np.std(resid)))


class RearAxle:
    """Rear-axle pose over time from the INS pose and its lever arm."""

    def __init__(self, ego, arm, yaw_bias):
        self.ego = ego
        self.yaw = ego.yaw + yaw_bias
        self.x = ego.east - arm * np.cos(self.yaw)
        self.y = ego.north - arm * np.sin(self.yaw)
        self.t = ego.t
        vx = np.gradient(self.x, self.t)
        vy = np.gradient(self.y, self.t)
        k = 15
        kernel = np.ones(k) / k
        self.speed = np.convolve(np.hypot(vx, vy), kernel, mode="same")
        self.dist = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(self.x), np.diff(self.y)))])

    def pose(self, t):
        return np.interp(t, self.t, self.x), np.interp(t, self.t, self.y), np.interp(t, self.t, self.yaw)

    def relative(self, t_ref, t):
        x0, y0, yaw0 = self.pose(t_ref)
        x, y, yaw = self.pose(t)
        c, s = math.cos(yaw0), math.sin(yaw0)
        return c * (x - x0) + s * (y - y0), -s * (x - x0) + c * (y - y0), yaw - yaw0

    def future_path(self, t_ref, length):
        """Positions over the next `length` metres, in the vehicle frame at t_ref: (N,2), distance travelled (N,)."""
        d0 = np.interp(t_ref, self.t, self.dist)
        i0 = int(np.searchsorted(self.t, t_ref))
        i1 = int(np.searchsorted(self.dist, d0 + length))
        idx = np.arange(i0, min(i1 + 1, len(self.t)))
        if idx.size < 2:
            return np.zeros((0, 2)), np.zeros(0)
        x, y, _ = self.relative(t_ref, self.t[idx])
        return np.stack([x, y], axis=1), self.dist[idx] - d0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bag", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--calibration", default=str(HERE / "calibration.json"))
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--hold-time", type=float, default=None, help="seconds the last lane is kept when a frame gives none; set above the frame spacing for bags with a slow camera topic")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cam = GroundCamera.load(args.calibration)
    wheelbase = json.loads(Path(args.calibration).read_text())["vehicle"]["wheelbase"]
    cfg = DetectorConfig()
    if args.hold_time is not None:
        cfg.hold_time = args.hold_time
    pp_cfg = PurePursuitConfig(wheelbase=wheelbase)
    extractor = LineExtractor(cam, cfg)
    tracker = LaneTracker(cfg)

    bag = Bag(args.bag)
    ego = EgoMotion(bag)
    arm, yaw_bias, slip_std = ins_lever_arm(ego)
    print(f"INS position is {arm:.2f} m ahead of the rear axle; heading offset {math.degrees(yaw_bias):+.2f} deg (fit scatter {slip_std:.2f} deg)")
    rear = RearAxle(ego, arm, yaw_bias)

    writer = None
    rows = []
    prev_t = None
    n = bag.count(IMAGE_TOPIC)
    for i in range(n):
        img, info = parse_image(bag.raw(IMAGE_TOPIC, i))
        t = info["stamp"]
        if t < rear.t[0] or t > rear.t[-1]:
            continue
        dt = None
        if prev_t is not None:
            dt = t - prev_t
            tracker.predict(*rear.relative(prev_t, t))
        prev_t = t
        points, mask, top = extractor.extract(img)
        est = tracker.update(points, dt)

        speed = float(np.interp(t, rear.t, rear.speed))
        yaw_rate = float(ego.yaw_rate_at(t))
        driver_curv = yaw_rate / speed if speed > 0.8 else float("nan")
        driver_steer = math.atan(wheelbase * driver_curv) if speed > 0.8 else float("nan")
        actual, travelled = rear.future_path(t, 12.0)

        # Pure Pursuit fed with the path the car really took: checks the steering law by itself.
        steer_on_actual = pure_pursuit(actual, speed, pp_cfg)[0] if len(actual) > 2 else None

        steer = target = None
        lookahead = float("nan")
        errors = {4: float("nan"), 6: float("nan"), 8: float("nan")}
        if est.usable:
            steer, target, lookahead = pure_pursuit(est.path(length=14.0, step=0.1), speed, pp_cfg)
            for dist in errors:
                k = np.searchsorted(travelled, dist)
                if k < len(travelled):
                    errors[dist] = float(arc_offset(actual[k : k + 1], *est.state)[0])
        rows.append(
            {
                "frame": i,
                "t": round(t - rear.t[0], 3),
                "speed": round(speed, 3),
                "seen": int(est.ok),
                "held_frames": est.age,
                "left_line": int(est.left > 0),
                "right_line": int(est.right > 0),
                "lane_offset": round(est.d, 3) if est.usable else "",
                "lane_heading_deg": round(math.degrees(est.psi), 2) if est.usable else "",
                "lane_curvature": round(est.kappa, 4) if est.usable else "",
                "fit_rms": round(est.rms, 3),
                "lookahead": round(lookahead, 2),
                "pp_steer_deg": round(math.degrees(steer), 2) if steer is not None else "",
                "pp_on_driven_path_deg": round(math.degrees(steer_on_actual), 2) if steer_on_actual is not None else "",
                "driver_steer_deg": round(math.degrees(driver_steer), 2) if not math.isnan(driver_steer) else "",
                "driver_curvature": round(driver_curv, 4) if not math.isnan(driver_curv) else "",
                "path_err_4m": round(errors[4], 3) if not math.isnan(errors[4]) else "",
                "path_err_6m": round(errors[6], 3) if not math.isnan(errors[6]) else "",
                "path_err_8m": round(errors[8], 3) if not math.isnan(errors[8]) else "",
            }
        )

        if not args.no_video:
            extra = [(actual, CYAN)] if len(actual) > 1 else []
            view = side_by_side(camera_panel(img, cam, est, extra_paths=extra), top_panel(extractor, top, mask, est, extra_paths=extra, target=target))
            text = [f"t {t - rear.t[0]:5.1f} s   speed {speed:.1f} m/s"]
            if steer is not None:
                text.append(f"Pure Pursuit steer {math.degrees(steer):+5.1f} deg   driver {math.degrees(driver_steer):+5.1f} deg")
            else:
                text.append("no lane")
            label(view, text)
            label(view, ["yellow: lane centre from camera", "blue: where the car really went"], origin=(12, view.shape[0] - 40))
            if writer is None:
                writer = cv2.VideoWriter(str(out_dir / "raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 3.0, (view.shape[1], view.shape[0]))
            writer.write(view)
    if writer is not None:
        writer.release()
        to_h264(out_dir / "raw.mp4", out_dir / "evaluation.mp4")

    with open(out_dir / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} frames written to {out_dir / 'frames.csv'}")
    text = summarize(rows, out_dir / "steering.png")
    (out_dir / "summary.txt").write_text(text + "\n")
    print(text)


def summarize(rows, plot_path):
    """Numbers and a plot comparing the lane-following output with the real drive."""

    def col(name):
        return np.array([float(r[name]) if r[name] != "" else np.nan for r in rows])

    def rms(x):
        return float(np.sqrt(np.nanmean(np.square(x))))

    t = col("t")
    seen, held = col("seen"), col("held_frames")
    left, right = col("left_line"), col("right_line")
    pp, on_driven, driver = col("pp_steer_deg"), col("pp_on_driven_path_deg"), col("driver_steer_deg")
    out = [
        f"frames {len(rows)}: lane seen {int(seen.sum())}, held {int(((seen == 0) & (held > 0)).sum())}, no lane {int(np.isnan(pp).sum())}",
        f"lines: both {int((left * right).sum())}, right only {int((right * (1 - left)).sum())}, left only {int((left * (1 - right)).sum())}",
        "",
        "Steering, Pure Pursuit on the camera lane centre vs the driver (deg):",
    ]
    both = ~np.isnan(pp) & ~np.isnan(driver)
    curve = np.abs(driver) > 5
    for name, m in (("all", both), ("straights (driver below 5 deg)", both & ~curve), ("curves", both & curve)):
        e = pp[m] - driver[m]
        corr = f", correlation {np.corrcoef(pp[m], driver[m])[0, 1]:.3f}" if name == "all" else ""
        out.append(f"  {name}: n {int(m.sum())}, mean difference {e.mean():+.2f}, rms {rms(e):.2f}{corr}")
    m = ~np.isnan(on_driven) & ~np.isnan(driver)
    e = on_driven[m] - driver[m]
    out += [
        "",
        "Steering law by itself, Pure Pursuit on the path the car really took vs the driver (deg):",
        f"  n {int(m.sum())}, mean difference {e.mean():+.2f}, rms {rms(e):.2f}, correlation {np.corrcoef(on_driven[m], driver[m])[0, 1]:.3f}",
        "",
        "Driven path relative to the camera lane centre (m, + = car went left of centre):",
    ]
    for dist in (4, 6, 8):
        err = col(f"path_err_{dist}m")
        for name, m in (("straights", ~curve), ("curves", curve)):
            v = err[m & ~np.isnan(err)]
            if len(v):
                out.append(f"  {dist} m ahead, {name}: n {len(v)}, mean {v.mean():+.2f}, median |.| {np.median(np.abs(v)):.2f}, 90% below {np.percentile(np.abs(v), 90):.2f}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    ax[0].plot(t, driver, "k-", lw=1.6, label="driver (from INS yaw rate and speed)")
    ax[0].plot(t, pp, "-o", color="C3", ms=2.5, lw=1.0, label="Pure Pursuit on camera lane centre")
    ax[0].plot(t, on_driven, "-", color="C0", lw=1.0, label="Pure Pursuit on the path really driven")
    ax[0].set_ylabel("steering angle, deg (+ left)")
    ax[0].legend(loc="upper right", fontsize=8)
    ax[1].plot(t, col("path_err_6m"), "-o", ms=2.5, lw=1.0)
    ax[1].axhline(0, color="0.5", lw=0.8)
    ax[1].set_ylabel("driven path 6 m ahead\nrelative to lane centre, m")
    ax[2].plot(t, col("lane_offset"), "-o", ms=2.5, lw=1.0, label="lane centre offset at the car, m")
    ax[2].plot(t, col("lane_curvature") * 10, "-", lw=1.0, label="lane curvature x 10, 1/m")
    ax[2].fill_between(t, -3, 3, where=(left * right) > 0, color="C2", alpha=0.12, label="both lines seen")
    ax[2].set_ylim(-3, 3)
    ax[2].legend(loc="upper right", fontsize=8)
    ax[2].set_xlabel("time, s")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=90)
    plt.close(fig)
    return "\n".join(out)


if __name__ == "__main__":
    main()

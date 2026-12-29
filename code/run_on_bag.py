"""Run lane detection and Pure Pursuit on the camera images of a bag.

Needs only the camera topic, so it works on bags without INS. Writes a video
(camera view + top view) and one CSV row per frame.

Usage:
    python3 run_on_bag.py --bag <bag folder> --out <folder> [--speed 3.0] [--start 0] [--end 1e9]
"""

import argparse
import csv
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from camera_geometry import GroundCamera
from lane_detector import DetectorConfig, LaneTracker, LineExtractor
from lane_view import camera_panel, label, side_by_side, top_panel
from pure_pursuit import PurePursuitConfig, SteeringFilter, pure_pursuit
from rosbag_reader import Bag, parse_image

IMAGE_TOPIC = "/zed/zed_node/rgb/image_rect_color"
HERE = Path(__file__).parent


def to_h264(src, dst):
    """Re-encode so the video plays everywhere. Keeps the original if ffmpeg is missing."""
    if shutil.which("ffmpeg") is None:
        shutil.move(src, dst)
        return
    cmd = ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(src),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(dst)]
    if subprocess.run(cmd).returncode == 0:
        Path(src).unlink()
    else:
        shutil.move(src, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bag", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--calibration", default=str(HERE / "calibration.json"))
    parser.add_argument("--speed", type=float, default=3.0, help="speed assumed for the lookahead distance, m/s")
    parser.add_argument("--start", type=float, default=0.0, help="seconds from the start of the bag")
    parser.add_argument("--end", type=float, default=1e9)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cam = GroundCamera.load(args.calibration)
    wheelbase = json.loads(Path(args.calibration).read_text())["vehicle"]["wheelbase"]
    cfg = DetectorConfig()
    pp_cfg = PurePursuitConfig(wheelbase=wheelbase)
    extractor = LineExtractor(cam, cfg)
    tracker = LaneTracker(cfg)
    smooth = SteeringFilter(pp_cfg)

    bag = Bag(args.bag)
    stamps = bag.stamps(IMAGE_TOPIC)
    fps = 1.0 / float(np.median(np.diff(stamps)))
    writer = None
    rows = []
    prev = None
    spent = 0.0
    for i in range(bag.count(IMAGE_TOPIC)):
        if stamps[i] < args.start or stamps[i] > args.end:
            continue
        img, info = parse_image(bag.raw(IMAGE_TOPIC, i))
        t = info["stamp"]
        dt = None if prev is None else t - prev
        prev = t
        tic = time.perf_counter()
        points, mask, top = extractor.extract(img)
        est = tracker.update(points, dt)
        steer = target = None
        if est.usable:
            steer, target, lookahead = pure_pursuit(est.path(length=14.0, step=0.1), args.speed, pp_cfg)
        command = smooth.update(steer, dt)
        spent += time.perf_counter() - tic

        rows.append(
            {
                "frame": i,
                "t": round(float(stamps[i]), 3),
                "seen": int(est.ok),
                "held_frames": est.age,
                "left_line": int(est.left > 0),
                "right_line": int(est.right > 0),
                "lane_offset": round(est.d, 3) if est.usable else "",
                "lane_heading_deg": round(math.degrees(est.psi), 2) if est.usable else "",
                "lane_curvature": round(est.kappa, 4) if est.usable else "",
                "fit_rms": round(est.rms, 3),
                "reach": round(est.reach, 2),
                "pp_steer_deg": round(math.degrees(steer), 2) if steer is not None else "",
                "steer_command_deg": round(math.degrees(command), 2) if command is not None else "",
            }
        )
        if not args.no_video:
            view = side_by_side(camera_panel(img, cam, est), top_panel(extractor, top, mask, est, target=target))
            lines = "both lines" if est.left > 0 and est.right > 0 else "left line" if est.left > 0 else "right line" if est.right > 0 else "held" if est.usable else "NO LANE"
            text = [f"t {stamps[i]:5.1f} s   {lines}"]
            if command is not None:
                text.append(f"steer {math.degrees(command):+5.1f} deg   lane offset {est.d:+.2f} m")
            label(view, text)
            if writer is None:
                writer = cv2.VideoWriter(str(out_dir / "raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (view.shape[1], view.shape[0]))
            writer.write(view)
    if writer is not None:
        writer.release()
        to_h264(out_dir / "raw.mp4", out_dir / "lane_following.mp4")

    with open(out_dir / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    seen = sum(r["seen"] for r in rows)
    held = sum(1 for r in rows if not r["seen"] and r["held_frames"] > 0)
    both = sum(1 for r in rows if r["left_line"] and r["right_line"])
    left = sum(1 for r in rows if r["left_line"] and not r["right_line"])
    right = sum(1 for r in rows if r["right_line"] and not r["left_line"])
    print(f"{n} frames at {fps:.1f} Hz, {1000 * spent / n:.1f} ms of processing per frame")
    print(f"lane seen in {seen} ({100 * seen / n:.1f}%): both lines {both}, right only {right}, left only {left}")
    print(f"held from the previous frames {held}, no lane {n - seen - held}")
    gaps = []
    run = 0
    for r in rows:
        if r["seen"]:
            if run:
                gaps.append(run)
            run = 0
        else:
            run += 1
    if run:
        gaps.append(run)
    if gaps:
        print(f"longest stretch without a line: {max(gaps)} frames ({max(gaps) / fps:.2f} s); stretches: {len(gaps)}")
    print("output in", out_dir)


if __name__ == "__main__":
    main()

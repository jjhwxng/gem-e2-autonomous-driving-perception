"""Run stop-sign / pedestrian detection with distances on a bag or on pictures.

Uses the ZED depth image when the bag has one (depth_registered/compressedDepth),
otherwise distances come from geometry alone. Writes a video with the boxes and
one CSV row per detection.

Usage (in the environment that has ultralytics):
    python detect_on_bag.py --bag <bag folder> --out <folder> [--every 3] [--labels "person,stop sign"]
    python detect_on_bag.py --images a.jpg b.jpg --out <folder>
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from camera_geometry import GroundCamera
from lane_view import label, mark_detections
from object_detector import ObjectDetector, RangeFinder
from rosbag_reader import Bag, parse_compressed_depth, parse_image
from run_on_bag import to_h264

IMAGE_TOPIC = "/zed/zed_node/rgb/image_rect_color"
DEPTH_TOPIC = "/zed/zed_node/depth/depth_registered/compressedDepth"
HERE = Path(__file__).parent


def draw(bgr, detections, scale=2.0):
    out = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    return mark_detections(out, detections, scale)


def rows_for(detections, frame, t):
    def num(v, digits=2):
        return round(float(v), digits) if np.isfinite(v) else ""

    return [
        {
            "frame": frame,
            "t": round(float(t), 3),
            "label": det.label,
            "confidence": round(det.confidence, 3),
            "x1": round(det.box[0], 1),
            "y1": round(det.box[1], 1),
            "x2": round(det.box[2], 1),
            "y2": round(det.box[3], 1),
            "x_ahead": num(det.x),
            "y_left": num(det.y),
            "source": det.source,
            "x_from_depth": num(det.x_depth),
            "x_from_geometry": num(det.x_geometry),
            "real_size": num(det.size),
            "rejected": det.rejected,
        }
        for det in detections
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bag")
    parser.add_argument("--images", nargs="*")
    parser.add_argument("--out", required=True)
    parser.add_argument("--calibration", default=str(HERE / "calibration.json"))
    parser.add_argument("--labels", default="person,stop sign")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--every", type=int, default=1, help="use every N-th camera frame")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=1e9)
    parser.add_argument("--sign-width", type=float, default=0.75, help="real width of the stop sign, metres")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = [name.strip() for name in args.labels.split(",")]
    detector = ObjectDetector(labels=labels, confidence=args.confidence)
    cam = GroundCamera.load(args.calibration)
    finder = RangeFinder(cam, sign_width=args.sign_width)
    rows = []

    if args.images:
        # Pictures from another camera: boxes only, the calibration does not apply to them.
        for path in args.images:
            img = cv2.imread(path)
            if img is None:
                parser.error(f"cannot read image {path!r}; provide a path to a readable image file")
            detections = detector.detect(img)
            rows += rows_for(detections, Path(path).name, 0.0)
            cv2.imwrite(str(out_dir / (Path(path).stem + "_detections.jpg")), draw(img, detections, scale=1.0))
            print(Path(path).name, ", ".join(f"{d.label} {d.confidence:.2f}" for d in detections) or "nothing")
    else:
        bag = Bag(args.bag)
        stamps = bag.stamps(IMAGE_TOPIC)
        # The depth image of a picture carries the same sensor time stamp as the picture.
        depth_stamps = bag.header_stamps(DEPTH_TOPIC) if bag.count(DEPTH_TOPIC) > 0 else None
        fps = 1.0 / float(np.median(np.diff(stamps))) / args.every
        writer = None
        frames = with_depth = 0
        spent = 0.0
        seen = {name: 0 for name in labels}
        boxes = {name: 0 for name in labels}
        for i in range(0, bag.count(IMAGE_TOPIC), args.every):
            if stamps[i] < args.start or stamps[i] > args.end:
                continue
            img, info = parse_image(bag.raw(IMAGE_TOPIC, i))
            depth = None
            if depth_stamps is not None:
                k = int(np.argmin(np.abs(depth_stamps - info["stamp"])))
                if abs(depth_stamps[k] - info["stamp"]) <= 0.05:
                    depth = parse_compressed_depth(bag.raw(DEPTH_TOPIC, k))[0]
                    if depth.shape != img.shape[:2]:
                        depth = None
            tic = time.perf_counter()
            detections = finder.locate(detector.detect(img), depth)
            spent += time.perf_counter() - tic
            frames += 1
            with_depth += depth is not None
            for name in {d.label for d in detections}:
                boxes[name] += 1
            for name in {d.label for d in detections if d.valid}:
                seen[name] += 1
            rows += rows_for(detections, i, stamps[i])
            view = draw(img, detections)
            label(view, [f"t {stamps[i]:5.1f} s" + ("" if depth is not None else "   no depth image")])
            if writer is None:
                writer = cv2.VideoWriter(str(out_dir / "raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), max(fps, 1.0), (view.shape[1], view.shape[0]))
            writer.write(view)
        if writer is not None:
            writer.release()
            to_h264(out_dir / "raw.mp4", out_dir / "detections.mp4")
        print(f"{frames} frames, {with_depth} with a depth image, {1000 * spent / max(frames, 1):.0f} ms per frame")
        for name, n in seen.items():
            print(f"  {name}: YOLO box in {boxes[name]} frames, of the right size in {n} frames")

    with open(out_dir / "detections.csv", "w", newline="") as f:
        fields = ["frame", "t", "label", "confidence", "x1", "y1", "x2", "y2", "x_ahead", "y_left", "source", "x_from_depth", "x_from_geometry", "real_size", "rejected"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("output in", out_dir)


if __name__ == "__main__":
    main()

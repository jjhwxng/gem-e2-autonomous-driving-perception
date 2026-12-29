"""Replay archived detections and motion through the production traffic logic."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from camera_geometry import GroundCamera
from lane_detector import DetectorConfig, LaneTracker, LineExtractor
from object_detector import Detection, ObjectDetector, RangeFinder
from rosbag_reader import Bag, parse_camera_info, parse_compressed_depth, parse_image, parse_twist_stamped
from traffic_control import TrafficControl

IMAGE = "/zed/zed_node/rgb/image_rect_color"
DEPTH = "/zed/zed_node/depth/depth_registered/compressedDepth"
CAMERA_INFO = "/zed/zed_node/rgb/camera_info"
INS = "/twist_ins"
OBJECT_REQUEST_PERIOD_S = 1.0 / 6.0
CONTROL_TICK_S = 1.0 / 20.0
SPEED_MAX_AGE_S = 0.5
IMAGE_MAX_AGE_S = 0.5


def fingerprint(*files):
    return {name: hashlib.sha256((CODE / name).read_bytes()).hexdigest() for name in files}


def as_json_detection(detection):
    return {name: value if not isinstance(value, (float, np.floating)) or np.isfinite(value) else None
            for name, value in asdict(detection).items()}


def from_json_detection(fields):
    return Detection(**{name: float("nan") if value is None else value for name, value in fields.items()})


def collect_detections(bag, cam, raw_stamps, frames):
    import torch
    from ultralytics.utils import torch_utils

    torch.set_num_threads(1)
    torch_utils.NUM_THREADS = 1  # CPU selection otherwise resets Torch's worker count.
    detector = ObjectDetector(device="cpu")
    finder = RangeFinder(cam)
    depth_stamps = bag.header_stamps(DEPTH) if bag.count(DEPTH) else np.empty(0)
    results = []
    for i in frames:
        image, _ = parse_image(bag.raw(IMAGE, i))
        depth = None
        if depth_stamps.size:
            j = int(np.argmin(np.abs(depth_stamps - raw_stamps[i])))
            if abs(depth_stamps[j] - raw_stamps[i]) <= 0.05:
                registered, _, _ = parse_compressed_depth(bag.raw(DEPTH, j))
                if registered.shape == image.shape[:2]:
                    depth = registered
        detected = detector.detect(image)
        rgb = finder.locate([replace(det) for det in detected])
        fused = finder.locate([replace(det) for det in detected], depth)
        results.append(dict(frame=i, has_depth=depth is not None,
                            rgb=[as_json_detection(det) for det in rgb],
                            fused=[as_json_detection(det) for det in fused]))
        if len(results) % 50 == 0:
            print(f"{bag.path.name}: {len(results)}/{len(frames)} object observations", flush=True)
    return results


def accepted_frames(raw_stamps, receive_times):
    received_camera = []
    requested_objects = []
    latest_capture = latest_request = -float("inf")
    for i, (capture, received) in enumerate(zip(raw_stamps, receive_times)):
        if capture <= latest_capture or not -0.05 <= received - capture <= IMAGE_MAX_AGE_S:
            continue
        latest_capture = capture
        received_camera.append(i)
        if received - latest_request >= OBJECT_REQUEST_PERIOD_S:
            latest_request = received
            requested_objects.append(i)
    return received_camera, requested_objects


def lane_results(bag, cam, raw_stamps, frames):
    tracker, extractor = LaneTracker(), LineExtractor(cam)
    fits = {}
    previous = None
    for i in frames:
        image, _ = parse_image(bag.raw(IMAGE, i))
        stamp = raw_stamps[i]
        dt = None if previous is None else stamp - previous
        if dt is not None and dt > 1.0:
            tracker.reset()
            dt = None
        fits[i] = replace(tracker.update(extractor.extract(image)[0], dt))
        previous = stamp
    return fits


def read_ins_speed(bag):
    stamps, speeds = [], []
    previous = -float("inf")
    for i, received in enumerate(bag.stamps(INS) if bag.count(INS) else ()):
        stamp, _, velocity, _ = parse_twist_stamped(bag.raw(INS, i))
        capture = stamp - bag.t0 / 1e9
        if capture <= previous or not -0.05 <= received - capture <= SPEED_MAX_AGE_S:
            continue
        if np.isfinite(velocity[:2]).all():
            stamps.append(received)
            speeds.append((min(received, capture), float(np.linalg.norm(velocity[:2]))))
            previous = capture
    return np.asarray(stamps), speeds


def replay(mode, reports, receive_times, capture_times, fits, speed_times, speed_samples):
    traffic = TrafficControl(DetectorConfig().lane_width)
    reports = iter(reports)
    report = next(reports, None)
    previous = None
    transitions, ticks = [], Counter()
    sign_holds, hold_start = [], None
    served = 0
    max_crossings = 0
    counts = Counter()
    active_speed_ticks = 0
    for now in np.arange(0.0, receive_times[-1] + CONTROL_TICK_S / 2, CONTROL_TICK_S):
        while report is not None and receive_times[report["frame"]] <= now:
            frame = report["frame"]
            detections = [from_json_detection(det) for det in report[mode]]
            for label in {det.label for det in detections}:
                counts[f"{label} YOLO"] += 1
            for label in {det.label for det in detections if det.valid}:
                counts[f"{label} ranged"] += 1
            for detection in detections:
                if detection.valid:
                    counts[f"{detection.label} range source {detection.source}"] += 1
            # Simulate zero inference latency beyond bag receipt and the controller tick.
            traffic.observe(min(receive_times[frame], capture_times[frame]), detections, fits[frame])
            report = next(reports, None)
        i = int(np.searchsorted(speed_times, now, side="right")) - 1
        speed = None
        if i >= 0 and now - speed_samples[i][0] <= SPEED_MAX_AGE_S:
            speed = speed_samples[i][1]
            active_speed_ticks += 1
        was_served = traffic.sign_served
        decision = traffic.update(now, speed, active=True)
        if decision.status == "holding at stop sign" and hold_start is None:
            hold_start = now
        if hold_start is not None and decision.status != "holding at stop sign":
            sign_holds.append(round(now - hold_start, 3))
            hold_start = None
        if traffic.sign_served and not was_served:
            served += 1
        max_crossings = max(max_crossings, traffic.crossings_counted)
        state = (decision.status, bool(decision.stop), int(traffic.crossings_counted))
        ticks[decision.status] += 1
        if state != previous:
            transitions.append(dict(time_s=round(float(now), 3), state=state[0], stop=state[1], crossings=state[2],
                                    ins_speed_mps=round(speed, 4) if speed is not None else None))
            previous = state
    return dict(detections=dict(counts), traffic_ticks=dict(ticks), transitions=transitions,
                complete_sign_holds=served, observed_hold_durations_s=sign_holds,
                sign_hold_in_progress_at_last_tick_s=round(float(now - hold_start), 3) if hold_start is not None else None,
                max_counted_crossings=max_crossings, active_speed_ticks=active_speed_ticks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reuse-detections", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    hashes = fingerprint("lane_detector.py", "traffic_control.py")
    bag = Bag(args.bag)
    cam = GroundCamera.load(CODE / "calibration.json")
    camera_info = parse_camera_info(bag.raw(CAMERA_INFO, 0)) if bag.count(CAMERA_INFO) else None
    intrinsics_max_delta = None
    if camera_info:
        live = camera_info["P"]
        intrinsics_max_delta = float(max(abs(live[0, 0] - cam.fx), abs(live[1, 1] - cam.fy),
                                         abs(live[0, 2] - cam.cx), abs(live[1, 2] - cam.cy)))
        if (camera_info["width"], camera_info["height"]) != (cam.width, cam.height) or not intrinsics_max_delta <= 3.0:
            raise ValueError("Archived camera intrinsics do not match the production calibration.")
    raw_stamps = bag.header_stamps(IMAGE)
    capture_times = raw_stamps - bag.t0 / 1e9
    receive_times = bag.stamps(IMAGE)
    accepted, requested = accepted_frames(capture_times, receive_times)
    detector_inputs = dict(file=bag.path.name, db_size_bytes=bag.path.stat().st_size, frames=requested,
                           hashes=fingerprint("object_detector.py", "calibration.json", "yolov8n.pt"))
    cache_path = args.out / "object_observations.json"
    if args.reuse_detections:
        cache = json.loads(cache_path.read_text())
        if cache["inputs"] != detector_inputs:
            raise ValueError("Detection inputs changed since the saved replay.")
        reports = cache["reports"]
    else:
        reports = collect_detections(bag, cam, raw_stamps, requested)
        cache_path.write_text(json.dumps(dict(inputs=detector_inputs, reports=reports), indent=2) + "\n")

    fits = lane_results(bag, cam, capture_times, accepted)
    speed_times, speed_samples = read_ins_speed(bag)
    if hashes != fingerprint("lane_detector.py", "traffic_control.py"):
        raise ValueError("The lane or traffic implementation changed during this replay. Rerun with --reuse-detections.")
    result = dict(source_bag=bag.path.name,
                  scope="Open-loop archived sensor replay with production lane, detector and traffic code.",
                  speed_source="Archived INS ground speed magnitude" if speed_samples else None,
                  timing="Archive camera and INS receipt timestamps with zero additional YOLO processing latency at a 20 Hz control tick.",
                  source_hashes={**hashes, **detector_inputs["hashes"]}, camera_info_available=camera_info is not None,
                  archived_intrinsics_max_delta_px=intrinsics_max_delta, archive_camera_frames=len(raw_stamps),
                  accepted_camera_frames=len(accepted), lane_seen=sum(bool(fit.ok) for fit in fits.values()),
                  lane_usable=sum(bool(fit.usable) for fit in fits.values()), requested_object_frames=len(requested),
                  registered_depth_matches=sum(report["has_depth"] for report in reports),
                  on_vehicle_rgb=replay("rgb", reports, receive_times, capture_times, fits, speed_times, speed_samples),
                  diagnostic_rgb_depth=replay("fused", reports, receive_times, capture_times, fits, speed_times, speed_samples))
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for key in ("on_vehicle_rgb", "diagnostic_rgb_depth"):
        stats = result[key]
        print(bag.path.name, key, stats["detections"], f"sign holds {stats['complete_sign_holds']}",
              f"crossings {stats['max_counted_crossings']}", flush=True)


if __name__ == "__main__":
    main()

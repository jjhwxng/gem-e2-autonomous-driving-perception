"""Exercise production YOLO and traffic logic with RGB actors on the photo course."""

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import cv2
import numpy as np

from run_course import BODY_LENGTH_M, BODY_WIDTH_M, CODE, ROOT, Camera, Car, Course, TrafficScene
from camera_geometry import GroundCamera
from lane_detector import LaneTracker, LineExtractor
from lane_view import mark_detections
from object_detector import ObjectDetector, RangeFinder
from pure_pursuit import PurePursuitConfig, SteeringFilter, pure_pursuit
from rendered_actors import draw_scene, load_sprites, pedestrian_contact
from traffic_control import TrafficControl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", type=Path, default=ROOT.parent / "results/simulation")
    parser.add_argument("--actors", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        sprites = load_sprites(args.actors)
    except ValueError as error:
        parser.error(str(error))
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    import torch

    torch.set_num_threads(1)
    course = Course(args.track, "photo")
    camera = GroundCamera.load(CODE / "calibration.json")
    raster = Camera(course, camera)
    vehicle = json.loads((CODE / "calibration.json").read_text())["vehicle"]
    body_center = -vehicle["rear_axle_x_in_base_link"]
    front, rear = body_center + BODY_LENGTH_M / 2, body_center - BODY_LENGTH_M / 2
    corners = np.array([(x, y * BODY_WIDTH_M / 2) for x in (rear, front) for y in (-1, 1)])
    pp = PurePursuitConfig(wheelbase=vehicle["wheelbase"])
    steering = SteeringFilter(pp)
    tracker, extractor = LaneTracker(), LineExtractor(camera)
    detector, finder = ObjectDetector(device="cpu"), RangeFinder(camera)
    traffic, scene = TrafficControl(course.lane_width), TrafficScene(course, 0, 8.5)
    sign_index, _ = course.scene_locations(0)
    sign_tangent = course.tangent[sign_index % len(course.route)]
    pose = course.route[0] + 0.15 * course.normal[0]
    car = Car(*pose, math.atan2(*course.tangent[0][::-1]))
    index = 0
    dt = 1.0 / 15
    last_observation = -math.inf
    released_at = None
    sign_served = False
    rows = []
    status = "time limit"
    saved = set()
    for frame in range(math.ceil(85 / dt)):
        t = frame * dt
        index, _ = course.nearest(car.position, index)
        progress = course.meters(index)
        image = raster.frame(car)
        # Scene geometry only places pixels. The controller receives YOLO results.
        draw_scene(image, sprites, scene, raster, car, t, progress, sign_served)
        fit = tracker.update(extractor.extract(image)[0], dt)
        if t - last_observation >= 1.0 / 6:
            detections = finder.locate(detector.detect(image), None)
            traffic.observe(t, detections, fit)
            last_observation = t
            for actor in detections:
                if actor.valid and actor.label not in saved:
                    cv2.imwrite(str(args.out / f"{actor.label.replace(' ', '_')}.png"),
                                mark_detections(image.copy(), detections, scale=1.0))
                    saved.add(actor.label)
        decision = traffic.update(t, car.speed, active=fit.usable)
        sign_served |= traffic.sign_served
        angle = pure_pursuit(fit.path(14.0, 0.1), car.speed, pp)[0] if fit.usable else None
        steer = steering.update(angle, dt) or 0.0
        limit = 1.0 if decision.speed_limit is None else min(1.0, decision.speed_limit)
        target = 0.0 if decision.stop or angle is None else limit
        clearance = course.corner_clearance(car, index, corners)
        before_sign = (scene.sign - car.position) @ sign_tangent - math.hypot(front, BODY_WIDTH_M / 2)
        rows.append(dict(time_s=t, progress_m=progress, speed_mps=car.speed, target_speed_mps=target,
                         status=decision.status, sign_served=sign_served, crossings=traffic.crossings_counted,
                         corner_clearance_m=clearance, bumper_before_sign_m=float(before_sign)))
        if clearance < 0 or pedestrian_contact(scene, t, car, front, rear, BODY_WIDTH_M / 2):
            status = "modeled lane departure or contact with a pedestrian"
            break
        if traffic.crossings_counted >= 2 and target > 0 and released_at is None:
            released_at = progress
        if released_at is not None and progress - released_at >= 2.0:
            status = "traffic scenario completed"
            break
        car.advance(steer, target, dt, pp.wheelbase)

    with (args.out / "frames.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    holds = [list(group) for key, group in itertools.groupby(rows, key=lambda r: r["status"])
             if key == "holding at stop sign"]
    stops_before_sign = any(len(hold) * dt >= 3.0 and all(
        r["speed_mps"] <= traffic.standstill_speed and r["bumper_before_sign_m"] > 0 for r in hold
    ) for hold in holds)
    after_first = [r for r in rows if r["crossings"] == 1]
    held_for_second = bool(after_first) and all(r["target_speed_mps"] == 0.0 for r in after_first)
    result = dict(passed=status == "traffic scenario completed" and stops_before_sign and held_for_second,
                  result=status, image_input="camera projection of recorded road with archived RGB actor sprites",
                  detector="packaged YOLOv8n and RGB RangeFinder", detected_labels=sorted(saved),
                  elapsed_s=round(rows[-1]["time_s"], 2), progress_m=round(rows[-1]["progress_m"], 2),
                  stop_holds_s=[round(len(hold) * dt, 3) for hold in holds],
                  stop_before_sign=stops_before_sign, held_until_second_crossing=held_for_second,
                  confirmed_crossings=rows[-1]["crossings"],
                  min_modeled_corner_clearance_m=round(min(r["corner_clearance_m"] for r in rows), 3))
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

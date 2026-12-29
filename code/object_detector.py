"""Stop signs and pedestrians: find them in the camera image and say where
they are relative to the car.

1. ObjectDetector: YOLOv8 (COCO weights) -> boxes of "person" and "stop sign".
2. RangeFinder: box -> position in the vehicle frame (x ahead of the rear axle,
   y to the left, metres), from the ZED depth image when it has data inside
   the box, otherwise from geometry:
     person     the bottom of the box stands on the road (flat-ground camera model)
     stop sign  the real width of the sign and its width in pixels
   With the distance known, the real size of the object follows from the size
   of the box. Things of the wrong size are marked as rejected: YOLO calls the
   traffic cones on the track "person" quite often, and they are 0.7 m tall.

Needs the `ultralytics` package (pip install ultralytics).
"""

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Thread

import numpy as np

from lane_detector import arc_offset

HERE = Path(__file__).parent
COCO_IDS = {"person": 0, "bicycle": 1, "car": 2, "bus": 5, "truck": 7, "stop sign": 11}


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple  # x1, y1, x2, y2 in pixels
    x: float = math.nan  # metres ahead of the rear axle
    y: float = math.nan  # metres to the left of the vehicle centreline
    source: str = ""  # what x and y come from: "depth", "ground", "size", "near"; "" = no position
    x_depth: float = math.nan  # x from the depth image alone
    x_geometry: float = math.nan  # x from geometry alone
    size: float = math.nan  # real height of a person / width of a sign that the box implies, metres
    rejected: str = ""  # why this is not a real person / stop sign; "" = fine

    @property
    def located(self):
        return self.source != ""

    @property
    def valid(self):
        """A real object with a position: what the driving logic should react to."""
        return self.located and not self.rejected


class ObjectDetector:
    def __init__(self, weights=None, labels=("person", "stop sign"), confidence=0.35, image_size=640, device=None):
        from ultralytics import YOLO

        self.model = YOLO(str(weights or HERE / "yolov8n.pt"))
        self.class_ids = [COCO_IDS[name] for name in labels]
        self.confidence = confidence
        self.image_size = image_size
        self.device = device

    def detect(self, bgr):
        """BGR image -> list of Detection (boxes only; RangeFinder adds positions)."""
        result = self.model.predict(bgr, imgsz=self.image_size, conf=self.confidence, classes=self.class_ids, device=self.device, verbose=False)[0]
        out = []
        for box, conf, cls in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(), result.boxes.cls.cpu().numpy()):
            out.append(Detection(label=result.names[int(cls)], confidence=float(conf), box=tuple(float(v) for v in box)))
        return out


class RangeFinder:
    def __init__(self, cam, sign_width=0.75, person_height=(1.0, 2.3), sign_width_range=(0.4, 1.1), max_depth=9.9, last_row=335, min_valid=0.25):
        self.cam = cam
        self.sign_width = sign_width  # metres across the stop sign; measure the one on the track
        self.person_height = person_height  # metres; shorter or taller things are not pedestrians
        self.sign_width_range = sign_width_range  # checked only when the depth image gives the distance
        self.max_depth = max_depth  # the ZED depth image stops at 10 m
        self.last_row = last_row  # image rows below this show the vehicle itself
        self.min_valid = min_valid  # fraction of the box centre that must have depth

    def _from_camera(self, u, v, z):
        """Pixel and depth along the optical axis -> (x, y) in the vehicle frame."""
        p = np.array([[(u - self.cam.cx) / self.cam.fx * z, (v - self.cam.cy) / self.cam.fy * z, z]])
        x, y, _ = self.cam.camera_to_vehicle(p)[0]
        return float(x), float(y)

    def by_depth(self, det, depth):
        """Median depth in the middle of the box -> (x, y, depth along the optical axis) or None.
        `depth` is in metres and aligned with the image."""
        x1, y1, x2, y2 = det.box
        w, h = x2 - x1, y2 - y1
        if det.label == "person":
            # the torso: away from the gaps beside the body and between the legs
            region = (x1 + 0.3 * w, y1 + 0.2 * h, x2 - 0.3 * w, y1 + 0.6 * h)
        else:
            region = (x1 + 0.2 * w, y1 + 0.2 * h, x2 - 0.2 * w, y2 - 0.2 * h)
        c0, r0 = max(int(math.floor(region[0])), 0), max(int(math.floor(region[1])), 0)
        c1, r1 = min(int(math.ceil(region[2])), depth.shape[1]), min(int(math.ceil(region[3])), depth.shape[0])
        if c1 - c0 < 2 or r1 - r0 < 2:
            return None
        patch = depth[r0:r1, c0:c1]
        good = np.isfinite(patch) & (patch > 0.3) & (patch < self.max_depth)
        if good.sum() < 8 or good.mean() < self.min_valid:
            return None
        z = float(np.median(patch[good]))
        return (*self._from_camera(0.5 * (c0 + c1), 0.5 * (r0 + r1), z), z)

    def by_geometry(self, det):
        """-> (x, y, depth along the optical axis, source) or None."""
        x1, y1, x2, y2 = det.box
        u = 0.5 * (x1 + x2)
        if det.label == "stop sign":
            size = max(x2 - x1, y2 - y1)  # a sign seen at an angle looks narrower, not lower
            if size < 4:
                return None
            z = self.cam.fx * self.sign_width / size
            return (*self._from_camera(u, 0.5 * (y1 + y2), z), z, "size")
        # Things standing on the road: the bottom of the box is where they touch it.
        near = y2 >= self.last_row - 2  # the feet are below what the camera sees of the road
        x, y = self.cam.pixel_to_ground(u, min(y2, self.last_row))
        if not np.isfinite(x) or x > 60:
            return None
        z = float(self.cam.ground_to_pixel(x, y)[2])
        return float(x), float(y), z, "near" if near else "ground"

    def locate(self, detections, depth=None):
        """Fill in position, real size and the size check. `depth` is optional.

        source "near" means the feet are cut off by the bottom of the view: the
        object is closer than the reported x (about 4 m), how much closer is unknown.
        """
        for det in detections:
            z = None
            geometry = self.by_geometry(det)
            if geometry is not None:
                det.x, det.y, z, det.source = geometry
                det.x_geometry = det.x
            measured = self.by_depth(det, depth) if depth is not None else None
            if measured is not None:
                det.x, det.y, z = measured
                det.x_depth = det.x
                det.source = "depth"
            if z is None or det.source == "near":
                continue
            x1, y1, x2, y2 = det.box
            if det.label == "person":
                det.size = (y2 - y1) * z / self.cam.fy
                low, high = self.person_height
                if y2 >= self.last_row - 2:
                    low = 0.0  # cut off by the bottom of the view: only part of the person is in the box
                if not low <= det.size <= high:
                    det.rejected = f"{det.size:.1f} m tall"
            elif det.label == "stop sign" and det.source == "depth":
                det.size = max(x2 - x1, y2 - y1) * z / self.cam.fx
                low, high = self.sign_width_range
                if not low <= det.size <= high:
                    det.rejected = f"{det.size:.1f} m wide"
        return detections


def offset_from_lane(lane, det):
    """How far left (+) or right (-) of the lane centre an object is, metres.
    `lane` is a LaneEstimate; |offset| below about half the lane width means it is in our lane."""
    if not det.located or not lane.usable:
        return math.nan
    return float(arc_offset(np.array([[det.x, det.y]]), lane.d, lane.psi, lane.kappa)[0])


@dataclass(frozen=True)
class ObjectResult:
    received: float
    lane: object
    detections: tuple = ()
    error: str | None = None


class ObjectWorker:
    """Run inference off the ROS thread with at most one waiting image."""

    def __init__(self, detector, finder):
        self.detector = detector
        self.finder = finder
        self._condition = Condition()
        self._pending = None
        self._results = deque(maxlen=8)
        self._closed = False
        self._thread = Thread(target=self._run, name="yolo", daemon=True)
        self._thread.start()

    def submit(self, image, received, lane):
        with self._condition:
            if not self._closed:
                self._pending = (image, received, lane)
                self._condition.notify()

    def drain(self):
        with self._condition:
            results = list(self._results)
            self._results.clear()
            return results

    def close(self):
        with self._condition:
            self._closed = True
            self._pending = None
            self._condition.notify()
        self._thread.join(timeout=2.0)

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending is not None or self._closed)
                if self._closed:
                    return
                image, received, lane = self._pending
                self._pending = None
            try:
                detections = tuple(self.finder.locate(self.detector.detect(image)))
                result = ObjectResult(received, lane, detections)
            except Exception as exc:
                result = ObjectResult(received, lane, error=str(exc) or type(exc).__name__)
            with self._condition:
                self._results.append(result)

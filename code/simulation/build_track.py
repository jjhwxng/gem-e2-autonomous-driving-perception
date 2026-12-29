"""Reconstruct a metric, flat-ground course from GNSS and camera recordings."""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE))
from camera_geometry import GroundCamera
from ego_motion import EARTH_RADIUS, EgoMotion
from evaluate_with_ins import RearAxle, ins_lever_arm
from lane_detector import DetectorConfig
from lane_view import label
from rosbag_reader import Bag, parse_image

IMAGE_TOPIC = "/zed/zed_node/rgb/image_rect_color"
# The origin of the course waypoint recorder in gem_ws.
ORIGIN_LAT, ORIGIN_LON = 40.0927422, -88.2359639
RESOLUTION = 0.05


def closed_samples(path, count):
    closed = np.vstack([path, path[0]])
    stations = np.r_[0., np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    sample = np.linspace(0, stations[-1], count, endpoint=False)
    return np.column_stack([np.interp(sample, stations, axis) for axis in closed.T])


def reference_route(rear):
    # Match a return to the same position and direction, excluding the extra
    # entry/exit and backing maneuvers present in the waypoint CSVs.
    trace = np.column_stack([rear.x, rear.y])[::4]
    yaw = rear.yaw[::4]
    distance = rear.dist[::4]
    neighbors = cKDTree(trace).query_ball_point(trace, r=0.9)
    minimum_lap = 1.7 * np.ptp(trace[:, 0])
    pairs = [(i, j) for i, nearby in enumerate(neighbors) for j in nearby
             if distance[j] - distance[i] >= minimum_lap and math.cos(yaw[j] - yaw[i]) > 0.995]
    if not pairs:
        raise ValueError("the primary camera/INS recording does not contain a closed lap")
    i, j = min(pairs, key=lambda pair: np.linalg.norm(trace[pair[0]] - trace[pair[1]]))
    sample = closed_samples(trace[i:j], 1200)
    path = gaussian_filter1d(sample, sigma=4, axis=0, mode="wrap")
    route = closed_samples(path, 1200)
    # Start in a low-curvature part of a straight for repeatable cold starts.
    tangent = directions(route)
    check = (np.arange(len(route))[:, None] + np.arange(-8, 130, 12)) % len(route)
    best = int(np.argmax(np.linalg.norm(tangent[check].mean(axis=1), axis=1)))
    return np.roll(route, -best, axis=0)


def compare_waypoints(route):
    tree = cKDTree(route)
    results = {}
    straight = route[(route[:, 0] > 30) & (route[:, 0] < 48)]
    for name in ("sunny.csv", "waypoints_gnss.csv"):
        file = ROOT / "data/gnss" / name
        points = np.loadtxt(file, delimiter=",", usecols=(0, 1))
        segment = points[(points[:, 0] > 30) & (points[:, 0] < 48)]
        translation = 0.5 * (route.min(axis=0) + route.max(axis=0) - points.min(axis=0) - points.max(axis=0))
        translation[1] = np.median(straight[:, 1]) - 0.5 * (segment[:, 1].min() + segment[:, 1].max())
        # An offset recording origin can be estimated from nearby main-course
        # points. Approach and exit points are excluded from the correction.
        for _ in range(12):
            gap, near = tree.query(points + translation)
            fit = gap <= 2.0
            if not np.any(fit):
                break
            translation += np.median(route[near[fit]] - points[fit] - translation, axis=0)
        gap, _ = tree.query(points + translation)
        on_course = gap <= 2.0
        results[str(file.relative_to(ROOT))] = {
            "translation_to_photo_m": translation.tolist(),
            "points_within_2m": int(np.count_nonzero(on_course)),
            "median_offset_of_matching_points_m": float(np.median(gap[on_course])) if np.any(on_course) else None,
            "total_recorded_points": len(points),
        }
    return results


def directions(route):
    tangent = np.roll(route, -1, axis=0) - np.roll(route, 1, axis=0)
    return tangent / np.linalg.norm(tangent, axis=1, keepdims=True)


def meter_pixels(points, origin, resolution):
    return (np.asarray(points) - origin) / (resolution * np.array([1, -1]))


def projected_patch(cam):
    # Pixel (0,0) of the patch is this position relative to the rear axle.
    x0, y0 = 3.8, 5.5
    x = np.arange(x0, 14, RESOLUTION)
    y = np.arange(y0, -y0, -RESOLUTION)
    xx, yy = np.meshgrid(x, y)
    u, v, z = cam.ground_to_pixel(xx, yy)
    weights = np.exp(-((xx - 6.0) / 4.5)**2 - (yy / 5.5)**2).astype(np.float32)
    weights *= (z > 0) & (u >= 2) & (u < cam.width - 2) & (v >= 2) & (v <= DetectorConfig().last_row)
    return x0, y0, u.astype(np.float32), v.astype(np.float32), weights


def world_rear(bag):
    ins = EgoMotion(bag)
    arm, bias, _ = ins_lever_arm(ins)
    rear = RearAxle(ins, arm, bias)
    longitude_scale = EARTH_RADIUS * math.cos(math.radians(ORIGIN_LAT))
    east = math.radians(ins.lon0 - ORIGIN_LON) * longitude_scale
    north = math.radians(ins.lat0 - ORIGIN_LAT) * EARTH_RADIUS
    rear.x += east
    rear.y += north
    return rear


def merge_recording(bag, rear, cam, origin, texture, quality):
    x0, y0, u, v, weights = projected_patch(cam)
    patch_height, patch_width = weights.shape
    corners = np.array([[0., 0.], [patch_width, 0.], [0., patch_height], [patch_width, patch_height]])
    height, width = quality.shape
    last = None
    mapped = 0
    for i in range(bag.count(IMAGE_TOPIC)):
        image, meta = parse_image(bag.raw(IMAGE_TOPIC, i))
        stamp = meta["stamp"]
        if stamp < rear.t[0] or stamp > rear.t[-1] or image.shape[:2] != (cam.height, cam.width):
            continue
        x, y, yaw = rear.pose(stamp)
        if last is not None and np.hypot(x - last[0], y - last[1]) < 0.5 and abs(yaw - last[2]) < 0.04:
            continue
        last = x, y, yaw
        c, s = math.cos(yaw), math.sin(yaw)
        anchor = meter_pixels([x + c*x0 - s*y0, y + s*x0 + c*y0], origin, RESOLUTION)
        rotation = np.array([[c, s], [-s, c]])
        vertices = corners @ rotation.T + anchor
        left, top = np.maximum(np.floor(vertices.min(axis=0)).astype(int), 0)
        right, bottom = np.minimum(np.ceil(vertices.max(axis=0)).astype(int), [width, height])
        if right <= left or bottom <= top:
            continue
        patch = cv2.remap(image, u, v, cv2.INTER_LINEAR)
        transform = np.column_stack([rotation, anchor - [left, top]])
        size = (right-left, bottom-top)
        candidate = cv2.warpAffine(weights, transform, size)
        current = quality[top:bottom, left:right]
        better = (candidate > 0.08) & (candidate > current)
        tile = cv2.warpAffine(patch, transform, size)
        texture[top:bottom, left:right][better] = tile[better]
        current[better] = candidate[better]
        mapped += 1
    print(f"{bag.path.name}: mapped {mapped} camera views", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", action="append", type=Path, help="camera + INS bag; first bag supplies the reference lap")
    parser.add_argument("--out", type=Path, default=ROOT / "results/simulation")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    paths = args.bag or [ROOT / "data/bags/rosbag_all"]
    primary = Bag(paths[0])
    rear = world_rear(primary)
    route = reference_route(rear)
    lo = np.floor(route.min(axis=0) - 10).astype(int)
    hi = np.ceil(route.max(axis=0) + 10).astype(int)
    origin = np.array([lo[0], hi[1]])
    width, height = np.ceil((hi - lo) / RESOLUTION).astype(int)
    photo = np.full((height, width, 3), 94, np.uint8)
    quality = np.zeros((height, width), np.float32)
    cam = GroundCamera.load(CODE / "calibration.json")
    merge_recording(primary, rear, cam, origin, photo, quality)
    for bag_path in paths[1:]:
        secondary = Bag(bag_path)
        merge_recording(secondary, world_rear(secondary), cam, origin, photo, quality)
    lane_width = DetectorConfig().lane_width
    tangents = directions(route)
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
    ideal = np.full_like(photo, 100)
    for sign in (-1, 1):
        boundary = route + sign * lane_width / 2 * normals
        pixels = np.rint(meter_pixels(boundary, origin, RESOLUTION)).astype(np.int32)
        cv2.polylines(ideal, [pixels], True, (225, 225, 225), 3, cv2.LINE_AA)

    pixels = meter_pixels(route, origin, RESOLUTION).round().astype(int)
    route_coverage = float(np.mean(quality[pixels[:, 1], pixels[:, 0]] > 0))
    station = np.r_[0., np.cumsum(np.linalg.norm(np.diff(np.vstack([route, route[0]]), axis=0), axis=1))]
    np.savez_compressed(args.out / "track_geometry.npz", route=route, origin=origin, station=station,
                        resolution=RESOLUTION, lane_width=lane_width)
    cv2.imwrite(str(args.out / "track_photo.png"), photo)
    cv2.imwrite(str(args.out / "track_ideal.png"), ideal)
    cv2.imwrite(str(args.out / "track_coverage.png"), (quality > 0).astype(np.uint8) * 255)
    overview = photo.copy()
    cv2.polylines(overview, [pixels.astype(np.int32)], True, (0, 75, 230), 2, cv2.LINE_AA)
    label(overview, ["Camera / INS road reconstruction", "Orange: recorded lap"], origin=(14, 24))
    scale_start = (18, height - 18)
    scale_end = (18 + round(10 / RESOLUTION), height - 18)
    cv2.line(overview, scale_start, scale_end, (245, 245, 245), 3, cv2.LINE_AA)
    label(overview, ["10 m"], origin=(18, height - 26))
    cv2.imwrite(str(args.out / "track_overview.png"), overview)
    info = {
        "map_resolution_m": RESOLUTION,
        "origin_enu_m": origin.tolist(),
        "image_size": [int(width), int(height)],
        "route_length_m": float(station[-1]),
        "route_bounds_m": (route.max(axis=0) - route.min(axis=0)).tolist(),
        "lane_width_assumption_m": lane_width,
        "fraction_of_reference_center_covered_by_photo": route_coverage,
        "gnss_crosscheck": compare_waypoints(route),
        "image_sources": [str(file.name) for file in paths],
    }
    (args.out / "track_metadata.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()

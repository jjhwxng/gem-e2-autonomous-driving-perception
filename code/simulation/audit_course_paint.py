"""Locate visible paint on a frozen course mosaic and cross-check separate recordings.

The output is paint evidence, kept separate from the reference trajectory and the
simulator's clearance corridor. Missing pixels and weak stripe responses are kept
as unobserved. An optional held-out mosaic uses the existing camera projection and
the recording's own INS pose without registration to the baseline mosaic.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from build_track import CODE, directions, merge_recording, meter_pixels, world_rear
from camera_geometry import GroundCamera
from rosbag_reader import Bag


def paint_profiles(photo, coverage, route, resolution, origin):
    """Sample narrow white responses in metric cross-sections of the route."""
    tangent = directions(route)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    offsets = np.arange(-2.75, 2.751, 0.05)
    points = route[:, None] + normal[:, None] * offsets[None, :, None]
    pixels = meter_pixels(points, origin, resolution)
    coords = [pixels[..., 1], pixels[..., 0]]

    # The minimum color channel favors white paint over colored markings. Erode
    # coverage first so atlas cutout boundaries do not look like white responses.
    size = max(3, int(round(0.65 / resolution)) | 1)
    neighborhood = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    white = np.min(photo, axis=2).astype(np.float32)
    contrast = cv2.morphologyEx(white, cv2.MORPH_TOPHAT, neighborhood)
    valid = cv2.erode(coverage.astype(np.uint8), np.ones((5, 5), np.uint8))
    visible = map_coordinates(valid, coords, order=0).astype(bool)
    scores = np.where(visible, map_coordinates(contrast, coords, order=1), 0.0)
    supported = np.median([np.roll(scores, lag, axis=0) for lag in range(-3, 4)], axis=0)
    return offsets, points, supported, visible


def observe_side(offsets, points, supported, visible, sign):
    """Select a stripe only when there is local contrast and nearby continuity."""
    in_band = (sign * offsets >= 0.50) & (sign * offsets <= 2.65)
    scores = np.where(in_band[None, :] & visible, supported, 0.0)
    positions = np.argmax(scores, axis=1)
    rows = np.arange(len(points))
    chosen = offsets[positions]
    peak = scores[rows, positions]
    contrast_ok = (peak >= 12.0) & in_band[positions]

    # Guard against isolated seams and competing stripes. A distinct competing
    # response within 15% of the first peak is marked ambiguous.
    separated = np.abs(offsets[None, :] - chosen[:, None]) >= 0.35
    other = np.max(np.where(separated, scores, 0.0), axis=1)
    distinct = other <= 0.85 * peak
    consistent = np.zeros(len(points), dtype=int)
    for lag in range(-2, 3):
        consistent += (np.roll(contrast_ok, lag)
                       & (np.abs(np.roll(chosen, lag) - chosen) <= 0.25))
    observed = contrast_ok & distinct & (consistent >= 3)
    return {
        "offset_m": np.where(observed, chosen, np.nan),
        "xy": np.where(observed[:, None], points[rows, positions], np.nan),
        "observed": observed,
        "contrast": peak,
    }


def observe_paint(photo, coverage, route, resolution, origin):
    profiles = paint_profiles(photo, coverage, route, resolution, origin)
    return {"left": observe_side(*profiles, 1), "right": observe_side(*profiles, -1)}


def sector_report(reference, width, mask):
    stats = {"samples": int(mask.sum())}
    for name, sign in (("left", 1), ("right", -1)):
        observed = mask & reference[name]["observed"]
        offsets = reference[name]["offset_m"][observed]
        difference = np.abs(offsets - sign * width / 2)
        stats[name] = {
            "observed_samples": int(observed.sum()),
            "median_signed_offset_m": round(float(np.median(offsets)), 3) if len(offsets) else None,
            "median_absolute_nominal_border_difference_m": round(float(np.median(difference)), 3) if len(offsets) else None,
            "p95_absolute_nominal_border_difference_m": round(float(np.percentile(difference, 95)), 3) if len(offsets) else None,
        }
    both = mask & reference["left"]["observed"] & reference["right"]["observed"]
    widths = reference["left"]["offset_m"][both] - reference["right"]["offset_m"][both]
    stats["paired_width_samples"] = int(both.sum())
    stats["median_candidate_width_m"] = round(float(np.median(widths)), 3) if len(widths) else None
    return stats


def crosscheck(reference, heldout, station, mask):
    result = {}
    for side in ("left", "right"):
        common = mask & reference[side]["observed"] & heldout[side]["observed"]
        residual = np.abs(reference[side]["offset_m"][common] - heldout[side]["offset_m"][common])
        result[side] = {
            "common_observed_samples": int(common.sum()),
            "median_absolute_border_difference_m": round(float(np.median(residual)), 3) if len(residual) else None,
            "p95_absolute_border_difference_m": round(float(np.percentile(residual, 95)), 3) if len(residual) else None,
            "differences_over_half_metre_at_stations_m": np.round(station[common][residual > 0.5], 3).tolist(),
        }
    return result


def save_overlay(path, photo, route, normal, width, origin, resolution, reference):
    annotated = photo.copy()
    for side, sign, color in (("left", 1, (95, 230, 95)), ("right", -1, (250, 240, 50))):
        nominal = np.rint(meter_pixels(route + sign * width / 2 * normal, origin, resolution)).astype(np.int32)
        cv2.polylines(annotated, [nominal], True, (200, 70, 210), 1, cv2.LINE_AA)
        measured = reference[side]["xy"][reference[side]["observed"]]
        for x, y in np.rint(meter_pixels(measured, origin, resolution)).astype(int):
            cv2.circle(annotated, (x, y), 2, color, -1, cv2.LINE_AA)
    legend = "Cyan = visible right | green = visible left | magenta = assumed corridor"
    cv2.putText(annotated, legend, (16, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (20, 20, 20), 4, cv2.LINE_AA)
    cv2.putText(annotated, legend, (16, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (240, 240, 240), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), annotated):
        raise OSError(f"could not write {path}")


def save_profile(path, station, observations):
    np.savez_compressed(path, station=station, **{
        f"{side}_{key}": value for side, info in observations.items() for key, value in info.items()
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", required=True, type=Path, help="existing photo course directory")
    parser.add_argument("--out", required=True, type=Path, help="separate report directory")
    parser.add_argument("--holdout-bag", action="append", type=Path, default=[], help="repeat for separate camera/INS recordings")
    args = parser.parse_args()
    if args.out.resolve() == args.track.resolve():
        parser.error("use a separate report directory")
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with np.load(args.track / "track_geometry.npz") as geometry:
        route = geometry["route"]
        station = geometry["station"][:-1]
        origin = geometry["origin"]
        resolution = float(geometry["resolution"])
        width = float(geometry["lane_width"])
    photo = cv2.imread(str(args.track / "track_photo.png"))
    coverage = cv2.imread(str(args.track / "track_coverage.png"), cv2.IMREAD_GRAYSCALE)
    if photo is None or coverage is None or photo.shape[:2] != coverage.shape:
        raise ValueError("the photo course and matching coverage raster are required")
    reference = observe_paint(photo, coverage > 0, route, resolution, origin)
    sectors = {
        "full_course": np.ones(len(station), dtype=bool),
        "outgoing_straight_10_to_32_m": (station >= 10.0) & (station < 32.0),
        "east_bend_150_to_169_m": (station >= 150.0) & (station < 169.0),
        "east_exit_169_to_178_m": (station >= 169.0) & (station < 178.0),
    }
    report = {
        "method": "Visible stripe candidates from recorded white paint on normal cross-sections. Unobserved or ambiguous positions are left missing.",
        "limitations": "Flat-ground projection and recording-derived poses. The 0.05 m raster spacing is not a survey error bound. Cross-checks share the camera calibration and do not establish absolute accuracy.",
        "nominal_corridor_width_m": width,
        "raster_spacing_m": resolution,
        "sectors": {name: sector_report(reference, width, mask) for name, mask in sectors.items()},
        "heldout_recordings": {},
    }
    cam = GroundCamera.load(CODE / "calibration.json")
    for path in args.holdout_bag:
        bag = Bag(path)
        projected = np.full_like(photo, 94)
        coverage = np.zeros(photo.shape[:2], np.float32)
        merge_recording(bag, world_rear(bag), cam, origin, projected, coverage)
        heldout = observe_paint(projected, coverage > 0, route, resolution, origin)
        profile_name = f"holdout_{bag.path.stem}.npz"
        save_profile(args.out / profile_name, station, heldout)
        report["heldout_recordings"][bag.path.name] = {
            "observation_profile": profile_name,
            "observations": {name: sector_report(heldout, width, mask) for name, mask in sectors.items()},
            "offset_comparison": {name: crosscheck(reference, heldout, station, mask) for name, mask in sectors.items()},
        }

    save_profile(args.out / "paint_profile.npz", station, reference)
    with (args.out / "paint_profile.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["station_m", "left_offset_m", "right_offset_m", "left_contrast", "right_contrast"])
        for i, distance in enumerate(station):
            writer.writerow([round(float(distance), 3), *[float(reference[side][key][i]) for key in ("offset_m", "contrast") for side in ("left", "right")]])
    tangent = directions(route)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    save_overlay(args.out / "paint_overlay.png", photo, route, normal, width, origin, resolution, reference)
    (args.out / "paint_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Audit simulated body-perimeter samples against observed paint cross-sections."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from build_track import CODE, directions
from run_course import BODY_LENGTH_M, BODY_WIDTH_M


BODY_SAMPLE_SPACING_M = 0.15


def body_perimeter(center_x):
    half_length = BODY_LENGTH_M / 2
    half_width = BODY_WIDTH_M / 2
    x = np.linspace(center_x - half_length, center_x + half_length,
                    math.ceil(BODY_LENGTH_M / BODY_SAMPLE_SPACING_M) + 1)
    y = np.linspace(-half_width, half_width, math.ceil(BODY_WIDTH_M / BODY_SAMPLE_SPACING_M) + 1)
    return np.array([(u, sign * half_width) for sign in (-1, 1) for u in x]
                    + [(center_x + sign * half_length, v) for sign in (-1, 1) for v in y[1:-1]])


def read_conflicts(report_path, station):
    conflicts = {side: np.zeros(len(station), dtype=bool) for side in ("left", "right")}
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for recording in report["heldout_recordings"].values():
        sides = recording["offset_comparison"]["full_course"]
        for side, data in sides.items():
            for value in data["differences_over_half_metre_at_stations_m"]:
                matches = np.abs(station - value) <= 0.00051
                if not np.any(matches):
                    raise ValueError("paint report and trajectory geometry have different station samples")
                conflicts[side] |= matches
    return conflicts


class PaintClearance:
    def __init__(self, track, evidence, report):
        with np.load(track) as data:
            self.route, self.station = data["route"], data["station"][:-1]
            self.length = float(data["station"][-1])
        n = len(self.route)
        with np.load(evidence) as data:
            if not np.array_equal(data["station"], self.station):
                raise ValueError("paint profile must use the same route stations")
            self.offsets = {side: data[f"{side}_offset_m"] for side in ("left", "right")}
            self.observed = {side: data[f"{side}_observed"] for side in self.offsets}
        self.conflicts = read_conflicts(report, self.station)
        self.tree = cKDTree(self.route)
        self.tangent = directions(self.route)
        self.steps = np.roll(self.route, -1, axis=0) - self.route
        self.segment_lengths = np.linalg.norm(self.steps, axis=1)
        if np.any(self.segment_lengths <= 0):
            raise ValueError("route contains a zero-length segment")
        self.normals = self.steps[:, [1, 0]] * np.array([-1.0, 1.0]) / self.segment_lengths[:, None]

    def rear_station(self, rear, yaw, hint):
        if hint is not None:
            index = int(np.searchsorted(self.station, hint % self.length, side="right") - 1)
            return index if np.linalg.norm(rear - self.route[index]) < 4.0 else None
        distance, nearby = self.tree.query(rear, k=min(45, len(self.route)))
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        valid = (distance < 4.0) & ((self.tangent[nearby] @ forward) >= 0.5)
        return int(nearby[np.flatnonzero(valid)[0]]) if np.any(valid) else None

    def sample_body(self, rear, yaw, perimeter, hint):
        anchor = self.rear_station(rear, yaw, hint)
        if anchor is None:
            return None
        cs, sn = math.cos(yaw), math.sin(yaw)
        body = perimeter @ np.array([[cs, sn], [-sn, cs]]) + rear
        nearby = (anchor + np.arange(-18, 30)) % len(self.route)
        relative = body[:, None, :] - self.route[nearby]
        steps = self.steps[nearby]
        along = np.clip(np.sum(relative * steps, axis=2) / self.segment_lengths[nearby] ** 2, 0.0, 1.0)
        residual = relative - along[..., None] * steps
        choice = np.argmin(np.sum(residual ** 2, axis=2), axis=1)
        rows = np.arange(len(body))
        first, fraction = nearby[choice], along[rows, choice]
        lateral = np.sum(residual[rows, choice] * self.normals[first], axis=1)
        station = (self.station[first] + fraction * self.segment_lengths[first]) % self.length
        return first, fraction, lateral, station

    def margin(self, samples, side, filter_conflicts=True):
        first, fraction, lateral, station = samples
        second = (first + 1) % len(self.route)
        consistent = np.abs(self.offsets[side][first] - self.offsets[side][second]) <= 0.35
        conflict = self.conflicts[side][first] | self.conflicts[side][second]
        observed = self.observed[side][first] & self.observed[side][second] & consistent
        if filter_conflicts:
            observed &= ~conflict
        offset = (1 - fraction) * self.offsets[side][first] + fraction * self.offsets[side][second]
        sign = 1 if side == "left" else -1
        return np.where(observed, sign * (offset - lateral), np.nan), conflict, station


def summarize(geometry, trace, perimeter):
    statistics = {side: {"observed_samples": 0, "unknown_samples": 0, "conflicting_samples": 0,
                         "frames_with_observed_crossing": 0, "worst_observed": None}
                  for side in ("left", "right")}
    frames = unmatched = fully_observed = crossing = unknown = 0
    with trace.open(newline="", encoding="utf-8") as source:
        rows = csv.DictReader(source)
        fields = set(rows.fieldnames or ())
        yaw_name = "yaw_rad" if "yaw_rad" in fields else "heading_rad"
        if not {"x_m", "y_m", yaw_name}.issubset(fields):
            raise ValueError("trajectory requires x_m, y_m and yaw_rad or heading_rad")
        for row in rows:
            frames += 1
            rear = np.array([float(row["x_m"]), float(row["y_m"])])
            yaw = float(row[yaw_name])
            if not (np.isfinite(rear).all() and math.isfinite(yaw)):
                raise ValueError(f"invalid pose at trajectory row {frames}")
            hint = float(row["station_m"]) if row.get("station_m") else None
            if hint is not None and not math.isfinite(hint):
                raise ValueError(f"invalid station at trajectory row {frames}")
            samples = geometry.sample_body(rear, yaw, perimeter, hint)
            if samples is None:
                unmatched += 1
                unknown += 1
                for item in statistics.values():
                    item["unknown_samples"] += len(perimeter)
                continue
            complete, crossed = True, False
            for side, item in statistics.items():
                margins, conflict, station = geometry.margin(samples, side)
                observed = np.isfinite(margins)
                item["observed_samples"] += int(observed.sum())
                item["unknown_samples"] += int((~observed).sum())
                item["conflicting_samples"] += int(conflict.sum())
                complete &= bool(observed.all())
                if np.any(observed):
                    index = int(np.nanargmin(margins))
                    margin = float(margins[index])
                    if margin < 0:
                        item["frames_with_observed_crossing"] += 1
                        crossed = True
                    if item["worst_observed"] is None or margin < item["worst_observed"]["margin_m"]:
                        time = row.get("time_s") or row.get("sim_s") or row.get("stamp_s")
                        item["worst_observed"] = {
                            "margin_m": margin,
                            "frame": frames - 1,
                            "station_m": float(station[index]),
                            "time_s": float(time) if time else None,
                        }
            fully_observed += int(complete)
            unknown += int(not complete)
            crossing += int(crossed)
    if not frames:
        raise ValueError("trajectory has no poses")
    return {"frames": frames, "body_perimeter_samples_per_frame": len(perimeter),
            "frames_with_both_sides_fully_observed": fully_observed, "frames_with_unknown_coverage": unknown,
            "frames_with_no_route_match": unmatched, "frames_with_observed_crossing": crossing,
            "paint_result": "observed crossing" if crossing else "incomplete coverage" if unknown else "clear at sampled paint",
            "sides": statistics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", type=Path, required=True, help="original track_geometry.npz")
    parser.add_argument("--evidence", type=Path, required=True, help="paint_profile.npz")
    parser.add_argument("--paint-audit", type=Path, required=True, help="paint_audit.json")
    parser.add_argument("--trajectory", type=Path, required=True, help="simulation CSV with metric positions and headings")
    parser.add_argument("--out", type=Path, required=True, help="separate output JSON")
    args = parser.parse_args()
    vehicle = json.loads((CODE / "calibration.json").read_text(encoding="utf-8"))["vehicle"]
    perimeter = body_perimeter(-vehicle["rear_axle_x_in_base_link"])
    geometry = PaintClearance(args.track, args.evidence, args.paint_audit)
    report = {
        "trajectory": str(args.trajectory),
        "method": "Sampled body perimeter. Signed lateral clearance uses local cross-sections on the matched route arm.",
        "scope": "Model and visible paint only. Unknown atlas coverage and conflicting holdout observations do not count as clearance.",
        "body_sample_spacing_at_most_m": BODY_SAMPLE_SPACING_M,
        "conflicting_stations_filtered": {side: int(mask.sum()) for side, mask in geometry.conflicts.items()},
        **summarize(geometry, args.trajectory, perimeter),
    }
    if args.out.resolve() in {p.resolve() for p in (args.track, args.evidence, args.paint_audit, args.trajectory)}:
        parser.error("use a separate output file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary = json.dumps(report, indent=2)
    args.out.write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()

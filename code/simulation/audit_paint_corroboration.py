"""Cross-check simulated paint crossings using separate camera and positioning recordings."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from audit_paint_clearance import CODE, PaintClearance, body_perimeter


ALIGNMENT_TOLERANCE_M = 0.25
ROBUST_CROSSING_DEPTH_M = 0.10


def station_ranges(values):
    if not values:
        return []
    bins = np.unique(np.rint(np.asarray(values) * 10).astype(int))
    groups = np.split(bins, np.flatnonzero(np.diff(bins) > 5) + 1)
    return [[float(group[0]) / 10, float(group[-1]) / 10] for group in groups]


def corroborate(geometry, holdouts, trace, perimeter):
    counters = {name: 0 for name in (
        "baseline", "any_holdout", "both_holdouts", "both_holdouts_under_minus_0_1",
        "holdout_pair_standalone", "holdout_pair_standalone_under_minus_0_1",
    )}
    by_side = {side: {name: [] for name in counters} for side in ("left", "right")}
    worst = {side: None for side in by_side}
    worst_pair = {side: None for side in by_side}
    frames = unmatched = 0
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
            hint = float(row["station_m"]) if row.get("station_m") else None
            if not np.all(np.isfinite([*rear, yaw, 0.0 if hint is None else hint])):
                raise ValueError(f"invalid pose or station at trajectory row {frames}")
            body = geometry.sample_body(rear, yaw, perimeter, hint)
            if body is None:
                unmatched += 1
                continue
            flags = set()
            for side, station_lists in by_side.items():
                baseline, _, station = geometry.margin(body, side)
                heldout = np.array([profile.margin(body, side)[0] for profile in holdouts])
                agrees = (heldout < 0) & (np.abs(heldout - baseline) <= ALIGNMENT_TOLERANCE_M)
                crossing = baseline < 0
                both = crossing & agrees.all(axis=0)
                robust = (baseline < -ROBUST_CROSSING_DEPTH_M) & (heldout < -ROBUST_CROSSING_DEPTH_M).all(axis=0)
                pair = np.array([profile.margin(body, side, filter_conflicts=False)[0] for profile in holdouts])
                pair_crossing = (pair < 0).all(axis=0) & (np.abs(pair[0] - pair[1]) <= ALIGNMENT_TOLERANCE_M)
                categories = {
                    "baseline": crossing,
                    "any_holdout": crossing & agrees.any(axis=0),
                    "both_holdouts": both,
                    "both_holdouts_under_minus_0_1": both & robust,
                    "holdout_pair_standalone": pair_crossing,
                    "holdout_pair_standalone_under_minus_0_1": pair_crossing & (pair < -ROBUST_CROSSING_DEPTH_M).all(axis=0),
                }
                for name, valid in categories.items():
                    if valid.any():
                        flags.add(name)
                        station_lists[name].extend(station[valid].tolist())
                timestamp = row.get("time_s") or row.get("sim_s") or row.get("stamp_s")
                if both.any():
                    confirmed = np.flatnonzero(both)
                    index = confirmed[np.argmin(baseline[confirmed])]
                    if worst[side] is None or baseline[index] < worst[side]["baseline_m"]:
                        worst[side] = {
                            "frame": frames - 1,
                            "station_m": float(station[index]),
                            "baseline_m": float(baseline[index]),
                            "heldout_m": heldout[:, index].tolist(),
                            "time_s": float(timestamp) if timestamp else None,
                        }
                if pair_crossing.any():
                    confirmed = np.flatnonzero(pair_crossing)
                    conservative = pair.max(axis=0)
                    index = confirmed[np.argmin(conservative[confirmed])]
                    if worst_pair[side] is None or conservative[index] < worst_pair[side]["least_negative_margin_m"]:
                        worst_pair[side] = {
                            "frame": frames - 1,
                            "station_m": float(station[index]),
                            "baseline_m": float(baseline[index]) if np.isfinite(baseline[index]) else None,
                            "heldout_m": pair[:, index].tolist(),
                            "least_negative_margin_m": float(conservative[index]),
                            "time_s": float(timestamp) if timestamp else None,
                        }
            for name in flags:
                counters[name] += 1
    if not frames:
        raise ValueError("trajectory has no poses")
    return {
        "frames": frames,
        "unmatched_frames": unmatched,
        "crossing_frames": counters,
        "station_spans_m": {side: {name: station_ranges(values) for name, values in items.items()}
                             for side, items in by_side.items()},
        "worst_confirmed_sample": worst,
        "worst_holdout_pair_sample": worst_pair,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", type=Path, required=True, help="original track_geometry.npz")
    parser.add_argument("--paint-audit", type=Path, required=True, help="paint_audit.json beside exported profiles")
    parser.add_argument("--trajectory", type=Path, required=True, help="simulation CSV with metric positions and headings")
    parser.add_argument("--out", type=Path, required=True, help="separate output JSON")
    args = parser.parse_args()
    root = args.paint_audit.parent
    sources = [root / "paint_profile.npz"]
    audit = json.loads(args.paint_audit.read_text(encoding="utf-8"))
    recordings = audit["heldout_recordings"]
    if len(recordings) != 2:
        parser.error("this comparison requires exactly two independently projected recordings")
    sources.extend(root / source["observation_profile"] for source in recordings.values())
    if args.out.resolve() in {p.resolve() for p in (args.track, args.paint_audit, args.trajectory, *sources)}:
        parser.error("use a separate output file")
    baseline, *holdouts = [PaintClearance(args.track, source, args.paint_audit) for source in sources]
    vehicle = json.loads((CODE / "calibration.json").read_text(encoding="utf-8"))["vehicle"]
    perimeter = body_perimeter(-vehicle["rear_axle_x_in_base_link"])
    report = {
        "trajectory": str(args.trajectory),
        "source_profiles": [source.name for source in sources],
        "alignment_tolerance_m": ALIGNMENT_TOLERANCE_M,
        "robust_crossing_depth_m": ROBUST_CROSSING_DEPTH_M,
        "method": "Compare lateral paint clearance at the same simulated body sample in each recording-derived profile. The standalone pair checks agreement between the two independent recordings without requiring coverage or agreement with the baseline atlas.",
        "limits": "Missing or conflicting paint remains unknown. The profiles share a ground-plane projection and camera calibration. Confirmations express agreement between recordings.",
        **corroborate(baseline, holdouts, args.trajectory, perimeter),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output = json.dumps(report, indent=2)
    args.out.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

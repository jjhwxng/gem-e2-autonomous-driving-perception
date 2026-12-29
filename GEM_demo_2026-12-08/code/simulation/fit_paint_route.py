"""Fit a smooth local reference inside independently observed boundary constraints."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import eye, hstack, vstack

from audit_paint_clearance import PaintClearance, body_perimeter
from build_track import CODE


def corroborated_edges(track, photo, check, audit):
    evidence = PaintClearance(track, photo, audit)
    confirmation = PaintClearance(track, check, audit)
    edges = {}
    for side, direction in (("left", 1), ("right", -1)):
        offset, second = evidence.offsets[side], confirmation.offsets[side]
        agrees = evidence.observed[side] & confirmation.observed[side] & (np.abs(offset - second) <= 0.25)
        # Use the inner observation of the two at each confirmed cross-section.
        edges[side] = np.where(agrees, direction * np.minimum(direction * offset, direction * second), np.nan)
    return evidence, edges


def supplement_left(geometry, edge, evidence_path):
    """Use visually reviewed archival agreement where the primary atlas is blank."""
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    count = 0
    for row in evidence["stations"]:
        if not row["primary_missing_and_pair_agrees"]:
            continue
        indices = np.flatnonzero(np.abs(geometry.station - row["station_m"]) <= 0.00051)
        primary, first, second = row["left_offset_m"]
        if (len(indices) != 1 or primary is not None or not all(np.isfinite([first, second]))
                or min(first, second) <= 0 or abs(first - second) > 0.25):
            raise ValueError("invalid supplemental left boundary observation")
        i = indices[0]
        if geometry.observed["left"][i] or geometry.conflicts["left"][i]:
            raise ValueError("supplement must apply to an unobserved, non-conflicting station")
        edge[i] = min(first, second)
        count += 1
    return evidence["sources"], count


def offset_constraints(geometry, edges, perimeter, lane_width, margin):
    normal = geometry.tangent[:, [1, 0]] * (-1, 1)
    low = np.full(len(normal), -0.45)
    high = np.full(len(normal), 0.45)
    for i, (position, heading) in enumerate(zip(geometry.route, geometry.tangent)):
        yaw = np.arctan2(heading[1], heading[0])
        first, fraction, lateral, _ = geometry.sample_body(position, yaw, perimeter, geometry.station[i])
        second = (first + 1) % len(normal)
        projection = geometry.normals[first] @ normal[i]
        stable = projection > 0.8
        if not np.any(stable):
            raise ValueError(f"no locally aligned body samples at station {geometry.station[i]:.2f}")
        scale = projection[stable]
        # Preserve the original corridor along the entire body. The tracker and
        # simulation scorer still apply the original geometry to the actual path.
        low[i] = max(low[i], np.max((-lane_width / 2 + 0.02 - lateral[stable]) / scale))
        high[i] = min(high[i], np.min((lane_width / 2 - 0.02 - lateral[stable]) / scale))
        for side, bound, direction, reduce in (("left", high, -1, min), ("right", low, 1, max)):
            start, end = edges[side][first], edges[side][second]
            known = stable & np.isfinite(start) & np.isfinite(end) & (np.abs(start - end) <= 0.35)
            if not np.any(known):
                continue
            edge = start[known] + fraction[known] * (end[known] - start[known])
            limit = (edge + direction * margin - lateral[known]) / projection[known]
            bound[i] = reduce(bound[i], reduce(limit))
    return normal, low, high


def smooth_offsets(station, low, high):
    if np.any(low > high):
        indices = np.flatnonzero(low > high)
        raise ValueError(f"boundary constraints conflict at stations {station[indices].round(2).tolist()}")
    n = len(low)
    identity = eye(n, format="csr")
    periodic_step = identity[np.roll(np.arange(n), -1)]
    first = periodic_step - identity
    second = first @ first
    zeros = 0 * identity
    matrix = vstack((hstack((identity, -identity)), hstack((-identity, -identity)),
                     hstack((first, zeros)), hstack((-first, zeros)),
                     hstack((second, zeros)), hstack((-second, zeros))), format="csr")
    spacing = float(np.median(np.diff(station)))
    limits = np.repeat([0, 0, 0.12 * spacing, 0.12 * spacing,
                        0.10 * spacing ** 2, 0.10 * spacing ** 2], n)
    bounds = list(zip(low, high)) + [(0, None)] * n
    result = linprog(np.r_[np.zeros(n), np.ones(n)], A_ub=matrix, b_ub=limits,
                     bounds=bounds, method="highs")
    if not result.success:
        raise ValueError(f"no smooth route satisfies the boundary constraints: {result.message}")
    return result.x[:n]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("track", "photo", "confirm", "audit", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--supplement-left", type=Path, help="visually reviewed independent left-boundary observations")
    args = parser.parse_args()
    input_paths = {path.resolve() for path in (args.track, args.photo, args.confirm, args.audit)}
    if args.supplement_left is not None:
        input_paths.add(args.supplement_left.resolve())
    if args.out.suffix != ".npz" or any(path.resolve() in input_paths for path in (args.out, args.out.with_suffix(".json"))):
        parser.error("use a separate .npz output path for the fitted route")
    geometry, edges = corroborated_edges(args.track, args.photo, args.confirm, args.audit)
    sources = [args.photo.name, args.confirm.name]
    supplemental_points = 0
    if args.supplement_left is not None:
        supplement_sources, supplemental_points = supplement_left(geometry, edges["left"], args.supplement_left)
        sources = list(dict.fromkeys(sources + supplement_sources))
    vehicle = json.loads((CODE / "calibration.json").read_text())["vehicle"]
    with np.load(args.track) as original:
        lane_width = float(original["lane_width"])
    perimeter = body_perimeter(-vehicle["rear_axle_x_in_base_link"])
    margin = 0.15
    normal, low, high = offset_constraints(geometry, edges, perimeter, lane_width, margin)
    offset = smooth_offsets(geometry.station, low, high)
    target = geometry.route + normal * offset[:, None]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, station=geometry.station, route=target, offset_m=offset)
    report = {
        "source": sources,
        "reviewed_supplemental_left_stations": supplemental_points,
        "nominal_footprint_paint_target_margin_m": margin,
        "offset_range_m": [float(offset.min()), float(offset.max())],
        "corroborated_sections": {side: int(np.count_nonzero(np.isfinite(edge))) for side, edge in edges.items()},
        "shifted_stations": int(np.count_nonzero(np.abs(offset) >= 0.005)),
        "scope": "Route target only. The original course, rendered texture, lane and body acceptance limits are unchanged."
                 " No synthetic paint is added where the recordings lack evidence.",
    }
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

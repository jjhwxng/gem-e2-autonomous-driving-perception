"""Associate rendered paint observations with boundaries measured in the photo atlas."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from map_lane_assist import in_vehicle_frame
from map_preview.paint_recovery import recover_stripe


@dataclass(frozen=True)
class PaintEvidence:
    contiguous: tuple[float, float] = (0.0, 0.0)
    instant: tuple[float, float] = (0.0, 0.0)
    fragmented: tuple[float, float] = (0.0, 0.0)
    recovered: tuple[float, float] = (0.0, 0.0)


class PaintProfile:
    """Observed boundary samples keyed to the existing metric course stations."""

    # The recorded weak-paint section spans 1.45 m. Keep a small spatial
    # margin to link neighboring samples at crawl speed. Every recovered run
    # still requires an aligned anchor in the current camera image.
    weak_history_m = 1.8
    weak_history_s = 5.0

    def __init__(self, path, course):
        self.lane_width = course.lane_width
        with np.load(path) as data:
            stations = data["station"]
            if stations.shape != course.station[:-1].shape or not np.allclose(stations, course.station[:-1], atol=1e-6, rtol=0):
                raise ValueError("paint profile stations do not match the simulation course")
            self.edges = tuple((data[f"{side}_xy"], data[f"{side}_observed"].astype(bool)) for side in ("left", "right"))
        for positions, observed in self.edges:
            if positions.shape != course.route.shape or observed.shape != stations.shape:
                raise ValueError("paint profile edge shapes do not match the simulation course")
            if not np.isfinite(positions[observed]).all():
                raise ValueError("observed paint positions must be finite")
        self.bin_count = int(np.ceil(course.station[-1] / 0.5))
        self.bin_width = float(course.station[-1]) / self.bin_count
        self.bins = np.floor(stations / self.bin_width).astype(int)
        self.history = deque()

    def observed_edge(self, side):
        positions, observed = self.edges[0 if side == "left" else 1]
        return positions[observed]

    def recover_weak_support(self, reference, sample, evidence, extractor, top):
        """Recover contrast on an already visible mapped stripe in the current image."""
        indices, position, yaw = sample
        cfg = extractor.cfg
        steps = np.diff(reference, axis=0)
        along = np.r_[0.0, np.cumsum(np.linalg.norm(steps, axis=1))]
        tangent = np.gradient(reference, axis=0)
        lengths = np.linalg.norm(tangent, axis=1)
        good = lengths > 1e-6
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0])) / np.maximum(lengths[:, None], 1e-6)
        reachable = good & (reference[:, 0] > 0) & (along <= cfg.fit_range + self.lane_width)
        recovered = []
        for direct, (coords, observed) in zip(evidence.instant, self.edges):
            valid = reachable & observed[indices]
            if direct < self.bin_width - 1e-6 or valid.sum() < 3:
                recovered.append(0.0)
                continue
            strip_indices = indices[valid]
            stripe = in_vehicle_frame(coords[strip_indices], position, yaw)
            extent = recover_stripe(top, extractor, stripe, normal[valid], self.bins[strip_indices],
                                    self.bin_count, self.bin_width, cfg.min_extent)
            recovered.append(extent)
        return tuple(recovered)

    def support(self, reference, sample, points, config):
        """Find sustained evidence using the delayed pose that supplied this reference."""
        if reference is None or sample is None or len(points) == 0:
            return 0.0, 0.0
        indices, position, yaw = sample
        station = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(reference, axis=0), axis=1))]
        reachable = (reference[:, 0] > 0) & (station <= config.fit_range + self.lane_width)
        return tuple(self._edge_support(coords[indices], reachable & observed[indices], station, position, yaw, points, config)
                     for coords, observed in self.edges)

    def temporal_support(self, stamp, reference, sample, points, config, *, speed=None):
        """Accumulate observed fragments on the same mapped stripe for a short time."""
        evidence = self.temporal_evidence(stamp, reference, sample, points, config, speed=speed)
        return evidence.contiguous, evidence.instant

    def temporal_evidence(self, stamp, reference, sample, points, config, *, speed=None, allow_fragmented=False,
                          allow_anchored_history=False, allow_weak_history=False):
        if reference is None or sample is None or not np.isfinite(stamp):
            self.history.clear()
            return PaintEvidence()
        indices, position, yaw = sample
        if self.history and stamp <= self.history[-1][0]:
            self.history.clear()
        travel_limit = config.min_extent / 2
        history_age = config.hold_time
        if speed is not None and np.isfinite(speed) and speed >= 0.15:
            # White paint is fixed to the pavement. At a crawl, retain the
            # same short spatial window without requiring the usual pace.
            # Only a live fragment on that same edge can use the stored points.
            history_age = max(history_age, min(3.0, travel_limit / speed))
        retained_age = self.weak_history_s if allow_weak_history else history_age
        retained_travel = max(travel_limit, self.weak_history_m) if allow_weak_history else travel_limit
        use_anchor = allow_anchored_history or allow_weak_history
        while self.history and (stamp - self.history[0][0] > retained_age
                                or np.linalg.norm(position - self.history[0][1]) > retained_travel):
            self.history.popleft()
        station = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(reference, axis=0), axis=1))]
        reachable = (reference[:, 0] > 0) & (station <= config.fit_range + self.lane_width)
        current, eligible, fragments, weak_anchors = [], [], [], []
        if use_anchor:
            tangent = np.gradient(reference, axis=0)
            tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-6)
        for coords, observed in self.edges:
            valid = reachable & observed[indices]
            mapped = in_vehicle_frame(coords[indices[valid]], position, yaw)
            bins = self.bins[indices[valid]]
            visible = np.zeros(self.bin_count, dtype=bool)
            visible[bins] = True
            fresh = np.zeros_like(visible)
            aligned = np.zeros_like(visible)
            extent = 0.0
            if len(mapped) >= 3 and points is not None and len(points):
                distance, nearest = cKDTree(mapped).query(points, distance_upper_bound=config.support_gate)
                matched = np.isfinite(distance)
                matched_bins = bins[nearest[matched]]
                counts = np.bincount(matched_bins, minlength=self.bin_count)
                fresh = counts >= max(1, config.min_blob // 3)
                if use_anchor:
                    aligned = self._aligned_bins(points[matched], mapped[nearest[matched]],
                                                 tangent[valid][nearest[matched]], matched_bins, counts, config)
                if allow_fragmented:
                    near = np.zeros_like(visible)
                    near[matched_bins[points[matched, 0] <= config.full_range]] = True
                    extent = self._fragmented_extent(counts >= config.min_blob, near, config.min_extent)
            current.append(fresh)
            eligible.append(visible)
            fragments.append(extent)
            weak_anchors.append(aligned)

        instant = tuple(self._longest_run(fresh, fresh) for fresh in current)
        combined = list(instant)
        recovered = [0.0, 0.0]
        for side, extent in enumerate(instant):
            if not (config.min_extent / 2 <= extent < config.min_extent):
                continue
            recent = current[side].copy()
            for past_stamp, past_position, previous in self.history:
                if (not allow_weak_history or stamp - past_stamp <= history_age
                        and np.linalg.norm(position - past_position) <= travel_limit):
                    recent |= previous[side]
            combined[side] = self._longest_run(recent & eligible[side], current[side])
        if use_anchor:
            for side, anchor in enumerate(weak_anchors):
                if not anchor.any() or combined[side] >= config.min_extent:
                    continue
                # Only use fragments seen in the same map bins recently. A
                # dense current bin verifies the stripe identity. Repeated
                # hits on one spot never increase the recovered extent.
                recent = current[side].copy()
                for _, _, previous in self.history:
                    recent |= previous[side]
                if any(stamp - t <= config.memory_time and (previous[side] & anchor).any()
                       for t, _, previous in self.history):
                    recovered[side] = self._longest_run(recent & eligible[side], anchor)
        self.history.append((stamp, position.copy(), current))
        return PaintEvidence(tuple(combined), instant, tuple(fragments), tuple(recovered))

    @staticmethod
    def _aligned_bins(points, stripe, tangent, bins, counts, config):
        """Constrain a short current anchor to a longitudinal paint fragment."""
        aligned = np.zeros(len(counts), dtype=bool)
        for index in np.flatnonzero(counts >= config.min_blob):
            selected = bins == index
            direction = tangent[selected].mean(axis=0)
            transverse = np.array([-direction[1], direction[0]])
            residual = (points[selected] - stripe[selected]) @ transverse
            low, median, high = np.quantile(residual, (0.1, 0.5, 0.9))
            extent = np.ptp(points[selected] @ direction)
            aligned[index] = extent >= 0.18 and high - low <= 0.16 and abs(median) <= 0.20
        return aligned

    def _fragmented_extent(self, dense, near, minimum):
        # Count observed bins on one stripe only. Two dense runs and near-field
        # evidence make a cross stripe or a single bright spot insufficient.
        occupied = np.flatnonzero(dense)
        extent = self.bin_width * len(occupied)
        if extent < minimum or not (dense & near).any() or dense.all():
            return 0.0
        split_at = np.flatnonzero(~dense)[0]
        occupied = np.flatnonzero(np.roll(dense, -split_at))
        runs = np.split(occupied, np.flatnonzero(np.diff(occupied) != 1) + 1)
        near = np.roll(near, -split_at)
        long_runs = [run for run in runs if len(run) >= 2]
        return extent if len(long_runs) >= 2 and any(near[run].any() for run in long_runs) else 0.0

    def _longest_run(self, supported, anchor):
        if not supported.any() or not anchor.any():
            return 0.0
        # Cut the circular bins in an unsupported section so the start/finish
        # boundary does not split a physical stripe.
        unsupported = np.flatnonzero(~supported)
        if len(unsupported):
            supported = np.roll(supported, -unsupported[0])
            anchor = np.roll(anchor, -unsupported[0])
        bins = np.flatnonzero(supported)
        runs = np.split(bins, np.flatnonzero(np.diff(bins) != 1) + 1)
        return self.bin_width * max((len(run) for run in runs if anchor[run].any()), default=0)

    @staticmethod
    def _edge_support(edge, usable, station, position, yaw, points, config):
        if usable.sum() < 3:
            return 0.0
        mapped = in_vehicle_frame(edge[usable], position, yaw)
        distance, indices = cKDTree(mapped).query(points, distance_upper_bound=config.support_gate)
        matched = np.isfinite(distance)
        bin_width = 0.5
        bins = np.bincount(np.floor(station[usable][indices[matched]] / bin_width).astype(int))
        supported = np.flatnonzero(bins >= max(1, config.min_blob // 3))
        runs = np.split(supported, np.flatnonzero(np.diff(supported) != 1) + 1)
        return bin_width * max(map(len, runs))

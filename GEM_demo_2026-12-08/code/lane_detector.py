"""Lane detection in metres.

1. LineExtractor: camera image -> top view -> pixels that look like painted
   white lines -> their positions on the road in the vehicle frame.
2. LaneTracker: fits one lane model to those points. The model is the lane
   centre as a circular arc (lateral offset, heading, curvature) with a line
   half a lane width to each side. One visible line is enough; lines of the
   neighbouring lane or old parking-lot paint do not fit and are ignored.

Vehicle frame: origin under the rear axle, x forward, y left, metres.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class DetectorConfig:
    # Top view
    x_near: float = 3.9  # closest road the camera sees ahead of the rear axle
    x_far: float = 15.9
    half_width: float = 8.0
    res: float = 0.04  # metres per top-view pixel
    last_row: int = 335  # image rows below this show the vehicle itself
    # Paint detection
    line_scale: float = 0.6  # things wider than this are not lane lines, metres
    min_contrast: float = 20.0  # paint must be this much brighter than the road around it (0-255)
    rel_contrast: float = 0.10  # ... and by this fraction of the local brightness
    min_blob: int = 12  # top-view pixels; smaller specks are dropped
    # Lane model
    lane_width: float = 2.95
    # Nearer paint counts more (helps bends where far paint leaves the image).
    full_range: float = 5.5  # paint closer than this to the rear axle counts fully ...
    fit_range: float = 8.5  # ... fading to nothing here, so the arc describes the road just ahead
    # Prefer the right edge of the ego lane. On a two-lane road the bright centre
    # stripe is the LEFT line of our lane and also the RIGHT line of the left lane;
    # without this bias the fit often jumps into the left lane and steers that way.
    left_weight: float = 0.40
    gate: float = 0.45  # points this close to a model line pull the fit, metres
    support_gate: float = 0.28  # points this close count as that line being seen
    max_rms: float = 0.16  # supporting points must hug the line this tightly, metres
    min_extent: float = 2.2  # a line must be seen over at least this length, metres (looser on bends)
    min_support: float = 50.0  # weighted top-view pixels needed on a line to count it
    max_curvature: float = 0.26  # 1/m, tighter than the loops on the track
    distant_straight_max_curvature: float = 0.10  # keep an established bend of radius 10 m or less
    max_offset: float = 1.6  # keep the lane centre near the car (rejects the neighbouring lane)
    max_heading: float = 1.0
    aim_distance: float = 3.0  # the lane's direction at the car should stay inside the lane this far ahead
    memory: float = 0.45  # pull toward the previous frame (0 = none); stronger = fewer lane jumps
    memory_time: float = 0.20  # seconds after which the previous frame says little
    frame_dt: float = 1.0 / 27.0  # used when update() is not told the time step
    search_period: float = 0.25  # full grid search is expensive; less often = higher FPS while tracking
    switch_ratio: float = 1.70  # a fresh search must beat the track by this factor ...
    switch_time: float = 0.40  # ... for this long before the track jumps to it
    hold_time: float = 1.2  # seconds the last lane is kept when no line is seen (helps on curves)
    # Reject "left line only" fits whose centre sits well to the left (classic left-lane lock).
    left_only_max_offset: float = 0.70


def arc_offset(points, d, psi, kappa):
    """Signed distance (left positive) of points from an arc through (0, d)
    with heading psi and curvature kappa."""
    qx = points[:, 0]
    qy = points[:, 1] - d
    qn = -np.sin(psi) * qx + np.cos(psi) * qy
    qq = qx * qx + qy * qy
    root = np.sqrt(np.maximum(1.0 - 2.0 * kappa * qn + kappa * kappa * qq, 0.0))
    return (2.0 * qn - kappa * qq) / (1.0 + root)


def arc_station(points, d, psi, kappa):
    """Distance along the arc of the arc point nearest to each point."""
    qx = points[:, 0]
    qy = points[:, 1] - d
    qt = np.cos(psi) * qx + np.sin(psi) * qy
    if abs(kappa) < 1e-6:
        return qt
    qn = -np.sin(psi) * qx + np.cos(psi) * qy
    return np.arctan2(kappa * qt, 1.0 - kappa * qn) / kappa


def arc_points(d, psi, kappa, s, offset=0.0):
    """Points at arc lengths s along the centre arc, shifted `offset` to the left."""
    s = np.asarray(s, dtype=np.float64)
    if abs(kappa) < 1e-6:
        x = s * np.cos(psi)
        y = d + s * np.sin(psi)
    else:
        x = (np.sin(psi + kappa * s) - np.sin(psi)) / kappa
        y = d + (np.cos(psi) - np.cos(psi + kappa * s)) / kappa
    heading = psi + kappa * s
    return np.stack([x - offset * np.sin(heading), y + offset * np.cos(heading)], axis=1)


class LineExtractor:
    def __init__(self, cam, cfg=None):
        self.cam = cam
        self.cfg = cfg or DetectorConfig()
        c = self.cfg
        xs = np.arange(c.x_far, c.x_near, -c.res) - c.res / 2
        ys = np.arange(c.half_width, -c.half_width, -c.res) - c.res / 2
        self.gx, self.gy = np.meshgrid(xs, ys, indexing="ij")
        u, v, depth = cam.ground_to_pixel(self.gx, self.gy)
        valid = (depth > 0.1) & (u >= 1) & (u <= cam.width - 2) & (v >= 1) & (v <= c.last_row)
        self.map_u = u.astype(np.float32)
        self.map_v = v.astype(np.float32)
        k = int(round(c.line_scale / c.res)) | 1
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        # Paint detection is unreliable right at the edge of what the camera sees.
        self.valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        self.shape = self.gx.shape

    def top_view(self, bgr):
        return cv2.remap(bgr, self.map_u, self.map_v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def to_cell(self, x, y):
        """Vehicle-frame metres -> top-view (column, row)."""
        c = self.cfg
        return (c.half_width - np.asarray(y)) / c.res, (c.x_far - np.asarray(x)) / c.res

    def extract(self, bgr):
        """Returns (points (N,2) in metres, paint mask in the top view, top view)."""
        c = self.cfg
        top = self.top_view(bgr)
        # White paint is bright in every channel; grass, cones and yellow paint are not.
        white = cv2.GaussianBlur(top.min(axis=2), (3, 3), 0)
        contrast = cv2.morphologyEx(white, cv2.MORPH_TOPHAT, self.kernel)
        local = cv2.subtract(white, contrast)
        mask = (contrast > c.min_contrast) & (contrast > c.rel_contrast * local.astype(np.float32)) & self.valid
        mask = mask.astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < c.min_blob)
        if small.size:
            mask[np.isin(labels, small)] = 0
        rows, cols = np.nonzero(mask)
        points = np.stack([self.gx[rows, cols], self.gy[rows, cols]], axis=1)
        return points, mask, top


@dataclass
class LaneEstimate:
    ok: bool = False  # a lane line is being seen in this frame
    d: float = 0.0  # lane centre is this far to the left of the rear axle, metres
    psi: float = 0.0  # lane heading relative to the vehicle, radians (left positive)
    kappa: float = 0.0  # lane curvature, 1/m (left turn positive)
    width: float = 2.95
    left: float = 0.0  # weighted paint pixels on the left line (0 = line not seen)
    right: float = 0.0
    rms: float = 0.0  # spread of the supporting points about the lines, metres
    reach: float = 0.0  # how far along the lane the lines are seen, metres
    score: float = 0.0  # how much paint the model explains (used to compare fits)
    age: int = 0  # frames since the lane was last seen; the last estimate is held meanwhile
    left_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    right_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))

    @property
    def state(self):
        return np.array([self.d, self.psi, self.kappa])

    @property
    def usable(self):
        """True while the estimate may be used for steering (seen now or held briefly)."""
        return self.ok or self.age > 0

    def path(self, length=10.0, step=0.5, start=0.0):
        """Centreline waypoints (x, y) in the vehicle frame."""
        return arc_points(self.d, self.psi, self.kappa, np.arange(start, length + 1e-9, step))

    def lines(self, length=12.0, step=0.25):
        s = np.arange(0.0, length + 1e-9, step)
        return (
            arc_points(self.d, self.psi, self.kappa, s, self.width / 2),
            arc_points(self.d, self.psi, self.kappa, s, -self.width / 2),
        )


class LaneTracker:
    def __init__(self, cfg=None):
        self.cfg = cfg or DetectorConfig()
        self.est = LaneEstimate(width=self.cfg.lane_width)
        self.tracking = False
        self._lost_for = 0.0
        self._since_search = 1e9
        self._better_for = 0.0
        d = np.arange(-1.5, 1.51, 0.25)
        psi = np.arange(-0.70, 0.701, 0.07)
        kappa = np.arange(-0.20, 0.201, 0.05)
        self._grid = np.array(np.meshgrid(d, psi, kappa, indexing="ij")).reshape(3, -1).T
        prior = self._own_lane(self._grid[:, 0], self._grid[:, 1]) * (1.0 - 0.3 * np.abs(self._grid[:, 1]))
        self._grid_prior = prior.astype(np.float32)
        grid = self._grid.astype(np.float32)
        self._grid_offset = grid[:, 0, None]
        self._grid_sin = np.sin(grid[:, 1, None])
        self._grid_cos = np.cos(grid[:, 1, None])
        self._grid_curvature = grid[:, 2, None]
        straight_d = np.arange(-1.0, 1.01, 0.125)
        straight_psi = np.arange(-0.14, 0.141, 0.02)
        self._straight_grid = np.array(np.meshgrid(straight_d, straight_psi, [0.0], indexing="ij")).reshape(3, -1).T
        self._scale = np.array([0.5, 0.15, 0.05])  # sizes of d, psi, kappa that matter about equally
        self._jump = np.array([0.5, 0.14, 0.09])  # more change than this in one frame is suspicious
        self._ego_ahead = np.array([[self.cfg.aim_distance, 0.0]])
        self._pending = None  # a far-off fit waiting to be confirmed by the next frame
        self._better = None  # a better-scoring lane found by the search, waiting to be found again
        self._outer_observed = False
        self._outer_candidate = None
        self._outer_frames = 0
        self._last_observed = None

    def _own_lane(self, d, psi):
        """Preference for the lane the vehicle is standing in over its neighbours.

        The camera sees no road closer than x_near, so a neighbouring lane can
        also be described as a lane that starts under the car and swerves
        sideways before the visible part. Such a lane points out of its own
        width within a few metres, which a lane the car is driving in does not.

        Extra penalty when the fitted centre sits to the left (positive d): that
        is usually the left lane of a two-lane road, not the ego (right) lane.
        """
        ahead = np.abs(d + np.tan(psi) * self.cfg.aim_distance)
        outside = np.maximum(np.maximum(np.abs(d), ahead) - self.cfg.lane_width / 2, 0.0)
        own = np.maximum(1.0 - 0.8 * outside, 0.25) * (1.0 - 0.15 * np.abs(d))
        # d > 0 means the lane centre is left of the car → neighbouring lane bias down.
        leftward = np.maximum(np.asarray(d, dtype=np.float64), 0.0)
        return own * (1.0 - 0.35 * np.clip(leftward / 1.5, 0.0, 1.0))

    def reset(self):
        self.tracking = False
        self._lost_for = 0.0
        self._since_search = 1e9
        self._better_for = 0.0
        self._pending = None
        self._better = None
        self._outer_observed = False
        self._outer_candidate = None
        self._outer_frames = 0
        self._last_observed = None
        self.est = LaneEstimate(width=self.cfg.lane_width)

    # -- geometry helpers ---------------------------------------------------
    def _residuals(self, points, state):
        e = arc_offset(points, *state)
        half = self.cfg.lane_width / 2
        r_left = e - half
        r_right = e + half
        is_left = np.abs(r_left) < np.abs(r_right)
        return np.where(is_left, r_left, r_right), is_left

    def _retains_marking(self, points, state, side):
        """Verify that the frame still contains a substantial run of an observed edge."""
        c = self.cfg
        if len(points) < c.min_support:
            return False
        residual = arc_offset(points, *state) - side * c.lane_width / 2
        near = points[np.abs(residual) < c.gate]
        return self._has_contiguous_support(arc_station(near, *state))

    def _has_contiguous_support(self, station):
        c = self.cfg
        if len(station) < c.min_support:
            return False
        # Require evidence across bins, since isolated specks can span a large distance.
        width = c.min_extent / 4
        bins, counts = np.unique(np.floor(station / width).astype(int), return_counts=True)
        supported = bins[counts >= c.min_blob // 2]
        runs = np.split(supported, np.flatnonzero(np.diff(supported) != 1) + 1)
        return max(map(len, runs)) >= 3

    def _preserves_marking_side(self, fit):
        if self._last_observed is None:
            return True
        state, had_left, had_right = self._last_observed
        if had_left and self._retains_marking(fit.right_points, state, 1):
            return False
        if had_right and self._retains_marking(fit.left_points, state, -1):
            return False
        if abs(state[2]) >= self.cfg.distant_straight_max_curvature:
            changed_side = (had_left and not had_right and fit.right > 0 and fit.left == 0
                            or had_right and not had_left and fit.left > 0 and fit.right == 0)
            if changed_side and np.any(np.abs(fit.state - state) > self._jump):
                # A new one-stripe fit alone cannot identify a different sharp branch.
                return False
        return True

    def _search(self, points, w, *, retry):
        """Search ranked fits and confirm a strong outer edge through ambiguous turns."""
        if len(points) < 20 or w.sum() < self.cfg.min_support:
            return None
        sub = slice(None, None, max(1, len(points) // 700))
        # The coarse grid ranks seeds. Keep its large arrays in single precision
        # and refine and validate the selected geometry in double precision.
        p = points[sub].astype(np.float32)
        ww = w[sub].astype(np.float32)
        kappa = self._grid_curvature
        qx = p[None, :, 0]
        qy = p[None, :, 1] - self._grid_offset
        qn = -self._grid_sin * qx + self._grid_cos * qy
        qq = qx * qx + qy * qy
        root = np.sqrt(np.maximum(1.0 - 2.0 * kappa * qn + kappa * kappa * qq, 0.0))
        e = (2.0 * qn - kappa * qq) / (1.0 + root)
        half = self.cfg.lane_width / 2
        hit_right = np.exp(-0.5 * ((e + half) / 0.2) ** 2)
        hit_left = np.exp(-0.5 * ((e - half) / 0.2) ** 2)
        score = ((hit_right + self.cfg.left_weight * hit_left) * ww[None, :]).sum(axis=1) * self._grid_prior
        # If tracking has failed, try a few distinct seeds from the same grid.
        # Nearby grid cells often converge to the same rejected fit.
        attempts = 6 if retry else 1
        neighbourhood = np.array([0.5, 0.14, 0.10]) + 1e-9  # two grid steps per axis
        fallback = None
        preferred = None
        for _ in range(attempts):
            best = int(np.argmax(score))
            if score[best] <= 0:
                break
            seed = self._grid[best]
            fit = self._measure(points, w, self._refine(points, w, seed))
            if fit.ok and self._preserves_marking_side(fit):
                if not retry or self._supports_reacquisition(fit):
                    preferred = fit
                    break
                if fallback is None and self._strong_outer_arc(fit):
                    fallback = fit
            score[np.all(np.abs(self._grid - seed) <= neighbourhood, axis=1)] = 0.0
        if fallback is not None and self._observe_outer_arc(fallback):
            if preferred is None or (
                fallback.score > preferred.score and preferred.rms >= 2 * fallback.rms
            ):
                return fallback
        return preferred

    def _strong_outer_arc(self, fit):
        """Find rare, well-observed bends where the usual one-stripe gate is too narrow."""
        c = self.cfg
        outer, inner = (fit.right, fit.left) if fit.kappa > 0 else (fit.left, fit.right)
        return (
            abs(fit.kappa) >= c.max_curvature / 2
            and inner == 0
            and outer >= 3 * c.min_support
            and fit.rms <= c.max_rms / 2
            and abs(fit.d) <= fit.width / 5
            and abs(fit.psi) <= np.arctan2(fit.width / 3, c.x_near)
        )

    def _observe_outer_arc(self, fit):
        """Confirm the same strong outer edge over three successive images."""
        state = fit.state
        same = self._outer_candidate is not None and np.all(
            np.abs(state - self._outer_candidate) <= self._jump / 2
        )
        self._outer_observed = True
        self._outer_candidate = state
        self._outer_frames = self._outer_frames + 1 if same else 1
        return self._outer_frames >= 3

    def _supports_reacquisition(self, fit):
        if fit.left > 0 and fit.right > 0:
            return True
        # When recovering from missing paint, even the best fit can mistake a
        # neighbouring stripe for our boundary. Without a second stripe, only
        # accept a hypothesis whose centre stays close to the car ahead.
        stations = [self.cfg.x_near, self.cfg.full_range]
        centre = arc_points(fit.d, fit.psi, fit.kappa, stations)
        limits = np.array([fit.width / 4, fit.width / 2])
        if np.all(np.abs(centre[:, 1]) <= limits):
            return True

        # The outer marking can carry a tight bend through a brief loss of
        # paint. Require continuity with the recent lane, since a single
        # curved stripe can also be a nearby turn or parking-lot marking.
        outer_support = fit.right if fit.kappa > 0 else fit.left
        return (
            self.tracking
            and fit.kappa * self.est.kappa > 0
            and np.all(np.abs(fit.state - self.est.state) <= self._jump)
            and outer_support >= 2 * self.cfg.min_support
            and abs(fit.d) <= limits[0]
            and abs(fit.psi) <= np.arctan2(limits[0], self.cfg.x_near)
        )

    def _search_distant_straight(self, points):
        """Look for two straight boundaries when the nearby paint cannot be fitted."""
        c = self.cfg
        if self.tracking and abs(self.est.kappa) >= c.distant_straight_max_curvature:
            # The straight visible beyond a bend may belong to a different
            # section. Keep the usual bounded hold while searching nearby.
            return None
        if self._last_observed is not None:
            state, had_left, had_right = self._last_observed
            if abs(state[2]) >= c.distant_straight_max_curvature:
                nearby = points[np.linalg.norm(points, axis=1) < c.fit_range]
                continuing = (had_left and self._retains_marking(nearby, state, 1)
                              or had_right and self._retains_marking(nearby, state, -1))
                if continuing or self._has_contiguous_support(nearby[:, 0]):
                    # A distant pair cannot explain substantial nearby turn paint,
                    # including when it no longer fits the last circular model.
                    return None
        distant = points[:, 0] >= c.fit_range
        points = points[distant]
        if len(points) < 2 * c.min_support:
            return None
        max_samples = 700
        stride = (len(points) + max_samples - 1) // max_samples
        samples = points[::stride]
        d = self._straight_grid[:, 0, None]
        psi = self._straight_grid[:, 1, None]
        lateral = np.cos(psi) * (samples[:, 1] - d) - np.sin(psi) * samples[:, 0]
        half = c.lane_width / 2
        left = np.exp(-0.5 * ((lateral - half) / 0.16) ** 2).sum(axis=1)
        right = np.exp(-0.5 * ((lateral + half) / 0.16) ** 2).sum(axis=1)
        score = np.minimum(left, right) * self._own_lane(d[:, 0], psi[:, 0])
        weights = np.ones(len(points))
        for best in np.argsort(-score)[:3]:
            state = self._refine(points, weights, self._straight_grid[best], straight=True)
            fit = self._measure(points, weights, state)
            both_boundaries = fit.left > 0 and fit.right > 0
            aligned = abs(fit.d) <= 1.0 and abs(fit.psi) <= 0.14
            if fit.ok and both_boundaries and aligned:
                return fit
        return None

    def _refine(self, points, w, state, prior=None, memory=0.0, *, straight=False):
        """Robust Gauss-Newton on (d, psi, kappa) with a shrinking gate."""
        c = self.cfg
        state = np.array(state, dtype=np.float64)
        eps = np.array([1e-3, 1e-3, 1e-4])
        dimensions = 2 if straight else 3
        scale = self._scale[:dimensions]
        weight_scale = np.diag(1.0 / scale**2)
        for gate in (c.gate * 1.6, c.gate * 1.2, c.gate, c.gate, c.gate):
            r, is_left = self._residuals(points, state)
            use = np.abs(r) < gate
            if use.sum() < 15:
                break
            p = points[use]
            wt = w[use] * (1.0 - (r[use] / gate) ** 2) ** 2  # Tukey weights
            wt = wt * np.where(is_left[use], c.left_weight, 1.0)
            r0 = r[use]
            jac = np.empty((len(p), dimensions))
            for k in range(dimensions):
                shifted = state.copy()
                shifted[k] += eps[k]
                jac[:, k] = (self._residuals(p, shifted)[0] - r0) / eps[k]
            A = jac.T @ (jac * wt[:, None]) + weight_scale * (1e-3 * wt.sum())
            b = -jac.T @ (wt * r0)
            if prior is not None and memory > 0:
                # Keep the solution near the previous frame where the data says little.
                pull = weight_scale * (memory * 0.05 * wt.sum())
                A = A + pull
                b = b + pull @ (prior[:dimensions] - state[:dimensions])
            step = np.linalg.solve(A, b)
            state[:dimensions] += np.clip(step, -3 * scale, 3 * scale)
            state[0] = np.clip(state[0], -c.max_offset, c.max_offset)
            state[1] = np.clip(state[1], -c.max_heading, c.max_heading)
            state[2] = np.clip(state[2], -c.max_curvature, c.max_curvature)
        return state

    def _measure(self, points, w, state):
        """How well a state is supported by the paint points."""
        c = self.cfg
        r, is_left = self._residuals(points, state)
        near = np.abs(r) < c.support_gate
        est = LaneEstimate(d=float(state[0]), psi=float(state[1]), kappa=float(state[2]), width=c.lane_width)
        if abs(state[0] + np.tan(state[1]) * c.aim_distance) > c.max_offset:
            return est  # heads out of the lane within a few metres: not the lane the car is driving in
        station = arc_station(points, *state)
        hit = w * np.exp(-0.5 * (r / 0.12) ** 2)
        seen = []
        for side, name, gain in ((near & is_left, "left", c.left_weight), (near & ~is_left, "right", 1.0)):
            weight = float(w[side].sum())
            if weight < c.min_support:
                continue
            rms = float(np.sqrt(np.sum(w[side] * r[side] ** 2) / weight))
            lo, hi = np.percentile(station[side], [3, 97])
            if rms > c.max_rms or hi - lo < c.min_extent:
                continue
            setattr(est, name, weight)
            setattr(est, name + "_points", points[side])
            seen.append((weight, rms, hi))
            est.score += gain * float(hit[side].sum())
        if seen:
            # Left paint only + centre shifted left ≈ locked onto the other lane.
            if est.left > 0 and est.right <= 0 and abs(state[0]) > c.left_only_max_offset and state[0] > 0:
                return est
            # A single stripe can support either of two lanes at a fork. Check
            # its inferred centre against the car's forward axis using the
            # fitted curvature as well as the heading.
            if len(seen) == 1 and abs(arc_offset(self._ego_ahead, *state)[0]) > c.max_offset:
                return est
            total = sum(s[0] for s in seen)
            est.rms = float(np.sqrt(sum(s[0] * s[1] ** 2 for s in seen) / total))
            est.reach = float(max(s[2] for s in seen))
            est.score *= float(self._own_lane(state[0], state[1]))
            est.ok = True
        return est

    # -- per frame ------------------------------------------------------------
    def predict(self, dx, dy, dyaw):
        """Move the remembered lane into the new vehicle frame.

        (dx, dy, dyaw) is the new vehicle pose seen from the old one. Only
        needed when frames are far apart; at camera rate it can be skipped.
        """
        if self.tracking:
            self.est.d, self.est.psi, self.est.kappa = self._moved(self.est.state, dx, dy, dyaw)
        if self._pending is not None:
            self._pending = np.array(self._moved(self._pending, dx, dy, dyaw))
        if self._better is not None:
            self._better = np.array(self._moved(self._better, dx, dy, dyaw))
        if self._outer_candidate is not None:
            self._outer_candidate = np.array(self._moved(self._outer_candidate, dx, dy, dyaw))
        if self._last_observed is not None:
            state, left, right = self._last_observed
            self._last_observed = (self._moved(state, dx, dy, dyaw), left, right)

    @staticmethod
    def _moved(state, dx, dy, dyaw):
        d, psi, kappa = (float(v) for v in state)
        s = np.arange(-6.0, 25.0, 0.02)
        pts = arc_points(d, psi, kappa, s)
        c, sn = np.cos(dyaw), np.sin(dyaw)
        x = c * (pts[:, 0] - dx) + sn * (pts[:, 1] - dy)
        y = -sn * (pts[:, 0] - dx) + c * (pts[:, 1] - dy)
        k = int(np.argmin(np.abs(x) + 1e3 * (np.abs(y) > 6)))
        return float(y[k]), float(psi + kappa * s[k] - dyaw), kappa

    def _needs_confirmation(self, fit, dt):
        within_hold = self.tracking and (
            self._lost_for == 0.0 or self._lost_for + dt <= self.cfg.hold_time
        )
        # A sharp opposite bend is a risky one-frame recovery even when the
        # old bend stops being usable. A recovered straight can replace it.
        reverses_bend = (
            self.est.kappa * fit.kappa < 0
            and min(abs(self.est.kappa), abs(fit.kappa)) >= self.cfg.distant_straight_max_curvature
        )
        return (within_hold or reverses_bend) and np.any(np.abs(fit.state - self.est.state) > self._jump)

    def update(self, points, dt=None):
        """Fit the lane to this frame's paint points. `dt` is the time since the last frame."""
        c = self.cfg
        dt = c.frame_dt if dt is None else float(dt)
        all_points = points
        r = np.hypot(points[:, 0], points[:, 1])
        w = np.clip((c.fit_range - r) / (c.fit_range - c.full_range), 0.0, 1.0)
        keep = w > 0
        points, w = points[keep], w[keep]
        self._since_search += dt
        self._outer_observed = False

        tracked = None
        if self.tracking:
            prior = self.est.state
            memory = c.memory * float(np.exp(-dt / c.memory_time))
            tracked = self._measure(points, w, self._refine(points, w, prior, prior, memory))
        accepted = tracked if tracked is not None and tracked.ok and self._preserves_marking_side(tracked) else None
        switched = False

        if accepted is None or self._since_search >= c.search_period:
            elapsed = min(self._since_search, 10.0)
            self._since_search = 0.0
            fresh = self._search(points, w, retry=accepted is None)
            if accepted is None and fresh is None:
                fresh = self._search_distant_straight(all_points)
            better = False
            if fresh is not None:
                if accepted is None:
                    accepted = fresh
                elif fresh.score > c.switch_ratio * tracked.score and np.any(np.abs(fresh.state - tracked.state) > self._scale):
                    # A clearly better lane exists. Jump to it only after later
                    # searches have found the same lane again for long enough.
                    better = True
                    same = self._better is not None and np.all(np.abs(fresh.state - self._better) <= self._jump)
                    self._better_for = self._better_for + elapsed if same else 0.0
                    self._better = fresh.state
                    if self._better_for >= c.switch_time:
                        accepted = fresh
                        switched = True
                        better = False
            if not better:
                self._better = None
                self._better_for = 0.0
        if not self._outer_observed:
            self._outer_candidate = None
            self._outer_frames = 0

        # A lane cannot jump between two frames. A fit far from the last one (a
        # corrupted image, or a real change of lane at a fork) must be confirmed
        # by the next frame before it is used. A switch has been confirmed already.
        if accepted is None:
            self._pending = None  # a frame without a fit breaks consecutive confirmation
        elif not switched and self._needs_confirmation(accepted, dt):
            confirmed = self._pending is not None and np.all(np.abs(accepted.state - self._pending) <= self._jump)
            if not confirmed:
                self._pending = accepted.state
                accepted = None
        if accepted is not None:
            self._pending = None

        if accepted is not None:
            self.est = accepted
            self._last_observed = (accepted.state, accepted.left > 0, accepted.right > 0)
            self.tracking = True
            self._lost_for = 0.0
        else:
            self._lost_for += dt
            held = self.est
            usable = self.tracking and self._lost_for <= c.hold_time
            self.est = LaneEstimate(d=held.d, psi=held.psi, kappa=held.kappa, width=held.width, age=held.age + 1 if usable else 0)
            self.tracking = usable
        return self.est

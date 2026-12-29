"""Localize the camera on the photographed ground and follow the recorded route."""

import math

import cv2
import numpy as np

from pure_pursuit import PurePursuitConfig, SteeringFilter, curvature_to_steering


def route_curvature(course, half_window_m, *, tangent=None):
    """Signed curvature from the change in route tangent over a short arc."""
    spacing = course.length / len(course.route)
    half_window = max(1, round(half_window_m / spacing))
    tangent = course.tangent if tangent is None else tangent
    before = np.roll(tangent, half_window, axis=0)
    after = np.roll(tangent, -half_window, axis=0)
    cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    dot = np.sum(before * after, axis=1)
    return np.arctan2(cross, dot) / (2 * half_window * spacing)


def curve_speed_profile(course, cruise_speed, *, tangent=None):
    """Plan a lower speed on bends, with room to slow down before turn-in."""
    spacing = course.length / len(course.route)
    curvature = np.abs(route_curvature(course, 0.9, tangent=tangent))

    # Cap v²κ on bends. Look a short way ahead and limit the approach and exit
    # to moderate deceleration and acceleration across the entire closed lap.
    lateral_accel = 0.16
    accel, decel = 0.22, 0.28
    preview_samples = round(0.6 / spacing)
    bounds_sq = np.minimum(cruise_speed ** 2, lateral_accel / np.maximum(curvature, 1e-6))
    bounds_sq = np.roll(bounds_sq, -preview_samples)
    planned_sq = bounds_sq.copy()
    transition_distance = float(np.ptp(bounds_sq)) / (2 * min(accel, decel))
    steps = min(len(bounds_sq) - 1, math.ceil(transition_distance / spacing))
    for step in range(1, steps + 1):
        distance = step * spacing
        planned_sq = np.minimum(planned_sq, np.roll(bounds_sq, -step) + 2 * decel * distance)
        planned_sq = np.minimum(planned_sq, np.roll(bounds_sq, step) + 2 * accel * distance)
    return np.sqrt(planned_sq)


class VisualRoute:
    """Track a local map pose from camera images and measured forward speed."""

    def __init__(self, course, camera, start, steering_config, cruise_speed, *, reference_path=None):
        self.course = course
        self.reference = course.route if reference_path is None else reference_path
        self.tangent = course.tangent
        if reference_path is not None:
            span = np.roll(reference_path, -1, axis=0) - np.roll(reference_path, 1, axis=0)
            self.tangent = span / np.linalg.norm(span, axis=1, keepdims=True)
        self.route_spacing = course.length / len(course.route)
        self.curvature = route_curvature(course, 0.75, tangent=self.tangent)
        self.speed_profile = curve_speed_profile(course, cruise_speed)
        if reference_path is not None:
            self.speed_profile = np.minimum(self.speed_profile, curve_speed_profile(course, cruise_speed, tangent=self.tangent))
        self.index = int(np.searchsorted(course.station[:-1], start % course.length)) % len(course.route)
        self.position = course.route[self.index].copy()
        self.yaw = math.atan2(*course.tangent[self.index][::-1])
        self.score = None
        self.path = None
        self.command = None
        self.config = PurePursuitConfig(wheelbase=steering_config.wheelbase)
        self.filter = SteeringFilter(self.config)

        # Rows advance along the car, columns advance left. The larger grid
        # covers the same patch plus a metre of pose correction in either axis.
        self.step = .075
        self.pad = 14
        rows, cols = 76, 80
        x = 4.25 + np.arange(rows, dtype=np.float32) * self.step
        y = (np.arange(cols, dtype=np.float32) - (cols - 1) / 2) * self.step
        template_y, template_x = np.meshgrid(y, x)
        u, v, _ = camera.ground_to_pixel(template_x, template_y)
        self.u, self.v = u.astype(np.float32), v.astype(np.float32)
        dy, dx = np.meshgrid(np.arange(-self.pad, cols + self.pad, dtype=np.float32),
                             np.arange(-self.pad, rows + self.pad, dtype=np.float32))
        self.map_x, self.map_y = x[0] + dx * self.step, y[0] + dy * self.step
        offsets = np.linspace(-1, 1, 2 * self.pad + 1, dtype=np.float32)
        self.penalty = .018 * (offsets[:, None] ** 2 + offsets[None, :] ** 2)
        self.map_gray = cv2.cvtColor(course.texture, cv2.COLOR_BGR2GRAY)

    @property
    def target_speed(self):
        return float(self.speed_profile[self.index % len(self.speed_profile)])

    @staticmethod
    def _peak_offset(scores, index):
        if 0 < index < len(scores) - 1:
            low, middle, high = map(float, scores[index - 1:index + 2])
            curvature = low - 2 * middle + high
            if curvature < -1e-6:
                return float(np.clip((low - high) / (2 * curvature), -.5, .5))
        return 0.0

    def _match_heading(self, template, degrees):
        yaw = self.yaw + math.radians(degrees)
        c, s = math.cos(yaw), math.sin(yaw)
        origin_x, origin_y = self.course.origin
        east = c * self.map_x - s * self.map_y + self.position[0]
        north = s * self.map_x + c * self.map_y + self.position[1]
        scale = self.course.resolution
        u = ((east - origin_x) / scale).astype(np.float32)
        v = ((origin_y - north) / scale).astype(np.float32)
        area = cv2.remap(self.map_gray, u, v, cv2.INTER_LINEAR)
        area = cv2.GaussianBlur(area, (5, 5), 0)
        corr = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
        penalized = corr - self.penalty
        _, quality, _, (col, row) = cv2.minMaxLoc(penalized)
        dx = row + self._peak_offset(penalized[:, col], row) - self.pad
        dy = col + self._peak_offset(penalized[row], col) - self.pad
        return quality - .0015 * abs(degrees), float(corr[row, col]), degrees, yaw, dx, dy

    def update(self, image, speed, dt):
        dt = min(dt, .35) if dt is not None else 0.0
        steer = self.filter.value or 0.0
        turn = speed * dt * math.tan(steer) / self.config.wheelbase
        self.position += speed * dt * np.array([math.cos(self.yaw + turn / 2), math.sin(self.yaw + turn / 2)])
        self.yaw += turn
        self.command = None
        self.path = None

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        template = cv2.remap(gray, self.u, self.v, cv2.INTER_LINEAR)
        template = cv2.GaussianBlur(template, (5, 5), 0)
        if np.std(template) < 3.0:
            self.score = 0.0
            return None

        # Refine between the coarse heading samples so heading error is less
        # likely to be absorbed as a sideways shift of the matched road patch.
        trials = [self._match_heading(template, angle) for angle in (0., -2.5, 2.5, -5., 5.)]
        coarse = max(trials, key=lambda candidate: candidate[0])
        degrees = coarse[2]
        fine = [self._match_heading(template, degrees + offset) for offset in (-1.25, 1.25)]
        _, self.score, _, yaw, dx, dy = max([coarse, *fine], key=lambda candidate: candidate[0])
        if self.score < .55:
            return None
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = dx * self.step, dy * self.step
        corrected = self.position + np.array([c * dx - s * dy, s * dx + c * dy])
        index, lateral = self.course.nearest(corrected, self.index)
        location = index % len(self.course.route)
        tangent = self.course.tangent[location]
        alignment = np.array([c, s]) @ tangent
        if abs(lateral) >= self.course.lane_width / 2 or alignment < .65:
            return None

        self.position = corrected
        self.yaw = yaw
        self.index = index
        ahead = self.reference[(index + np.arange(-1, 80)) % len(self.reference)] - corrected
        self.path = np.column_stack([ahead[:, 0] * c + ahead[:, 1] * s, -ahead[:, 0] * s + ahead[:, 1] * c])

        # Preview the bend a little to account for the steering response time.
        # Heading and lateral feedback then bring the rear axle back to the route.
        tangent = self.tangent[location]
        displacement = corrected - self.reference[location]
        along = displacement @ tangent
        lateral = displacement @ np.array([-tangent[1], tangent[0]])
        preview = (along + 0.08 + speed * 0.37) / self.route_spacing
        offset = math.floor(preview)
        blend = preview - offset
        a = (location + offset) % len(self.curvature)
        b = (a + 1) % len(self.curvature)
        bend = (1 - blend) * self.curvature[a] + blend * self.curvature[b]
        heading_error = math.remainder(math.atan2(tangent[1], tangent[0]) - yaw, 2 * math.pi)
        feedback_distance = 1.8
        desired_curvature = bend + 1.5 * heading_error / feedback_distance - lateral / feedback_distance**2
        angle = curvature_to_steering(desired_curvature, self.config.wheelbase)
        self.command = self.filter.update(float(np.clip(angle, -self.config.max_steer, self.config.max_steer)), dt)
        return self.command

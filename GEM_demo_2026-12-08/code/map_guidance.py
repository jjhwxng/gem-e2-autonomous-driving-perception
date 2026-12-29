"""Map and camera guidance shared by the read-only preview and simulator."""

from dataclasses import dataclass
import math

import numpy as np

from map_lane_assist import evaluate_map_turn, map_edge_support


@dataclass(frozen=True)
class MapGuidanceResult:
    angle: float | None = None
    target: np.ndarray | None = None
    source: str = "none"
    status: str = "map unavailable"
    speed_scale: float = 0.0
    left_paint_m: float = 0.0
    right_paint_m: float = 0.0
    minimum_angle: float | None = None
    maximum_angle: float | None = None
    turn_status: str = "unavailable"


class MapGuidance:
    """Require fresh evidence on the matched route before proposing motion."""

    paint_hold_s = 0.35
    one_edge_speed_scale = 0.8
    hold_speed_scale = 0.4

    def __init__(self, lane_width, detector_config, steering_config, *, curvature_config=None):
        self.lane_width = lane_width
        self.detector_config = detector_config
        self.steering_config = steering_config
        self.curvature_config = curvature_config
        self.last_paint_stamp = None

    def reset(self):
        self.last_paint_stamp = None

    def update(self, stamp, reference, lane, paint, speed, *, uncertainty=None, edge_support=None,
               recovered_support=None):
        if (reference is None or not np.isfinite(reference).all()
                or not math.isfinite(stamp) or not math.isfinite(speed) or speed < 0):
            self.reset()
            return MapGuidanceResult()
        if self.last_paint_stamp is not None and stamp < self.last_paint_stamp:
            self.reset()

        if paint is None or len(paint) == 0:
            edge_support = (0.0, 0.0)
            recovered_support = None
        elif edge_support is None:
            edge_support = map_edge_support(reference, paint, self.lane_width, self.detector_config)
        left, right = edge_support
        if not all(math.isfinite(length) and length >= 0.0 for length in (left, right)):
            self.reset()
            return MapGuidanceResult(status="invalid paint support")
        edges = sum(length >= self.detector_config.min_extent for length in (left, right))
        pose_bounds = {} if uncertainty is None else dict(uncertainty)
        if self.curvature_config is not None:
            pose_bounds["curvature_config"] = self.curvature_config
        turn = evaluate_map_turn(reference, lane, speed, self.steering_config, **pose_bounds)
        turn_details = dict(left_paint_m=left, right_paint_m=right, minimum_angle=turn.minimum_angle,
                            maximum_angle=turn.maximum_angle, turn_status=turn.status)
        if turn.angle is None:
            self.reset()
            return MapGuidanceResult(status=turn.status, **turn_details)

        if edges:
            self.last_paint_stamp = stamp
            limit = 1.0 if edges == 2 else self.one_edge_speed_scale
            status = "two mapped edges" if edges == 2 else "one mapped edge"
        elif (recovered_support is not None and max(recovered_support) >= self.detector_config.min_extent
              and (turn.status == "left" and turn.minimum_angle > 0
                   or turn.status == "right" and turn.maximum_angle < 0)):
            # Weak paint has to be measured again each frame. It cannot renew
            # the normal hold timer or change the mapped steering law.
            limit = self.hold_speed_scale
            status = "recovered mapped edge"
            turn_details.update(left_paint_m=max(left, recovered_support[0]),
                                right_paint_m=max(right, recovered_support[1]))
        elif self.last_paint_stamp is not None and stamp - self.last_paint_stamp <= self.paint_hold_s:
            limit = self.hold_speed_scale
            status = "short paint gap"
        else:
            return MapGuidanceResult(status="no recent mapped edge", **turn_details)

        if turn.status == "ambiguous":
            status = "ambiguous turn"
        return MapGuidanceResult(angle=turn.angle, target=turn.target, source=turn.source, status=status,
                                 speed_scale=min(limit, turn.speed_scale), **turn_details)

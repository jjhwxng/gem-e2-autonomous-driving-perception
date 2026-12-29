"""Stop-sign and pedestrian behavior driven by timestamped camera results."""

import math
from dataclasses import dataclass

from map_preview.field_inputs import CourseTrafficContext
from object_detector import offset_from_lane


@dataclass(frozen=True)
class TrafficDecision:
    status: str = "traffic clear"
    stop: bool = False
    speed_limit: float | None = None


@dataclass
class PedestrianTrack:
    box: tuple
    updated: float
    entry_side: int = 0
    blocking: bool = False
    exit_side: int = 0
    outside_frames: int = 0
    counted: bool = False


class TrafficControl:
    """Latch stops across missed detections and release on positive evidence."""

    result_timeout = 0.8
    standstill_speed = 0.06
    pedestrian_range = 10.0  # metres ahead of the rear axle
    pedestrian_tracking_range = 22.0  # observe crossings beyond the braking range
    pedestrian_margin = 0.45
    pedestrian_clear_time = 1.0
    pedestrian_match_timeout = 1.0
    pedestrian_reacquire_timeout = 2.0  # brief gaps in an otherwise continuous crossing
    sign_approach_range = 12.0
    sign_rearm_distance = 9.0

    def __init__(self, lane_width, stop_hold=3.0, crossings=2):
        self.lane_width = lane_width
        self.stop_hold = stop_hold
        self.crossings = crossings
        self.last_frame = None
        self.sign_distance = None
        self.sign_frames = 0
        self.sign_stopping = False
        self.sign_served = False
        self._still_since = None
        self._since_sign = 0.0
        self._last_tick = None
        self._people = []
        self._pedestrian_stop = False
        self._clear_since = None
        self.crossings_counted = 0

    def observe(self, stamp, detections, lane):
        """Consume one inference result using the lane from that same image."""
        if self.last_frame is not None:
            if stamp <= self.last_frame:
                return
            if stamp - self.last_frame > self.result_timeout:
                self.invalidate()
        self.last_frame = stamp
        course = lane if isinstance(lane, CourseTrafficContext) else None
        if course is not None:
            lane = course.lane
        signs = []
        people = []
        lane_usable = lane is not None and lane.usable
        for det in detections:
            if not det.valid or not (math.isfinite(det.x) and math.isfinite(det.y)) or det.x <= 0:
                continue
            if det.label == "stop sign":
                lateral = det.y
                if lane_usable and (det.x <= 8.5 or abs(lane.kappa) <= 0.025):
                    lateral = offset_from_lane(lane, det)
                if abs(lateral) <= self.lane_width / 2 + 1.4:
                    signs.append(det.x)
            elif det.label == "person" and det.x <= self.pedestrian_tracking_range:
                # Use one lane coordinate system for the approach, stop and exit.
                lateral = offset_from_lane(lane, det) if lane_usable else det.y
                mapped_in_lane = course is not None and course.covers(det, self.lane_width / 2 + self.pedestrian_margin)
                people.append((det, lateral, mapped_in_lane))
        sign = min(signs, default=None)
        if sign is not None and sign <= self.sign_approach_range:
            self.sign_frames = self.sign_frames + 1 if self.sign_distance is not None and abs(sign - self.sign_distance) < 4 else 1
            self.sign_distance = sign
        else:
            self.sign_frames = 0
            self.sign_distance = None
        self._observe_people(stamp, people, lane_seen=lane is not None and lane.ok)

    def invalidate(self):
        """An inference gap clears evidence of standstill or a clear corridor."""
        self.last_frame = None
        self.sign_frames = 0
        self.sign_distance = None
        self._still_since = None
        self._clear_since = None
        for track in self._people:
            track.outside_frames = 0

    @staticmethod
    def _box_distance(box, previous):
        # Compare image centres, so switching range estimates cannot split a
        # single crossing into two tracks.
        x1, y1, x2, y2 = box
        ox1, oy1, ox2, oy2 = previous
        x = (x1 + x2 - ox1 - ox2) / (2 * max(30, x2 - x1, ox2 - ox1))
        y = (y1 + y2 - oy1 - oy2) / (2 * max(35, y2 - y1, oy2 - oy1))
        return math.hypot(x, y)

    def _match_person(self, box, stamp, unmatched, *, reacquire):
        recent = (track for track in unmatched if stamp - track.updated <= self.pedestrian_match_timeout)
        track = min(recent, key=lambda item: self._box_distance(box, item.box), default=None)
        if track is not None and self._box_distance(box, track.box) <= 1.0:
            return track

        if reacquire:
            # With one visible person and one blocker, a closely matching box
            # can recover that track. Clearance still requires fresh exit evidence.
            blockers = [track for track in unmatched if track.blocking]
            if len(blockers) == 1:
                track, = blockers
                if (stamp - track.updated <= self.pedestrian_reacquire_timeout
                        and self._box_distance(box, track.box) <= 0.5):
                    return track
        return None

    @staticmethod
    def _contained_fragment(fragment, full):
        """Recognize a weaker, partial box of the same occupied image region."""
        if full.confidence - fragment.confidence < 0.30 or fragment.source != full.source:
            return False
        x1, y1, x2, y2 = fragment.box
        fx1, fy1, fx2, fy2 = full.box
        height, full_height = y2 - y1, fy2 - fy1
        if not 0.85 * full_height <= height <= full_height or height <= 0 or x2 <= x1:
            return False
        if abs(y2 - fy2) > 0.12 * full_height or abs(fragment.x - full.x) > max(0.8, 0.12 * full.x):
            return False
        overlap_width = max(0.0, min(x2, fx2) - max(x1, fx1))
        overlap_height = max(0.0, min(y2, fy2) - max(y1, fy1))
        return overlap_width * overlap_height >= 0.90 * (x2 - x1) * height

    def _observe_people(self, stamp, people, *, lane_seen):
        # Keep completed identities through brief detector gaps. A missing box
        # followed by a nearby reappearance offers no evidence of a new person.
        self._people = [track for track in self._people
                        if track.blocking or stamp - track.updated <= self.pedestrian_match_timeout]
        unmatched = self._people.copy()
        reacquire = lane_seen and len(people) == 1
        corridor = self.lane_width / 2 + self.pedestrian_margin
        observed = []
        for det, lateral, mapped_in_lane in sorted(people, key=lambda person: person[0].x):
            track = self._match_person(det.box, stamp, unmatched, reacquire=reacquire)
            if track is not None:
                unmatched.remove(track)
            # Mapped occupancy may add a brake request. Crossing identity and
            # positive clearance still require the original fresh camera evidence.
            outside = abs(lateral) > corridor and not mapped_in_lane
            # A clipped detection's position is an upper bound on distance.
            within_range = det.x <= self.pedestrian_range or det.source == "near"
            observed.append((det, lateral, outside, within_range and not outside, track))
        for det, lateral, outside, occupies, track in observed:
            if track is None:
                # A contained, weaker detection cannot create a second blocker
                # when a stronger detection already represents that occupancy.
                # Give previously established tracks their own exit evidence.
                if occupies and any(other_occupies and self._contained_fragment(det, other)
                                    for other, _, _, other_occupies, _ in observed):
                    continue
                track = PedestrianTrack(det.box, stamp)
                self._people.append(track)
            track.box, track.updated = det.box, stamp
            outside_measured = outside and lane_seen and det.source != "near"
            side = 1 if lateral > 0 else -1
            if occupies:
                if not self._pedestrian_stop:
                    self._pedestrian_stop = True
                    self.crossings_counted = 0
                track.blocking = True
            if not track.blocking:
                if outside_measured:
                    track.entry_side = side
                continue
            if outside_measured:
                track.outside_frames = track.outside_frames + 1 if track.exit_side == side else 1
                track.exit_side = side
                if track.outside_frames >= 2:
                    track.blocking = False
                    if track.entry_side == -side and not track.counted:
                        self.crossings_counted += 1
                        track.counted = True
                    track.entry_side = side
            else:
                track.outside_frames = 0
        for track in unmatched:
            track.outside_frames = 0
        blocked = any(track.blocking for track in self._people)
        if blocked or not lane_seen or self.crossings_counted < self.crossings:
            self._clear_since = None
        elif self._pedestrian_stop:
            if self._clear_since is None:
                self._clear_since = stamp
            elif stamp - self._clear_since >= self.pedestrian_clear_time:
                self._pedestrian_stop = False
                self._clear_since = None

    def update(self, now, speed, *, active):
        """Use a fresh measured speed, or None when there is no valid report."""
        dt = 0.0 if self._last_tick is None else min(now - self._last_tick, 0.2)
        self._last_tick = now
        if self.last_frame is None or now - self.last_frame > self.result_timeout:
            self.invalidate()
            return TrafficDecision("waiting for fresh YOLO results", stop=True)

        if self.sign_served:
            if active and speed is not None:
                self._since_sign += max(speed, 0.0) * dt
            if self._since_sign >= self.sign_rearm_distance and self.sign_distance is None:
                self.sign_served = False

        if not self.sign_served and self.sign_frames >= 2:
            # x comes from the rear axle. Leave room for the front of the car
            # and for the existing brake ramp at the measured approach speed.
            brake_at = max(5.0, 3.5 + 1.5 * abs(speed or 0.0))
            if self.sign_distance <= brake_at:
                self.sign_stopping = True

        if self.sign_stopping:
            if not active or speed is None or abs(speed) > self.standstill_speed:
                self._still_since = None
            elif self._still_since is None:
                self._still_since = now
            elif now - self._still_since >= self.stop_hold:
                self.sign_stopping = False
                self.sign_served = True
                self._still_since = None
                self._since_sign = 0.0

        if self._pedestrian_stop:
            blocking = [track for track in self._people if track.blocking]
            if blocking:
                if any(now - track.updated > self.pedestrian_match_timeout for track in blocking):
                    status = "pedestrian obscured; holding brake"
                else:
                    status = f"pedestrian in lane ({self.crossings_counted}/{self.crossings} crossed)"
            elif self.crossings_counted < self.crossings:
                status = f"waiting for crossing {self.crossings_counted + 1}/{self.crossings}"
            else:
                status = "confirming pedestrian lane clear"
            return TrafficDecision(status, stop=True)
        if self.sign_stopping:
            status = "holding at stop sign" if self._still_since is not None else "braking for stop sign"
            return TrafficDecision(status, stop=True)
        if not self.sign_served and self.sign_frames >= 2:
            return TrafficDecision("approaching stop sign", speed_limit=0.9)
        return TrafficDecision()

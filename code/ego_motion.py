"""Vehicle pose over time from the INS topics in a bag (/navsatfix, /imu).

Positions are metres east/north of the first fix. Yaw is in the usual ROS
sense: radians, counter-clockwise from east.

Checked on rosbag_all: the /imu orientation yaw is a compass heading
(clockwise from north), so yaw_enu = 90 deg - imu_yaw. /twist_ins linear.x is
the north velocity and linear.y the east velocity, so it is not used here.
"""

import math

import numpy as np

from rosbag_reader import parse_imu, parse_navsatfix

EARTH_RADIUS = 6378137.0
RATE = 50.0  # Hz of the internal timeline


def _smooth(values, seconds):
    k = max(3, int(round(seconds * RATE)) | 1)
    padded = np.pad(values, k // 2, mode="edge")
    return np.convolve(padded, np.ones(k) / k, mode="valid")


class EgoMotion:
    def __init__(self, bag, fix_topic="/navsatfix", imu_topic="/imu"):
        fixes = np.array([parse_navsatfix(bag.raw(fix_topic, i))[:4] for i in range(bag.count(fix_topic))])
        t_fix = fixes[:, 0]
        lat, lon = fixes[:, 2], fixes[:, 3]
        self.lat0, self.lon0 = float(lat[0]), float(lon[0])
        east = np.radians(lon - self.lon0) * EARTH_RADIUS * math.cos(math.radians(self.lat0))
        north = np.radians(lat - self.lat0) * EARTH_RADIUS

        t_imu = []
        heading = []
        for i in range(bag.count(imu_topic)):
            stamp, _, q, _, _ = parse_imu(bag.raw(imu_topic, i))
            x, y, z, w = q
            heading.append(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
            t_imu.append(stamp)
        t_imu = np.array(t_imu)
        yaw = np.unwrap(math.pi / 2 - np.array(heading))

        # Messages sometimes arrive in bursts with almost identical stamps, so
        # everything is put on one even timeline before differentiating.
        order = np.argsort(t_fix)
        order_imu = np.argsort(t_imu)
        start = max(t_fix.min(), t_imu.min())
        end = min(t_fix.max(), t_imu.max())
        self.t = np.arange(start, end, 1.0 / RATE)
        self.east = np.interp(self.t, t_fix[order], east[order])
        self.north = np.interp(self.t, t_fix[order], north[order])
        self.yaw = np.interp(self.t, t_imu[order_imu], yaw[order_imu])

        ve = np.gradient(_smooth(self.east, 0.3), self.t)
        vn = np.gradient(_smooth(self.north, 0.3), self.t)
        self.speed = np.hypot(ve, vn)
        self.yaw_rate = np.gradient(_smooth(self.yaw, 0.3), self.t)
        self.distance = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(self.east), np.diff(self.north)))])

    def pose(self, t):
        """(east, north, yaw) at absolute time(s) t."""
        return np.interp(t, self.t, self.east), np.interp(t, self.t, self.north), np.interp(t, self.t, self.yaw)

    def speed_at(self, t):
        return np.interp(t, self.t, self.speed)

    def yaw_rate_at(self, t):
        return np.interp(t, self.t, self.yaw_rate)

    def distance_at(self, t):
        return np.interp(t, self.t, self.distance)

    def relative(self, t_ref, t):
        """Position and heading at time(s) t, seen from the vehicle at t_ref.

        Returns (x forward, y left, yaw change). The reference point is the
        INS position, wherever the receiver is mounted.
        """
        e0, n0, y0 = self.pose(t_ref)
        e, n, y = self.pose(t)
        de, dn = e - e0, n - n0
        c, s = math.cos(y0), math.sin(y0)
        return c * de + s * dn, -s * de + c * dn, y - y0

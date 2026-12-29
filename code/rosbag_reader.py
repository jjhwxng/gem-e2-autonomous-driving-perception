"""Read ROS 2 sqlite3 bags directly, without a ROS installation.

Only the message types this project needs are decoded. Messages are stored as
little-endian CDR; alignment is counted from the byte after the 4-byte
encapsulation header.
"""

import sqlite3
import struct
from pathlib import Path

import cv2
import numpy as np


class CdrReader:
    def __init__(self, buf):
        self.b = buf
        self.o = 4

    def align(self, n):
        self.o = 4 + ((self.o - 4 + n - 1) & ~(n - 1))

    def u8(self):
        v = self.b[self.o]
        self.o += 1
        return v

    def i8(self):
        v = self.u8()
        return v - 256 if v > 127 else v

    def u16(self):
        self.align(2)
        v = int.from_bytes(self.b[self.o : self.o + 2], "little")
        self.o += 2
        return v

    def u32(self):
        self.align(4)
        v = int.from_bytes(self.b[self.o : self.o + 4], "little")
        self.o += 4
        return v

    def i32(self):
        self.align(4)
        v = int.from_bytes(self.b[self.o : self.o + 4], "little", signed=True)
        self.o += 4
        return v

    def f64s(self, n):
        self.align(8)
        v = np.frombuffer(self.b, dtype="<f8", count=n, offset=self.o).copy()
        self.o += 8 * n
        return v

    def f64seq(self):
        n = self.u32()
        return self.f64s(n) if n else np.zeros(0)

    def string(self):
        n = self.u32()
        v = bytes(self.b[self.o : self.o + max(0, n - 1)]).decode("utf-8", "replace")
        self.o += n
        return v

    def header(self):
        """Returns (stamp in seconds, frame_id)."""
        sec = self.i32()
        nsec = self.u32()
        return sec + nsec * 1e-9, self.string()


class Bag:
    """Index of one bag. `path` is the bag folder or the .db3 file."""

    def __init__(self, path):
        path = Path(path)
        if path.is_dir():
            files = sorted(path.glob("*.db3"))
            if len(files) != 1:
                raise FileNotFoundError(f"expected one .db3 in {path}, found {len(files)}")
            path = files[0]
        self.path = path
        self.con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        self.cur = self.con.cursor()
        names = {}
        self.types = {}
        for tid, name, typ in self.cur.execute("SELECT id, name, type FROM topics"):
            names[tid] = name
            self.types[name] = typ
        ids = {}
        stamps = {}
        for mid, tid, ts in self.cur.execute("SELECT id, topic_id, timestamp FROM messages ORDER BY timestamp"):
            name = names[tid]
            ids.setdefault(name, []).append(mid)
            stamps.setdefault(name, []).append(ts)
        self._ids = ids
        self._stamps = {k: np.array(v, dtype=np.int64) for k, v in stamps.items()}
        self.t0 = min(v[0] for v in self._stamps.values())
        self.t1 = max(v[-1] for v in self._stamps.values())

    def count(self, topic):
        return len(self._ids.get(topic, []))

    def stamps(self, topic):
        """Receive times in seconds from the start of the bag."""
        return (self._stamps[topic] - self.t0) / 1e9

    def raw(self, topic, i):
        return self.cur.execute("SELECT data FROM messages WHERE id=?", (self._ids[topic][i],)).fetchone()[0]

    def head(self, topic, i, n=256):
        return self.cur.execute("SELECT substr(data,1,?) FROM messages WHERE id=?", (n, self._ids[topic][i])).fetchone()[0]

    def nearest(self, topic, t):
        """Index of the message received closest to `t` seconds from bag start."""
        return int(np.argmin(np.abs(self.stamps(topic) - t)))

    def header_stamps(self, topic):
        """Sensor timestamps (seconds, absolute) of every message on a topic."""
        return np.array([CdrReader(self.head(topic, i, 16)).header()[0] for i in range(self.count(topic))])


def parse_image(buf):
    """sensor_msgs/Image -> (array, info). Colour images come back as BGR."""
    r = CdrReader(buf)
    stamp, frame = r.header()
    h = r.u32()
    w = r.u32()
    enc = r.string()
    r.u8()
    step = r.u32()
    n = r.u32()
    off = r.o
    info = {"stamp": stamp, "frame": frame, "width": w, "height": h, "encoding": enc}
    if enc in ("bgra8", "bgr8", "rgb8", "rgba8"):
        ch = 4 if enc.endswith("a8") else 3
        arr = np.frombuffer(buf, np.uint8, count=h * step, offset=off).reshape(h, step)[:, : w * ch].reshape(h, w, ch)
        arr = arr[:, :, :3]
        if enc.startswith("rgb"):
            arr = arr[:, :, ::-1]
        return np.ascontiguousarray(arr), info
    if enc == "mono8":
        return np.frombuffer(buf, np.uint8, count=h * step, offset=off).reshape(h, step)[:, :w].copy(), info
    if enc in ("mono16", "16UC1"):
        return np.frombuffer(buf, "<u2", count=h * w, offset=off).reshape(h, w).copy(), info
    if enc == "32FC1":
        return np.frombuffer(buf, "<f4", count=h * w, offset=off).reshape(h, w).copy(), info
    raise ValueError(f"unsupported image encoding {enc}")


def parse_camera_info(buf):
    r = CdrReader(buf)
    stamp, frame = r.header()
    h = r.u32()
    w = r.u32()
    model = r.string()
    d = r.f64seq()
    k = r.f64s(9).reshape(3, 3)
    rect = r.f64s(9).reshape(3, 3)
    p = r.f64s(12).reshape(3, 4)
    return {"stamp": stamp, "frame": frame, "width": w, "height": h, "model": model, "D": d, "K": k, "R": rect, "P": p}


def parse_tf(buf):
    """tf2_msgs/TFMessage -> list of (parent, child, xyz, quaternion xyzw, stamp)."""
    r = CdrReader(buf)
    out = []
    for _ in range(r.u32()):
        stamp, parent = r.header()
        child = r.string()
        v = r.f64s(7)
        out.append((parent, child, v[:3], v[3:], stamp))
    return out


def parse_compressed_depth(buf):
    """compressedDepth of a 32FC1 image -> (depth in metres with NaN where empty, stamp, max range)."""
    r = CdrReader(buf)
    stamp, frame = r.header()
    fmt = r.string()
    n = r.u32()
    payload = bytes(buf[r.o : r.o + n])
    if "32FC1" not in fmt:
        raise ValueError(f"unexpected depth format {fmt!r}")
    _, a, b = struct.unpack_from("<iff", payload, 0)
    inv = cv2.imdecode(np.frombuffer(payload, np.uint8, offset=12), cv2.IMREAD_UNCHANGED)
    depth = np.full(inv.shape, np.nan, np.float32)
    ok = inv > 0
    depth[ok] = a / (inv[ok].astype(np.float32) - b)
    return depth, stamp, a / (1.0 - b)


_POINT_DTYPES = {1: "i1", 2: "u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4", 7: "<f4", 8: "<f8"}


def parse_cloud(buf, fields=("x", "y", "z")):
    """sensor_msgs/PointCloud2 -> (dict of (height, width) arrays, info).

    The grid shape is kept so that rows are lidar rings and columns are
    azimuth steps. Points with no return are all zeros.
    """
    r = CdrReader(buf)
    stamp, frame = r.header()
    h = r.u32()
    w = r.u32()
    layout = {}
    for _ in range(r.u32()):
        name = r.string()
        off = r.u32()
        dtype = r.u8()
        r.u32()
        layout[name] = (off, _POINT_DTYPES[dtype])
    r.u8()
    point_step = r.u32()
    r.u32()
    r.u32()
    raw = np.frombuffer(buf, np.uint8, count=h * w * point_step, offset=r.o).reshape(h * w, point_step)
    out = {}
    for name in fields:
        off, dtype = layout[name]
        size = np.dtype(dtype).itemsize
        out[name] = raw[:, off : off + size].copy().view(dtype).reshape(h, w)
    return out, {"stamp": stamp, "frame": frame, "height": h, "width": w, "fields": list(layout)}


def parse_cloud_xyz(buf):
    """sensor_msgs/PointCloud2 -> ((N,3) array of valid points, stamp, frame)."""
    cloud, info = parse_cloud(buf)
    xyz = np.stack([cloud[a].reshape(-1) for a in "xyz"], axis=1).astype(np.float64)
    keep = np.isfinite(xyz).all(axis=1) & (np.abs(xyz).sum(axis=1) > 0)
    return xyz[keep], info["stamp"], info["frame"]


def parse_navsatfix(buf, *, include_covariance_type=False):
    r = CdrReader(buf)
    stamp, frame = r.header()
    status = r.i8()
    r.u16()
    lat, lon, alt = r.f64s(3)
    cov = r.f64s(9)
    if include_covariance_type:
        return stamp, status, lat, lon, alt, cov, r.u8()
    return stamp, status, lat, lon, alt, cov


def parse_twist_stamped(buf):
    """TwistStamped or TwistWithCovarianceStamped -> (stamp, frame, linear xyz, angular xyz)."""
    r = CdrReader(buf)
    stamp, frame = r.header()
    v = r.f64s(6)
    return stamp, frame, v[:3], v[3:]


def parse_imu(buf, *, include_orientation_covariance=False):
    """sensor_msgs/Imu -> (stamp, frame, quaternion xyzw, angular velocity, linear acceleration)."""
    r = CdrReader(buf)
    stamp, frame = r.header()
    q = r.f64s(4)
    orientation_covariance = r.f64s(9)
    w = r.f64s(3)
    r.f64s(9)
    a = r.f64s(3)
    if include_orientation_covariance:
        return stamp, frame, q, w, a, orientation_covariance
    return stamp, frame, q, w, a


def quat_to_matrix(q):
    x, y, z, w = q
    s = 2.0 / (x * x + y * y + z * z + w * w)
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
        ]
    )


class TfTree:
    """Fixed transforms from /tf_static (and optionally /tf)."""

    def __init__(self, bag, topics=("/tf_static",), max_messages=None):
        self.parent = {}
        for topic in topics:
            n = bag.count(topic)
            for i in range(n if max_messages is None else min(n, max_messages)):
                for parent, child, xyz, q, _ in parse_tf(bag.raw(topic, i)):
                    T = np.eye(4)
                    T[:3, :3] = quat_to_matrix(q)
                    T[:3, 3] = xyz
                    self.parent[child] = (parent, T)

    def to_root(self, frame):
        """(root name, 4x4 that maps points in `frame` to the root frame)."""
        T = np.eye(4)
        while frame in self.parent:
            parent, Tp = self.parent[frame]
            T = Tp @ T
            frame = parent
        return frame, T

    def transform(self, target, source):
        """4x4 that maps points in `source` to `target`."""
        root_s, Ts = self.to_root(source)
        root_t, Tt = self.to_root(target)
        if root_s != root_t:
            raise ValueError(f"{source} and {target} are not connected ({root_s} vs {root_t})")
        return np.linalg.inv(Tt) @ Ts

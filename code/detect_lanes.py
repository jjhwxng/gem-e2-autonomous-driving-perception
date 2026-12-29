"""Lane overlay for the GEM left camera.

White lane markings are thin bright ridges on asphalt. This finds those ridges,
links them into curves, and keeps the pair that brackets the vehicle center.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

Y_TOP = 175
Y_BOTTOM = 338
VEHICLE_X = 320


def ridge_score(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))
    score = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel).astype(np.int16)
    yellow = (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 42) & (hsv[:, :, 1] >= 70)
    score[yellow] = 0
    score[:Y_TOP, :] = 0
    score[Y_BOTTOM:, :] = 0
    # The left edge of the frame is the building, not a lane line.
    score[:, :30] = 0
    return score


def row_peaks(score, y, thresh=20):
    row = score[y]
    xs = np.flatnonzero(row > thresh)
    if xs.size == 0:
        return []
    groups = np.split(xs, np.flatnonzero(np.diff(xs) > 10) + 1)
    peaks = []
    for group in groups:
        if group.size < 2:
            continue
        strength = int(row[group].max())
        peaks.append((int(round(float(group.mean()))), strength))
    return peaks


def link_chains(score):
    chains = []
    active = []
    for y in range(Y_BOTTOM - 1, Y_TOP, -3):
        peaks = row_peaks(score, y)
        used = set()
        next_active = []
        for chain in active:
            pred = chain[-1][0]
            best_i = None
            best_dx = 28
            for i, (x, _strength) in enumerate(peaks):
                if i in used:
                    continue
                dx = abs(x - pred)
                if dx < best_dx:
                    best_dx = dx
                    best_i = i
            if best_i is None:
                if len(chain) >= 12:
                    chains.append(chain)
                continue
            used.add(best_i)
            x, strength = peaks[best_i]
            chain.append((x, y, strength))
            next_active.append(chain)
        for i, (x, strength) in enumerate(peaks):
            if i not in used and strength >= 28:
                next_active.append([(x, y, strength)])
        active = next_active
    for chain in active:
        if len(chain) >= 12:
            chains.append(chain)
    return chains


def fit_chain(chain):
    xs = np.array([p[0] for p in chain], dtype=np.float64)
    ys = np.array([p[1] for p in chain], dtype=np.float64)
    linear = np.polyfit(ys, xs, 1)
    y_span = float(ys.max() - ys.min())
    if y_span < 45 or len(chain) < 12:
        return None
    coeff = np.array([0.0, linear[0], linear[1]])
    if len(chain) >= 16:
        quad = np.polyfit(ys, xs, 2)
        linear_err = float(np.mean((np.polyval(linear, ys) - xs) ** 2))
        quad_err = float(np.mean((np.polyval(quad, ys) - xs) ** 2))
        ys_s = np.linspace(ys.min(), ys.max(), 12)
        swing = float(np.max(np.abs(np.polyval(quad, ys_s) - np.polyval(linear, ys_s))))
        if quad_err < 0.45 * linear_err and swing < 80:
            coeff = quad
    y_ref = min(Y_BOTTOM - 8, float(ys.max()))
    x_ref = float(np.polyval(coeff, y_ref))
    strength = float(np.mean([p[2] for p in chain]))
    return {
        "coeff": coeff,
        "x_ref": x_ref,
        "y_ref": y_ref,
        "strength": strength,
        "n": len(chain),
        "y0": float(ys.min()),
        "y1": float(ys.max()),
    }


def choose_pair(fits, width):
    center = width / 2.0
    lefts = [fit for fit in fits if 20 <= fit["x_ref"] < center - 20]
    rights = [fit for fit in fits if center + 20 < fit["x_ref"] <= width - 5]
    left = max(lefts, key=lambda fit: fit["x_ref"]) if lefts else None
    right = min(rights, key=lambda fit: fit["x_ref"]) if rights else None
    if left and right:
        gap = right["x_ref"] - left["x_ref"]
        if gap < 70 or gap > 520:
            # Keep the stronger side rather than a pair that is not a lane.
            if left["strength"] >= right["strength"]:
                right = None
            else:
                left = None
    return left, right


def curve_points(coeff, y0, y1, step=2):
    ys = np.arange(int(y0), int(y1) + 1, step, dtype=np.float64)
    xs = np.polyval(coeff, ys)
    pts = np.stack([xs, ys], axis=1)
    pts = pts[(pts[:, 0] >= -20) & (pts[:, 0] <= 660)]
    return np.round(pts).astype(np.int32)


def draw_lane(bgr, left, right):
    out = bgr.copy()
    overlay = out.copy()
    if left and right:
        y0 = max(left["y0"], right["y0"], Y_TOP)
        y1 = min(left["y1"], right["y1"], Y_BOTTOM - 1)
        ys = np.arange(int(y0), int(y1) + 1, 2, dtype=np.float64)
        left_x = np.polyval(left["coeff"], ys)
        right_x = np.polyval(right["coeff"], ys)
        keep = (left_x >= -20) & (left_x <= 660) & (right_x >= -20) & (right_x <= 660)
        if np.count_nonzero(keep) >= 2:
            left_pts = np.round(np.stack([left_x[keep], ys[keep]], axis=1)).astype(np.int32)
            right_pts = np.round(np.stack([right_x[keep], ys[keep]], axis=1)).astype(np.int32)
            poly = np.vstack([left_pts, right_pts[::-1]])
            cv2.fillPoly(overlay, [poly], (0, 180, 0))
            center = np.round(np.stack([(left_x[keep] + right_x[keep]) / 2, ys[keep]], axis=1)).astype(np.int32)
            cv2.polylines(out, [center], False, (0, 255, 255), 2, cv2.LINE_AA)
    if left:
        pts = curve_points(left["coeff"], left["y0"], left["y1"])
        if len(pts) >= 2:
            cv2.polylines(out, [pts], False, (0, 220, 0), 3, cv2.LINE_AA)
    if right:
        pts = curve_points(right["coeff"], right["y0"], right["y1"])
        if len(pts) >= 2:
            cv2.polylines(out, [pts], False, (0, 80, 255), 3, cv2.LINE_AA)
    if left and right:
        cv2.addWeighted(overlay, 0.28, out, 0.72, 0, out)
    return out


class LaneTracker:
    def __init__(self):
        self.left = None
        self.right = None
        self.miss_left = 0
        self.miss_right = 0

    def update(self, bgr):
        score = ridge_score(bgr)
        fits = []
        for chain in link_chains(score):
            fit = fit_chain(chain)
            if fit is None or fit["strength"] < 24:
                continue
            if not np.isfinite(fit["x_ref"]):
                continue
            fits.append(fit)
        left, right = choose_pair(fits, bgr.shape[1])
        left = self._smooth(self.left, left, "left")
        right = self._smooth(self.right, right, "right")
        self.left = left
        self.right = right
        return draw_lane(bgr, left, right), left is not None, right is not None

    def _smooth(self, prev, cur, side):
        miss = self.miss_left if side == "left" else self.miss_right
        if cur is None:
            miss += 1
            held = prev if prev is not None and miss <= 6 else None
        else:
            miss = 0
            if prev is not None:
                cur = dict(cur)
                cur["coeff"] = 0.65 * cur["coeff"] + 0.35 * prev["coeff"]
            held = cur
        if side == "left":
            self.miss_left = miss
        else:
            self.miss_right = miss
        return held


def process_video(src, dst):
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"could not open {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 17.5
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        str(dst),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    tracker = LaneTracker()
    both = left_only = right_only = neither = 0
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        drawn, has_left, has_right = tracker.update(frame)
        if has_left and has_right:
            both += 1
            label = "both lane lines"
        elif has_left:
            left_only += 1
            label = "left line only"
        elif has_right:
            right_only += 1
            label = "right line only"
        else:
            neither += 1
            label = "no lane line"
        cv2.putText(
            drawn,
            label,
            (16, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(drawn)
        n += 1
    cap.release()
    writer.release()
    print(
        f"frames {n} both {both} left {left_only} right {right_only} none {neither}"
    )


def process_stills(folder, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(folder.glob("left_[0-9]*.png")):
        frame = cv2.imread(str(path))
        tracker = LaneTracker()
        drawn, has_left, has_right = tracker.update(frame)
        dest = out_dir / path.name
        cv2.imwrite(str(dest), drawn)
        print(path.name, "L" if has_left else "-", "R" if has_right else "-")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stills", type=Path)
    parser.add_argument("--still-out", type=Path)
    args = parser.parse_args()
    if args.stills:
        process_stills(args.stills, args.still_out)
    if args.video:
        process_video(args.video, args.output)


if __name__ == "__main__":
    main()

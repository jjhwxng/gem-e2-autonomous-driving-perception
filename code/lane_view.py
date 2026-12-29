"""Drawing helpers: camera view and top view with the detected lane."""

import cv2
import numpy as np

GREEN = (60, 220, 60)
ORANGE = (0, 140, 255)
YELLOW = (0, 255, 255)
GREY = (150, 150, 150)
WHITE = (255, 255, 255)
RED = (60, 60, 255)
CYAN = (255, 220, 0)


def _polyline(img, pts, colour, thickness=2):
    pts = np.asarray(pts)
    if len(pts) < 2:
        return
    cv2.polylines(img, [np.round(pts * 8).astype(np.int32)], False, colour, thickness, cv2.LINE_AA, shift=3)


def _project(cam, pts, scale, last_row):
    """Road points -> image polyline, keeping only the part the camera sees."""
    u, v, depth = cam.ground_to_pixel(pts[:, 0], pts[:, 1])
    keep = (depth > 0.5) & (u > -50) & (u < cam.width + 50) & (v > 0) & (v < last_row + 20)
    # keep one continuous run so that the line does not jump across the frame
    idx = np.flatnonzero(keep)
    if idx.size < 2:
        return np.zeros((0, 2))
    breaks = np.flatnonzero(np.diff(idx) > 1)
    idx = idx[: breaks[0] + 1] if breaks.size else idx
    return np.stack([u[idx], v[idx]], axis=1) * scale


def camera_panel(bgr, cam, est, scale=1.5, last_row=335, extra_paths=()):
    out = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    if est is not None and (est.ok or est.age > 0):
        left, right = est.lines(length=14.0, step=0.2)
        centre = est.path(length=14.0, step=0.2)
        fresh = est.age == 0
        pl = _project(cam, left, scale, last_row)
        pr = _project(cam, right, scale, last_row)
        if len(pl) > 1 and len(pr) > 1 and fresh:
            overlay = out.copy()
            cv2.fillPoly(overlay, [np.round(np.vstack([pl, pr[::-1]])).astype(np.int32)], (0, 170, 0))
            cv2.addWeighted(overlay, 0.22, out, 0.78, 0, out)
        _polyline(out, pl, GREEN if est.left > 0 else GREY, 3 if est.left > 0 else 1)
        _polyline(out, pr, ORANGE if est.right > 0 else GREY, 3 if est.right > 0 else 1)
        _polyline(out, _project(cam, centre, scale, last_row), YELLOW, 2)
    for pts, colour in extra_paths:
        _polyline(out, _project(cam, np.asarray(pts), scale, last_row), colour, 2)
    return out


def top_panel(extractor, top, mask, est, scale=1.8, extra_paths=(), target=None):
    out = (top * 0.55).astype(np.uint8)
    out[mask > 0] = (235, 235, 235)
    out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)

    def cell(pts):
        col, row = extractor.to_cell(pts[:, 0], pts[:, 1])
        return np.stack([col, row], axis=1) * scale

    cfg = extractor.cfg
    for x in range(5, int(cfg.x_far) + 1, 5):
        row = int((cfg.x_far - x) / cfg.res * scale)
        cv2.line(out, (0, row), (out.shape[1] - 1, row), (70, 70, 70), 1)
        cv2.putText(out, f"{x} m", (6, row - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    centre_col = int(cfg.half_width / cfg.res * scale)
    cv2.line(out, (centre_col, 0), (centre_col, out.shape[0] - 1), (70, 70, 70), 1)

    if est is not None and (est.ok or est.age > 0):
        for pts, colour in ((est.left_points, GREEN), (est.right_points, ORANGE)):
            for c, r in cell(pts)[::3] if len(pts) else []:
                cv2.circle(out, (int(c), int(r)), 1, colour, -1)
        left, right = est.lines(length=16.0, step=0.2)
        _polyline(out, cell(left), GREEN if est.left > 0 else GREY, 2 if est.left > 0 else 1)
        _polyline(out, cell(right), ORANGE if est.right > 0 else GREY, 2 if est.right > 0 else 1)
        way = est.path(length=12.0, step=0.5, start=4.0)
        _polyline(out, cell(est.path(length=16.0, step=0.2)), YELLOW, 1)
        for c, r in cell(way):
            cv2.circle(out, (int(c), int(r)), 3, YELLOW, -1, cv2.LINE_AA)
    for pts, colour in extra_paths:
        _polyline(out, cell(np.asarray(pts)), colour, 2)
    if target is not None:
        c, r = cell(np.asarray([target]))[0]
        cv2.circle(out, (int(c), int(r)), 7, RED, 2, cv2.LINE_AA)
    return out


def label(img, lines, origin=(12, 26), colour=WHITE):
    x, y = origin
    for text in lines:
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1, cv2.LINE_AA)
        y += 24
    return img


def mark_detections(img, detections, scale=1.0):
    """Draw detection boxes on an already resized camera panel."""
    for det in detections:
        x1, y1, x2, y2 = (int(round(v * scale)) for v in det.box)
        colour = GREY if det.rejected else ORANGE if det.label == "person" else RED if det.label == "stop sign" else GREEN
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 1 if det.rejected else 2)
        text = f"{det.label} {det.confidence:.2f}"
        if det.rejected:
            text = f"not a {det.label}: {det.rejected}"
        elif det.located:
            closer = "under " if det.source == "near" else ""
            text += f"  {closer}{det.x:.1f} m ahead, {abs(det.y):.1f} m {'left' if det.y > 0 else 'right'} ({det.source})"
        label(img, [text], origin=(x1, max(y1 - 8, 18)), colour=colour)
    return img


def side_by_side(camera_img, top_img):
    h = max(camera_img.shape[0], top_img.shape[0])

    def pad(img):
        if img.shape[0] == h:
            return img
        out = np.zeros((h, img.shape[1], 3), np.uint8)
        out[: img.shape[0]] = img
        return out

    return np.hstack([pad(camera_img), pad(top_img)])

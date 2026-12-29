"""Composite archived actors into the course camera and check physical contact."""

import math

import cv2
import numpy as np


def load_sprites(directory):
    sprites = {name: cv2.imread(str(directory / f"{name}.png"), cv2.IMREAD_UNCHANGED)
               for name in ("stop_sign", "person_0", "person_1")}
    if any(sprite is None or sprite.ndim != 3 or sprite.shape[2] != 4 for sprite in sprites.values()):
        raise ValueError("actors must include stop_sign.png, person_0.png and person_1.png with alpha masks")
    return sprites


def draw_actor(image, sprite, box):
    x0, x1 = sorted(round(x) for x in (box[0], box[2]))
    y0, y1 = sorted(round(y) for y in (box[1], box[3]))
    if x1 <= x0 or y1 <= y0:
        return
    height, width = image.shape[:2]
    left, right = max(0, x0), min(width, x1)
    top, bottom = max(0, y0), min(height, y1)
    if left >= right or top >= bottom:
        return
    interpolation = cv2.INTER_AREA if x1 - x0 < sprite.shape[1] else cv2.INTER_LINEAR
    rgba = cv2.resize(sprite, (x1 - x0, y1 - y0), interpolation=interpolation)
    rgba = rgba[top-y0:bottom-y0, left-x0:right-x0]
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    background = image[top:bottom, left:right]
    background[:] = np.rint(rgba[:, :, :3] * alpha + background * (1.0 - alpha)).astype(np.uint8)


def draw_scene(image, sprites, scene, camera, car, time, progress, sign_served):
    for name, actor in scene.actor_projections(camera, car, time, progress, sign_served):
        sprite = sprites[name]
        box = actor.box
        if name.startswith("person_"):
            left, top, right, bottom = box
            center = (left + right) / 2
            # The projected vertical size determines the scale. A single fixed
            # image width would squeeze wide walking poses and outstretched limbs.
            half_width = abs(bottom - top) * sprite.shape[1] / (2 * sprite.shape[0])
            box = center - half_width, top, center + half_width, bottom
        draw_actor(image, sprite, box)


def pedestrian_contact(scene, stamp, car, front, rear, half_width):
    c, s = math.cos(car.yaw), math.sin(car.yaw)
    for _, position in scene.pedestrians(stamp):
        dx, dy = position - car.position
        x, y = c * dx + s * dy, -s * dx + c * dy
        dx = max(rear - x, x - front, 0.0)
        dy = max(abs(y) - half_width, 0.0)
        if math.hypot(dx, dy) < 0.25:
            return True
    return False

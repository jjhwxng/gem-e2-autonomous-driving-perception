"""Check current camera pixels for a continuous ridge on a mapped stripe."""

import math

import numpy as np


LATERAL_OFFSETS_M = (-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20)
FLANK_M = 0.15


def _sample_brightness(white, visible, cols, rows):
    """Bilinearly sample brightness where all four source cells are valid."""
    height, width = white.shape
    inside = (cols >= 0) & (cols < width - 1) & (rows >= 0) & (rows < height - 1)
    cols = np.where(inside, cols, 0.0)
    rows = np.where(inside, rows, 0.0)
    x = cols.astype(np.intp)
    y = rows.astype(np.intp)
    dx = cols - x
    dy = rows - y
    above = (1 - dx) * white[y, x] + dx * white[y, x + 1]
    below = (1 - dx) * white[y + 1, x] + dx * white[y + 1, x + 1]
    valid = inside & visible[y, x] & visible[y, x + 1] & visible[y + 1, x] & visible[y + 1, x + 1]
    return (1 - dy) * above + dy * below, valid


def recover_stripe(top, extractor, stripe, normals, bins, bin_count, bin_width, minimum):
    """Return fresh contiguous support in metres for one mapped paint stripe.

    ``top`` is a BGR bird's-eye view from ``extractor``. ``stripe`` and its unit
    ``normals`` are matched route samples in vehicle coordinates. ``bins`` gives
    the global station bin of each sample. Test one lateral offset at a time so
    different edges cannot donate evidence to the same run. Each accepted bin
    needs several current samples of light paint with darker pavement on both
    sides. Empty, weak, or isolated responses return zero.
    """
    stripe = np.asarray(stripe, dtype=float)
    normals = np.asarray(normals, dtype=float)
    bins = np.asarray(bins)
    if (stripe.ndim != 2 or stripe.shape[1] != 2 or normals.shape != stripe.shape
            or bins.shape != (len(stripe),) or not np.issubdtype(bins.dtype, np.integer)
            or bin_count < 1 or not math.isfinite(bin_width) or bin_width <= 0
            or not math.isfinite(minimum) or minimum <= 0
            or np.any((bins < 0) | (bins >= bin_count))
            or not np.isfinite(stripe).all()
            or not np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-3)):
        return 0.0
    if (top is None or top.ndim != 3 or top.shape[2] != 3 or min(top.shape[:2]) < 2
            or top.shape[:2] != extractor.valid.shape):
        return 0.0

    bins = bins.astype(np.intp, copy=False)
    white = top.min(axis=2)
    samples = np.bincount(bins, minlength=bin_count)
    # A transverse line or an isolated bright pixel cannot fill a run of bins.
    required = np.maximum(2, np.ceil(2 * samples / 3))
    flank_offsets = np.array([-FLANK_M, 0.0, FLANK_M])
    best = 0.0
    for offset in LATERAL_OFFSETS_M:
        cross_sections = stripe[:, None, :] + (offset + flank_offsets)[None, :, None] * normals[:, None, :]
        cols, rows = extractor.to_cell(cross_sections[..., 0], cross_sections[..., 1])
        # to_cell returns boundary coordinates. Brightness lives at the cell centers.
        brightness, valid = _sample_brightness(white, extractor.valid, cols - 0.5, rows - 0.5)
        flanks = np.maximum(brightness[:, 0], brightness[:, 2])
        contrast = brightness[:, 1] - flanks
        ridge = (valid.all(axis=1) & (contrast > extractor.cfg.min_contrast)
                 & (contrast > extractor.cfg.rel_contrast * flanks))
        supported = np.bincount(bins[ridge], minlength=bin_count) >= required
        if supported.sum() * bin_width < minimum:
            continue
        # A course may wrap at bin zero. Break the search at an unsupported bin.
        breaks = np.flatnonzero(~supported)
        if breaks.size:
            supported = np.roll(supported, -breaks[0])
        bins_seen = np.flatnonzero(supported)
        runs = np.split(bins_seen, np.flatnonzero(np.diff(bins_seen) != 1) + 1)
        best = max(best, max(map(len, runs)) * bin_width)
    return best if best >= minimum else 0.0

"""Detect new or missing structure in a registered guide."""

import cv2 as cv
import numpy as np

from . import field


def discrepancy(a, b):
    # Check detailed structure on both sides. A single changed edge has a small
    # spatial footprint relative to a textured object added or taken away.
    def detail(v):
        k = field.blur(v, 0.72) - field.blur(v, 2.6)
        return k / np.sqrt(k * k + 16)

    sa, sb = detail(a), detail(b)
    aa, ab, bb = (field.blur(z, 2.1) for z in (sa * sa, sa * sb, sb * sb))
    return (aa + bb - 2 * ab) / (aa + bb + 0.10), aa + bb


def mask(src, ref):
    """Isolate local changes larger than the typical edit on this frame."""
    smoothed = field.blur(ref - src, 1.1)
    central = np.median(smoothed[::2, ::2], axis=(0, 1))
    residual = smoothed - central
    dist = np.linalg.norm(residual, axis=2)
    floor = max(7.0, float(np.median(dist)) * 3.2)
    if floor > 24:
        return None
    error, texture = discrepancy(src[..., 0], ref[..., 0])
    active = (dist > floor).astype(np.uint8)
    if active.mean() > 0.31:
        return None
    # Group nearby strokes, never interpolate across a scene-wide mismatch.
    seed = cv.morphologyEx(active, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    exterior = (active == 0) & (texture > 0.14)
    if exterior.mean() < 0.04 or np.median(error[exterior]) > 0.36:
        return None
    n, labels, stats, _ = cv.connectedComponentsWithStats(seed)
    bad = np.zeros_like(seed)
    for j in range(1, n):
        x, y, w, h, size = stats[j]
        if size < max(24, dist.size * 0.00055) or size > 0.26 * dist.size:
            continue
        roi = np.s_[y : y + h, x : x + w]
        component = labels[roi] == j
        support = component & (active[roi] > 0)
        if support.sum() < max(16, 0.22 * size):
            continue
        detail = support & (texture[roi] > 0.14)
        if detail.sum() < 0.25 * support.sum():
            continue
        # A plausible cast shadow is primarily a decrease in lightness. Also
        # abstain if the correction would simply adjust exposure over an intact object.
        delta = residual[roi][support]
        strong = np.linalg.norm(delta, axis=1)
        if np.percentile(strong, 70) < floor * 1.6:
            continue
        if (
            np.mean(delta[:, 0] < -0.73 * strong) > 0.60
            and np.mean(delta[:, 0] > 0.45 * strong) < 0.12
        ):
            continue
        if np.mean(error[roi][detail] > 0.52) < 0.55:
            continue
        bad[roi][component] = 1
    if not bad.any() or bad.mean() > 0.3:
        return None
    return bad


def candidate(source, guide, prior):
    h, w = prior.changes.shape[:2]
    if min(h, w) < 24:
        return prior
    scale = min(1, 384 / max(w, h))
    dims = (max(1, round(w * scale)), max(1, round(h * scale)))
    s, g = (field.lab(cv.resize(v, dims, interpolation=cv.INTER_AREA)) for v in (source, guide))
    suspect = mask(s, g)
    if suspect is None:
        return prior
    radius = max(3, round(max(dims) / 55))
    # Surrounding supported *adjustments* supply color and exposure, never texture.
    strength = field.blur(
        cv.dilate(suspect, None, iterations=radius).astype(np.float32), radius * 0.6
    )
    good = (1 - cv.dilate(suspect, None, iterations=radius * 2)).astype(np.float32)
    if good.mean() < 0.3:
        return prior
    d = g - s
    avg = np.median(d[good > 0], axis=0)
    num = field.blur(d * good[..., None], radius * 2.5)
    den = field.blur(good, radius * 2.5)
    fill = (num + 0.025 * avg) / (den[..., None] + 0.025)
    if dims != (w, h):
        fill = cv.resize(fill, (w, h))
        strength = cv.resize(strength, (w, h))
    return field.Field(prior.changes + strength[..., None] * (fill - prior.changes))

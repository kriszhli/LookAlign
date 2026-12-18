"""Counter a local color replacement by continuing a visible lighting boundary.

Only the source, guide and the fitted Lab field are used. All corrections
modify the field; the material texture is always rendered from the source.
"""

import cv2 as cv
import numpy as np

from . import field


def _mask(src, d, scale):
    # Model how a surface's chromaticity varies with the lightness change.
    x = np.dstack((np.ones_like(d[..., 0]), src[..., 1:] / 20, d[..., 0] / 20))
    a = x[::2, ::2].reshape(-1, 4)
    b = d[::2, ::2, 1:].reshape(-1, 2)
    w = np.ones(len(a), np.float32)
    reg = np.diag(np.array([0.0001, 0.012, 0.012, 0.012], np.float32)) * len(a)
    for _ in range(4):
        aw = a.T * w
        fit = np.linalg.solve(aw @ a + reg, aw @ b)
        err = a @ fit - b
        w = 1 / (1 + (err * err).sum(1) / 12)
    err = d[..., 1:] - cv.transform(x, fit.T)
    err = field.blur(err, 1.25 * scale)
    dev = np.sqrt((err * err).sum(2))
    threshold = max(8.0, float(np.median(dev[::2, ::2])) * 4.5)
    high = (dev > threshold).astype(np.uint8)
    n, labels, stats, _ = cv.connectedComponentsWithStats(high)
    mask = np.zeros_like(high)
    for j in range(1, n):
        x, y, w, h, count = stats[j]
        if not 0.004 * dev.size < count < 0.15 * dev.size or count / (w * h) < 0.30:
            continue
        roi = np.s_[y : y + h, x : x + w]
        blob = labels[roi] == j
        if dev[roi][blob].mean() <= threshold * 1.60:
            continue
        # A smooth recoloring of an existing surface can also be a strong
        # chroma outlier. Require lightness structure unexplained by an
        # affine exposure change on that surface before overriding the field.
        source_l = src[roi][..., 0][blob]
        delta_l = d[roi][..., 0][blob]
        centered = source_l - source_l.mean()
        slope = (centered @ delta_l) / (centered @ centered + 1e-5)
        if np.std(delta_l - slope * centered) > 3.5:
            mask[roi][blob] = 1
    return mask


def _continue(d, zone, scale):
    """Split the visible annulus into two levels and estimate the separator."""
    width = 5
    ring = (cv.dilate(zone, None, iterations=round(width * scale)) > 0) & (zone == 0)
    if np.count_nonzero(ring) < 16:
        return None
    points = d[ring]
    luminance = points[:, 0]
    lo, hi = np.percentile(luminance, [15, 85])
    for _ in range(4):
        mid = (lo + hi) / 2
        a = luminance < mid
        if not a.any() or a.all():
            break
        lo, hi = np.median(luminance[a]), np.median(luminance[~a])
    if hi - lo < 11 or min(a.mean(), 1 - a.mean()) < 0.12:
        return None
    if hi - lo < 7 or a.mean() < 0.06 or a.mean() > 0.94:
        return np.broadcast_to(np.median(points, axis=0), d.shape)
    # A regularized logistic fit continues the two levels through the gap.
    # The harmonic quadratic terms allow a curved separator, while excluding
    # a radial term that could generate an unsupported closed island.
    y, x = np.indices(d.shape[:2], dtype=np.float32)
    coords = np.dstack(
        ((x - x.mean()) / max(1, x.std()), (y - y.mean()) / max(1, y.std()), np.ones_like(x))
    )
    u, v = coords[..., 0], coords[..., 1]
    coords = np.dstack((coords, 0.6 * (u * u - v * v), 1.2 * u * v))
    p = coords[ring]
    labels = ((luminance - lo) / (hi - lo)).clip(0, 1)
    labels = ((labels - 0.3) / 0.4).clip(0, 1)
    theta = np.zeros(5, np.float32)
    reg = np.eye(5, dtype=np.float32) * len(p) * 0.003
    for _ in range(6):
        prob = 1 / (1 + np.exp((-p @ theta).clip(-40, 40)))
        jac = p.T * (prob * (1 - prob))
        theta += np.linalg.solve(jac @ p + reg, p.T @ (labels - prob) - reg @ theta)
    weight = 1 / (1 + np.exp((-coords @ theta).clip(-40, 40)))
    # Only extend a boundary that explains both visible sides of the gap.
    # Use per-side medians so a small shadow cannot be ignored by the fit.
    residual = abs(luminance - (lo + (hi - lo) * weight[ring])) / (hi - lo)
    if max(np.median(residual[a]), np.median(residual[~a])) > 0.22:
        return None
    if np.mean(residual.clip(0, 1)) > 0.25:
        return None
    dark = np.median(points[a], axis=0)
    light = np.median(points[~a], axis=0)
    return dark + weight[..., None] * (light - dark)


def candidate(source, guide, base):
    h, w = base.changes.shape[:2]
    if min(h, w) < 16:
        return base
    scale = max(1.0, max(h, w) / 160)

    def preview(x):
        p = x if x.shape[:2] == (h, w) else cv.resize(x, (w, h), interpolation=cv.INTER_AREA)
        return field.blur(field.lab(p), 1.0 * scale)

    src = preview(source)
    d = preview(guide) - src
    mask = _mask(src, d, scale)
    if not mask.any() or mask.mean() > 0.18:
        return base
    zone = cv.dilate(mask, None, iterations=round(2 * scale))
    count, labels, stats, _ = cv.connectedComponentsWithStats(zone)
    out = base.changes.copy()
    pad = round(7 * scale)
    for j in range(1, count):
        x, y, a, b, _ = stats[j]
        roi = np.s_[max(0, y - pad) : y + b + pad, max(0, x - pad) : x + a + pad]
        region = (labels[roi] == j).astype(np.uint8)
        prediction = _continue(d[roi], region, scale)
        if prediction is None:
            continue
        mix = field.blur(region.astype(np.float32), 1.4 * scale)[..., None]
        out[roi] += mix * (prediction - out[roi])
    return field.Field(out)

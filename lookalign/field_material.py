"""Reject changes that violate material consistency under the scene's light.

The fit is per image, uses aligned uint8 RGB pairs and the current Lab field,
and does not consume a segmentation, target or generator output beyond the guide.
"""

import cv2 as cv
import numpy as np

from . import field


def _ramp(x):
    z = np.clip(x, 0, 1)
    return z * z * (3 - 2 * z)


def _fit_change(s, d):
    """Fit the prevailing change in light as a function of original material."""
    # Lab chroma depends on brightness. Include two chromatic coordinates
    # and a lightness slope to tolerate that dependence and surface tint.
    x = np.dstack((np.ones_like(s[..., 0]), (s[..., 0] - 50) / 30, s[..., 1:] / 20))
    a = x[::3, ::3].reshape(-1, 4)
    b = d[::3, ::3].reshape(-1, 3)
    weights = np.ones(len(a), np.float32)
    penalty = np.diag(np.array([0.00001, 0.018, 0.035, 0.035], np.float32)) * len(a)
    floor = np.array([4.0, 1.5, 1.5], np.float32)
    for _ in range(3):
        at = a.T * weights
        theta = np.linalg.solve(at @ a + penalty, at @ b)
        errors = b - a @ theta
        scale = np.median(np.abs(errors), axis=0) * 1.48 + floor
        weights = 1 / (1 + np.sum((errors / scale) ** 2, axis=1))
    return cv.transform(x, theta.T), errors


def _gate(s, d, expected, errors):
    """Use the covariance of observed color and light changes as a soft prior."""
    floor = np.array([3.0, 1.25, 1.25], np.float32)
    scale = np.median(np.abs(errors), axis=0) * 1.48 + floor
    # A coherent illumination shift has a direction in Lab. Keep that
    # direction cheap even if its magnitude varies across a cast shadow.
    energy = (errors / scale) ** 2
    w = 1 / (1 + np.sum(energy, axis=1) / 10)
    cov = (errors.T * w) @ errors / np.sum(w) + np.diag(floor**2)
    diff = d - expected
    inv = np.linalg.inv(cov)
    score = np.sqrt(np.maximum((cv.transform(diff, inv) * diff).sum(2), 0))
    extent = field.blur(score.clip(0, 7), 2.5)
    # Pure luminance changes with little color shift are plausible shadows.
    chromatic = np.linalg.norm(diff[..., 1:] / scale[1:], axis=2)
    tint = field.blur(chromatic, 2.5)
    # Correlated detail can be evidence for a real lighting change, even if
    # its color differs strongly from the prevailing scene illumination.
    a = s[..., 0]
    b = a + d[..., 0]
    a, b = (x - field.blur(x, 3) for x in (a, b))
    aa, bb, ab = (field.blur(x, 2.8) for x in (a * a, b * b, a * b))
    same = ab / np.sqrt((aa + 0.03) * (bb + 0.03))
    protect = _ramp((same - 0.33) / 0.48)
    return _ramp((extent - 1.55) / 1.30) * _ramp((tint - 0.50) / 1.05) * (1 - protect)


def candidate(source, guide, base):
    """Return a new Lab field, interpolating edits across suspect material."""
    h, w = base.changes.shape[:2]
    if min(h, w) < 8:
        return field.Field(base.changes.copy())

    def preview(x):
        small = x if x.shape[:2] == (h, w) else cv.resize(x, (w, h), interpolation=cv.INTER_AREA)
        return field.blur(field.lab(small), 1.3)

    s = preview(source)
    d = preview(guide) - s
    # Only presume a single prevailing illuminant if most of the image
    # changes brightness in one direction with a measurable color cast.
    # Local casting and mixed illumination violate this assumption.
    light = d[..., 0]
    direction = max((light > 0).mean(), (light < 0).mean())
    cast = np.linalg.norm(np.median(d[::3, ::3, 1:], axis=(0, 1)))
    eligible = np.float32(_ramp((direction - 0.81) / 0.08) * _ramp((cast - 0.55) / 1.25))
    if not eligible:
        return field.Field(base.changes.copy())
    expected, errors = _fit_change(s, d)
    gate = eligible * _gate(s, d, expected, errors)
    width = max(2.5, max(h, w) / 64)
    bad = field.blur(cv.dilate(gate, None, iterations=3), 1.6)
    mass = (1 - bad) ** 3
    # Reconstruct broad color and illumination from trusted neighbors.
    # Never copy colors or structures from another location into source RGB.
    residual = d - expected
    num = field.blur(mass[..., None] * residual, 3.0 * width)
    den = field.blur(mass, 3.0 * width)
    fill = expected + num / (den[..., None] + 0.05)
    return field.Field(base.changes + bad[..., None] * (fill - base.changes))

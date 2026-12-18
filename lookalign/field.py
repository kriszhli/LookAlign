"""Fit an additive Lab adjustment to a registered image pair. Requires only OpenCV and NumPy.

The renderer accepts the original and a three-channel field. It never resamples
the original and never receives the guide. Inputs and outputs are RGB uint8.
"""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

# Linear sRGB to XYZ relative to the D65 white point.
XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    np.float32,
) / np.array([[0.95047], [1.0], [1.08883]], np.float32)
INV = np.linalg.inv(XYZ)
_CODES = np.arange(256, dtype=np.float32) / 255
_LINEAR = np.where(_CODES <= 0.04045, _CODES / 12.92, ((_CODES + 0.055) / 1.055) ** 2.4)
E = 6 / 29


def lab(rgb):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB pixels")
    x = cv.transform(_LINEAR[rgb], XYZ)
    f, g, h = cv.split(np.where(x > E**3, np.cbrt(x), x / (3 * E**2) + 4 / 29))
    return cv.merge((116 * g - 16, 500 * (f - g), 200 * (g - h)))


def rgb(lab_image):
    """Keep L* in gamut and compress outlying colors toward gray at the same Y."""
    L, a, b = cv.split(lab_image)
    g = (L.clip(0, 100) + 16) / 116
    x = cv.merge((g + a / 500, g, g - b / 200))
    xyz = np.where(x > E, x * x * x, 3 * E**2 * (x - 4 / 29))
    linear = cv.transform(xyz, INV)
    Y = xyz[..., 1]
    hi = linear.max(2)
    lo = linear.min(2)
    top = (1 - Y) / np.maximum(hi - Y, 1e-6)
    bottom = Y / np.maximum(Y - lo, 1e-6)
    scale = np.minimum(top, bottom).clip(0, 1)
    u = (Y[..., None] + scale[..., None] * (linear - Y[..., None])).clip(0, 1)
    encoded = np.where(u <= 0.0031308, 12.92 * u, 1.055 * u ** (1 / 2.4) - 0.055)
    return np.rint(255 * encoded).astype(np.uint8)


def blur(x, sigma):
    return cv.GaussianBlur(x, (0, 0), sigma)


def step_adjustment(src, difference, radius):
    """Estimate two local levels of light change and retain supported transitions.

    For a centered two-level signal t, t**2 = (m3/m2)*t + m2.
    The residual energy of that quadratic tests the two-level assumption.
    Only the lightness change is sharpened, never the original photograph.
    """
    pilot = blur(difference, 0.72)

    def avg(x):
        return blur(x, radius)

    z = pilot.astype(np.float64)
    z2 = z * z
    mu, q, c, k = (avg(v) for v in (z, z2, z2 * z, z2 * z2))
    v = (q - mu * mu).clip(0)
    m3 = c - mu * (3 * q - 2 * mu * mu)
    m4 = k - mu * (4 * c - mu * (6 * q - 3 * mu * mu))
    split = m3 / (v + 1)
    residual = (m4 - v * v - m3 * split).clip(0)
    fit = (1 - residual / (1.55 * (v + 1) ** 2)).clip(0, 1)
    power = ((np.sqrt(v) - 2.5) / 5.5).clip(0, 1)
    # A blurred or missing source edge can look like a new step in the edit.
    # Discount transitions explained by intensity variations already in the source.
    s = blur(src, 0.72).astype(np.float64)
    center = avg(s)
    corr2 = (avg(s * z) - center * mu) ** 2 / (
        (v + 1) * ((avg(s * s) - center * center).clip(0) + 2)
    )
    trust = power * (0.30 + 0.70 * fit) * (1 - corr2.clip(0, 1)) ** 2
    # The two roots give the two plateau levels. Steepen the transition only
    # within those limits. Regress on the unblurred observations for amplitude.
    middle = 0.5 * split
    half = np.sqrt(v + middle**2)
    delta = middle + np.clip(1.55 * (z - mu - middle), -half, half)
    d = difference.astype(np.float64)
    slope = ((avg(z * d) - mu * avg(d)) / (v + 1)).clip(0.75, 1.40)
    return (trust * delta * slope).astype(np.float32)


def support(src, ref, radius):
    """Estimate local evidence for using narrow lighting and color corrections."""

    def band(v):
        return blur(v, 0.8) - blur(v, 2.6)

    a, b = band(src), band(ref)
    aa, ab, bb = [blur(x, radius) for x in (a * a, a * b, b * b)]
    correlation = ab / np.sqrt((aa + 0.1) * (bb + 0.1))
    agreement = ((correlation - 0.08) / 0.50).clip(0, 1)
    # Flat original patches can carry a genuine new shadow but little texture evidence.
    available = aa / (aa + 1.5)
    reliability = 1 - available * (1 - agreement)
    base = blur(src, radius)
    variance = (blur(src * src, radius) - base * base).clip(0)
    flat = 1 / (1 + variance / 55)
    return flat, reliability, variance


def selective(src, ref, raw, coarse, jump, radius):
    flat, trust, variance = support(src[..., 0], ref[..., 0], radius)
    # Rejected local correspondences fall back to a wider average of supported changes.
    weights = trust**3 + 0.01
    wide = blur(raw * weights[..., None], radius * 3) / blur(weights, radius * 3)[..., None]
    mix = trust * flat
    # Do not let a visible surface pattern veto an independent lighting step.
    # Measure how much the spatial change exceeds the original variation.
    s = src[..., 0]
    d = blur(raw[..., 0], 0.85)
    v = (blur(d * d, radius) - blur(d, radius) ** 2).clip(0)
    cov = blur(s * d, radius) - blur(s, radius) * blur(d, radius)
    independent = (1 - cov**2 / ((v + 4) * (variance + 4))).clip(0, 1)
    dominant = v / (v + 0.50 * variance + 9)
    mix += (1 - mix) * dominant * independent
    out = wide + trust[..., None] * (coarse - wide)
    out[..., 0] = wide[..., 0] + mix * (coarse[..., 0] + jump - wide[..., 0])
    return out


@dataclass
class Field:
    changes: np.ndarray

    def apply(self, source, strength=1.0, protect=None):
        if source.ndim != 3 or source.shape[2] != 3 or source.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB pixels")
        if not 0 <= strength <= 1:
            raise ValueError("Strength must be between 0 and 1")
        h, w = source.shape[:2]
        if protect is not None and (
            protect.shape != (h, w)
            or not np.isfinite(protect).all()
            or protect.min() < 0
            or protect.max() > 1
        ):
            raise ValueError("Expected a source-size mask in [0,1]")
        if not strength:
            return source.copy()
        changes = self.changes
        if changes.shape[:2] != (h, w):
            changes = cv.resize(changes, (w, h), interpolation=cv.INTER_LINEAR)
        result = np.empty_like(source)
        for start in range(0, h, 192):
            slab = slice(start, start + 192)
            weight = np.float32(strength)
            if protect is not None:
                weight = weight * (1 - protect[slab].astype(np.float32))[..., None]
            edit = weight * changes[slab]
            out = rgb(lab(source[slab]) + edit)
            result[slab] = np.where((edit == 0).all(2, keepdims=True), source[slab], out)
        return result


def fit(source, guide, *, repair=None):
    """Estimate a lighting field from registered HWC uint8 sRGB arrays."""
    from . import field_reconstruct, field_shadow

    max_edge = 640
    if (
        source.ndim != 3
        or source.shape[2] != 3
        or source.shape != guide.shape
        or source.dtype != np.uint8
        or guide.dtype != np.uint8
    ):
        raise ValueError("Use registered, equal-sized byte RGB inputs")
    h, w = source.shape[:2]
    if min(h, w) < 2:
        raise ValueError("Invalid image or working size")
    scale = min(1.0, max_edge / max(h, w))
    size = max(1, round(scale * w)), max(1, round(scale * h))

    def preview(x):
        return lab(x if scale == 1 else cv.resize(x, size, interpolation=cv.INTER_AREA))

    src, ref = preview(source), preview(guide)
    raw = ref - src

    radius = max(2.8, max(size) / 60)
    jump = step_adjustment(src[..., 0], raw[..., 0], radius)
    change = selective(src, ref, raw, blur(raw, radius), jump, radius)
    # Compensate for chromatic shifts caused by gamut clipping.
    displayed = lab(rgb(src + change))
    error = blur(src[..., 1:] + change[..., 1:] - displayed[..., 1:], radius)
    change[..., 1:] += error.clip(-8, 8)
    prior = field_shadow.fit(source, guide, Field(change))
    return field_reconstruct.refine(source, guide, prior, repair=repair)

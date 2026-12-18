"""Predict confidence in local texture from paired Lab previews."""

from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from . import field

HERE = Path(__file__).resolve().parent
PARAMS = HERE / "reject.npz"


def pool(x, r):
    return cv.blur(x, (2 * r + 1, 2 * r + 1))


def mag(x):
    return np.sqrt((x * x).sum(-1))


def features(s, g):
    """Use multiscale pixel agreement and evidence in neighboring windows. No position input."""
    a, b = s[..., 0], g[..., 0]

    def grad(x):
        y = field.blur(x, 1.1)
        return np.stack([cv.Scharr(y, cv.CV_32F, i, 1 - i, scale=1 / 32) for i in (0, 1)], axis=-1)

    def band(x):
        return field.blur(x, 0.8) - field.blur(x, 3.3)

    maps = []
    for u, v, floor in (
        (grad(a), grad(b), 0.8),
        (band(s[..., 1:]), band(g[..., 1:]), 1.0),
        (band(a)[..., None], band(b)[..., None], 1.3),
    ):
        uu, vv, uv = (z.sum(-1) for z in (u * u, v * v, u * v))
        cosine = uv / np.sqrt((uu + floor) * (vv + floor))
        for r in (3, 10, 24):
            x, y, z = (pool(t, r) for t in (uu, vv, uv))
            maps.extend(
                (pool(cosine, r), z / np.sqrt((x + 0.03) * (y + 0.03)), np.log1p(x), np.log1p(y))
            )
    d = field.blur(g - s, 0.9)
    sq = d * d
    for r in (4, 12, 22):
        local = pool(d, r)
        variation = (pool(sq, r) - local * local).clip(0)
        maps.extend([np.log1p(variation[..., 0]), np.log1p(variation[..., 1:].sum(2))])
        if r == 4:
            center = local
        else:
            gap = center - local
            maps.extend([np.log1p(abs(gap[..., 0])), np.log1p(mag(gap[..., 1:]))])
    # A global grade or moderate defocus can change gradients everywhere.
    # Measure local agreement relative to the full frame as well.
    for j in (1, 5, 13, 17, 25, 29):
        maps.append(maps[j] - maps[j].mean())
    return np.stack(maps, axis=-1)


@lru_cache(maxsize=1)
def parameters():
    with np.load(PARAMS, allow_pickle=False) as archive:
        return dict(archive)


def probability(s, g):
    p = parameters()
    h, w = s.shape[:2]
    x = features(s, g).reshape(h * w, -1)
    x = ((x - p["mu"]) * p["inverse"]).clip(-5, 5)
    for i in range(3):
        x = cv.gemm(x, p[f"w{i}"], 1, None, 0) + p[f"b{i}"]
        if i < 2:
            x = x.clip(0)
    return 1 / (1 + np.exp(-x.reshape(h, w).clip(-14, 14)))


def _repair(source, guide, base, detector):
    dims = base.changes.shape[:2][::-1]
    scale = min(1.0, 160 / max(dims))
    size = tuple(max(1, round(side * scale)) for side in dims)

    def preview(v):
        return field.lab(
            v if v.shape[:2][::-1] == size else cv.resize(v, size, interpolation=cv.INTER_AREA)
        )

    s, g = preview(source), preview(guide)
    reject = detector(s, g)
    if reject.max() == 0:
        return base
    # Exclude pixels on the boundary as well, since neighboring guide values
    # enter the original field before rejection.
    w = (1 - cv.dilate(reject, None, iterations=3)) ** 3
    raw = g - s
    prior = np.median(raw[::3, ::3], axis=(0, 1))
    num = field.blur(raw * w[..., None], 9)
    den = field.blur(w, 9)[..., None]
    fill = (num + 0.018 * prior) / (den + 0.018)
    amount = field.blur(reject, 1.1)
    if size != dims:
        fill = cv.resize(fill, dims, interpolation=cv.INTER_LINEAR)
        amount = cv.resize(amount, dims, interpolation=cv.INTER_LINEAR)
    return field.Field(base.changes + amount[..., None] * (fill - base.changes))


def conservative_mask(s, g):
    """Require a dense core of disputed texture before replacing a surrounding edit.

    s and g are CIE Lab previews, up to 160 pixels on their longest side.
    A narrow line of disagreement can be a genuine new shadow boundary.
    The detector score is a classification signal, not a calibrated probability.
    """
    q = field.blur(probability(s, g), 2)
    high = ((q - 0.88) / 0.11).clip(0, 1)
    density = cv.dilate(pool(high, 19), None, iterations=12)
    gate = ((density - 0.072) / 0.1).clip(0, 1)
    extent = field.blur(cv.dilate(q, None, iterations=3), 1.9)
    return ((extent - 0.33) / 0.32).clip(0, 1) * field.blur(gate, 2)


def conservative(source, guide, base):
    """Apply the coverage test without changing the original candidate or its weights."""
    return _repair(source, guide, base, conservative_mask)

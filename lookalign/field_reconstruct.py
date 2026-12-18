"""Reconstruct a Lab adjustment where the content-confidence model rejects detail.

Network #2 regresses a convex mixture of adjustment fields, with different
spatial support for exposure and chroma. The network has no RGB output path.
"""

from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from . import field, field_local
from . import field_confidence as fc

WEIGHTS = Path(__file__).with_name("illumination.npz")
NAMES = ("near", "medium", "broad", "affine", "robust", "distant", "scene", "trusted", "identity")


def smooth(x, r):
    # Three box filters approximate a Gaussian even on the two large windows.
    return fc.pool(fc.pool(fc.pool(x, r), r), r)


def moments(s, g):
    level = s[..., 0]
    delta = g - s
    return np.concatenate(
        [delta, level[..., None], (level * level)[..., None], delta * level[..., None], delta**2],
        axis=2,
    )


def affine(m, level):
    mean = m[..., :3]
    y = m[..., 3]
    variance = (m[..., 4] - y * y).clip(0)
    slope = (m[..., 5:8] - mean * y[..., None]) / (variance[..., None] + 90)
    slope = slope.clip(
        np.array([-0.65, -0.38, -0.38], np.float32), np.array([0.8, 0.38, 0.38], np.float32)
    )
    guess = mean + slope * (level - y)[..., None]
    return guess, np.sqrt(variance), np.sqrt((m[..., 8:] - mean**2).clip(0))


def conditional(x, w, r):
    den = smooth(w, r)
    return smooth(x * w[..., None], r) / np.maximum(den[..., None], 1e-5), den


def evidence(s, g, risk):
    """Source and registered guide on the confidence model's grid, without labels."""
    a, b = (field.lab(x) for x in (s, g))
    delta = b - a
    level = field.blur(a[..., 0], 1.3)
    d = field.blur(delta, 0.95)
    mid = smooth(delta, 5)
    broad = smooth(delta, 14)
    x = moments(a, b)
    mat, _, _ = affine(smooth(x, 11), level)
    # Trim large disagreements with the local tone response, retaining a weight
    # floor. A widespread grade can make the entire guide appear suspicious.
    residual = fc.norm(d - mat)
    weight = (0.12 + 0.88 * (1 - risk) ** 2) / (1 + (residual / 15) ** 2)
    estimate, support = conditional(x, weight, 16)
    robust, sd, vol = affine(estimate, level)
    far_mass, far_support = conditional(x, weight, 34)
    distant, _, _ = affine(far_mass, level)
    center = np.median(delta[::2, ::2], axis=(0, 1))
    global_cast = np.broadcast_to(center, delta.shape)
    m, z = conditional(delta, (1 - risk) ** 2, 16)
    rel = (z / (z + 0.10))[..., None]
    trusted = rel * m + (1 - rel) * global_cast
    candidates = np.stack(
        (d, mid, broad, mat, robust, distant, global_cast, trusted, np.zeros_like(d)), axis=2
    )
    # Orient relative features by magnitude so cool grades and warm grades can
    # share evidence. Additional log ratios test multiplicative attenuation.
    log = np.log(
        (field.blur(g.astype(np.float32), 0.85) + 12)
        / (field.blur(s.astype(np.float32), 0.85) + 12)
    )
    amount = log.mean(2)
    tint = log - amount[..., None]
    maps = [
        risk,
        fc.pool(risk, 4),
        fc.pool(risk, 15),
        z,
        support,
        far_support,
        sd,
        residual,
        amount,
        fc.norm(tint),
        fc.norm(d),
        level,
        level + d[..., 0],
    ]
    maps.extend(cv.split(vol))
    for t in (mid, broad, mat, robust, distant, global_cast, trusted):
        maps.extend(
            [
                t[..., 0],
                fc.norm(t[..., 1:]),
                abs(d[..., 0] - t[..., 0]),
                fc.norm(d[..., 1:] - t[..., 1:]),
            ]
        )
    maps.extend([fc.norm(robust - global_cast), fc.norm(mid - robust), fc.norm(robust - distant)])
    # Spatial agreement of shadow color and of underlying surface texture.
    band1 = a - field.blur(a, 2.2)
    band2 = b - field.blur(b, 2.2)
    stats = np.stack(
        [
            amount,
            amount**2,
            fc.norm(tint) ** 2,
            (band1**2).sum(2),
            (band2**2).sum(2),
            (band1 * band2).sum(2),
            (a[..., 0] < 8) | (a[..., 0] > 96),
            (b[..., 0] < 8) | (b[..., 0] > 96),
        ],
        2,
    )
    for r in (2, 7, 17, 34):
        avg, sq, color, sa, sb, ab, black, white = cv.split(fc.pool(stats, r))
        chroma = fc.pool(tint, r)
        maps.extend(
            [
                avg,
                np.sqrt((sq - avg**2).clip(0)),
                np.sqrt((color - (chroma * chroma).sum(2)).clip(0)),
                np.log1p(sa),
                np.log1p(sb),
                ab / np.sqrt((sa + 6) * (sb + 6)),
                black,
                white,
            ]
        )
    return np.stack(maps, axis=2).astype(np.float32), candidates


@lru_cache(maxsize=3)
def weights(path=WEIGHTS):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def mixture(x, p):
    h, w, d = x.shape
    z = ((x.reshape(-1, d) - p["mean"]) * p["inverse"]).clip(-5, 5)
    for i in range(3):
        z = cv.gemm(z, p[f"w{i}"], 1, None, 0) + p[f"b{i}"]
        if i < 2:
            z = np.maximum(z, 0)
    z = z.reshape(h, w, 2, len(NAMES))
    scores = np.exp(z - z.max(3, keepdims=True))
    return scores / scores.sum(3, keepdims=True)


def predict(features, candidates, p, *, sigma=2):
    a = mixture(features, p)
    h, w = a.shape[:2]
    if sigma:
        a = field.blur(a.reshape(h, w, -1), sigma).reshape(a.shape)
    q = a.transpose(0, 1, 3, 2)
    return np.concatenate(
        ((q[..., :1] * candidates[..., :1]).sum(2), (q[..., 1:] * candidates[..., 1:]).sum(2)),
        axis=2,
    )


def combine(prior, mask, estimate):
    if mask.max() == 0:
        return prior
    h, w = prior.changes.shape[:2]
    if estimate.shape[:2] != (h, w):
        estimate = cv.resize(estimate, (w, h))
    if mask.shape != (h, w):
        mask = cv.resize(mask, (w, h))
    return field.Field(prior.changes + mask[..., None] * (estimate - prior.changes))


def refine(source, guide, prior, *, repair=None):
    """Reconstruct exposure and chroma only where repair is requested."""
    if repair is not None and (
        repair.shape != source.shape[:2]
        or not np.isfinite(repair).all()
        or repair.min() < 0
        or repair.max() > 1
    ):
        raise ValueError("Expected a source-size repair mask in [0,1]")
    if min(prior.changes.shape[:2]) < 12 or np.array_equal(source, guide):
        return prior
    score = fc.risk(source, guide)
    mask = field_local.gate(source, guide, score)
    if repair is not None:
        small = cv.resize(repair.astype(np.float32), mask.shape[::-1], interpolation=cv.INTER_AREA)
        mask = np.maximum(mask, field.blur(cv.dilate(small, None, iterations=4), 1.75))
    if mask.max() == 0:
        return prior
    features, candidates = evidence(fc.grid(source), fc.grid(guide), score)
    return combine(prior, mask, predict(features, candidates, weights()))

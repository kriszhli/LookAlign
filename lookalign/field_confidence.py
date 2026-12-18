"""Estimate whether the registered guide is changing content or just lighting.

The learned score operates on the image pair alone. Rendering uses the original
and a repaired three-channel Lab adjustment. Neither RGB texture nor a segmentation
mask can pass from the network into the output.
"""

from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from . import field

WEIGHTS = Path(__file__).with_name("confidence.npz")


def grid(image):
    h, w = image.shape[:2]
    scale = min(1, 160 / max(h, w))
    if scale == 1:
        return image
    return cv.resize(
        image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv.INTER_AREA
    )


def pool(x, r):
    return cv.blur(x, (2 * r + 1, 2 * r + 1))


def norm(x):
    return np.sqrt((x * x).sum(2))


def features(source, guide):
    """Multiscale local photometry and agreement of intensity, chroma and edges."""
    blur = field.blur
    s, g = (blur(field.lab(v), 0.72) for v in (source, guide))
    a, b = s[..., 0], g[..., 0]
    d = g - s
    ch = norm(d[..., 1:])
    # A cast shadow can have a new edge. Test how the surface changes on both sides.
    log_gain = np.log(
        (blur(guide.astype(np.float32), 1.0) + 12) / (blur(source.astype(np.float32), 1.0) + 12)
    )
    level = log_gain.mean(2)
    cast = log_gain - level[..., None]
    tint = norm(cast)
    chroma_residual = norm(cast - blur(cast, 6))
    maps = [
        a,
        b,
        b - a,
        abs(b - a),
        ch,
        level,
        tint,
        chroma_residual,
        norm(s[..., 1:]),
        norm(g[..., 1:]),
    ]

    def grad(y):
        return cv.merge([cv.Scharr(y, cv.CV_32F, i, 1 - i, scale=1 / 32) for i in (0, 1)])

    sa, gb = grad(a), grad(b)
    da, db = norm(sa), norm(gb)
    # A guide edge that has a nearby counterpart may merely be offset by one pixel.
    new = np.maximum(0, db - cv.dilate(da, None))
    lost = np.maximum(0, da - cv.dilate(db, None))

    def align(x, y):
        xx, yy, xy = ((z).sum(2) for z in (x * x, y * y, x * y))
        cosine = xy / np.sqrt((xx + 1) * (yy + 1))
        for r in (3, 9, 21):
            aa, bb, ab = (pool(z, r) for z in (xx, yy, xy))
            maps.extend(
                [
                    ab / np.sqrt((aa + 0.08) * (bb + 0.08)),
                    pool(cosine, r),
                    np.log1p(aa),
                    np.log1p(bb),
                    np.log1p((aa + bb - 2 * ab).clip(0)),
                ]
            )

    align(sa, gb)
    for x, y in ((s, g), (blur(s, 1.7), blur(g, 1.7))):
        u, v = x - blur(x, 3.8), y - blur(y, 3.8)
        align(u[..., 1:], v[..., 1:])
        align(u[..., :1], v[..., :1])
    for r in (4, 12, 24):
        for x in (a, b, b - a, ch, level, tint):
            mean = pool(x, r)
            sd = np.sqrt((pool(x * x, r) - mean * mean).clip(0))
            maps.extend((mean, sd))
        gain = pool(cast, r)
        maps.extend(
            [
                pool(new, r),
                pool(lost, r),
                pool((new > 4).astype(np.float32), r),
                pool((lost > 4).astype(np.float32), r),
                norm(gain),
                pool(chroma_residual, r),
            ]
        )
        # Relative agreement after a local affine exposure transform.
        av, bv = pool(a, r), pool(b, r)
        va = (pool(a * a, r) - av * av).clip(0)
        vb = (pool(b * b, r) - bv * bv).clip(0)
        co = pool(a * b, r) - av * bv
        maps.extend(
            [
                co / np.sqrt((va + 1) * (vb + 1)),
                np.log1p((vb - co * co / (va + 1)).clip(0)),
                np.log1p((va - co * co / (vb + 1)).clip(0)),
            ]
        )
    # Self-calibration against defocus, grain and widespread changes of light.
    for i in (10, 15, 20, 25, 30, 40, 45, 55, 70):
        maps.append(maps[i] - maps[i].mean())
    return np.stack(maps, axis=2).astype(np.float32, copy=False)


@lru_cache(maxsize=4)
def weights(path=WEIGHTS):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def predict(x, params):
    z = ((x - params["mean"]) * params["inverse"]).clip(-6, 6)
    for i in range(3):
        z = cv.gemm(z, params[f"w{i}"], 1, None, 0) + params[f"b{i}"]
        if i < 2:
            z = z.clip(0)
    return 1 / (1 + np.exp(-z[..., 0].clip(-16, 16)))


def risk(source, guide, params=None):
    s, g = grid(source), grid(guide)
    features_map = features(s, g)
    h, w, n = features_map.shape
    return predict(features_map.reshape(-1, n), weights() if params is None else params).reshape(
        h, w
    )


def gate(score, threshold):
    """Reject spatially supported disagreements, feather across their perimeter."""
    local = field.blur(score, 1.25)
    strong = ((local - threshold) / (1.0 - threshold)).clip(0, 1)
    support = pool(strong, 7)
    seeds = ((support - 0.46) / 0.30).clip(0, 1)
    if seeds.max() == 0:
        return seeds
    neighborhood = cv.dilate(seeds, None, iterations=12)
    extent = cv.dilate(((local - 0.20) / 0.45).clip(0, 1), None, iterations=4)
    return field.blur(neighborhood * extent, 1.65)


def consistent_light(log_gain, mask):
    """Can one change in the illuminant explain the candidate across materials?

    A common direction in log RGB allows both sun and shade, with different
    amounts of coverage. A mostly darkening area warrants extra caution.
    """
    d = log_gain[mask]
    n = np.linalg.norm(d, axis=1)
    use = n > 0.21
    if use.sum() < 16:
        return True
    q = d[use] / n[use, None]
    energy = np.linalg.eigvalsh(q.T @ q / len(q))[-1]
    # A group of new colored highlights on a flat surface can itself
    # approximate a single color direction. Test for *patterned* light
    # with a large channel ratio, without relaxing the dark-shadow check.
    gain = d[use]
    saturated = (gain.max(1) > np.log(3)) & (np.ptp(gain, axis=1) > np.log(2))
    if saturated.mean() > 0.35 and (gain.mean(1) > 0).mean() > 0.85:
        variation = log_gain - field.blur(log_gain, 2)
        if (norm(variation)[mask] > 0.24).mean() > 0.16:
            return False
    return energy >= 0.96 or ((q.mean(1) < 0).mean() >= 0.95 and energy >= 0.86)


def protected_gate(source, guide, score, threshold):
    """Check connected disagreements as units. This variant uses the frozen MLP."""
    anchor = gate(score, threshold)
    if anchor.max() <= 0.08:
        return np.zeros_like(score)
    s, g = (field.blur(grid(x).astype(np.float32), 0.85) for x in (source, guide))
    log_gain = np.log((g + 12) / (s + 12))
    # Connect short gaps between strokes only if their neighborhood is suspicious.
    candidate = field.blur(score, 1.25) > 0.45
    core = cv.morphologyEx(candidate.astype(np.uint8), cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv.connectedComponentsWithStats(core)
    grow = np.zeros_like(score)
    for i in range(1, count):
        x, y, w, h, size = stats[i]
        if size < 24:
            continue
        rect = np.s_[y : y + h, x : x + w]
        active = (labels[rect] == i) & candidate[rect]
        if not active.any() or anchor[rect][active].max() < 0.12:
            continue
        if consistent_light(log_gain[rect], active):
            continue
        grow[rect][labels[rect] == i] = 1
    return field.blur(cv.dilate(grow, None, iterations=4), 1.75)

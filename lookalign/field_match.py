"""Displaced-texture veto for same-scene color and lighting fields.

An edit can legitimately add an edge. Require positive evidence of a better
correspondence elsewhere in the original before overriding a local edit.
"""

import cv2 as cv
import numpy as np

from . import field


def _band(x):
    x = field.blur(x, 0.85) - field.blur(x, 3)
    return x / np.sqrt(12 + x * x)


def _corr(a, b):
    e, f, c = (cv.blur(x, (9, 9)) for x in (a * a, b * b, a * b))
    return c / np.sqrt((e + 0.004) * (f + 0.004))


def _descriptors(a):
    a = np.ascontiguousarray(a)
    patches = np.lib.stride_tricks.sliding_window_view(a, (11, 11))[::2, ::2, ::2, ::2]
    v = patches.reshape(-1, 36).copy()
    v -= v.mean(1, keepdims=True)
    v /= np.sqrt((v * v).sum(1, keepdims=True) + 0.04)
    return v, patches.shape[1]


def _proposals(a, b, local):
    # Query a sparse set of distinctive guide neighborhoods that disagree
    # with the local source. Search a dense bank of original patches.
    h, w = a.shape
    score = (cv.blur(b * b, (11, 11)) * (0.65 - local).clip(0, 0.65))[5:-5:4, 5:-5:4]
    idx = np.flatnonzero(score > 0.028)
    if len(idx) < 4:
        return []
    idx = idx[np.argsort(score.ravel()[idx])[-128:]]
    yi, xi = np.divmod(idx, score.shape[1])
    src, n = _descriptors(a)
    ref, m = _descriptors(b)
    queries = ref[2 * (yi * m + xi)]
    matches = cv.gemm(queries, src, 1.0, None, 0.0, flags=cv.GEMM_2_T)
    nearest = matches.argmax(axis=1)
    sim = matches[np.arange(len(idx)), nearest]
    y, x = np.divmod(nearest, n)
    dx, dy = x - 2 * xi, y - 2 * yi
    # Also vote from non-self guide matches. This rescues faint textures
    # whose contrast is very different between the source and the edit.
    matches = cv.gemm(queries, ref, 1.0, None, 0.0, flags=cv.GEMM_2_T)
    matches = matches.reshape(len(xi), -1, m)
    for j, (cx, cy) in enumerate(zip(2 * xi, 2 * yi, strict=True)):
        matches[j, max(0, cy - 4) : cy + 5, max(0, cx - 4) : cx + 5] = -1
    matches = matches.reshape(len(xi), -1)
    peers = matches.argmax(axis=1)
    py, px = np.divmod(peers, m)
    dx = np.r_[dx, px - 2 * xi]
    dy = np.r_[dy, py - 2 * yi]
    ok = np.r_[sim > 0.68, matches[np.arange(len(idx)), peers] > 0.78] & (dx * dx + dy * dy > 16)
    hist = np.zeros((h + 2, w + 2), np.float32)
    np.add.at(hist, (dy[ok] + h // 2, dx[ok] + w // 2), 1)
    votes = cv.boxFilter(hist, -1, (3, 3), normalize=False)
    result = []
    for _ in range(5):
        j, i = np.unravel_index(votes.argmax(), votes.shape)
        if votes[j, i] < 4:
            break
        good = ok & (np.abs(dx - (i - w // 2)) <= 1) & (np.abs(dy - (j - h // 2)) <= 1)
        if good.any():
            result.append((round(2 * dy[good].mean()), round(2 * dx[good].mean())))
        votes[max(0, j - 3) : j + 4, max(0, i - 3) : i + 4] = 0
    return result


def _suspicion(a, b):
    local = _corr(a, b)
    confidence = np.zeros_like(a)
    h, w = a.shape
    for dy, dx in _proposals(a, b, local):
        moved = cv.warpAffine(a, np.float32([[1, 0, -dx], [0, 1, -dy]]), (w, h))
        score = _corr(moved, b)
        strength = ((score - 0.32) / 0.41).clip(0, 1) * ((score - local - 0.15) / 0.4).clip(0, 1)
        # One accidental matching edge is insufficient. Require an extended
        # cluster corroborating the same displacement.
        cluster = cv.blur(strength, (13, 13))
        if cluster.max() < 0.24:
            continue
        # A repeated architectural feature can match elsewhere. Require the
        # guide to contain corroborating structure in both places. Refine
        # the two-pixel descriptor lattice around its best matching cluster.
        j, i = np.unravel_index(cluster.argmax(), cluster.shape)
        smooth = field.blur(b, 1.0)
        pad = 9
        origin = cv.copyMakeBorder(smooth, pad + 2, pad + 2, pad + 2, pad + 2, cv.BORDER_REPLICATE)
        if not (0 <= i + dx < w and 0 <= j + dy < h):
            continue
        template = origin[j + 2 : j + 3 + 2 * pad, i + 2 : i + 3 + 2 * pad]
        area = origin[j + dy : j + dy + 5 + 2 * pad, i + dx : i + dx + 5 + 2 * pad]
        peak = cv.matchTemplate(area, template, cv.TM_CCOEFF_NORMED)
        if peak.max() < 0.83:
            continue
        oy, ox = np.unravel_index(peak.argmax(), peak.shape)
        mat = np.float32([[1, 0, 2 - dx - ox], [0, 1, 2 - dy - oy]])
        peer = cv.warpAffine(smooth, mat, (w, h))
        aa, ab, bb = [cv.blur(x, (13, 13)) for x in (smooth * smooth, smooth * peer, peer * peer)]
        repeat = ab / np.sqrt((aa + 0.0006) * (bb + 0.0006))
        direct = _corr(cv.warpAffine(a, mat, (w, h)), b)
        strength = ((direct - 0.18) / 0.5).clip(0, 1) * ((direct - local - 0.05) / 0.42).clip(0, 1)
        strength *= ((repeat - 0.86) / 0.11).clip(0, 1)
        consistency = cv.blur(strength, (11, 11))
        if consistency.max() > 0.4:
            confidence = np.maximum(confidence, ((consistency - 0.11) / 0.25).clip(0, 1))
    return confidence


def candidate(source, guide, base):
    """Accept RGB bytes and a Lab field. Never use the guide as output texture."""
    h, w = base.changes.shape[:2]
    if min(h, w) < 24:
        return base
    size = (w, h)

    def preview(v):
        return v if v.shape[:2] == (h, w) else cv.resize(v, size, interpolation=cv.INTER_AREA)

    work = (
        max(24, round(w * min(1.0, 192 / max(w, h)))),
        max(24, round(h * min(1.0, 192 / max(w, h)))),
    )
    a, b = (
        _band(
            cv.cvtColor(cv.resize(v, work, interpolation=cv.INTER_AREA), cv.COLOR_RGB2GRAY).astype(
                np.float32
            )
            * 0.39
        )
        for v in (source, guide)
    )
    bad = _suspicion(a, b)
    if bad.max() < 0.1:
        return base
    bad = cv.dilate(bad, cv.getStructuringElement(cv.MORPH_ELLIPSE, (31, 31)))
    amount = cv.resize(field.blur(bad, 2.0), size)
    support = (1 - cv.resize(cv.dilate(bad, None, iterations=2), size)) ** 4
    sigma = max(8.0, max(h, w) / 15.0)
    raw = field.lab(preview(guide)) - field.lab(preview(source))
    prior = np.median(base.changes[::3, ::3], axis=(0, 1))
    replacement = (field.blur(raw * support[..., None], sigma) + 0.005 * prior) / (
        field.blur(support, sigma)[..., None] + 0.005
    )
    return field.Field(base.changes + amount[..., None] * (replacement - base.changes))

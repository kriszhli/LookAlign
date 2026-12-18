"""Protect coherent cast shadows surrounded by unchanged material."""

import cv2 as cv
import numpy as np

from . import field
from . import field_confidence as fc


def shade(source, guide):
    s, g = (field.blur(fc.grid(x).astype(np.float32), 0.85) for x in (source, guide))
    gain = np.log((g + 12) / (s + 12))
    stable = fc.norm(gain) < 0.14
    low = gain.mean(2) < -0.10
    count, labels, stats, _ = cv.connectedComponentsWithStats(low.astype(np.uint8))
    keep = np.zeros_like(low, dtype=np.float32)
    for i in range(1, count):
        x, y, w, h, size = stats[i]
        if size < 24:
            continue
        area = np.s_[max(0, y - 9) : y + h + 9, max(0, x - 9) : x + w + 9]
        part = labels[area] == i
        if not fc.consistent_light(gain[area], part):
            continue
        mask = part.astype(np.uint8)
        ring = (cv.dilate(mask, None, iterations=8) > 0) & (
            cv.dilate(mask, None, iterations=2) == 0
        )
        if ring.sum() < 24 or stable[area][ring].mean() < 0.6:
            continue
        keep[area][part] = 1
    return field.blur(cv.dilate(keep, None, iterations=3), 1.35)


def gate(source, guide, score, *, anchor=None):
    if anchor is None:
        anchor = fc.protected_gate(source, guide, score, float(fc.weights()["threshold"]))
    if anchor.max() == 0:
        return anchor
    return anchor * (1 - shade(source, guide)).clip(0, 1)

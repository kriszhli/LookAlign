"""Check proposed repairs against correspondence and material evidence."""

import cv2 as cv
import numpy as np

from . import (
    field,
    field_learned,
    field_match,
    field_material,
)


def patch_stage(source, guide, base):
    """Require reliable texture correspondence outside the patch."""
    dual = guarded(source, guide, base)
    if dual is not base:
        size = base.changes.shape[:2][::-1]
        scale = min(1.0, 160 / max(size))
        shape = tuple(max(1, round(v * scale)) for v in size)
        amount = np.linalg.norm(dual.changes - base.changes, axis=2)
        area = cv.resize(amount, shape, interpolation=cv.INTER_AREA) > 2.5
        if not area.any() or area.mean() > 0.22:
            dual = base
        else:

            def band(img):
                y = field.lab(cv.resize(img, shape, interpolation=cv.INTER_AREA))[..., 0]
                return field.blur(y, 0.9) - field.blur(y, 3.2)

            a, b = band(source), band(guide)
            aa, bb, ab = [field.blur(x, 2.4) for x in (a * a, b * b, a * b)]
            corr = ab / np.sqrt((aa + 0.4) * (bb + 0.4))
            inside = np.percentile(corr[area], 35)
            outside = np.percentile(corr[~area], 70)
            if inside > 0.35 or outside - inside < 0.22:
                dual = base
    return dual


def guarded(source, guide, base):
    """Require the learned proposal to agree with independent scene evidence."""
    proposal = field_learned.conservative(source, guide, base)
    if proposal is base:
        return base
    match = field_match.candidate(source, guide, base)
    material = field_material.candidate(source, guide, base)
    d = proposal.changes - base.changes
    evidence = np.zeros(d.shape[:2], np.float32)
    energy = (d * d).sum(2)
    for method in (match, material):
        e = method.changes - base.changes
        # Require the two corrections to agree in direction and have nontrivial size.
        confidence = (d * e).sum(2) / np.sqrt((energy + 9) * ((e * e).sum(2) + 9))
        evidence = np.maximum(evidence, ((confidence - 0.45) / 0.35).clip(0, 1))
    if evidence.max() == 0:
        return base
    scale = max(1, max(evidence.shape) / 160)
    support = field.blur(evidence, 2.0 * scale)
    gate = ((support - 0.12) / 0.44).clip(0, 1)
    gate = field.blur(cv.dilate(gate, None, iterations=round(7 * scale)), 1.8 * scale)
    return field.Field(base.changes + gate[..., None] * d)

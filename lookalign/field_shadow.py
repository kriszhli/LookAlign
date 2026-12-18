"""Preserve cast shadows by checking proposed adjustments against the original surface."""

import cv2 as cv
import numpy as np

from . import field, field_conflict, field_physical


def _evidence(source, guide, shape):
    scale = max(1.0, max(shape) / 160)

    def prepare(x):
        if x.shape[:2] != shape:
            x = cv.resize(x, shape[::-1], interpolation=cv.INTER_AREA)
        x = x.astype(np.float32)
        return field.blur(x, scale), cv.cvtColor(x, cv.COLOR_RGB2GRAY)

    (s, a), (g, b) = map(prepare, (source, guide))
    # Log attenuation in the encoded channels. Floor limits instability in black shadows.
    ratio = np.log((g + 10) / (s + 10))
    offset = ratio.mean(2)
    tint = ratio - offset[..., None]

    # Check if the tonal order of visible source detail survives the lighting change.
    def band(x):
        v = field.blur(x, 0.85 * scale) - field.blur(x, 2.6 * scale)
        return v / np.sqrt(v * v + 36)

    sa, sb = band(a), band(b)
    aa, bb, ab = [field.blur(x, 2.2 * scale) for x in (sa * sa, sb * sb, sa * sb)]
    agree = ab / np.sqrt((aa + 0.01) * (bb + 0.01))
    return offset, tint, agree, aa


def masks(source, guide, base, strict):
    """Get proposed repair components and independent reasons to keep the lighting."""
    h, w = base.changes.shape[:2]
    delta = strict.changes - base.changes
    energy = (delta * delta).sum(2)
    if not (energy > 1).any():
        return {}
    scale = max(1.0, max(h, w) / 160)
    offsets, tint, agree, power = _evidence(source, guide, (h, w))
    # Use connected support including the blend falloff. A hard cut inside a feathered
    # repair would leave a visible fringe around the shadow.
    n, labels, stats, _ = cv.connectedComponentsWithStats((energy > 0).astype(np.uint8))
    result = {}
    for j in range(1, n):
        x, y, rw, rh, area = stats[j]
        if area < 12:
            continue
        pad = round(10 * scale)
        region = np.s_[max(y - pad, 0) : y + rh + pad, max(x - pad, 0) : x + rw + pad]
        part = labels[region] == j
        e = energy[region]
        active = part & (e > max(1, 0.02 * e[part].max()))
        if active.sum() < 10:
            continue
        # A component can enclose discontinuous lighting on the same material.
        # Find pixels whose shadows would actually be lifted by the proposal.
        lift = delta[region][..., 0]
        halo = (cv.dilate(active.astype(np.uint8), None, iterations=round(7 * scale)) > 0) & ~active
        if halo.sum() < 8:
            halo = ~active
        if halo.sum() < 8:
            continue
        shade = offsets[region]
        background = np.percentile(shade[halo], 70)
        depth = np.maximum(0, background - shade)
        proposed = active & (lift > 2) & (depth > 0.08)
        if proposed.sum() < max(8, 0.14 * active.sum()):
            continue
        # Test both absolute color preservation and preservation relative to local white balance.
        cast = tint[region]
        reference = np.median(cast[halo], axis=0)
        hue = np.sqrt(np.minimum((cast**2).mean(2), ((cast - reference) ** 2).mean(2)))
        plausible = hue < 0.065 + 0.16 * depth.clip(0, 1.5)
        texture = agree[region]
        textured = power[region] > 0.075
        same = (texture > 0.40) & textured
        useful = proposed & textured
        color = plausible[proposed].mean() >= 0.66
        detail = useful.sum() >= max(8, proposed.sum() * 0.20) and same[useful].mean() > 0.60
        if color or detail:
            result[j] = (region, part, bool(color), bool(detail))
    return result


def preserve_shadow(source, guide, base, strict, *, require_texture=False):
    out = None
    for region, part, _, detail in masks(source, guide, base, strict).values():
        if require_texture and not detail:
            continue
        if out is None:
            out = strict.changes.copy()
        out[region][part] = base.changes[region][part]
    return strict if out is None else field.Field(out)


def candidate(source, guide, base, strict):
    physical = field_physical.candidate(source, guide, base, strict)
    if physical is base:
        return base
    return preserve_shadow(source, guide, base, strict)


def structural(source, guide, prior):
    proposed = field_conflict.candidate(source, guide, prior)
    return candidate(source, guide, prior, proposed)


def staged(source, guide, base, patch, strict):
    """Separate the evidence required to veto a patch from a contour interpolation."""
    from . import field_cross

    # A patch already has two independent appearance checks. Overrule that
    # evidence only for visible source detail or a repeated attenuation.
    first = field_physical.candidate(source, guide, base, patch)
    if first is not base:
        first = preserve_shadow(source, guide, base, first, require_texture=True)
    if first is patch:
        second = strict
    else:
        second = field_cross.candidate(source, guide, first)
    # The contour proposal predicts the contents of an apparent hole.
    # Its shape can cut across real shading, so also check local color.
    return candidate(source, guide, first, second)


def fit(source, guide, base):
    """Check local repairs against shadows and original scene structure."""
    from . import field_cross, rejection

    patch = rejection.patch_stage(source, guide, base)
    strict = field_cross.candidate(source, guide, patch)
    stage = staged(source, guide, base, patch, strict)
    return structural(source, guide, stage)

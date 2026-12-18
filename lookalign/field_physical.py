"""Identify shadow colors that recur under a shared illuminant."""

import cv2 as cv
import numpy as np

from . import field


def _supported_shadow(log_gain, core, outside):
    """Test the direction and spread of gain vectors in the disputed area."""
    samples = log_gain[core]
    axis = np.median(samples, axis=0)
    red, green, blue = axis
    # A sunlit surface moving into skylight loses more red than blue. Allow
    # slight departures of green from the interval due to clipping and noise.
    if not (red < blue < 0 and red - 0.02 < green < blue + 0.02 and green < 0):
        return False

    # A multiplicative color change has a common direction in log RGB.
    # Partial coverage can vary its strength across a penumbra. Limit both
    # the spread in exposure and the error perpendicular to this direction.
    exposure = -axis.mean()
    spread = np.median(np.linalg.norm(samples - axis, axis=1))
    if np.hypot(spread, samples.mean(axis=1).std()) > 0.5 * exposure:
        return False
    strength = ((samples @ axis) / (axis @ axis + 1e-8)).clip(0)
    residual = samples - strength[:, None] * axis
    if np.percentile(np.linalg.norm(residual, axis=1), 85) > 0.10:
        return False

    # Require at least 0.5% of the surrounding photo to exhibit the same
    # three-channel attenuation independently of the proposed correction.
    distance = np.linalg.norm(log_gain[outside] - axis, axis=1)
    return np.mean(distance < 0.12) >= 0.005


def candidate(source, guide, base, strict):
    """Return one of the existing fields without resampling or changing either."""
    if strict is base:
        return base
    h, w = base.changes.shape[:2]
    scale = min(1.0, 160 / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    amount = np.linalg.norm(strict.changes - base.changes, axis=2)
    amount = cv.resize(amount, size, interpolation=cv.INTER_AREA)
    core = amount > max(2.0, 0.35 * amount.max())
    outside = amount < 0.7
    if core.sum() < 16 or outside.sum() < 64:
        return strict

    def log_preview(image):
        small = cv.resize(image, size, interpolation=cv.INTER_AREA).astype(np.float32)
        # A code-value floor limits the influence of near-black sensor noise.
        return np.log(field.blur(small, 1.2) + 16)

    gain = log_preview(guide) - log_preview(source)
    return base if _supported_shadow(gain, core, outside) else strict

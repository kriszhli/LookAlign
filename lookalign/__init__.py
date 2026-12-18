"""LookAlign color and illumination transfer."""

from .field import Field, fit

__all__ = ["Field", "fit", "transfer"]


def transfer(source, guide, *, strength=1.0, repair=None, protect=None):
    """Return sRGB pixels with the aligned guide's lighting and source geometry."""
    return fit(source, guide, repair=repair).apply(source, strength, protect)

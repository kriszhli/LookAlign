"""Transfer color and illumination between registered photographs."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageOps

from . import transfer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original photograph")
    parser.add_argument("guide", type=Path, help="Aligned guide at the same resolution")
    parser.add_argument("output", type=Path, help="New sRGB PNG")
    parser.add_argument("--strength", type=float, default=1, help="Transfer strength from 0 to 1")
    parser.add_argument("--repair", type=Path, help="White adds areas for lighting reconstruction")
    parser.add_argument("--protect", type=Path, help="White preserves the original pixels")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("Output must be a .png file")
    if not 0 <= args.strength <= 1:
        parser.error("Strength must be between 0 and 1")
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))

    def load(path, *, mask=False):
        if path is None:
            return None
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original)
            if mask:
                return np.asarray(image.convert("L"), np.float32) / 255
            profile = image.info.get("icc_profile")
            if profile:
                image = ImageCms.profileToProfile(
                    image, ImageCms.ImageCmsProfile(BytesIO(profile)), srgb, outputMode="RGB"
                )
            return np.asarray(image.convert("RGB"))

    try:
        if args.output.exists():
            parser.error(f"Output already exists: {args.output}")
        output = transfer(
            load(args.source),
            load(args.guide),
            strength=args.strength,
            repair=load(args.repair, mask=True),
            protect=load(args.protect, mask=True),
        )
        with args.output.open("xb") as stream:
            Image.fromarray(output).save(stream, format="PNG", icc_profile=srgb.tobytes())
    except (OSError, ValueError, ImageCms.PyCMSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

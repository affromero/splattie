"""Read picture files upright and with all their tones."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import numpy as np
from klogr import get_logger
from PIL import Image, ImageOps

logger = get_logger()


def read_picture(source: Path | BinaryIO, mode: str = "RGB") -> Image.Image:
    """Decode a picture upright and with all its tones.

    Phones store photos sideways and note the rotation in the EXIF data, which Pillow leaves to its caller. It also
    turns nearly every tone of a 16-bit gray picture into white.
    """
    picture = Image.open(source)
    picture.load()
    try:
        # In place, Pillow turns the picture before it writes the EXIF data again, which some photos do not survive.
        ImageOps.exif_transpose(picture, in_place=True)
    except Exception:
        logger.warning("Pillow cannot read the EXIF data of a picture or write it again.")
    if picture.mode.startswith("I;16"):
        picture = Image.fromarray((np.asarray(picture) >> 8).astype(np.uint8))
    return picture.convert(mode)

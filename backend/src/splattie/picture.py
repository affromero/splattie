"""Read picture files the way a browser shows them."""

from __future__ import annotations

import struct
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
        picture = ImageOps.exif_transpose(picture)
    except (struct.error, SyntaxError, TypeError, ValueError) as exc:
        logger.warning(f"The EXIF data of a picture is damaged, so it stays as it is stored: {exc}")
    if picture.mode.startswith("I;16"):
        picture = Image.fromarray((np.asarray(picture) >> 8).astype(np.uint8))
    return picture.convert(mode)

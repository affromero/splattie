"""Read uploaded pictures in memory. Nothing here writes to disk."""

from __future__ import annotations

from fastapi import HTTPException, UploadFile
from PIL import Image

from splattie.picture import read_picture


def open_picture(upload: UploadFile, mode: str = "RGB") -> Image.Image:
    """Decode an uploaded picture. A file that Pillow cannot read is the client's mistake, so it answers 400.

    Pillow raises errors of many types for damaged files, even AttributeError and TypeError.
    """
    try:
        return read_picture(upload.file, mode)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Splattie cannot read this file as a picture.") from exc

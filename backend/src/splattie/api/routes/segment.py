"""Segmentation endpoint (server-side fallback for SAM 3)."""

from __future__ import annotations

import base64
import io

import numpy as np
from fastapi import APIRouter, UploadFile
from PIL import Image

from splattie.api.picture import open_picture
from splattie.segmentation.sam3 import segment_head
from splattie.types import SegmentationResult

router = APIRouter()


@router.post("/segment")
async def segment(image: UploadFile) -> SegmentationResult:
    """Segment the head from an uploaded photo. Both pictures travel in the answer, so the server keeps nothing."""
    photo = np.array(open_picture(image))
    mask = segment_head(photo)

    overlay = photo.copy()
    overlay[~mask] = (overlay[~mask] * 0.3).astype(np.uint8)

    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    bbox = (int(cols[0]), int(rows[0]), int(cols[-1] - cols[0]), int(rows[-1] - rows[0]))

    return SegmentationResult(
        mask_url=_png_data_url(Image.fromarray((mask * 255).astype(np.uint8))),
        preview_url=_png_data_url(Image.fromarray(overlay)),
        bbox=bbox,
    )


def _png_data_url(picture: Image.Image) -> str:
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"

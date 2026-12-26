"""Generation endpoints for uploaded pictures."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncGenerator, Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Annotated, TypeVar

import numpy as np
from fastapi import APIRouter, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from klogr import get_logger
from PIL import Image

from splattie.api.picture import open_picture
from splattie.methods.base import AssetGenerationMethod, UnsuitablePhotoError
from splattie.methods.registry import registry
from splattie.types import AssetType, ReconstructBackend

logger = get_logger()
router = APIRouter()
T = TypeVar("T")

# The methods share models, GPU memory and the working directory of the process, so they all run in this one thread.
_generation_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="generation")

# Module-level so FastAPI resolves it via get_type_hints (a `Query(...)` written
# directly in the signature becomes an unresolvable string under
# `from __future__ import annotations`).
AssetTypeQuery = Annotated[AssetType, Query(alias="assetType")]
BackendQuery = Annotated[ReconstructBackend | None, Query(alias="backend")]


def _method_for(asset_type: AssetType, backend: ReconstructBackend | None) -> AssetGenerationMethod:
    """Resolve the method for a category, honoring a per-request reconstruction backend.

    Only the quadruped pipeline currently offers the TripoSplat/TRELLIS choice; a non-None backend
    returns a fresh instance of the same method configured with it. Constructing from the resolved
    singleton's class (rather than importing the concrete method) keeps this route decoupled from a
    specific method and avoids perturbing registration order. Other categories reuse the singleton.
    """
    method = registry.for_asset_type(asset_type)
    if backend is not None and asset_type is AssetType.quadruped_mammal:
        return type(method)(backend=backend)
    return method


def _attempt(work: Callable[[], T]) -> T:
    """Turn a failure into an answer that web pages can read. Only a problem with the photo is spelled out.

    The logger keeps the variables of its caller. If the error were one of them, the photo and the GPU memory of the
    failed generation would stay allocated, so the error that gets logged has no name here.
    """
    try:
        return work()
    except UnsuitablePhotoError as exc:
        code, reason = 422, str(exc)
    except Exception:
        logger.exception("The generation failed.")
        code, reason = 500, "The server could not make this asset. Its log shows why."
    raise HTTPException(status_code=code, detail=reason)


async def _in_generation_thread(work: Callable[[], T]) -> T:
    """Wait for ``work`` and let the server answer other requests meanwhile."""
    return await asyncio.get_running_loop().run_in_executor(_generation_thread, _attempt, work)


async def wait_for_generation() -> None:
    """Return when no generation runs, not even one whose visitor has left."""
    await _in_generation_thread(lambda: None)


def _generate(method: AssetGenerationMethod, photo: Image.Image, cutout: Image.Image | None) -> Mapping[str, object]:
    """Make the asset and describe it. Without a cutout the whole photo counts."""
    image = np.array(photo)
    mask = np.ones(image.shape[:2], dtype=np.bool_) if cutout is None else np.array(cutout) > 127
    start = time.monotonic()
    result = method.generate(image, mask)
    return {**result.model_dump(by_alias=True), "inferenceSeconds": round(time.monotonic() - start, 2)}


@router.post("/generate")
async def generate(
    image: UploadFile,
    mask: UploadFile,
    asset_type: AssetTypeQuery = AssetType.head,
    backend: BackendQuery = None,
) -> StreamingResponse:
    """Generate a 3DGS asset from a photo and its mask. Returns an SSE stream.

    The stream ends with the event ``complete`` or ``error``. The query parameters are those of
    ``/generate-from-upload``.
    """
    photo = await run_in_threadpool(open_picture, image)
    cutout = await run_in_threadpool(open_picture, mask, "L")
    if cutout.size != photo.size:
        raise HTTPException(status_code=400, detail="The mask must have the size of the photo.")
    return StreamingResponse(_generation_stream(photo, cutout, asset_type, backend), media_type="text/event-stream")


@router.post("/generate-from-upload")
async def generate_from_upload(
    image: UploadFile,
    asset_type: AssetTypeQuery = AssetType.head,
    backend: BackendQuery = None,
) -> JSONResponse:
    """Generate a 3DGS asset directly from an uploaded image. Returns JSON.

    ``?assetType=<head|body|object|quadruped_mammal>`` selects the asset *category*; the registry
    resolves the method behind it. ``?backend=<triposplat|trellis>`` optionally selects the quadruped
    reconstruction backend (ignored by the other categories).
    """
    photo = await run_in_threadpool(open_picture, image)
    method = _method_for(asset_type, backend)
    await _in_generation_thread(method.load)
    return JSONResponse(await _in_generation_thread(partial(_generate, method, photo, None)))


async def _generation_stream(
    photo: Image.Image,
    cutout: Image.Image,
    asset_type: AssetType,
    backend: ReconstructBackend | None,
) -> AsyncGenerator[str, None]:
    yield _sse("progress", {"stage": "loading_model", "pct": 10})
    method = _method_for(asset_type, backend)
    try:
        await _in_generation_thread(method.load)
        yield _sse("progress", {"stage": "generating", "pct": 50})
        asset = await _in_generation_thread(partial(_generate, method, photo, cutout))
    except HTTPException as exc:
        yield _sse("error", {"detail": exc.detail})
        return
    yield _sse("progress", {"stage": "done", "pct": 100})
    yield _sse("complete", asset)


def _sse(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"

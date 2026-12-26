"""FastAPI application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from splattie.api.routes import generate, health, models, segment, stats
from splattie.methods.gnm_bound.method import GNMBoundHeadMethod
from splattie.methods.lam.method import LAMMethod
from splattie.methods.lhm.method import LHMMethod
from splattie.methods.object.method import ObjectRigMethod
from splattie.methods.quadruped_mammal.method import QuadrupedMammalMethod
from splattie.storage.local import get_storage_path, remove_abandoned_work

# Keep explicit references so method modules are imported and registry decorators run.
# LAMMethod makes the heads. GNMBoundHeadMethod does not read the photo, so the API only lists it.
_REGISTERED_METHOD_CLASSES = (
    GNMBoundHeadMethod,
    LAMMethod,
    LHMMethod,
    ObjectRigMethod,
    QuadrupedMammalMethod,
)


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    remove_abandoned_work()
    yield
    await generate.wait_for_generation()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Splattie API",
        description="Generates rigged 3D Gaussian assets",
        version="0.4.0",
        lifespan=_lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(segment.router)
    app.include_router(generate.router)
    app.include_router(models.router)
    app.include_router(stats.router)

    @app.get("/storage/{model_id}/{filename}")
    async def serve_storage(model_id: str, filename: str) -> FileResponse:
        """Serve finished .splattie bundles. Photos and working files are never served."""
        path = get_storage_path(model_id, filename)
        if path is None:
            raise HTTPException(status_code=404)
        return FileResponse(path)

    return app

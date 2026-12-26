"""Shared test fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from splattie.api.app import create_app
from splattie.storage import local


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Give the test a data folder of its own."""
    folder = tmp_path / "data"
    monkeypatch.setattr(local, "GENERATION_DIR", folder / "generations")
    monkeypatch.setattr(local, "WORK_DIR", folder / "work")
    return folder


@pytest.fixture
async def client() -> AsyncClient:
    """Create an async test client for the FastAPI app."""
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac

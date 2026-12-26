"""How the server behaves while it generates."""

from __future__ import annotations

import asyncio
import io
import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from httpx import AsyncClient
from PIL import Image

from splattie.api.routes import stats as stats_routes
from splattie.methods.base import UnsuitablePhotoError
from splattie.methods.registry import registry
from splattie.storage.local import generation_folder
from splattie.types import AssetType, GenerationResult

pytestmark = pytest.mark.usefixtures("data")


class _Method:
    """Stands in for a GPU method. ``work`` runs where the model would."""

    def __init__(self, work: Callable[[], None]) -> None:
        self._work = work

    def load(self) -> None:
        """Nothing to load."""

    def generate(self, _image: np.ndarray, _mask: np.ndarray) -> GenerationResult:
        with generation_folder() as (model_id, folder):
            self._work()
            (folder / f"{model_id}.splattie").write_text("new bundle")
        url = f"/storage/{model_id}/{model_id}.splattie"
        return GenerationResult(
            model_id=model_id, splattie_url=url, splattie_size_bytes=10, num_gaussians=1, method_id="test"
        )


def _use(monkeypatch: pytest.MonkeyPatch, work: Callable[[], None]) -> None:
    monkeypatch.setattr(registry, "for_asset_type", lambda _asset_type: _Method(work))


def _photo() -> dict[str, tuple[str, bytes, str]]:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 30, 30)).save(buffer, format="PNG")
    return {"image": ("photo.png", buffer.getvalue(), "image/png")}


async def test_the_server_answers_while_it_generates(
    client: AsyncClient, data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The vendored pipelines change the working directory of the whole process, so the paths must not depend on it."""
    vendor = tmp_path / "vendor"
    vendor.mkdir()
    running, answered = threading.Event(), threading.Event()

    def work() -> None:
        previous = Path.cwd()
        os.chdir(vendor)
        try:
            running.set()
            assert answered.wait(10), "the server gave no answer while it generated"
        finally:
            os.chdir(previous)

    _use(monkeypatch, work)
    monkeypatch.setattr(stats_routes, "START_DIR", tmp_path)
    monkeypatch.setattr(stats_routes, "_store", None)
    monkeypatch.delenv("STATS_DB_PATH", raising=False)
    finished = data / "generations/m1/m1.splattie"
    finished.parent.mkdir(parents=True)
    finished.write_text("older bundle")

    generation = asyncio.create_task(client.post("/generate-from-upload", files=_photo()))
    assert await asyncio.to_thread(running.wait, 10)
    assert (await client.get("/health")).status_code == 200
    assert (await client.get("/storage/m1/m1.splattie")).text == "older bundle"
    assert (await client.post("/track", content="{}")).status_code == 204
    assert (await client.post("/segment", files=_photo())).status_code == 200
    assert not generation.done()
    answered.set()

    response = await generation
    assert response.status_code == 200
    assert (await client.get(response.json()["splattieUrl"])).text == "new bundle"
    assert (data / "stats.db").exists()
    assert list(vendor.iterdir()) == []


async def test_generations_wait_for_each_other(client: AsyncClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """The methods share models, GPU memory and the working directory, so only one may run."""
    running: list[int] = []
    side_by_side: list[int] = []

    def work() -> None:
        running.append(1)
        time.sleep(0.05)
        side_by_side.append(len(running))
        running.pop()

    _use(monkeypatch, work)
    answers = await asyncio.gather(
        *(
            client.post("/generate-from-upload", params={"assetType": asset_type}, files=_photo())
            for asset_type in AssetType
        )
    )
    assert [answer.status_code for answer in answers] == [200] * len(AssetType)
    assert side_by_side == [1] * len(AssetType)


@pytest.mark.parametrize(
    ("error", "code", "reason"),
    [
        (UnsuitablePhotoError("Splattie found no face in this photo."), 422, "Splattie found no face in this photo."),
        (RuntimeError("no weights in /srv/private"), 500, "The server could not make this asset. Its log shows why."),
    ],
    ids=["photo", "server"],
)
async def test_a_failed_generation_tells_the_web_page_why(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch, error: Exception, code: int, reason: str
) -> None:
    def fail() -> None:
        raise error

    _use(monkeypatch, fail)
    page = {"Origin": "https://splattie.example"}
    answer = await client.post("/generate-from-upload", files=_photo(), headers=page)
    assert answer.status_code == code
    assert answer.json() == {"detail": reason}
    assert answer.headers["access-control-allow-origin"] in {"*", page["Origin"]}

    photo_and_mask = {**_photo(), "mask": _photo()["image"]}
    stream = (await client.post("/generate", files=photo_and_mask, headers=page)).text
    *_, last = stream.strip().split("\n\n")
    event, data = last.split("\n")
    assert event == "event: error"
    assert json.loads(data.removeprefix("data: ")) == {"detail": reason}

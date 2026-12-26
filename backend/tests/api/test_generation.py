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

import pytest
from httpx import AsyncClient
from PIL import ExifTags, Image

from splattie.api.routes import stats as stats_routes
from splattie.methods.base import UnsuitablePhotoError
from splattie.methods.registry import registry
from splattie.types import AssetType
from tests.stand_in import StandInMethod

pytestmark = pytest.mark.usefixtures("data")


def _use(monkeypatch: pytest.MonkeyPatch, work: Callable[[], None]) -> None:
    monkeypatch.setattr(registry, "for_asset_type", lambda _asset_type: StandInMethod(work))


def _photo(width: int = 8, height: int = 8, orientation: int = 1) -> tuple[str, bytes, str]:
    buffer = io.BytesIO()
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = orientation
    Image.new("RGB", (width, height), (200, 30, 30)).save(buffer, format="PNG", exif=exif)
    return "photo.png", buffer.getvalue(), "image/png"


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

    generation = asyncio.create_task(client.post("/generate-from-upload", files={"image": _photo()}))
    assert await asyncio.to_thread(running.wait, 10)
    assert (await client.get("/health")).status_code == 200
    assert (await client.get("/storage/m1/m1.splattie")).text == "older bundle"
    assert (await client.post("/track", content="{}")).status_code == 204
    assert (await client.post("/segment", files={"image": _photo()})).status_code == 200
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
            client.post("/generate-from-upload", params={"assetType": asset_type}, files={"image": _photo()})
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
    answer = await client.post("/generate-from-upload", files={"image": _photo()}, headers=page)
    assert answer.status_code == code
    assert answer.json() == {"detail": reason}
    assert answer.headers["access-control-allow-origin"] in {"*", page["Origin"]}

    photo_and_mask = {"image": _photo(), "mask": _photo()}
    stream = (await client.post("/generate", files=photo_and_mask, headers=page)).text
    *_, last = stream.strip().split("\n\n")
    event, data = last.split("\n")
    assert event == "event: error"
    assert json.loads(data.removeprefix("data: ")) == {"detail": reason}


async def test_a_mask_fits_the_photo_as_the_browser_shows_it(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The phone stored this portrait sideways. The browser turns it, so its mask is upright."""
    method = StandInMethod()
    monkeypatch.setattr(registry, "for_asset_type", lambda _asset_type: method)
    files = {"image": _photo(width=8, height=4, orientation=6), "mask": _photo(width=4, height=8)}
    answer = await client.post("/generate", files=files)
    assert answer.status_code == 200
    ((seen_photo, seen_mask),) = method.seen
    assert seen_photo.shape == (8, 4, 3)
    assert seen_mask.shape == (8, 4)

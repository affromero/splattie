"""API endpoint tests."""

from __future__ import annotations

import base64
import io
import tomllib
from pathlib import Path

import pytest
from httpx import AsyncClient
from PIL import Image

from splattie.api.app import create_app
from tests.gpu import GPU_TEST_SKIP_REASON, gpu_tests_enabled

# A committed demo portrait — LAM's FLAME tracking needs a real face.
_FACE_IMAGE = Path(__file__).resolve().parents[3] / "apps" / "web" / "public" / "demos" / "heads" / "h1.jpg"


def _face_png_bytes() -> io.BytesIO:
    buf = io.BytesIO()
    Image.open(_FACE_IMAGE).convert("RGB").save(buf, format="PNG")
    buf.seek(0)
    return buf


def _picture_from(data_url: str) -> Image.Image:
    prefix, encoded = data_url.split(",", 1)
    assert prefix == "data:image/png;base64"
    return Image.open(io.BytesIO(base64.b64decode(encoded)))


async def test_health(client: AsyncClient) -> None:
    response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "lam" in data["methodsLoaded"]
    assert isinstance(data["gpu"], dict)
    assert "available" in data["gpu"]
    assert "modelLoaded" in data["gpu"]


def test_api_reports_the_released_version() -> None:
    project = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())["project"]
    assert create_app().openapi()["info"]["version"] == project["version"]


@pytest.fixture
def storage(data: Path) -> Path:
    """Fill the data folder with one finished bundle, photos beside it as older versions left them, and private files."""
    for name, content in {
        "generations/m1/m1.splattie": "bundle",
        "generations/m1/input.png": "private photo",
        "uploads/u1/original.png": "private photo",
        "uploads/u1/u1.splattie": "private photo",
        "work/w1/w1.splattie": "private, still in progress",
        "stats.db": "private",
        "...splattie": "private",
    }.items():
        path = data / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return data


@pytest.mark.usefixtures("storage")
async def test_storage_serves_a_finished_bundle(client: AsyncClient) -> None:
    assert (await client.get("/storage/m1/m1.splattie")).text == "bundle"


@pytest.mark.usefixtures("storage")
@pytest.mark.parametrize(
    "path",
    [
        "/storage/m1/input.png",
        "/storage/u1/original.png",
        "/storage/u1/u1.splattie",
        "/storage/w1/w1.splattie",
        "/storage/nope/nope.splattie",
        "/storage/m1/nope.splattie",
        "/storage/m1/%00",
        "/storage/%2e%2e/stats.db",
        "/storage/%2e%2e/generations",
        "/storage/m1/%2e%2e",
        "/storage/%2e%2e/%2e%2e.splattie",
        "/storage/%00/%00.splattie",
        pytest.param(f"/storage/{'a' * 256}/{'a' * 256}.splattie", id="name too long"),
    ],
)
async def test_storage_answers_404_for_everything_else(client: AsyncClient, path: str) -> None:
    response = await client.get(path)
    assert response.status_code == 404
    assert "private" not in response.text


@pytest.mark.parametrize("target", ["stats.db", "generations-old"])
async def test_storage_never_follows_a_link_out_of_its_folder(client: AsyncClient, storage: Path, target: str) -> None:
    (storage / target).write_text("private")
    (storage / "generations/m2").mkdir()
    (storage / "generations/m2/m2.splattie").symlink_to(storage / target)
    assert (await client.get("/storage/m2/m2.splattie")).status_code == 404


async def test_models(client: AsyncClient) -> None:
    response = await client.get("/models")
    assert response.status_code == 200
    data = response.json()
    assert data["default"] == "lam"
    by_id = {m["id"]: m for m in data["methods"]}
    assert by_id["gnm-bound-3dgs"]["assetType"] == "head"
    assert by_id["lam"]["assetType"] == "head"
    assert by_id["lhm"]["assetType"] == "body"


@pytest.mark.parametrize(
    ("mode", "color", "expected_rgb"),
    [
        ("RGB", (120, 80, 40), (120, 80, 40)),
        ("RGBA", (120, 80, 40, 100), (120, 80, 40)),
        ("L", 100, (100, 100, 100)),
        ("P", 1, (120, 80, 40)),
    ],
)
async def test_segmentation_preserves_colors_and_returns_masked_pngs(
    client: AsyncClient,
    mode: str,
    color: int | tuple[int, ...],
    expected_rgb: tuple[int, int, int],
) -> None:
    img = Image.new(mode, (200, 200), color)
    if mode == "P":
        img.putpalette([0, 0, 0, 120, 80, 40] + [0] * 762)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    response = await client.post(
        "/segment",
        files={"image": ("test.png", buf, "image/png")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["bbox"] == [50, 50, 100, 100]

    with _picture_from(data["maskUrl"]) as mask:
        assert mask.format == "PNG"
        assert mask.size == (200, 200)
        assert mask.getpixel((100, 100)) == 255
        assert mask.getpixel((0, 0)) == 0

    with _picture_from(data["previewUrl"]) as preview:
        assert preview.format == "PNG"
        assert preview.size == (200, 200)
        assert preview.getpixel((100, 100)) == expected_rgb
        assert preview.getpixel((0, 0)) == tuple(int(value * 0.3) for value in expected_rgb)


async def test_generate_from_upload_propagates_load_failure(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No silent fallback at the API layer: a model-load failure surfaces as an error.

    Forces the model load to fail so it runs on any machine, proving
    /generate-from-upload does not serve a demo bundle when the model can't load.
    """
    import splattie.methods.lam.method as lam_method

    def _boom() -> None:
        msg = "simulated model-load failure (no GPU)"
        raise RuntimeError(msg)

    monkeypatch.setattr(lam_method, "_load_model", _boom)

    img = Image.new("RGB", (200, 200), (128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    response = await client.post("/generate-from-upload", files={"image": ("test.png", buf, "image/png")})
    assert response.status_code == 500
    assert "splattieUrl" not in response.json()


@pytest.mark.skipif(not gpu_tests_enabled(), reason=GPU_TEST_SKIP_REASON)
@pytest.mark.skipif(not _FACE_IMAGE.exists(), reason="demo portrait not present")
async def test_generate_from_upload_produces_bundle(client: AsyncClient) -> None:
    response = await client.post(
        "/generate-from-upload",
        files={"image": ("face.png", _face_png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    data = response.json()
    assert "modelId" in data
    assert data["splattieUrl"].endswith(".splattie")


@pytest.mark.skipif(not gpu_tests_enabled(), reason=GPU_TEST_SKIP_REASON)
@pytest.mark.skipif(not _FACE_IMAGE.exists(), reason="demo portrait not present")
async def test_generate(client: AsyncClient) -> None:
    seg_response = await client.post(
        "/segment",
        files={"image": ("face.png", _face_png_bytes(), "image/png")},
    )
    mask = io.BytesIO()
    _picture_from(seg_response.json()["maskUrl"]).save(mask, format="PNG")

    gen_response = await client.post(
        "/generate",
        files={
            "image": ("face.png", _face_png_bytes(), "image/png"),
            "mask": ("mask.png", mask.getvalue(), "image/png"),
        },
    )
    assert gen_response.status_code == 200

    text = gen_response.text
    assert "event: progress" in text
    assert "event: complete" in text
    assert '"modelId"' in text
    assert '"splattieUrl"' in text

"""The promise on /create: a photo is deleted when its generation ends, and the server never hands it out."""

from __future__ import annotations

import asyncio
import errno
import fcntl
import gc
import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import threading
import time
import weakref
import zipfile
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

import splattie.methods.lam.method as lam_method
import splattie.methods.lhm.method as body_method
import splattie.methods.object.method as object_method
import splattie.methods.quadruped_mammal.method as quadruped_method
from splattie.api.app import create_app
from splattie.methods.base import UnsuitablePhotoError
from splattie.storage import local
from splattie.types import AssetType, GenerationResult

pytestmark = pytest.mark.usefixtures("data")

Stage = Callable[[Path], None]


def _files(folder: Path) -> list[str]:
    """List every file and link, except the empty lock file of the work area."""
    names = (str(path.relative_to(folder)) for path in folder.rglob("*") if not path.is_dir())
    return sorted(name for name in names if name != "work/.lock")


def _picture(picture: Image.Image | None = None) -> tuple[str, bytes, str]:
    buffer = io.BytesIO()
    (picture or Image.new("RGB", (64, 64), (200, 30, 30))).save(buffer, format="PNG")
    return "photo.png", buffer.getvalue(), "image/png"


def _damaged_texture() -> bytes:
    """Build a DDS picture in a format that Pillow does not know. It answers with a RuntimeError of its own."""
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, format="DDS")
    content = bytearray(buffer.getvalue())
    content[80:88] = (4).to_bytes(4, "little") + b"XXXX"
    return bytes(content)


def _damaged_scan() -> bytes:
    """Build a TIFF picture that names a fraction as the place of its pixels. Pillow answers with a TypeError."""
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, format="TIFF")
    place, damaged = (struct.pack("<HHL", 273, kind, 1) for kind in (4, 11))
    assert buffer.getvalue().count(place) == 1
    return buffer.getvalue().replace(place, damaged)


def _client() -> AsyncClient:
    transport = ASGITransport(app=create_app(), raise_app_exceptions=False)
    return AsyncClient(transport=transport, base_url="http://test")


def _restart() -> None:
    async def start_and_stop() -> None:
        app = create_app()
        async with app.router.lifespan_context(app):
            pass

    asyncio.run(start_and_stop())


def _install_modules(monkeypatch: pytest.MonkeyPatch, modules: Mapping[str, Mapping[str, object]]) -> None:
    for name, members in modules.items():
        module = ModuleType(name)
        vars(module).update(members)
        monkeypatch.setitem(sys.modules, name, module)


class _FaceTracker:
    """Stands in for LAM's shared tracker. It writes crops, masks and landmarks of the face into its three folders."""

    output_preprocess = output_tracking = output_export = ""

    def __init__(self, failing_step: str = "") -> None:
        self._failing_step = failing_step
        self.photo = b""
        self.crops: list[Path] = []

    def vgghead_encoder(self, *_frame: object) -> None:
        if self._failing_step == "detector":
            msg = "out of GPU memory"
            raise RuntimeError(msg)

    def preprocess(self, photo: str) -> int:
        self.photo = Path(photo).read_bytes()
        for folder in (self.output_preprocess, self.output_tracking, self.output_export):
            self.crops.append(Path(folder) / "input" / "00000.png")
            self.crops[-1].parent.mkdir(parents=True)
            self.crops[-1].write_bytes(self.photo)
        try:
            self.vgghead_encoder(self.photo, 0)
        except RuntimeError:
            return 1
        if self._failing_step == "landmarks":
            raise UnboundLocalError
        return int(self._failing_step == "preprocess")

    def optimize(self) -> int:
        return int(self._failing_step == "optimize")

    def export(self) -> tuple[int, str]:
        return 0, self.output_export


def _stand_in_for_lam(monkeypatch: pytest.MonkeyPatch, vendor: Path, tracker: _FaceTracker) -> None:
    """Replace the network of LAM. It answers with one splat."""

    def save_ply(path: str, **_kwargs: object) -> None:
        Path(path).write_bytes(b"ply\nelement vertex 1\nend_header\n")

    network = MagicMock()
    network.renderer.get_query_points.return_value = None, None
    network.forward_latent_points.return_value = None, MagicMock()
    network.renderer.forward_gs.return_value = [SimpleNamespace(save_ply=save_ply)], None, None, None
    config = SimpleNamespace(dataset=SimpleNamespace(source_image_res=512))
    head_utils = {"preprocess_image": lambda *_, **__: (MagicMock(), None, None, MagicMock())}
    _install_modules(
        monkeypatch,
        {
            "torch": {"float32": None, "no_grad": nullcontext, "zeros": lambda *_, **__: None},
            "einops": {"rearrange": lambda *_, **__: None},
            "lam": {},
            "lam.runners": {},
            "lam.runners.infer": {},
            "lam.runners.infer.head_utils": head_utils,
        },
    )
    monkeypatch.syspath_prepend(vendor)
    monkeypatch.setattr(lam_method, "VENDOR_LAM", vendor)
    monkeypatch.setattr(lam_method, "_load_model", lambda: (network, config))
    monkeypatch.setattr(lam_method, "_load_flame_tracker", lambda: tracker)


def _stand_in_for_gpu(monkeypatch: pytest.MonkeyPatch, vendor: Path, last_stage: Stage) -> None:
    """Replace the GPU stages with ones that write the same files. The last one calls ``last_stage`` first."""

    def bundle(**kwargs: object) -> tuple[Path, int]:
        folder = Path(str(kwargs["output_dir"]))
        last_stage(folder)
        path = folder / f"{kwargs['model_id']}.splattie"
        path.write_bytes(b"bundle")
        return path, 1

    def reconstruct(*, output_dir: Path, model_id: str, **_kwargs: object) -> Path:
        output_dir.mkdir(parents=True)
        path = output_dir / f"{model_id}.ply"
        path.write_bytes(b"ply")
        return path

    def infer_mesh(image_path: str, dump_tmp_dir: str, dump_mesh_dir: str, **_kwargs: object) -> None:
        (Path(dump_tmp_dir) / f"refer_{Path(image_path).name}").write_bytes(b"masked photo")
        (Path(dump_mesh_dir) / f"{Path(image_path).stem}.ply").write_bytes(b"ply")

    def trellis(**kwargs: object) -> SimpleNamespace:
        path = reconstruct(**kwargs)
        return SimpleNamespace(gaussian_ply=path, mesh_obj=path)

    def keypoints(_smal: object, _splat: object, folder: Path) -> None:
        (folder / "views").mkdir(parents=True)
        (folder / "views" / "view_0.png").write_bytes(b"render")

    def bundle_head(*, output_path: Path, **_kwargs: object) -> None:
        bundle(output_dir=output_path.parent, model_id=output_path.stem)

    _stand_in_for_lam(monkeypatch, vendor, _FaceTracker())
    monkeypatch.setattr(lam_method, "bundle_splattie", bundle_head)

    renderer = SimpleNamespace(renderer=SimpleNamespace(smplx_model=None))
    inferrer = SimpleNamespace(pose_estimator=None, model=renderer, infer_mesh=infer_mesh)
    monkeypatch.setattr(body_method, "load_inferrer", lambda: inferrer)
    monkeypatch.setattr(body_method, "chdir", lambda _path: nullcontext())
    monkeypatch.setattr(body_method, "build_body_splattie", bundle)

    monkeypatch.setattr(object_method.runtime, "require_object_runtime", lambda: None)
    monkeypatch.setattr(object_method, "reconstruct_object_with_trellis", trellis)
    monkeypatch.setattr(
        object_method, "rig_object_mesh_with_puppeteer", lambda **_: SimpleNamespace(input_mesh=None, skin_txt=None)
    )
    monkeypatch.setattr(
        object_method, "bind_rigged_splat", lambda **_: SimpleNamespace(skeleton=None, lbs_weights=None)
    )
    monkeypatch.setattr(object_method, "build_object_splattie", bundle)

    monkeypatch.setattr(quadruped_method.runtime, "require_quadruped_runtime", lambda _backend=None: None)
    monkeypatch.setattr(quadruped_method, "reconstruct_gaussian_splat", reconstruct)
    monkeypatch.setattr(quadruped_method, "GaussianSplat", lambda _path: None)
    diagnostics = SimpleNamespace(model_dump=lambda **_: {})
    package = "splattie.methods.quadruped_mammal"
    _install_modules(
        monkeypatch,
        {
            f"{package}.smal": {"SMAL": lambda *_, **__: None},
            f"{package}.keypoints": {"DEVICE": "cpu", "detect_keypoints_3d": keypoints},
            f"{package}.fit": {"fit_smal": lambda *_: SimpleNamespace(diagnostics=diagnostics)},
            f"{package}.bind": {"bind_and_bundle": lambda *_, **kwargs: bundle(**kwargs)},
        },
    )


@pytest.mark.parametrize("asset_type", list(AssetType))
async def test_only_the_bundle_is_left_after_a_generation(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asset_type: AssetType
) -> None:
    seen: list[str] = []

    def ask_for_every_file(folder: Path) -> None:
        """Another visitor asks for each working file while the generation still runs."""

        async def answers() -> list[int]:
            async with _client() as visitor:
                return [(await visitor.get(f"/storage/{folder.name}/{name}")).status_code for name in seen]

        seen.extend(name for name in _files(folder))
        with ThreadPoolExecutor(1) as other_thread:
            assert set(other_thread.submit(asyncio.run, answers()).result()) == {404}

    _stand_in_for_gpu(monkeypatch, tmp_path, ask_for_every_file)
    async with _client() as client:
        response = await client.post(
            "/generate-from-upload", params={"assetType": asset_type}, files={"image": _picture()}
        )
        assert response.status_code == 200, response.text
        model_id = response.json()["modelId"]
        assert {"input.jpg", f"{model_id}.jpg", f"{model_id}.png"} & set(seen), "the stand-ins must see the photo"
        assert _files(data) == [f"generations/{model_id}/{model_id}.splattie"]
        assert (await client.get(response.json()["splattieUrl"])).content == b"bundle"


@pytest.mark.parametrize("asset_type", list(AssetType))
async def test_nothing_is_left_after_a_failed_generation(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asset_type: AssetType
) -> None:
    def fail(_folder: Path) -> None:
        msg = "out of GPU memory"
        raise RuntimeError(msg)

    _stand_in_for_gpu(monkeypatch, tmp_path, fail)
    async with _client() as client:
        response = await client.post(
            "/generate-from-upload", params={"assetType": asset_type}, files={"image": _picture()}
        )
    assert response.status_code == 500
    assert _files(data) == []


async def test_a_head_is_made_from_the_photo(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tracker = _FaceTracker()
    _stand_in_for_lam(monkeypatch, tmp_path, tracker)
    async with _client() as client:
        response = await client.post("/generate-from-upload", files={"image": _picture()})
        assert response.status_code == 200, response.text
        bundle = await client.get(response.json()["splattieUrl"])
    with Image.open(io.BytesIO(tracker.photo)) as photo:
        assert np.allclose(photo.getpixel((32, 32)), (200, 30, 30), atol=3)
    with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    assert manifest["assetType"] == "head"
    assert manifest["generator"]["method"] == "lam"
    assert manifest["metadata"]["sourceImageHash"] == f"sha256:{hashlib.sha256(tracker.photo).hexdigest()}"
    model_id = response.json()["modelId"]
    assert _files(data) == [f"generations/{model_id}/{model_id}.splattie"]


@pytest.mark.parametrize(
    ("failing_step", "error", "reason"),
    [
        ("preprocess", UnsuitablePhotoError, "no face"),
        ("landmarks", UnsuitablePhotoError, "no face"),
        ("detector", RuntimeError, "out of GPU memory"),
        ("optimize", RuntimeError, "optimize"),
    ],
)
def test_nothing_is_left_when_face_tracking_fails(
    data: Path, monkeypatch: pytest.MonkeyPatch, failing_step: str, error: type[Exception], reason: str
) -> None:
    tracker = _FaceTracker(failing_step)
    _stand_in_for_lam(monkeypatch, data.parent, tracker)
    with pytest.raises(error, match=reason):
        lam_method.LAMMethod().generate(np.zeros((8, 8, 3), dtype=np.uint8), np.ones((8, 8), dtype=np.bool_))
    assert len(tracker.crops) == 3
    assert not any(crop.exists() for crop in tracker.crops)
    assert _files(data) == []


async def test_a_failed_face_search_frees_its_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Tensor:
        """Stands for the GPU memory of the head detector."""

    tensors: list[weakref.ref[Tensor]] = []

    class Tracker(_FaceTracker):
        def vgghead_encoder(self, *_frame: object) -> None:
            tensor = Tensor()
            tensors.append(weakref.ref(tensor))
            super().vgghead_encoder()

    _stand_in_for_lam(monkeypatch, tmp_path, Tracker("detector"))
    gc.disable()
    try:
        async with _client() as client:
            await client.post("/generate-from-upload", files={"image": _picture()})
        assert [tensor() for tensor in tensors] == [None]
    finally:
        gc.enable()


def test_nothing_is_left_when_the_tracker_still_draws(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The FLAME tracker draws the face in a thread of its own, which goes on after a failure."""

    def log_media(folder: Path) -> None:
        time.sleep(0.2)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "face.jpg").write_bytes(b"face")

    def fail(_method: object, _image: object, _model_id: str, folder: Path) -> None:
        threading.Thread(target=log_media, args=(folder / "tracking",)).start()
        msg = "out of GPU memory"
        raise RuntimeError(msg)

    monkeypatch.setattr(lam_method.LAMMethod, "_generate_with_lam", fail)
    with pytest.raises(RuntimeError, match="memory"):
        lam_method.LAMMethod().generate(np.zeros((8, 8, 3), dtype=np.uint8), np.ones((8, 8), dtype=np.bool_))
    time.sleep(0.4)
    assert _files(data) == []


def test_a_head_does_not_wait_for_the_threads_of_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """The server may start a thread while it generates, and that thread may live as long as the server."""
    server_stops = threading.Event()

    def make(_method: object, _image: object, model_id: str, folder: Path) -> GenerationResult:
        threading.Thread(target=server_stops.wait, args=(5,)).start()
        (folder / f"{model_id}.splattie").write_bytes(b"bundle")
        return GenerationResult(
            model_id=model_id, splattie_url="", splattie_size_bytes=6, num_gaussians=1, method_id="lam"
        )

    monkeypatch.setattr(lam_method.LAMMethod, "_generate_with_lam", make)
    start = time.monotonic()
    lam_method.LAMMethod().generate(np.zeros((8, 8, 3), dtype=np.uint8), np.ones((8, 8), dtype=np.bool_))
    waited = time.monotonic() - start
    server_stops.set()
    assert waited < 4


async def test_progress_stream_cuts_out_the_mask_and_leaves_only_the_bundle(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cutouts: list[Image.Image] = []
    _stand_in_for_gpu(
        monkeypatch, tmp_path, lambda folder: cutouts.append(Image.open(next(folder.glob("*.png"))).copy())
    )
    mask = Image.new("L", (64, 64))
    mask.paste(255, (0, 0, 32, 64))
    files = {"image": _picture(), "mask": _picture(mask)}
    async with _client() as client:
        response = await client.post("/generate", params={"assetType": "object"}, files=files)
    assert "event: complete" in response.text
    [cutout] = cutouts
    left, right = (cutout.convert("RGBA").getpixel((x, 32)) for x in (8, 56))
    assert left == (200, 30, 30, 255)
    assert right != left
    [bundle] = _files(data)
    assert bundle.endswith(".splattie")


async def test_a_mask_of_another_size_is_refused(data: Path) -> None:
    files = {"image": _picture(), "mask": _picture(Image.new("L", (10, 10), 255))}
    async with _client() as client:
        response = await client.post("/generate", params={"assetType": "object"}, files=files)
    assert response.status_code == 400
    assert _files(data) == []


@pytest.mark.parametrize("path", ["/segment", "/generate-from-upload", "/generate"])
@pytest.mark.parametrize(
    "content", [b"not a picture", _damaged_texture(), _damaged_scan()], ids=["text", "damaged texture", "damaged scan"]
)
async def test_a_file_that_is_no_picture_is_refused_and_not_kept(data: Path, path: str, content: bytes) -> None:
    junk = ("photo.png", content, "image/png")
    async with _client() as client:
        response = await client.post(path, files={"image": junk, "mask": junk})
    assert response.status_code == 400
    assert _files(data) == []


async def test_segmentation_keeps_nothing(data: Path) -> None:
    async with _client() as client:
        assert (await client.post("/segment", files={"image": _picture()})).status_code == 200
    assert _files(data) == []


def test_start_deletes_the_photo_of_a_killed_generation(data: Path) -> None:
    script = (
        "import sys, time\n"
        "from splattie.storage.local import generation_folder\n"
        "with generation_folder() as (model_id, folder):\n"
        "    (folder / 'input.png').write_bytes(b'photo')\n"
        "    print('ready', flush=True)\n"
        "    time.sleep(60)\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    command = [sys.executable, "-c", script]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, env=env, cwd=data.parent) as other:
        assert other.stdout is not None
        try:
            assert other.stdout.readline() == "ready\n"
            _restart()
            assert any(name.endswith("input.png") for name in _files(data)), "a running generation keeps its files"
        finally:
            other.kill()
    _restart()
    assert _files(data) == []


def test_the_next_generation_deletes_the_photo_of_a_killed_one(data: Path) -> None:
    photo = data / "work" / "splattie-killed" / "input.png"
    photo.parent.mkdir(parents=True)
    photo.write_text("photo")
    with pytest.raises(FileNotFoundError, match="splattie"), local.generation_folder():
        assert not photo.exists()
    assert _files(data) == []


def test_a_changed_working_directory_does_not_move_the_files(tmp_path: Path) -> None:
    """The vendored pipelines run in their own folders. Only a new process has the folders of a real server."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    script = (
        "import os\n"
        "from splattie.storage.local import generation_folder, get_storage_path\n"
        "with generation_folder() as (model_id, folder):\n"
        "    os.chdir('elsewhere')\n"
        "    (folder / 'input.png').write_text('photo')\n"
        "    (folder / f'{model_id}.splattie').write_text('bundle')\n"
        "assert get_storage_path(model_id, f'{model_id}.splattie'), 'the server lost the bundle'\n"
        "print(model_id)\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    command = [sys.executable, "-c", script]
    server = subprocess.run(command, stdout=subprocess.PIPE, text=True, env=env, cwd=tmp_path, check=True)
    model_id = server.stdout.strip()
    assert _files(tmp_path / "data") == [f"generations/{model_id}/{model_id}.splattie"]
    assert _files(elsewhere) == []


def test_generations_work_on_a_network_file_system(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """NFS turns the lock into one that needs a file open for reading, and for writing if nobody may share it."""
    lock = fcntl.flock

    def flock(file: io.TextIOWrapper, mode: int) -> None:
        if not (file.writable() if mode & fcntl.LOCK_EX else file.readable()):
            raise OSError(errno.EBADF, os.strerror(errno.EBADF))
        lock(file, mode)

    monkeypatch.setattr(local.fcntl, "flock", flock)
    with local.generation_folder() as (model_id, folder):
        (folder / f"{model_id}.splattie").write_text("bundle")
    assert _files(data) == [f"generations/{model_id}/{model_id}.splattie"]


def test_start_leaves_the_files_of_older_versions_alone(data: Path) -> None:
    """Versions up to 0.3.3 kept photos and working files. Deleting them is up to the operator."""
    names = [
        "generations/_flame_tracking/preprocess/input/images/00000.png",
        "generations/aaaaaaaaaaaa/aaaaaaaaaaaa.ply",
        "generations/aaaaaaaaaaaa/aaaaaaaaaaaa.splattie",
        "generations/aaaaaaaaaaaa/input.png",
        "stats.db",
        "uploads/0123456789ab/original.png",
    ]
    for name in names:
        path = data / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    _restart()
    assert _files(data) == names


def test_start_never_deletes_through_a_link(data: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.png").write_text("keep")
    (data / "work").mkdir(parents=True)
    (data / "work" / "splattie-link").symlink_to(outside)
    _restart()
    assert _files(outside) == ["keep.png"]


def test_start_leaves_an_empty_server_alone(data: Path) -> None:
    _restart()
    assert not data.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root may delete anything")
def test_start_goes_on_when_a_photo_cannot_be_deleted(data: Path) -> None:
    folder = data / "work" / "splattie-killed"
    folder.mkdir(parents=True)
    (folder / "input.png").write_text("photo")
    folder.chmod(0o500)
    _restart()
    folder.chmod(0o700)
    assert _files(data) == ["work/splattie-killed/input.png"]


def test_two_generations_never_share_a_folder() -> None:
    with local.generation_folder() as (first, a), local.generation_folder() as (second, b):
        assert first != second
        assert a != b
        (a / f"{first}.splattie").write_text("a")
        (b / f"{second}.splattie").write_text("b")
        assert local.get_storage_path(first, f"{first}.splattie") is None
    assert _files(local.GENERATION_DIR) == sorted([f"{first}/{first}.splattie", f"{second}/{second}.splattie"])

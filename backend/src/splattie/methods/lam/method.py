"""LAM (Large Avatar Model) head generation method.

SIGGRAPH 2025 - single image to drivable 3DGS head with FLAME animation.
Calls LAM's Python API directly from vendor/LAM submodule.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt
from beartype import beartype
from jaxtyping import Bool, UInt8, jaxtyped
from klogr import get_logger

from splattie.methods.base import UnsuitablePhotoError
from splattie.methods.bundle_common import (
    DEFAULT_STATES_HEAD,
    HEAD_RIG,
    build_manifest,
    bundle_splattie,
    count_ply_vertices,
    read_widget_version,
)
from splattie.methods.lam.assets import verify_lam_assets
from splattie.methods.registry import registry
from splattie.storage.local import generation_folder
from splattie.types import AssetType, GenerationResult, MethodCapabilities, MethodInfo

logger = get_logger()

VENDOR_LAM = Path(__file__).resolve().parents[4] / "vendor" / "LAM"
MODEL_ZOO = VENDOR_LAM / "model_zoo"

_lam_model = None
_lam_config = None
_flame_tracker = None
# LAM + its FLAME tracker read cwd-relative paths and the tracker is shared, so inference is
# serialized and run from vendor/LAM.
_inference_lock = threading.Lock()


@contextlib.contextmanager
def _chdir(path: Path) -> Iterator[None]:
    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


@contextlib.contextmanager
def _drawings_finished() -> Iterator[None]:
    """Wait until the FLAME tracker has drawn the face. It does so in threads of its own and never joins them.

    Python names them after the drawing function. The server has other threads, and some of those never end.
    """
    try:
        yield
    finally:
        for thread in threading.enumerate():
            if thread.name.endswith("(log_media)"):
                thread.join()


def _load_flame_tracker():
    """Load the FLAME single-image tracker once and cache it."""
    global _flame_tracker
    if _flame_tracker is not None:
        return _flame_tracker

    lam_path = str(VENDOR_LAM)
    if lam_path not in sys.path:
        sys.path.insert(0, lam_path)
    verify_lam_assets(VENDOR_LAM, tracker=True)
    _patch_chumpy_compat()

    from tools.flame_tracking_single_image import FlameTrackingSingleImage

    tracking_models = VENDOR_LAM / "model_zoo" / "flame_tracking_models"
    # FlameTrackingSingleImage calls argparse.parse_args() internally; strip
    # sys.argv to just the program name so it doesn't choke on the host process's
    # args (pytest, uvicorn, …). Also chdir to vendor/LAM for its cwd-relative
    # vhap/FLAME assets.
    saved_argv = sys.argv
    sys.argv = sys.argv[:1]
    try:
        with _chdir(VENDOR_LAM):
            _flame_tracker = FlameTrackingSingleImage(
                output_dir="",  # Each generation sets its own folders.
                alignment_model_path=str(tracking_models / "68_keypoints_model.pkl"),
                vgghead_model_path=str(tracking_models / "vgghead" / "vgg_heads_l.trcd"),
                human_matting_path=str(tracking_models / "matting" / "stylematte_synth.pt"),
                facebox_model_path=str(tracking_models / "FaceBoxesV2.pth"),
                detect_iris_landmarks=False,
            )
    finally:
        sys.argv = saved_argv
    logger.info("FLAME tracker loaded")
    return _flame_tracker


class _FaceTracker(Protocol):
    """The parts of LAM's tracker that look for the face."""

    vgghead_encoder: Callable[..., object]

    def preprocess(self, input_image_path: str) -> int: ...


def _face_found(tracker: _FaceTracker, photo: Path) -> bool:
    """Let the tracker cut out the face. It looks for a head first, then for the face of that head.

    The tracker takes every fault of the first search, such as full GPU memory, for a photo without a head. This
    raises the fault instead. If the second search finds nothing, the tracker stops at landmarks that it never made.
    """
    find_head = tracker.vgghead_encoder
    faults: list[Exception] = []

    def keep_fault(*frame: object) -> object:
        try:
            return find_head(*frame)
        except Exception as exc:
            faults.append(exc)
            raise

    tracker.vgghead_encoder = keep_fault
    try:
        found = tracker.preprocess(str(photo)) == 0
    except UnboundLocalError:
        found = False
    finally:
        tracker.vgghead_encoder = find_head
    if faults:
        raise faults.pop()  # an error that its own function still holds would keep the GPU memory
    return found


def _patch_chumpy_compat() -> None:
    """Restore stdlib/numpy names that chumpy 0.70 needs.

    FLAME's ``flame2023.pkl`` unpickles chumpy objects, but chumpy 0.70 predates
    Python 3.11 (which removed ``inspect.getargspec``) and numpy >= 1.24 (which
    removed ``np.bool`` / ``np.int`` / …). Restore the shims so the pickle loads.
    """
    import inspect

    import numpy as np

    if not hasattr(inspect, "getargspec"):
        inspect.getargspec = inspect.getfullargspec
    # chumpy/__init__.py does `from numpy import bool, int, float, complex,
    # object, unicode, str, ...` — all removed/renamed in modern numpy.
    for name, typ in {
        "bool": bool,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "str": str,
        "unicode": str,
    }.items():
        if not hasattr(np, name):
            setattr(np, name, typ)


def _load_model():
    """Load the LAM model once and cache it."""
    global _lam_model, _lam_config

    if _lam_model is not None:
        return _lam_model, _lam_config

    lam_path = str(VENDOR_LAM)
    if lam_path not in sys.path:
        sys.path.insert(0, lam_path)

    verify_lam_assets(VENDOR_LAM)
    _patch_chumpy_compat()

    from lam.models.modeling_lam import ModelLAM
    from omegaconf import OmegaConf
    from safetensors.torch import load_file

    config_path = VENDOR_LAM / "configs" / "inference" / "lam-20k-8gpu.yaml"
    cfg = OmegaConf.load(str(config_path))
    # The config points at FLAME/SMPL-X assets via a cwd-relative
    # "./model_zoo/human_parametric_models" path, which only resolves when the
    # process runs from vendor/LAM. Absolutize it so the model loads no matter
    # the working dir (the API server runs from backend/).
    cfg.model.human_model_path = str(VENDOR_LAM / "model_zoo" / "human_parametric_models")

    logger.info("Building LAM model...")
    model = ModelLAM(**cfg.model).to("cuda")

    ckpt_path = MODEL_ZOO / "lam_models" / "releases" / "lam" / "lam-20k" / "step_045500" / "model.safetensors"
    ckpt = load_file(str(ckpt_path), device="cpu")
    model.load_state_dict(ckpt, strict=False)
    model.eval()
    logger.info("LAM model loaded on GPU")

    _lam_model = model
    _lam_config = cfg
    return model, cfg


@registry.register
class LAMMethod:
    """LAM: Large Avatar Model for one-shot animatable Gaussian heads."""

    @property
    def info(self) -> MethodInfo:
        return MethodInfo(
            id="lam",
            name="LAM (SIGGRAPH 2025)",
            description="Single image → drivable 3DGS head with FLAME LBS animation",
            paper_url="https://arxiv.org/abs/2502.17796",
            repo_url="https://github.com/aigc3d/LAM",
            asset_type=AssetType.head,
        )

    @property
    def capabilities(self) -> MethodCapabilities:
        return MethodCapabilities(
            supports_single_image=True,
            supports_expression=True,
            max_output_gaussians=20_000,
            typical_inference_seconds=30.0,
        )

    def load(self) -> None:
        # No fallback: if the model can't load (no GPU / missing weights), let it
        # raise so the caller returns a 500 instead of silently serving a demo.
        _load_model()

    @jaxtyped(typechecker=beartype)
    def generate(
        self,
        image: UInt8[npt.NDArray[np.uint8], "h w 3"],
        mask: Bool[npt.NDArray[np.bool_], "h w"],
    ) -> GenerationResult:
        # No fallback: inference failure propagates as a 500 (no-fallback rule).
        with generation_folder() as (model_id, output_dir), _drawings_finished():
            return self._generate_with_lam(image, model_id, output_dir)

    @jaxtyped(typechecker=beartype)
    def _generate_with_lam(
        self,
        image: UInt8[npt.NDArray[np.uint8], "h w 3"],
        model_id: str,
        output_dir: Path,
    ) -> GenerationResult:
        import torch
        from PIL import Image as PILImage

        img_path = output_dir / "input.jpg"
        PILImage.fromarray(image).save(str(img_path))

        model, cfg = _load_model()
        tracker = _load_flame_tracker()
        source_size = cfg.dataset.source_image_res

        lam_path = str(VENDOR_LAM)
        if lam_path not in sys.path:
            sys.path.insert(0, lam_path)
        from lam.runners.infer.head_utils import preprocess_image

        ply_path = output_dir / f"{model_id}.ply"

        # LAM and its FLAME tracker use cwd-relative paths and share the tracker,
        # so serialize and run them from vendor/LAM.
        with _inference_lock, _chdir(VENDOR_LAM):
            tracker.output_preprocess, tracker.output_tracking, tracker.output_export = (
                str(output_dir / name) for name in ("preprocess", "tracking", "export")
            )
            # FLAME single-image fitting → cropped image + mask + shape params.
            if not _face_found(tracker, img_path):
                msg = (
                    "Splattie found no face in this photo. The whole head should be visible, with some space around it."
                )
                raise UnsuitablePhotoError(msg)
            if tracker.optimize() != 0:
                msg = "FLAME tracking optimize failed"
                raise RuntimeError(msg)
            code, tracked_dir = tracker.export()
            if code != 0:
                msg = "FLAME tracking export failed"
                raise RuntimeError(msg)
            tracked_dir = Path(tracked_dir)
            tracked_img = tracked_dir / "images" / "00000_00.png"
            tracked_mask = tracked_dir / "fg_masks" / "00000_00.png"

            img_tensor, _, _, shape_param = preprocess_image(
                str(tracked_img),
                mask_path=str(tracked_mask),
                intr=None,
                pad_ratio=0,
                bg_color=1.0,
                max_tgt_size=None,
                aspect_standard=1.0,
                enlarge_ratio=[1.0, 1.0],
                render_tgt_size=source_size,
                multiply=14,
                need_mask=True,
                get_shape_param=True,
            )

            # We only need the canonical gaussian model (cano_gs), not LAM's driving
            # animation — the widget animates the FLAME rig client-side. So replicate
            # just the pre-animation half of infer_single_view (forward_gs) and skip
            # forward_animate_gs (which needs per-frame driving params we don't have).
            logger.info("Running LAM forward pass (canonical gaussians only)...")
            import math

            from einops import rearrange

            with torch.no_grad():
                image_in = img_tensor.unsqueeze(0).to("cuda", torch.float32)
                flame_params = {
                    "betas": shape_param.unsqueeze(0).to("cuda"),
                    "expr": torch.zeros(1, 100, device="cuda"),
                    "rotation": torch.zeros(1, 1, 3, device="cuda"),
                    "neck_pose": torch.zeros(1, 1, 3, device="cuda"),
                    "jaw_pose": torch.zeros(1, 1, 3, device="cuda"),
                    "eyes_pose": torch.zeros(1, 1, 6, device="cuda"),
                    "translation": torch.zeros(1, 1, 3, device="cuda"),
                }

                query_points = None
                if model.latent_query_points_type.startswith("e2e_flame"):
                    query_points, flame_params = model.renderer.get_query_points(flame_params, device=image_in.device)
                latent_points, image_feats = model.forward_latent_points(
                    image_in[:, 0], camera=None, query_points=query_points
                )
                image_feats_bchw = rearrange(
                    image_feats, "b (h w) c -> b c h w", h=int(math.sqrt(image_feats.shape[1]))
                )
                gs_model_list, _, _, _ = model.renderer.forward_gs(
                    gs_hidden_features=latent_points,
                    query_points=query_points,
                    flame_data=flame_params,
                    additional_features={
                        "image_feats": image_feats,
                        "image": image_in[:, 0],
                        "image_feats_bchw": image_feats_bchw,
                    },
                )
                cano_gs = gs_model_list[0]

            # Save the absolute-position PLY (rgb2sh=True, offset2xyz=False) — the
            # same flavor the demo batch builder ships and the widget renders. The
            # shared bundler then wraps it with the canonical FLAME rig + manifest
            # so the served .splattie matches a batch-built head demo in shape.
            cano_gs.save_ply(str(ply_path), rgb2sh=True, offset2xyz=False)
        logger.info(f"PLY saved: {ply_path.name} ({ply_path.stat().st_size // 1024} KB)")

        num_gaussians = count_ply_vertices(ply_path)
        manifest = build_manifest(
            splat_filename=f"{model_id}.ply",
            num_gaussians=num_gaussians,
            widget_version=read_widget_version(),
            asset_type=AssetType.head,
            rig=HEAD_RIG,
            generator_tool="lam/method.py",
            source_image_path=img_path,
        )
        splattie_path = output_dir / f"{model_id}.splattie"
        bundle_splattie(
            output_path=splattie_path,
            splat_path=ply_path,
            manifest=manifest,
            states=DEFAULT_STATES_HEAD.jsonable(),
        )
        bundle_size = splattie_path.stat().st_size
        logger.info(f"Bundle: {splattie_path.name} ({bundle_size // 1024} KB)")

        bundle_url = f"/storage/{model_id}/{model_id}.splattie"
        return GenerationResult(
            model_id=model_id,
            splattie_url=bundle_url,
            splattie_size_bytes=bundle_size,
            num_gaussians=num_gaussians,
            method_id="lam",
        )

    def unload(self) -> None:
        global _lam_model, _lam_config
        if _lam_model is not None:
            _lam_model = None
            _lam_config = None
            import torch

            torch.cuda.empty_cache()
            logger.info("LAM model unloaded")

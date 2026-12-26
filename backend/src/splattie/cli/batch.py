"""Batch `.splattie` generation commands."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from klogr import get_logger

from splattie.methods.base import AssetGenerationMethod
from splattie.methods.lam.method import LAMMethod
from splattie.methods.lhm.method import LHMMethod
from splattie.methods.object.method import ObjectRigMethod
from splattie.methods.quadruped_mammal.method import QuadrupedMammalMethod
from splattie.picture import read_picture
from splattie.storage.local import get_storage_path
from splattie.types import AssetType, GenerationResult, ReconstructBackend

logger = get_logger()

_IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png"})


def _method_for(asset_type: AssetType, backend: ReconstructBackend | None = None) -> AssetGenerationMethod:
    if asset_type is AssetType.body:
        return LHMMethod()
    if asset_type is AssetType.object:
        return ObjectRigMethod()
    if asset_type is AssetType.head:
        return LAMMethod()
    if asset_type is AssetType.quadruped_mammal:
        return QuadrupedMammalMethod(backend=backend) if backend is not None else QuadrupedMammalMethod()
    msg = f"no batch method wired for asset type {asset_type.value!r}"
    raise NotImplementedError(msg)


def generate_one(method: AssetGenerationMethod, image_path: Path, output_path: Path) -> GenerationResult:
    """Turn one source image into a bundle at ``output_path``."""
    image = np.array(read_picture(image_path))
    mask = np.ones(image.shape[:2], dtype=np.bool_)
    result = method.generate(image, mask)
    produced = get_storage_path(result.model_id, f"{result.model_id}.splattie")
    if produced is None:
        msg = f"generation returned {result.model_id}, but its bundle is missing"
        raise FileNotFoundError(msg)
    shutil.copy(produced, output_path)
    return result


def generate_splattie_batch(
    images_dir: Path,
    output_dir: Path,
    asset_type: AssetType = AssetType.head,
    backend: ReconstructBackend | None = None,
) -> None:
    """Batch-generate `.splattie` files from a directory of source images.

    Args:
        images_dir: Directory of input images (.jpg/.jpeg/.png).
        output_dir: Directory to write `<image-stem>.splattie` bundles into.
        asset_type: `head` uses LAM, `body` uses LHM, `object` uses TRELLIS + Puppeteer,
            `quadruped_mammal` uses TripoSplat/TRELLIS + SMAL.
        backend: Reconstruction backend for `quadruped_mammal` (`triposplat` default, or `trellis`);
            ignored by the other categories.

    """
    output_dir.mkdir(parents=True, exist_ok=True)
    image_files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in _IMAGE_EXTS)
    if not image_files:
        logger.info(f"No images found in {images_dir}")
        return

    method = _method_for(asset_type, backend)
    logger.info(f"{asset_type.value}: loading method for {len(image_files)} images")
    method.load()
    try:
        for index, image_path in enumerate(image_files, 1):
            output_path = output_dir / f"{image_path.stem}.splattie"
            logger.info(f"[{index}/{len(image_files)}] {image_path.name}")
            try:
                generate_one(method, image_path, output_path)
                logger.info(f"  OK -> {output_path} ({output_path.stat().st_size // 1024} KB)")
            except Exception as exc:
                logger.error(f"  FAILED {image_path.stem}")  # noqa: TRY400 - keep batch going
                print(exc)  # the logger would read brackets as markup, and "[/x]" would end the batch
    finally:
        method.unload()

    logger.info(f"Done: {len(list(output_dir.glob('*.splattie')))} .splattie files in {output_dir}")

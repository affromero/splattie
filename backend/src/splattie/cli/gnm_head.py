"""CLI subcommand for packing GNM-triangle-bound multi-expression 3DGS heads."""

from __future__ import annotations

from pathlib import Path

from splattie.methods.gnm_bound.bundle import bundle_gnm_bound_head


def bundle_gnm_head(
    mesh_package: Path,
    checkpoint: Path,
    output_dir: Path,
    model_id: str = "gnm-head",
    source_image: Path | None = None,
) -> Path:
    """Pack a calibrated GNM mesh package and trained bound-3DGS checkpoint into a `.splattie` archive."""
    stats = bundle_gnm_bound_head(
        mesh_package_npz=mesh_package,
        model_checkpoint_npz=checkpoint,
        output_dir=output_dir,
        model_id=model_id,
        source_image_path=source_image,
    )
    print(
        f"Packed {stats.bundle_path} ({stats.num_gaussians:,} Gaussians, "
        f"neg_RGB={stats.neg_rgb_count}, overdrive_RGB={stats.overdrive_rgb_count}, "
        f"face_offset_p50={stats.face_offset_p50_mm:.2f}mm)"
    )
    return stats.bundle_path

"""Apple Silicon MPS / CUDA GNM-triangle-bound multi-expression 3DGS head generation method."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import numpy as np
import numpy.typing as npt
from beartype import beartype
from jaxtyping import Bool, UInt8, jaxtyped
from PIL import Image

from splattie.methods.gnm_bound.bundle import bundle_gnm_bound_head
from splattie.methods.registry import registry
from splattie.types import AssetType, GenerationResult, MethodCapabilities, MethodInfo

DEFAULT_WORKSPACE_ENV = "SPLATTIE_GNM_BOUND_DIR"


def require_gnm_bound_workspace(workspace_dir: Path | None = None) -> tuple[Path, Path]:
    """Return calibrated ``(mesh_package_npz, model_checkpoint_npz)`` or raise without silent fallback."""
    resolved = workspace_dir
    if resolved is None:
        env_value = os.environ.get(DEFAULT_WORKSPACE_ENV, "").strip()
        if not env_value:
            msg = (
                f"GNM-bound head workspace not configured. Set {DEFAULT_WORKSPACE_ENV} to a directory "
                "containing gnm_mesh_package.npz and gnm_bound_model.npz, or run `splattie bundle-gnm-head`."
            )
            raise RuntimeError(msg)
        resolved = Path(env_value)

    mesh_pkg = resolved / "gnm_mesh_package.npz"
    model_ckpt = resolved / "gnm_bound_model.npz"
    missing = [str(path) for path in (mesh_pkg, model_ckpt) if not path.exists()]
    if missing:
        msg = f"GNM-bound head artifacts missing: {', '.join(missing)}"
        raise FileNotFoundError(msg)
    return mesh_pkg, model_ckpt


@registry.register
class GNMBoundHeadMethod:
    """GNM v4 triangle-bound multi-expression 3DGS head method for local Apple Silicon MPS or CUDA."""

    _info = MethodInfo(
        id="gnm-bound-3dgs",
        name="GNM Triangle-Bound 3DGS (Local MPS)",
        description=(
            "Google GNM v4 triangle-bound multi-expression 3D Gaussian Splatting with sigmoid "
            "zero-cancellation color, real 3D eyeballs, teeth, and EXPH facial expressions."
        ),
        paper_url="https://github.com/google/GNM",
        repo_url="https://github.com/google/GNM",
        asset_type=AssetType.head,
    )

    def __init__(self, workspace_dir: Path | None = None) -> None:
        self._workspace_dir = workspace_dir
        self._resolved_artifacts: tuple[Path, Path] | None = None

    @property
    def info(self) -> MethodInfo:
        """Return method metadata."""
        return self._info

    @property
    def capabilities(self) -> MethodCapabilities:
        """Return method capabilities."""
        return MethodCapabilities(
            supports_single_image=True,
            supports_expression=True,
            max_output_gaussians=75_000,
            typical_inference_seconds=1800.0,
        )

    def load(self) -> None:
        """Validate that the calibrated GNM mesh package and trained checkpoint exist."""
        self._resolved_artifacts = require_gnm_bound_workspace(self._workspace_dir)

    @jaxtyped(typechecker=beartype)
    def generate(
        self,
        image: UInt8[npt.NDArray[np.uint8], "h w 3"],
        mask: Bool[npt.NDArray[np.bool_], "h w"],
    ) -> GenerationResult:
        """Pack a calibrated GNM-triangle-bound head checkpoint into a `.splattie` bundle."""
        mesh_pkg, model_ckpt = self._resolved_artifacts or require_gnm_bound_workspace(self._workspace_dir)
        model_id = uuid.uuid4().hex[:12]
        output_dir = Path("data/generations") / model_id
        output_dir.mkdir(parents=True, exist_ok=True)
        source_path = output_dir / "input.png"
        Image.fromarray(image).save(source_path)

        stats = bundle_gnm_bound_head(
            mesh_package_npz=mesh_pkg,
            model_checkpoint_npz=model_ckpt,
            output_dir=output_dir,
            model_id=model_id,
            source_image_path=source_path,
        )
        return GenerationResult(
            model_id=model_id,
            splattie_url=f"/storage/{model_id}/{stats.bundle_path.name}",
            splattie_size_bytes=stats.bundle_path.stat().st_size,
            num_gaussians=stats.num_gaussians,
            method_id=self._info.id,
        )

    def unload(self) -> None:
        """Release cached artifact references."""
        self._resolved_artifacts = None

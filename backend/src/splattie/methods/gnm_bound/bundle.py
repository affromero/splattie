"""Bundler for GNM-triangle-bound multi-expression 3DGS head `.splattie` archives."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
from beartype import beartype
from jaxtyping import Float, Int, jaxtyped
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from splattie.methods.bundle_common import (
    HeadAutoBlinkConfig,
    HeadCameraConfig,
    HeadGhostConfig,
    HeadTrackingConfig,
    HeadTransitionConfig,
    HeadTransitions,
    RigExpressionSpec,
    RigSpec,
    build_manifest,
    bundle_splattie,
    read_widget_version,
)
from splattie.methods.gnm_bound.geometry import (
    compose_hover_expression_delta,
    compute_barycentric_head_lbs,
    decode_sigmoid_sh_dc,
    encode_exph_basis,
    eval_bound_gaussians,
    prune_beard_rim_specks,
    softmax_barycentric,
    write_dc_ply,
)
from splattie.methods.gnm_bound.types import (
    GNMBoundBundleStats,
    GNMHeadGazeConfig,
    GNMHeadStateDefinition,
    GNMHeadStateSet,
    GNMHeadWidgetConfig,
    GNMHeadWidgetDefaults,
    GNMRegion,
)
from splattie.types import AssetType, SplatFormat

EXPRESSION_BASIS_FILE = "expression_basis.bin"
EXPRESSION_META_FILE = "expression_basis.json"

GNM_BOUND_HEAD_RIG = RigSpec(
    rig="flame",
    topology="gnm-v4-triangle-bound",
    splat_format=SplatFormat.PLY,
    skeleton_file="bone_tree.json",
    weights_file="lbs_weight_gnm.json",
    expression=RigExpressionSpec(system="gnm-openxr", basis=EXPRESSION_BASIS_FILE),
)

_NEUTRAL_EXPRESSION: Mapping[str, float] = {
    "expr_0": 0.0,
    "expr_1": 0.0,
    "expr_2": 0.0,
    "expr_3": 0.0,
    "expr_4": 0.0,
    "expr_5": 0.0,
    "mouthFrown": 0.0,
    "lipPucker": 0.0,
    "jawOpen": 0.0,
    "browRaiseL": 0.0,
    "browRaiseR": 0.0,
    "browFrownL": 0.0,
    "browFrownR": 0.0,
    "eyeSquint": 0.0,
    "cheekPuff": 0.0,
    "noseSneer": 0.0,
    "neckTilt": 0.0,
    "neckYaw": 0.0,
    "neckRoll": 0.0,
    "gazeX": 0.0,
    "gazeY": 0.0,
}

_HOVER_EXPRESSION: Mapping[str, float] = {**_NEUTRAL_EXPRESSION, "expr_5": 1.0}

_GNM_CAMERA_IDLE = HeadCameraConfig(theta=0.0, phi=88.0, radius=0.72, fov=32.0)
_GNM_CAMERA_CLICK = HeadCameraConfig(theta=0.0, phi=88.0, radius=1.18, fov=38.0)

DEFAULT_GNM_STATES_HEAD = GNMHeadWidgetConfig(
    defaults=GNMHeadWidgetDefaults(
        camera=_GNM_CAMERA_IDLE,
        auto_blink=HeadAutoBlinkConfig(interval=(2000, 7000), duration=150),
        gaze=GNMHeadGazeConfig(max_neck_yaw=0.18, max_neck_pitch=0.10, max_eye_yaw=0.22, max_eye_pitch=0.14),
    ),
    states=GNMHeadStateSet(
        idle=GNMHeadStateDefinition(
            ghost=HeadGhostConfig(amplitude=0.003, frequency=0.4, wobble=0.2),
            expression=_NEUTRAL_EXPRESSION,
            camera=_GNM_CAMERA_IDLE,
            rotation=(0.0, 0.0, 0.0),
            tracking=HeadTrackingConfig(eyes=1.0, head=1.0),
        ),
        hover=GNMHeadStateDefinition(
            ghost=HeadGhostConfig(amplitude=0.003, frequency=0.4, wobble=0.2),
            expression=_HOVER_EXPRESSION,
            camera=_GNM_CAMERA_IDLE,
            rotation=(0.0, 0.0, 0.0),
            tracking=HeadTrackingConfig(eyes=1.0, head=1.0),
        ),
        click=GNMHeadStateDefinition(
            ghost=HeadGhostConfig(amplitude=0.003, frequency=0.4, wobble=0.2),
            expression=_HOVER_EXPRESSION,
            camera=_GNM_CAMERA_CLICK,
            rotation=(-12.1, 14.8, 0.0),
            tracking=HeadTrackingConfig(eyes=1.0, head=0.15),
        ),
    ),
    transitions=HeadTransitions(
        idle_hover=HeadTransitionConfig(duration=0.3, easing="ease-out"),
        hover_idle=HeadTransitionConfig(duration=0.5, easing="ease-in"),
        any_click=HeadTransitionConfig(duration=0.1, easing="ease-in-out"),
    ),
)


@jaxtyped(typechecker=beartype)
def build_gnm_bone_tree(
    joints: Float[npt.NDArray[np.float32], "4 3"],
    *,
    jaw_position: tuple[float, float, float] = (0.0, -0.088, -0.044),
) -> Mapping[str, object]:
    """Build the 5-bone head ``bone_tree.json`` payload from GNM ``[neck, head, left_eye, right_eye]`` joints."""
    return {
        "bones": [
            {
                "name": "root",
                "position": joints[0].astype(float).tolist(),
                "children": [
                    {
                        "name": "neck",
                        "position": joints[1].astype(float).tolist(),
                        "children": [
                            {"name": "jaw", "position": list(jaw_position)},
                            {"name": "leftEye", "position": joints[2].astype(float).tolist()},
                            {"name": "rightEye", "position": joints[3].astype(float).tolist()},
                        ],
                    }
                ],
            }
        ]
    }


def _build_states_for_labels(
    labels: Sequence[str],
    *,
    hover_label: str = "skeptical_pucker",
    gaze: GNMHeadGazeConfig | None = None,
) -> GNMHeadWidgetConfig:
    """Create a ``states.json`` config targeting the calibrated hover expression index."""
    neutral = dict(_NEUTRAL_EXPRESSION)
    for idx, label in enumerate(labels):
        neutral[f"expr_{idx}"] = 0.0
        neutral[label] = 0.0
    hover = dict(neutral)
    hover_idx = labels.index(hover_label) if hover_label in labels else (len(labels) - 1 if labels else 0)
    if labels:
        hover[f"expr_{hover_idx}"] = 1.0

    defaults = GNMHeadWidgetDefaults(
        camera=_GNM_CAMERA_IDLE,
        auto_blink=HeadAutoBlinkConfig(interval=(2000, 7000), duration=150),
        gaze=gaze or GNMHeadGazeConfig(),
    )
    return GNMHeadWidgetConfig(
        defaults=defaults,
        states=GNMHeadStateSet(
            idle=GNMHeadStateDefinition(
                ghost=HeadGhostConfig(amplitude=0.003, frequency=0.4, wobble=0.2),
                expression=neutral,
                camera=_GNM_CAMERA_IDLE,
                rotation=(0.0, 0.0, 0.0),
                tracking=HeadTrackingConfig(eyes=1.0, head=1.0),
            ),
            hover=GNMHeadStateDefinition(
                ghost=HeadGhostConfig(amplitude=0.003, frequency=0.4, wobble=0.2),
                expression=hover,
                camera=_GNM_CAMERA_IDLE,
                rotation=(0.0, 0.0, 0.0),
                tracking=HeadTrackingConfig(eyes=1.0, head=1.0),
            ),
            click=GNMHeadStateDefinition(
                ghost=HeadGhostConfig(amplitude=0.003, frequency=0.4, wobble=0.2),
                expression=hover,
                camera=_GNM_CAMERA_CLICK,
                rotation=(-12.1, 14.8, 0.0),
                tracking=HeadTrackingConfig(eyes=1.0, head=0.15),
            ),
        ),
        transitions=DEFAULT_GNM_STATES_HEAD.transitions,
    )


@dataclass(config=ConfigDict(arbitrary_types_allowed=True, frozen=True), kw_only=True)
class _DecodedHeadArrays:
    """Decoded triangle-bound neutral Gaussians, expression deltas, and 5-bone LBS."""

    xyz: Float[npt.NDArray[np.float32], "n 3"]
    quats: Float[npt.NDArray[np.float32], "n 4"]
    sh_dc: Float[npt.NDArray[np.float32], "n 3"]
    log_scales: Float[npt.NDArray[np.float32], "n 3"]
    opac_logit: Float[npt.NDArray[np.float32], "n"]
    expr_deltas: Float[npt.NDArray[np.float32], "n e 3"]
    lbs5: Float[npt.NDArray[np.float32], "n 5"]
    joints: Float[npt.NDArray[np.float32], "4 3"]
    rgb: Float[npt.NDArray[np.float32], "n 3"]
    tri_regions: Int[npt.NDArray[np.int64], "n"]
    local_offsets: Float[npt.NDArray[np.float32], "n 3"]
    photo_labels: tuple[str, ...]


def _decode_checkpoint_head_arrays(
    *,
    mesh_package_npz: Path,
    model_checkpoint_npz: Path,
    min_opacity: float,
) -> _DecodedHeadArrays:
    """Decode and prune triangle-bound neutral Gaussians, EXPH deltas, and 5-bone LBS."""
    with np.load(mesh_package_npz) as pkg_npz, np.load(model_checkpoint_npz) as ckpt_npz:
        v_neutral = pkg_npz["V_neutral"].astype(np.float32)
        triangles = pkg_npz["triangles"].astype(np.int64)
        tri_region_lut = pkg_npz["tri_region"].astype(np.int64)
        gnm_lbs4 = pkg_npz["lbs_weights"].astype(np.float32)
        joints = pkg_npz["joints"].astype(np.float32)
        photo_deltas = pkg_npz["photo_expr_deltas"].astype(np.float32)
        photo_labels = tuple(str(x) for x in pkg_npz["photo_expr_labels"])
        gnm_deltas = pkg_npz["gnm_expr_deltas"].astype(np.float32)
        gnm_labels = tuple(str(x) for x in pkg_npz["gnm_expr_labels"])

        tri_ids = ckpt_npz["tri_id"].astype(np.int64)
        bary = softmax_barycentric(ckpt_npz["bary_logits"].astype(np.float32))
        max_dn, max_tan = ckpt_npz["MAX_DN"].astype(np.float32), ckpt_npz["MAX_TAN"].astype(np.float32)
        max_scale, min_scale = ckpt_npz["MAX_SCALE"].astype(np.float32), ckpt_npz["MIN_SCALE"].astype(np.float32)
        raw_off = ckpt_npz["raw_off"].astype(np.float32)
        rgb, sh_dc = decode_sigmoid_sh_dc(ckpt_npz["raw_rgb"].astype(np.float32))
        opac_logit = ckpt_npz["opac_logit"].astype(np.float32)
        q_local = ckpt_npz["q_local"].astype(np.float32)
        reg = tri_region_lut[tri_ids]
        log_scales = np.clip(
            ckpt_npz["log_scale"].astype(np.float32),
            np.log(min_scale[reg])[:, None],
            np.log(max_scale[reg])[:, None],
        ).astype(np.float32)

    off_b = np.concatenate(
        [np.tanh(raw_off[:, :2]) * max_tan[reg][:, None], np.tanh(raw_off[:, 2:3]) * max_dn[reg][:, None]],
        axis=-1,
    ).astype(np.float32)
    keep = (1.0 / (1.0 + np.exp(-np.clip(opac_logit, -12.0, 12.0)))) > min_opacity
    tri_ids, reg, bary, off_b, sh_dc, log_scales, opac_logit, q_local, rgb = (
        tri_ids[keep],
        reg[keep],
        bary[keep],
        off_b[keep],
        sh_dc[keep],
        log_scales[keep],
        opac_logit[keep],
        q_local[keep],
        rgb[keep],
    )
    xyz_h, quats_h = eval_bound_gaussians(
        v_neutral,
        triangles,
        tri_ids=tri_ids,
        bary=bary,
        local_offsets=off_b,
        local_quats=q_local,
    )
    assert quats_h is not None  # noqa: S101 - local_quats is passed

    keep_rim = prune_beard_rim_specks(xyz_h, reg, rgb)
    xyz_h, quats_h, sh_dc, log_scales, opac_logit, reg, tri_ids, bary, rgb, off_b = (
        xyz_h[keep_rim],
        quats_h[keep_rim],
        sh_dc[keep_rim],
        log_scales[keep_rim],
        opac_logit[keep_rim],
        reg[keep_rim],
        tri_ids[keep_rim],
        bary[keep_rim],
        rgb[keep_rim],
        off_b[keep_rim],
    )
    n_expr = photo_deltas.shape[1]
    expr_h = np.zeros((len(xyz_h), n_expr, 3), dtype=np.float32)
    for ei in range(n_expr):
        delta_v = compose_hover_expression_delta(
            v_neutral,
            photo_deltas=photo_deltas,
            photo_labels=photo_labels,
            gnm_deltas=gnm_deltas,
            gnm_labels=gnm_labels,
            expr_index=ei,
        )
        xyz_e, _ = eval_bound_gaussians(
            v_neutral + delta_v,
            triangles,
            tri_ids=tri_ids,
            bary=bary,
            local_offsets=off_b,
            local_quats=None,
        )
        expr_h[:, ei, :] = xyz_e - xyz_h

    jaw_idx = photo_labels.index("jaw_open") if "jaw_open" in photo_labels else min(4, n_expr - 1)
    lbs_h = compute_barycentric_head_lbs(
        xyz_h,
        tri_ids=tri_ids,
        triangles=triangles,
        bary=bary,
        tri_regions=reg,
        gnm_lbs4=gnm_lbs4,
        jaw_open_delta=expr_h[:, jaw_idx, :],
    )
    return _DecodedHeadArrays(
        xyz=xyz_h,
        quats=quats_h,
        sh_dc=sh_dc,
        log_scales=log_scales,
        opac_logit=opac_logit,
        expr_deltas=expr_h,
        lbs5=lbs_h,
        joints=joints,
        rgb=rgb,
        tri_regions=reg,
        local_offsets=off_b,
        photo_labels=photo_labels,
    )


def bundle_gnm_bound_head(
    *,
    mesh_package_npz: Path,
    model_checkpoint_npz: Path,
    output_dir: Path,
    model_id: str,
    min_opacity: float = 0.03,
    gaze: GNMHeadGazeConfig | None = None,
    source_image_path: Path | None = None,
) -> GNMBoundBundleStats:
    """Export a trained GNM-triangle-bound checkpoint and calibrated mesh package into a `.splattie` ZIP."""
    decoded = _decode_checkpoint_head_arrays(
        mesh_package_npz=mesh_package_npz,
        model_checkpoint_npz=model_checkpoint_npz,
        min_opacity=min_opacity,
    )
    xyz_h, quats_h, sh_dc, log_scales, opac_logit = (
        decoded.xyz,
        decoded.quats,
        decoded.sh_dc,
        decoded.log_scales,
        decoded.opac_logit,
    )
    expr_h, lbs_h, joints, rgb, reg, off_b, photo_labels = (
        decoded.expr_deltas,
        decoded.lbs5,
        decoded.joints,
        decoded.rgb,
        decoded.tri_regions,
        decoded.local_offsets,
        decoded.photo_labels,
    )
    face_mask = np.isin(
        reg,
        [int(GNMRegion.SKIN), int(GNMRegion.BROWS), int(GNMRegion.EYEBALLS), int(GNMRegion.MOUTH_INTERIOR)],
    )
    face_offsets_mm = (
        np.linalg.norm(off_b[face_mask], axis=1) * 1000.0 if np.any(face_mask) else np.zeros(1, dtype=np.float32)
    )
    neg_rgb = int((rgb.min(axis=1) < 0.0).sum())
    over_rgb = int((rgb.max(axis=1) > 1.0).sum())

    output_dir.mkdir(parents=True, exist_ok=True)
    lbs_filename = f"lbs_weight_{max(1, len(xyz_h) // 1000)}k.json"
    rig = RigSpec(
        rig=GNM_BOUND_HEAD_RIG.rig,
        topology=GNM_BOUND_HEAD_RIG.topology,
        splat_format=GNM_BOUND_HEAD_RIG.splat_format,
        skeleton_file=GNM_BOUND_HEAD_RIG.skeleton_file,
        weights_file=lbs_filename,
        expression=GNM_BOUND_HEAD_RIG.expression,
    )

    bundle_path = output_dir / f"{model_id}.splattie"
    states = _build_states_for_labels(photo_labels, gaze=gaze)
    with tempfile.TemporaryDirectory(prefix="splattie_gnm_pack_") as tmp_name:
        tmp_dir = Path(tmp_name)
        ply_path = tmp_dir / f"{model_id}.ply"
        n_written = write_dc_ply(
            ply_path,
            xyz=xyz_h,
            sh_dc=sh_dc,
            log_scales=log_scales,
            quats=quats_h,
            opac_logit=opac_logit,
        )
        bone_tree_path = tmp_dir / rig.skeleton_file
        bone_tree_path.write_text(json.dumps(build_gnm_bone_tree(joints), indent=2))
        weights_path = tmp_dir / lbs_filename
        weights_path.write_text(json.dumps(np.round(lbs_h, 4).tolist(), separators=(",", ":")))
        exph_path = tmp_dir / EXPRESSION_BASIS_FILE
        exph_path.write_bytes(encode_exph_basis(expr_h))
        exph_meta_path = tmp_dir / EXPRESSION_META_FILE
        exph_meta_path.write_text(json.dumps({"labels": list(photo_labels)}, indent=2))

        manifest = build_manifest(
            splat_filename=ply_path.name,
            num_gaussians=n_written,
            widget_version=read_widget_version(),
            asset_type=AssetType.head,
            rig=rig,
            generator_method="gnm-bound-3dgs",
            generator_method_version="v1",
            generator_tool="splattie gnm_bound",
            source_image_path=source_image_path,
        )
        bundle_splattie(
            output_path=bundle_path,
            splat_path=ply_path,
            manifest=manifest,
            states=states.jsonable(),
            rig_files={
                rig.skeleton_file: bone_tree_path,
                rig.weights_file: weights_path,
                EXPRESSION_BASIS_FILE: exph_path,
            },
            extra_files={EXPRESSION_META_FILE: exph_meta_path},
        )

    return GNMBoundBundleStats(
        bundle_path=bundle_path,
        num_gaussians=n_written,
        head_gaussians=n_written,
        sweater_gaussians=0,
        neg_rgb_count=neg_rgb,
        overdrive_rgb_count=over_rgb,
        face_offset_p50_mm=float(np.median(face_offsets_mm)),
        face_offset_p95_mm=float(np.percentile(face_offsets_mm, 95)),
        expression_labels=photo_labels,
    )

"""Triangle-bound local-frame geometry, zero-cancellation SH DC, EXPH, and LBS math."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
from beartype import beartype
from jaxtyping import Bool, Float, Int, jaxtyped

from splattie.methods.gnm_bound.types import GNMRegion

SH_C0 = 0.28209479177387814
EXPH_MAGIC = b"EXPH"
# ExpressionBasisApplier in splattie-widget multiplies decoded EXPH deltas by 3.0.
EXPH_WIDGET_SCALE = 3.0


@jaxtyped(typechecker=beartype)
def quat_to_rotmat(
    quats: Float[npt.NDArray[np.float32], "n 4"],
) -> Float[npt.NDArray[np.float32], "n 3 3"]:
    """Convert unit quaternions (w, x, y, z) to 3x3 rotation matrices."""
    q = quats / np.maximum(np.linalg.norm(quats, axis=-1, keepdims=True), 1e-8)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    rot = np.empty((len(q), 3, 3), dtype=np.float32)
    rot[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    rot[:, 0, 1] = 2.0 * (x * y - w * z)
    rot[:, 0, 2] = 2.0 * (x * z + w * y)
    rot[:, 1, 0] = 2.0 * (x * y + w * z)
    rot[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    rot[:, 1, 2] = 2.0 * (y * z - w * x)
    rot[:, 2, 0] = 2.0 * (x * z - w * y)
    rot[:, 2, 1] = 2.0 * (y * z + w * x)
    rot[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return rot


@jaxtyped(typechecker=beartype)
def rotmat_to_quat(
    rot: Float[npt.NDArray[np.float32], "n 3 3"],
) -> Float[npt.NDArray[np.float32], "n 4"]:
    """Convert 3x3 rotation matrices to unit quaternions (w, x, y, z) via Shepperd selection."""
    r00, r01, r02 = rot[:, 0, 0], rot[:, 0, 1], rot[:, 0, 2]
    r10, r11, r12 = rot[:, 1, 0], rot[:, 1, 1], rot[:, 1, 2]
    r20, r21, r22 = rot[:, 2, 0], rot[:, 2, 1], rot[:, 2, 2]
    t0 = 1.0 + r00 + r11 + r22
    t1 = 1.0 + r00 - r11 - r22
    t2 = 1.0 - r00 + r11 - r22
    t3 = 1.0 - r00 - r11 + r22
    candidates = np.stack(
        [
            np.stack([t0, r21 - r12, r02 - r20, r10 - r01], axis=-1),
            np.stack([r21 - r12, t1, r01 + r10, r02 + r20], axis=-1),
            np.stack([r02 - r20, r01 + r10, t2, r12 + r21], axis=-1),
            np.stack([r10 - r01, r02 + r20, r12 + r21, t3], axis=-1),
        ],
        axis=1,
    )
    best = np.argmax(np.stack([t0, t1, t2, t3], axis=-1), axis=-1)
    q = candidates[np.arange(len(rot)), best]
    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    return q.astype(np.float32)


@jaxtyped(typechecker=beartype)
def eval_bound_gaussians(
    vertices: Float[npt.NDArray[np.float32], "v 3"],
    triangles: Int[npt.NDArray[np.int64], "f 3"],
    *,
    tri_ids: Int[npt.NDArray[np.int64], "n"],
    bary: Float[npt.NDArray[np.float32], "n 3"],
    local_offsets: Float[npt.NDArray[np.float32], "n 3"],
    local_quats: Float[npt.NDArray[np.float32], "n 4"] | None = None,
) -> tuple[Float[npt.NDArray[np.float32], "n 3"], Float[npt.NDArray[np.float32], "n 4"] | None]:
    """Evaluate world-space positions (and optional rotations) of triangle-bound Gaussians.

    Each Gaussian lives in the orthonormal local frame ``[t1, t2, n]`` of its parent mesh
    triangle at barycentric coordinate ``bary`` plus bounded local offset ``local_offsets``.
    Deforming ``vertices`` rigidly transports every bound splat with zero surface drift.
    """
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    e1 = v1 - v0
    t1 = e1 / np.maximum(np.linalg.norm(e1, axis=-1, keepdims=True), 1e-8)
    normal = np.cross(e1, v2 - v0)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8)
    t2 = np.cross(normal, t1)
    r_tri = np.stack([t1, t2, normal], axis=-1)

    p_tri = (
        bary[:, 0:1] * v0[tri_ids]
        + bary[:, 1:2] * v1[tri_ids]
        + bary[:, 2:3] * v2[tri_ids]
    )
    r_parent = r_tri[tri_ids]
    xyz = (p_tri + np.einsum("nij,nj->ni", r_parent, local_offsets)).astype(np.float32)
    if local_quats is None:
        return xyz, None
    r_world = np.einsum("nij,njk->nik", r_parent, quat_to_rotmat(local_quats)).astype(np.float32)
    return xyz, rotmat_to_quat(r_world)


@jaxtyped(typechecker=beartype)
def decode_sigmoid_sh_dc(
    raw_rgb: Float[npt.NDArray[np.float32], "n 3"],
) -> tuple[Float[npt.NDArray[np.float32], "n 3"], Float[npt.NDArray[np.float32], "n 3"]]:
    """Map unconstrained color logits through sigmoid into strictly bounded RGB and SH DC.

    Sigmoid parametrization mathematically eliminates negative-RGB and overdrive-white
    cancelling splat pairs that smear apart under facial deformation.
    """
    clipped = np.clip(raw_rgb, -12.0, 12.0)
    rgb = (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)
    sh_dc = ((rgb - 0.5) / SH_C0).astype(np.float32)
    return rgb, sh_dc


@jaxtyped(typechecker=beartype)
def softmax_barycentric(
    bary_logits: Float[npt.NDArray[np.float32], "n 3"],
) -> Float[npt.NDArray[np.float32], "n 3"]:
    """Convert unconstrained logits into valid simplex barycentric weights."""
    shifted = bary_logits - bary_logits.max(axis=-1, keepdims=True)
    exp_b = np.exp(shifted)
    return (exp_b / exp_b.sum(axis=-1, keepdims=True)).astype(np.float32)


@jaxtyped(typechecker=beartype)
def compose_hover_expression_delta(
    neutral_vertices: Float[npt.NDArray[np.float32], "v 3"],
    *,
    photo_deltas: Float[npt.NDArray[np.float32], "v e 3"],
    photo_labels: Sequence[str],
    gnm_deltas: Float[npt.NDArray[np.float32], "v g 3"],
    gnm_labels: Sequence[str],
    expr_index: int,
) -> Float[npt.NDArray[np.float32], "v 3"]:
    """Build the vertex displacement for an expression channel.

    For ``skeptical_pucker``, blends the calibrated skeptical pucker with viewer-left
    ``brows_up`` and GNM OpenXR brow raise/frown using smooth hemi-face masks centered on
    the nose bridge so the raised brow lifts cleanly without inner-corner shear.
    """
    delta_v = photo_deltas[:, expr_index, :].copy()
    if photo_labels[expr_index] != "skeptical_pucker":
        return delta_v.astype(np.float32)

    brows_up_idx = photo_labels.index("brows_up") if "brows_up" in photo_labels else min(3, photo_deltas.shape[1] - 1)
    brow_raise_idx = (
        gnm_labels.index("gnm_brow_raise_r") if "gnm_brow_raise_r" in gnm_labels else min(3, gnm_deltas.shape[1] - 1)
    )
    brow_frown_idx = (
        gnm_labels.index("gnm_brow_frown_l") if "gnm_brow_frown_l" in gnm_labels else min(4, gnm_deltas.shape[1] - 1)
    )

    vleft_w = np.clip((-neutral_vertices[:, 0] + 0.014) / 0.028, 0.0, 1.0)[:, None].astype(np.float32)
    vright_w = np.clip((neutral_vertices[:, 0] + 0.004) / 0.024, 0.0, 1.0)[:, None].astype(np.float32)
    blended = (
        0.70 * delta_v
        + 0.70 * (photo_deltas[:, brows_up_idx, :] * vleft_w)
        + 0.55 * (gnm_deltas[:, brow_raise_idx, :] * vleft_w)
        + 0.28 * (gnm_deltas[:, brow_frown_idx, :] * vright_w)
    )
    return blended.astype(np.float32)


@jaxtyped(typechecker=beartype)
def compute_barycentric_head_lbs(
    xyz: Float[npt.NDArray[np.float32], "n 3"],
    *,
    tri_ids: Int[npt.NDArray[np.int64], "n"],
    triangles: Int[npt.NDArray[np.int64], "f 3"],
    bary: Float[npt.NDArray[np.float32], "n 3"],
    tri_regions: Int[npt.NDArray[np.int64], "n"],
    gnm_lbs4: Float[npt.NDArray[np.float32], "v 4"],
    jaw_open_delta: Float[npt.NDArray[np.float32], "n 3"],
) -> Float[npt.NDArray[np.float32], "n 5"]:
    """Interpolate GNM 4-bone weights ``[neck, head, left_eye, right_eye]`` to Splattie 5-bone head LBS.

    Output bone order matches FLAME/head ``bone_tree.json``:
    ``[root, neck, jaw, leftEye, rightEye]``.
    """
    v_lbs = (
        bary[:, 0:1] * gnm_lbs4[triangles[tri_ids, 0]]
        + bary[:, 1:2] * gnm_lbs4[triangles[tri_ids, 1]]
        + bary[:, 2:3] * gnm_lbs4[triangles[tri_ids, 2]]
    )
    n_splats = len(xyz)
    lbs5 = np.zeros((n_splats, 5), dtype=np.float32)

    # Smooth C1 ramp anchors the lower neck to root below the chin.
    t_y = np.clip((-0.105 - xyz[:, 1]) / 0.040, 0.0, 1.0)
    root_w = np.clip(np.maximum(0.5 - 0.5 * np.cos(np.pi * t_y), v_lbs[:, 0] * 0.8), 0.0, 1.0)

    is_eyeball = tri_regions == int(GNMRegion.EYEBALLS)
    left_eye_w = np.where(is_eyeball, v_lbs[:, 2], 0.0)
    right_eye_w = np.where(is_eyeball, v_lbs[:, 3], 0.0)
    head_w = np.maximum(0.0, 1.0 - root_w - left_eye_w - right_eye_w)

    jaw_disp_down = np.clip(-jaw_open_delta[:, 1] / 0.012, 0.0, 1.0)
    jaw_w = jaw_disp_down * head_w * (~is_eyeball).astype(np.float32) * 0.85
    neck_w = np.maximum(0.0, head_w - jaw_w)

    lbs5[:, 0] = root_w
    lbs5[:, 1] = neck_w
    lbs5[:, 2] = jaw_w
    lbs5[:, 3] = left_eye_w
    lbs5[:, 4] = right_eye_w
    lbs5 /= np.maximum(lbs5.sum(axis=1, keepdims=True), 1e-6)
    return lbs5


@jaxtyped(typechecker=beartype)
def prune_beard_rim_specks(
    xyz: Float[npt.NDArray[np.float32], "n 3"],
    tri_regions: Int[npt.NDArray[np.int64], "n"],
    rgb: Float[npt.NDArray[np.float32], "n 3"],
) -> Bool[npt.NDArray[np.bool_], "n"]:
    """Return a keep mask dropping pure-white background specks on the lower beard rim."""
    is_white_speck = (
        (tri_regions == int(GNMRegion.BEARD_JAW))
        & (xyz[:, 1] < -0.082)
        & (rgb.min(axis=1) > 0.85)
    )
    return ~is_white_speck


@jaxtyped(typechecker=beartype)
def encode_exph_basis(
    deltas: Float[npt.NDArray[np.float32], "n e 3"],
) -> bytes:
    """Serialize per-Gaussian expression deltas into the widget's ``EXPH`` float16 binary format."""
    num_gaussians, num_expressions, _ = deltas.shape
    scaled = (deltas / EXPH_WIDGET_SCALE).astype("<f2")
    header = EXPH_MAGIC + struct.pack("<II", num_gaussians, num_expressions)
    return header + scaled.tobytes()


@jaxtyped(typechecker=beartype)
def write_dc_ply(
    path: Path,
    *,
    xyz: Float[npt.NDArray[np.float32], "n 3"],
    sh_dc: Float[npt.NDArray[np.float32], "n 3"],
    log_scales: Float[npt.NDArray[np.float32], "n 3"],
    quats: Float[npt.NDArray[np.float32], "n 4"],
    opac_logit: Float[npt.NDArray[np.float32], "n"],
) -> int:
    """Write a compact DC-only binary little-endian 3DGS PLY file."""
    prop_names = (
        "x",
        "y",
        "z",
        "nx",
        "ny",
        "nz",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    )
    n_splats = len(xyz)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n_splats}\n"
        + "".join(f"property float {name}\n" for name in prop_names)
        + "end_header\n"
    ).encode("ascii")
    dtype = np.dtype([(name, "<f4") for name in prop_names])
    buf = np.zeros(n_splats, dtype=dtype)
    buf["x"], buf["y"], buf["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    buf["f_dc_0"], buf["f_dc_1"], buf["f_dc_2"] = sh_dc[:, 0], sh_dc[:, 1], sh_dc[:, 2]
    buf["opacity"] = opac_logit.reshape(-1)
    buf["scale_0"], buf["scale_1"], buf["scale_2"] = log_scales[:, 0], log_scales[:, 1], log_scales[:, 2]
    buf["rot_0"], buf["rot_1"], buf["rot_2"], buf["rot_3"] = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    with path.open("wb") as handle:
        handle.write(header)
        handle.write(buf.tobytes())
    return n_splats

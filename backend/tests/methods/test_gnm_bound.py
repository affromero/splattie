"""Unit tests for the GNM-triangle-bound multi-expression 3DGS head method and bundler."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from splattie.methods.base import AssetGenerationMethod
from splattie.methods.gnm_bound.bundle import (
    EXPRESSION_BASIS_FILE,
    EXPRESSION_META_FILE,
    build_gnm_bone_tree,
    bundle_gnm_bound_head,
)
from splattie.methods.gnm_bound.geometry import (
    EXPH_MAGIC,
    EXPH_WIDGET_SCALE,
    SH_C0,
    compute_barycentric_head_lbs,
    decode_sigmoid_sh_dc,
    encode_exph_basis,
    eval_bound_gaussians,
    prune_beard_rim_specks,
)
from splattie.methods.gnm_bound.method import DEFAULT_WORKSPACE_ENV, GNMBoundHeadMethod
from splattie.methods.gnm_bound.types import DEFAULT_REGION_BUDGETS, GNMRegion
from splattie.methods.registry import registry
from splattie.types import AssetType


def _write_synthetic_gnm_workspace(workspace: Path) -> tuple[Path, Path]:
    """Create a minimal synthetic GNM mesh package and bound-3DGS checkpoint."""
    vertices = np.array(
        [
            [-0.03, 0.02, 0.04],
            [0.03, 0.02, 0.04],
            [0.00, 0.06, 0.04],
            [-0.02, -0.09, 0.03],
            [0.02, -0.09, 0.03],
            [0.00, -0.14, 0.02],
        ],
        dtype=np.float32,
    )
    triangles = np.array([[0, 1, 2], [0, 3, 1], [3, 5, 4]], dtype=np.int64)
    tri_region = np.array(
        [int(GNMRegion.BROWS), int(GNMRegion.EYEBALLS), int(GNMRegion.BEARD_JAW)],
        dtype=np.int64,
    )
    lbs_weights = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    joints = np.array(
        [
            [0.0, -0.12, -0.02],
            [0.0, -0.05, -0.01],
            [-0.032, 0.012, 0.030],
            [0.032, 0.012, 0.030],
        ],
        dtype=np.float32,
    )
    photo_labels = np.array(["hover", "smile", "blink", "brows_up", "jaw_open", "skeptical_pucker"])
    photo_deltas = np.zeros((len(vertices), len(photo_labels), 3), dtype=np.float32)
    photo_deltas[0:3, 3, 1] = 0.004  # brows_up lifts brow triangle
    photo_deltas[3:6, 4, 1] = -0.015  # jaw_open lowers jaw triangle
    photo_deltas[0:3, 5, 1] = 0.002  # skeptical_pucker

    gnm_labels = np.array(
        ["gnm_hover", "gnm_smile", "gnm_blink", "gnm_brow_raise_r", "gnm_brow_frown_l", "gnm_jaw_open"]
    )
    gnm_deltas = np.zeros((len(vertices), len(gnm_labels), 3), dtype=np.float32)
    gnm_deltas[0:3, 3, 1] = 0.006

    mesh_pkg = workspace / "gnm_mesh_package.npz"
    np.savez(
        mesh_pkg,
        V_neutral=vertices,
        triangles=triangles,
        tri_region=tri_region,
        lbs_weights=lbs_weights,
        joints=joints,
        photo_expr_deltas=photo_deltas,
        photo_expr_labels=photo_labels,
        gnm_expr_deltas=gnm_deltas,
        gnm_expr_labels=gnm_labels,
    )

    n_splats = 5
    tri_id = np.array([0, 1, 2, 2, 0], dtype=np.int64)
    bary_logits = np.zeros((n_splats, 3), dtype=np.float32)
    raw_off = np.zeros((n_splats, 3), dtype=np.float32)
    raw_rgb = np.array(
        [
            [0.5, 0.2, -0.3],
            [-1.5, -1.5, -1.5],
            [0.4, 0.1, -0.5],  # warm beard hair: kept
            [4.0, 4.0, 4.0],  # pure white lower beard rim speck: pruned
            [0.0, 0.0, 0.0],  # low opacity: filtered out
        ],
        dtype=np.float32,
    )
    log_scale = np.full((n_splats, 3), np.log(0.001), dtype=np.float32)
    opac_logit = np.array([2.0, 2.0, 2.0, 2.0, -5.0], dtype=np.float32)
    q_local = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n_splats, 1))

    ckpt = workspace / "gnm_bound_model.npz"
    np.savez(
        ckpt,
        tri_id=tri_id,
        bary_logits=bary_logits,
        MAX_DN=np.asarray(DEFAULT_REGION_BUDGETS.max_normal_offset, dtype=np.float32),
        MAX_TAN=np.asarray(DEFAULT_REGION_BUDGETS.max_tangent_offset, dtype=np.float32),
        MAX_SCALE=np.asarray(DEFAULT_REGION_BUDGETS.max_scale, dtype=np.float32),
        MIN_SCALE=np.asarray(DEFAULT_REGION_BUDGETS.min_scale, dtype=np.float32),
        raw_off=raw_off,
        raw_rgb=raw_rgb,
        log_scale=log_scale,
        opac_logit=opac_logit,
        q_local=q_local,
    )
    return mesh_pkg, ckpt


def test_gnm_bound_is_listed_but_makes_no_heads_from_photos() -> None:
    method = GNMBoundHeadMethod()
    assert isinstance(method, AssetGenerationMethod)
    assert method.info.id == "gnm-bound-3dgs"
    assert method.info.asset_type is AssetType.head
    assert registry.get("gnm-bound-3dgs").info.id == "gnm-bound-3dgs"
    assert registry.for_asset_type(AssetType.head).info.id == "lam"


def test_gnm_bound_generate_raises_when_workspace_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DEFAULT_WORKSPACE_ENV, raising=False)
    method = GNMBoundHeadMethod()
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    mask = np.ones((64, 64), dtype=np.bool_)
    with pytest.raises(RuntimeError, match=DEFAULT_WORKSPACE_ENV):
        method.generate(image, mask)


def test_gnm_bound_generate_keeps_only_the_bundle(data: Path, tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _write_synthetic_gnm_workspace(workspace)
    result = GNMBoundHeadMethod(workspace).generate(
        np.zeros((64, 64, 3), dtype=np.uint8), np.ones((64, 64), dtype=np.bool_)
    )
    bundle = f"{result.model_id}.splattie"
    assert result.num_gaussians > 0
    assert [path.name for path in (data / "generations").rglob("*") if path.is_file()] == [bundle]


def test_eval_bound_gaussians_tracks_mesh_translation_exactly() -> None:
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    tris = np.array([[0, 1, 2]], dtype=np.int64)
    tri_ids = np.array([0], dtype=np.int64)
    bary = np.array([[0.25, 0.5, 0.25]], dtype=np.float32)
    off = np.array([[0.01, -0.02, 0.005]], dtype=np.float32)
    q_local = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    xyz_rest, quats_rest = eval_bound_gaussians(
        verts,
        tris,
        tri_ids=tri_ids,
        bary=bary,
        local_offsets=off,
        local_quats=q_local,
    )
    shift = np.array([0.1, 0.2, -0.3], dtype=np.float32)
    xyz_moved, quats_moved = eval_bound_gaussians(
        verts + shift,
        tris,
        tri_ids=tri_ids,
        bary=bary,
        local_offsets=off,
        local_quats=q_local,
    )

    assert quats_rest is not None
    assert quats_moved is not None
    assert np.allclose(xyz_moved - xyz_rest, shift, atol=1e-6)
    assert np.allclose(np.abs(np.sum(quats_rest * quats_moved, axis=-1)), 1.0, atol=1e-6)


def test_decode_sigmoid_sh_dc_eliminates_negative_and_overdrive_rgb() -> None:
    extreme = np.array([[-100.0, 0.0, 100.0], [-5.0, 2.5, 8.0]], dtype=np.float32)
    rgb, sh_dc = decode_sigmoid_sh_dc(extreme)
    reconstructed = 0.5 + SH_C0 * sh_dc
    assert np.all(rgb > 0.0)
    assert np.all(rgb < 1.0)
    assert np.allclose(reconstructed, rgb, atol=1e-5)


def test_compute_barycentric_head_lbs_isolates_eyeballs_and_normalizes() -> None:
    tris = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    gnm_lbs4 = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    xyz = np.array([[0.0, 0.02, 0.04], [-0.03, 0.01, 0.03]], dtype=np.float32)
    tri_ids = np.array([0, 1], dtype=np.int64)
    bary = np.array([[0.34, 0.33, 0.33], [0.34, 0.33, 0.33]], dtype=np.float32)
    regs = np.array([int(GNMRegion.SKIN), int(GNMRegion.EYEBALLS)], dtype=np.int64)
    jaw_delta = np.zeros((2, 3), dtype=np.float32)

    lbs5 = compute_barycentric_head_lbs(
        xyz,
        tri_ids=tri_ids,
        triangles=tris,
        bary=bary,
        tri_regions=regs,
        gnm_lbs4=gnm_lbs4,
        jaw_open_delta=jaw_delta,
    )
    assert np.allclose(lbs5.sum(axis=1), 1.0, atol=1e-5)
    assert lbs5[0, 1] > 0.99  # skin splat moves with neck/head
    assert lbs5[0, 3] == 0.0
    assert lbs5[1, 3] > 0.99  # eyeball splat moves strictly with leftEye


def test_prune_beard_rim_specks_only_drops_bright_white_lower_beard_points() -> None:
    xyz = np.array(
        [
            [0.0, -0.09, 0.04],  # white speck on lower beard rim -> drop
            [0.0, -0.09, 0.04],  # warm auburn beard hair -> keep
            [0.0, 0.02, 0.04],  # bright skin highlight on forehead -> keep
        ],
        dtype=np.float32,
    )
    regs = np.array([int(GNMRegion.BEARD_JAW), int(GNMRegion.BEARD_JAW), int(GNMRegion.SKIN)], dtype=np.int64)
    rgb = np.array([[0.98, 0.95, 0.91], [0.78, 0.52, 0.34], [0.95, 0.92, 0.90]], dtype=np.float32)
    keep = prune_beard_rim_specks(xyz, regs, rgb)
    assert keep.tolist() == [False, True, True]


def test_encode_exph_basis_round_trips_header_and_widget_scale() -> None:
    deltas = np.array([[[0.003, 0.006, -0.009], [0.0, 0.012, 0.0]]], dtype=np.float32)
    blob = encode_exph_basis(deltas)
    assert blob[:4] == EXPH_MAGIC
    n_splats, n_expr = struct.unpack("<II", blob[4:12])
    assert (n_splats, n_expr) == (1, 2)
    decoded = np.frombuffer(blob[12:], dtype="<f2").reshape(1, 2, 3).astype(np.float32) * EXPH_WIDGET_SCALE
    assert np.allclose(decoded, deltas, atol=1e-4)


def test_bundle_gnm_bound_head_writes_widget_loadable_archive(tmp_path: Path) -> None:
    mesh_pkg, ckpt = _write_synthetic_gnm_workspace(tmp_path)
    out_dir = tmp_path / "out"
    stats = bundle_gnm_bound_head(
        mesh_package_npz=mesh_pkg,
        model_checkpoint_npz=ckpt,
        output_dir=out_dir,
        model_id="demo-head",
    )

    # 5 input splats minus 1 low-opacity splat minus 1 white beard-rim speck = 3 kept splats.
    assert stats.num_gaussians == 3
    assert stats.neg_rgb_count == 0
    assert stats.overdrive_rgb_count == 0
    assert stats.bundle_path.exists()

    with zipfile.ZipFile(stats.bundle_path) as zf:
        names = set(zf.namelist())
        assert {
            "manifest.json",
            "demo-head.ply",
            "bone_tree.json",
            "lbs_weight_1k.json",
            EXPRESSION_BASIS_FILE,
            EXPRESSION_META_FILE,
            "states.json",
        } == names
        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["assetType"] == "head"
        assert manifest["avatar"]["splat"]["topology"] == "gnm-v4-triangle-bound"
        assert manifest["avatar"]["splat"]["numGaussians"] == 3
        assert manifest["animation"]["expression"] == {"system": "gnm-openxr", "basis": EXPRESSION_BASIS_FILE}
        weights = json.loads(zf.read("lbs_weight_1k.json"))
        assert len(weights) == 3
        assert all(len(row) == 5 for row in weights)
        exph_bytes = zf.read(EXPRESSION_BASIS_FILE)
        assert exph_bytes[:4] == EXPH_MAGIC
        states = json.loads(zf.read("states.json"))
        assert states["states"]["hover"]["expression"]["expr_5"] == 1.0
        assert states["defaults"]["gaze"]["maxEyeYaw"] == 0.22


def test_the_packing_command_writes_a_bundle(tmp_path: Path) -> None:
    """CI installs no torch, so this also shows that packing works without it."""
    mesh_package, checkpoint = _write_synthetic_gnm_workspace(tmp_path)
    script = "from splattie.cli.app import main; main()"
    options = ["--mesh-package", mesh_package, "--checkpoint", checkpoint, "--output-dir", tmp_path / "out"]
    subprocess.run([sys.executable, "-c", script, "bundle-gnm-head", *options], check=True)
    assert (tmp_path / "out" / "gnm-head.splattie").exists()


def test_build_gnm_bone_tree_preserves_joint_hierarchy() -> None:
    joints = np.array(
        [[0.0, -0.1, 0.0], [0.0, -0.05, 0.0], [-0.03, 0.01, 0.03], [0.03, 0.01, 0.03]],
        dtype=np.float32,
    )
    tree = build_gnm_bone_tree(joints)
    root = tree["bones"][0]
    assert root["name"] == "root"
    neck = root["children"][0]
    assert neck["name"] == "neck"
    child_names = [child["name"] for child in neck["children"]]
    assert child_names == ["jaw", "leftEye", "rightEye"]

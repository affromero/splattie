"""Differentiable tile-based 3D Gaussian Splatting rasterizer in pure PyTorch (MPS / CUDA / CPU)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from beartype import beartype
from jaxtyping import Float, Int, jaxtyped
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from splattie.methods.gnm_bound.geometry import SH_C0

if TYPE_CHECKING:
    import torch


@dataclass(config=ConfigDict(arbitrary_types_allowed=True, frozen=True), kw_only=True)
class RasterCamera:
    """OpenCV pinhole camera parameters for differentiable 3DGS rasterization."""

    w2c_cv: object
    fx: float
    fy: float
    cx: float
    cy: float
    height: int
    width: int


@dataclass(config=ConfigDict(arbitrary_types_allowed=True, frozen=True), kw_only=True)
class ProjectedSplats:
    """Depth-sorted 2D projected Gaussians ready for tile binning and compositing."""

    u: object
    v: object
    radius: object
    conic_a: object
    conic_b: object
    conic_c: object
    opacity: object
    color: object


@jaxtyped(typechecker=beartype)
def quat_to_rotmat_torch(
    quats: Float[torch.Tensor, "n 4"],
) -> Float[torch.Tensor, "n 3 3"]:
    """Convert normalized ``(N, 4)`` wxyz quaternions to ``(N, 3, 3)`` rotation matrices."""
    import torch
    import torch.nn.functional as fn

    q = fn.normalize(quats, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)


@jaxtyped(typechecker=beartype)
def _project_and_sort(
    *,
    xyz: Float[torch.Tensor, "n 3"],
    scales: Float[torch.Tensor, "n 3"],
    quats: Float[torch.Tensor, "n 4"],
    opacities: Float[torch.Tensor, "..."],
    sh_dc: Float[torch.Tensor, "n 3"],
    camera: RasterCamera,
    tile_size: int,
    min_opacity: float,
) -> ProjectedSplats | None:
    """Project 3D Gaussians into 2D conics, frustum-cull, and depth-sort front-to-back."""
    import torch

    w2c_cv = camera.w2c_cv
    assert isinstance(w2c_cv, torch.Tensor)  # noqa: S101
    r_wc, t_wc = w2c_cv[:3, :3], w2c_cv[:3, 3]
    p_cam = xyz @ r_wc.T + t_wc[None, :]
    z = p_cam[:, 2]
    opac = opacities.reshape(-1)
    keep = (z > 0.08) & (opac > min_opacity)
    if keep.sum() == 0:
        return None

    p_cam, z = p_cam[keep], z[keep]
    scales_k = scales[keep].clamp(min=1e-5, max=0.05)
    quats_k, opac_k = quats[keep], opac[keep]
    colors_k = (0.5 + SH_C0 * sh_dc[keep]).clamp(0.0, 1.0)

    inv_z = 1.0 / z
    u = camera.fx * p_cam[:, 0] * inv_z + camera.cx
    v = camera.fy * p_cam[:, 1] * inv_z + camera.cy

    w_rs = torch.matmul(r_wc[None, :, :], quat_to_rotmat_torch(quats_k) * scales_k[:, None, :])
    cov_cam = torch.matmul(w_rs, w_rs.transpose(1, 2))
    inv_z2 = inv_z * inv_z
    j00, j02 = camera.fx * inv_z, -camera.fx * p_cam[:, 0] * inv_z2
    j11, j12 = camera.fy * inv_z, -camera.fy * p_cam[:, 1] * inv_z2

    c00, c01, c02 = cov_cam[:, 0, 0], cov_cam[:, 0, 1], cov_cam[:, 0, 2]
    c11, c12, c22 = cov_cam[:, 1, 1], cov_cam[:, 1, 2], cov_cam[:, 2, 2]
    cov_a = j00 * j00 * c00 + 2.0 * j00 * j02 * c02 + j02 * j02 * c22 + 0.3
    cov_b = j00 * j11 * c01 + j00 * j12 * c02 + j02 * j11 * c12 + j02 * j12 * c22
    cov_c = j11 * j11 * c11 + 2.0 * j11 * j12 * c12 + j12 * j12 * c22 + 0.3

    inv_det = 1.0 / (cov_a * cov_c - cov_b * cov_b).clamp(min=1e-6)
    conic_a, conic_b, conic_c = cov_c * inv_det, -cov_b * inv_det, cov_a * inv_det

    mid = 0.5 * (cov_a + cov_c)
    disc = torch.sqrt(((0.5 * (cov_a - cov_c)) ** 2 + cov_b * cov_b).clamp(min=1e-8))
    radius = torch.ceil(2.6 * torch.sqrt((mid + disc).clamp(min=0.25))).clamp(min=1.0, max=float(tile_size))

    in_view = (u + radius >= 0) & (u - radius < camera.width) & (v + radius >= 0) & (v - radius < camera.height)
    if in_view.sum() == 0:
        return None

    u, v, z, radius = u[in_view], v[in_view], z[in_view], radius[in_view]
    conic_a, conic_b, conic_c = conic_a[in_view], conic_b[in_view], conic_c[in_view]
    opac_k, colors_k = opac_k[in_view], colors_k[in_view]
    order = torch.argsort(z)
    return ProjectedSplats(
        u=u[order],
        v=v[order],
        radius=radius[order],
        conic_a=conic_a[order],
        conic_b=conic_b[order],
        conic_c=conic_c[order],
        opacity=opac_k[order],
        color=colors_k[order],
    )


@jaxtyped(typechecker=beartype)
def _bin_splats_to_tiles(
    *,
    u: Float[torch.Tensor, "m"],
    v: Float[torch.Tensor, "m"],
    radius: Float[torch.Tensor, "m"],
    n_tx: int,
    n_ty: int,
    tile_size: int,
    max_per_tile: int,
) -> tuple[Int[torch.Tensor, "a"], Int[torch.Tensor, "a k"]]:
    """Assign each visible Gaussian to its overlapping tiles in front-to-back order."""
    import torch

    device = u.device
    num_vis = len(u)
    n_tiles = n_tx * n_ty
    with torch.no_grad():
        tx0 = torch.floor((u - radius) / tile_size).to(torch.int64).clamp(0, n_tx - 1)
        tx1 = torch.floor((u + radius) / tile_size).to(torch.int64).clamp(0, n_tx - 1)
        ty0 = torch.floor((v - radius) / tile_size).to(torch.int64).clamp(0, n_ty - 1)
        ty1 = torch.floor((v + radius) / tile_size).to(torch.int64).clamp(0, n_ty - 1)

        ox = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2], device=device, dtype=torch.int64)[None, :]
        oy = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2], device=device, dtype=torch.int64)[None, :]
        cand_tx, cand_ty = tx0[:, None] + ox, ty0[:, None] + oy
        valid_pair = (cand_tx <= tx1[:, None]) & (cand_ty <= ty1[:, None])

        g_idx_full = torch.arange(num_vis, device=device, dtype=torch.int64)[:, None].expand(num_vis, 9)
        pair_tid = (cand_ty * n_tx + cand_tx)[valid_pair]
        pair_gid = g_idx_full[valid_pair]

        s_ord = torch.argsort(pair_tid * (num_vis + 1) + pair_gid)
        pair_tid, pair_gid = pair_tid[s_ord], pair_gid[s_ord]

        counts = torch.bincount(pair_tid, minlength=n_tiles)
        active_tiles = torch.nonzero(counts > 0, as_tuple=False).reshape(-1)
        if len(active_tiles) == 0:
            return active_tiles, torch.empty((0, 0), device=device, dtype=torch.int64)

        starts = torch.cumsum(counts, dim=0) - counts
        local_rank = torch.arange(len(pair_tid), device=device, dtype=torch.int64) - starts[pair_tid]
        max_k = int(min(int(counts.max().item()), max_per_tile))
        keep_rank = local_rank < max_k

        tid_to_active = torch.full((n_tiles,), -1, device=device, dtype=torch.int64)
        tid_to_active[active_tiles] = torch.arange(len(active_tiles), device=device, dtype=torch.int64)
        tile_gids = torch.full((len(active_tiles), max_k), num_vis, device=device, dtype=torch.int64)
        tile_gids[tid_to_active[pair_tid[keep_rank]], local_rank[keep_rank]] = pair_gid[keep_rank]
    return active_tiles, tile_gids


@jaxtyped(typechecker=beartype)
def _composite_tiles(
    *,
    proj: ProjectedSplats,
    active_tiles: Int[torch.Tensor, "a"],
    tile_gids: Int[torch.Tensor, "a k"],
    camera: RasterCamera,
    bg_color: Float[torch.Tensor, "3"],
    tile_size: int,
) -> tuple[Float[torch.Tensor, "3 h w"], Float[torch.Tensor, "1 h w"]]:
    """Evaluate front-to-back alpha compositing across all active tiles."""
    import torch

    u, v = proj.u, proj.v
    conic_a, conic_b, conic_c = proj.conic_a, proj.conic_b, proj.conic_c
    opac_k, colors_k = proj.opacity, proj.color
    assert isinstance(u, torch.Tensor)  # noqa: S101
    device = u.device
    num_vis = len(u)
    n_tx = (camera.width + tile_size - 1) // tile_size

    z1 = torch.zeros(1, device=device, dtype=u.dtype)
    z3 = torch.zeros(1, 3, device=device, dtype=u.dtype)
    u_p, v_p = torch.cat([u, z1]), torch.cat([v, z1])
    ca_p, cb_p, cc_p = torch.cat([conic_a, z1]), torch.cat([conic_b, z1]), torch.cat([conic_c, z1])
    op_p, col_p = torch.cat([opac_k, z1]), torch.cat([colors_k, z3], dim=0)

    out_rgb = bg_color[:, None, None].expand(3, camera.height, camera.width).clone()
    out_alpha = torch.zeros(1, camera.height, camera.width, device=device)

    py_off, px_off = torch.meshgrid(
        torch.arange(tile_size, device=device, dtype=torch.float32) + 0.5,
        torch.arange(tile_size, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    px_flat, py_flat = px_off.reshape(1, -1, 1), py_off.reshape(1, -1, 1)
    n_pix = tile_size * tile_size

    for start in range(0, len(active_tiles), 128):
        end = min(len(active_tiles), start + 128)
        chunk = end - start
        tids_c, gids_c = active_tiles[start:end], tile_gids[start:end]
        px = (tids_c % n_tx).to(torch.float32)[:, None, None] * tile_size + px_flat
        py = (tids_c // n_tx).to(torch.float32)[:, None, None] * tile_size + py_flat

        rgb_acc = torch.zeros((chunk, n_pix, 3), device=device, dtype=u.dtype)
        trans = torch.ones((chunk, n_pix), device=device, dtype=u.dtype)
        chunk_max_k = int((gids_c < num_vis).sum(dim=1).max().item())
        for k_start in range(0, chunk_max_k, 64):
            g_sub = gids_c[:, k_start : min(chunk_max_k, k_start + 64)]
            dx, dy = px - u_p[g_sub][:, None, :], py - v_p[g_sub][:, None, :]
            power = 0.5 * (
                ca_p[g_sub][:, None, :] * dx * dx
                + 2.0 * cb_p[g_sub][:, None, :] * dx * dy
                + cc_p[g_sub][:, None, :] * dy * dy
            )
            alpha = (op_p[g_sub][:, None, :] * torch.exp(-power.clamp(min=0.0, max=20.0))).clamp(max=0.99)
            alpha = torch.where(power < 12.0, alpha, torch.zeros_like(alpha))
            t_incl = torch.cumprod((1.0 - alpha).clamp(min=1e-5), dim=-1)
            t_local = torch.cat(
                [torch.ones((chunk, n_pix, 1), device=device, dtype=alpha.dtype), t_incl[:, :, :-1]],
                dim=-1,
            )
            rgb_acc = rgb_acc + torch.bmm(trans[:, :, None] * t_local * alpha, col_p[g_sub])
            trans = trans * t_incl[:, :, -1]
            if float(trans.max().item()) < 0.005:
                break

        tile_rgb = (
            (rgb_acc + trans[:, :, None] * bg_color[None, None, :])
            .reshape(chunk, tile_size, tile_size, 3)
            .permute(0, 3, 1, 2)
        )
        tile_a = (1.0 - trans).reshape(chunk, 1, tile_size, tile_size)
        for ci, tid in enumerate(tids_c.tolist()):
            y0, x0 = (tid // n_tx) * tile_size, (tid % n_tx) * tile_size
            y1, x1 = min(camera.height, y0 + tile_size), min(camera.width, x0 + tile_size)
            out_rgb[:, y0:y1, x0:x1] = tile_rgb[ci, :, : y1 - y0, : x1 - x0]
            out_alpha[:, y0:y1, x0:x1] = tile_a[ci, :, : y1 - y0, : x1 - x0]

    return out_rgb.clamp(0.0, 1.0), out_alpha.clamp(0.0, 1.0)


@jaxtyped(typechecker=beartype)
def render_gaussians_torch(
    *,
    xyz: Float[torch.Tensor, "n 3"],
    scales: Float[torch.Tensor, "n 3"],
    quats: Float[torch.Tensor, "n 4"],
    opacities: Float[torch.Tensor, "..."],
    sh_dc: Float[torch.Tensor, "n 3"],
    camera: RasterCamera,
    bg_color: Float[torch.Tensor, "3"],
    tile_size: int = 8,
    max_per_tile: int = 1024,
    min_opacity: float = 0.015,
) -> tuple[Float[torch.Tensor, "3 h w"], Float[torch.Tensor, "1 h w"]]:
    """Differentiable front-to-back tile-binned 3DGS rasterizer for Apple Silicon MPS, CUDA, or CPU."""
    import torch

    proj = _project_and_sort(
        xyz=xyz,
        scales=scales,
        quats=quats,
        opacities=opacities,
        sh_dc=sh_dc,
        camera=camera,
        tile_size=tile_size,
        min_opacity=min_opacity,
    )
    if proj is None:
        return bg_color[:, None, None].expand(3, camera.height, camera.width), torch.zeros(
            1, camera.height, camera.width, device=xyz.device
        )

    n_tx = (camera.width + tile_size - 1) // tile_size
    n_ty = (camera.height + tile_size - 1) // tile_size
    assert isinstance(proj.u, torch.Tensor)  # noqa: S101
    assert isinstance(proj.v, torch.Tensor)  # noqa: S101
    assert isinstance(proj.radius, torch.Tensor)  # noqa: S101
    active_tiles, tile_gids = _bin_splats_to_tiles(
        u=proj.u,
        v=proj.v,
        radius=proj.radius,
        n_tx=n_tx,
        n_ty=n_ty,
        tile_size=tile_size,
        max_per_tile=max_per_tile,
    )
    if len(active_tiles) == 0:
        return bg_color[:, None, None].expand(3, camera.height, camera.width), torch.zeros(
            1, camera.height, camera.width, device=xyz.device
        )

    return _composite_tiles(
        proj=proj,
        active_tiles=active_tiles,
        tile_gids=tile_gids,
        camera=camera,
        bg_color=bg_color,
        tile_size=tile_size,
    )

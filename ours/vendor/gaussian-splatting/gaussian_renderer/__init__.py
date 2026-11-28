#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import math
import os
import json
import numpy as np
import torch.nn as nn
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer, rasterize_tmu_video_stream, rasterize_tmu_hevc_stream, rasterize_tmu_video_gpu_cache, rasterize_tmu_video_gpu_cache_software_bc1, rasterize_tmu_nvdec_stream, rasterize_lightgaussian_vq_gpu, rasterize_rdo_vq_gpu
from diff_gaussian_rasterization import load_bc1_texture, load_bc6h_texture, load_bc7_texture
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh

def _build_sh_texture(shs: torch.Tensor):
    """Pack per-Gaussian SH coefficients into 4x4 float4 texels."""
    shs = shs.contiguous()
    if shs.dtype != torch.float32:
        shs = shs.float()
    point_count, coeff_count, channels = shs.shape
    if channels != 3:
        raise ValueError("SH tensor must have shape [P, M, 3]")
    if coeff_count > 16:
        raise ValueError("Texture SH packing currently supports at most 16 coefficients")
    if point_count == 0:
        return torch.empty((0, 0, 4), dtype=torch.float32, device=shs.device), 0

    block_cols = math.ceil(math.sqrt(point_count))
    block_rows = math.ceil(point_count / block_cols)
    tex = torch.zeros((block_rows * 4, block_cols * 4, 4), dtype=torch.float32, device=shs.device)

    point_ids = torch.arange(point_count, device=shs.device)
    coeff_ids = torch.arange(coeff_count, device=shs.device)
    block_x = point_ids % block_cols
    block_y = point_ids // block_cols
    tex_x = block_x[:, None] * 4 + (coeff_ids[None, :] % 4)
    tex_y = block_y[:, None] * 4 + torch.div(coeff_ids[None, :], 4, rounding_mode="floor")
    tex[tex_y.reshape(-1), tex_x.reshape(-1), :3] = shs.reshape(-1, 3)
    return tex.contiguous(), block_cols

def _get_cached_sh_texture(pc: GaussianModel):
    cache_key = (
        pc.get_features_dc.data_ptr(),
        pc.get_features_rest.data_ptr(),
        tuple(pc.get_features_dc.shape),
        tuple(pc.get_features_rest.shape),
        pc.active_sh_degree,
    )
    cached = getattr(pc, "_sh_texture_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1], cached[2]

    shs_view = pc.get_features.transpose(1, 2).contiguous()
    sh_texture, sh_texture_block_cols = _build_sh_texture(shs_view)
    pc._sh_texture_cache = (cache_key, sh_texture, sh_texture_block_cols)
    return sh_texture, sh_texture_block_cols

def _apply_morton_order_once(pc: GaussianModel, order_path: str):
    if not order_path:
        raise ValueError("--sh_morton_order is required when --sh_storage bc6h uses Morton-sorted DDS artifacts")
    order_path = os.path.abspath(order_path)
    if getattr(pc, "_sh_morton_order_applied", None) == order_path:
        return

    order_np = np.load(order_path)
    order = torch.from_numpy(order_np.astype(np.int64, copy=False)).to(device=pc.get_xyz.device)
    point_count = pc.get_xyz.shape[0]
    if order.numel() != point_count:
        raise ValueError(f"Morton order length {order.numel()} does not match Gaussian count {point_count}")

    def reorder_param(param):
        return nn.Parameter(param.detach()[order].contiguous().requires_grad_(param.requires_grad))

    pc._xyz = reorder_param(pc._xyz)
    pc._features_dc = reorder_param(pc._features_dc)
    pc._features_rest = reorder_param(pc._features_rest)
    pc._opacity = reorder_param(pc._opacity)
    pc._scaling = reorder_param(pc._scaling)
    pc._rotation = reorder_param(pc._rotation)
    pc._sh_texture_cache = None
    pc._sh_bc6h_texture_cache = None
    pc._sh_morton_order_applied = order_path

def _get_cached_bc6h_texture(pc: GaussianModel, bc6h_dir: str, first_coeff: int = 0, coeff_count: int = 16):
    if not bc6h_dir:
        raise ValueError("--sh_bc6h_dir is required when --sh_storage bc6h")
    bc6h_dir = os.path.abspath(bc6h_dir)
    cache_key = (bc6h_dir, pc.active_sh_degree, first_coeff, coeff_count)
    cached = getattr(pc, "_sh_bc6h_texture_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1], cached[2]

    handle = load_bc6h_texture(bc6h_dir, first_coeff, coeff_count)
    block_cols = int(handle[4].item())
    pc._sh_bc6h_texture_cache = (cache_key, handle, block_cols)
    return handle, block_cols

def _get_cached_bc1_texture(pc: GaussianModel, bc1_dir: str, first_coeff: int = 1, coeff_count: int = 15):
    if not bc1_dir:
        raise ValueError("--sh_bc6h_dir is required when --sh_storage bc1_mixed")
    bc1_dir = os.path.abspath(bc1_dir)
    cache_key = (bc1_dir, pc.active_sh_degree, first_coeff, coeff_count)
    cached = getattr(pc, "_sh_bc1_texture_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1], cached[2], cached[3]

    handle = load_bc1_texture(bc1_dir, first_coeff, coeff_count)
    block_cols = int(handle[4].item())
    norm_path = os.path.join(bc1_dir, "normalization.json")
    with open(norm_path, "r", encoding="utf-8") as f:
        norm_meta = json.load(f)
    if int(norm_meta["start_coeff"]) != first_coeff or int(norm_meta["coeff_count"]) != coeff_count:
        raise ValueError("BC1 normalization metadata does not match requested coefficient range")
    mins = torch.tensor(norm_meta["mins"], dtype=torch.float32, device=pc.get_xyz.device)
    scales = torch.tensor(norm_meta["scales"], dtype=torch.float32, device=pc.get_xyz.device)
    norm = torch.stack((mins, scales), dim=1).contiguous()
    pc._sh_bc1_texture_cache = (cache_key, handle, block_cols, norm)
    return handle, block_cols, norm

def _get_cached_software_bc1_blocks(pc: GaussianModel, bc1_dir: str, coeff_count: int = 15):
    """Load the exact DDS BC1 payload as global-memory CUDA bytes.

    The 148-byte DDS header is intentionally excluded; the resulting tensor
    is [layer, compressed-4x4-block, byte] and is consumed by the manual BC1
    decoder used only for the controlled NCU baseline.
    """
    bc1_dir = os.path.abspath(bc1_dir)
    cache_key = (bc1_dir, coeff_count)
    cached = getattr(pc, "_software_bc1_blocks_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    payloads = []
    for coeff in range(1, coeff_count + 1):
        path = os.path.join(bc1_dir, f"coeff_{coeff:02d}.dds")
        raw = np.fromfile(path, dtype=np.uint8)
        if raw.size <= 148 or raw[:4].tobytes() != b"DDS ":
            raise ValueError(f"invalid BC1 DDS payload: {path}")
        payload = raw[148:]
        if payload.size % 8:
            raise ValueError(f"BC1 payload is not an integer number of blocks: {path}")
        payloads.append(payload.reshape(-1, 8))
    if len({p.shape[0] for p in payloads}) != 1:
        raise ValueError("BC1 layers have inconsistent compressed block counts")
    blocks = torch.from_numpy(np.stack(payloads, axis=0).copy()).to(device=pc.get_xyz.device, non_blocking=False)
    pc._software_bc1_blocks_cache = (cache_key, blocks)
    return blocks

def _get_cached_bc7_texture(pc: GaussianModel, bc7_dir: str, first_coeff: int = 1, coeff_count: int = 15):
    if not bc7_dir:
        raise ValueError("--sh_bc6h_dir is required when --sh_storage bc7_mixed")
    bc7_dir = os.path.abspath(bc7_dir)
    cache_key = (bc7_dir, pc.active_sh_degree, first_coeff, coeff_count)
    cached = getattr(pc, "_sh_bc7_texture_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1], cached[2], cached[3]

    handle = load_bc7_texture(bc7_dir, first_coeff, coeff_count)
    block_cols = int(handle[4].item())
    norm_path = os.path.join(bc7_dir, "normalization.json")
    with open(norm_path, "r", encoding="utf-8") as f:
        norm_meta = json.load(f)
    if int(norm_meta["start_coeff"]) != first_coeff or int(norm_meta["coeff_count"]) != coeff_count:
        raise ValueError("BC7 normalization metadata does not match requested coefficient range")
    mins = torch.tensor(norm_meta["mins"], dtype=torch.float32, device=pc.get_xyz.device)
    scales = torch.tensor(norm_meta["scales"], dtype=torch.float32, device=pc.get_xyz.device)
    norm = torch.stack((mins, scales), dim=1).contiguous()
    pc._sh_bc7_texture_cache = (cache_key, handle, block_cols, norm)
    return handle, block_cols, norm

def _get_cached_attr_texture(pc: GaussianModel, attr_dir: str, fmt: str):
    if not attr_dir:
        raise ValueError(f"--sh_attr_dir is required when --sh_storage {fmt}_attr_mixed")
    attr_dir = os.path.abspath(attr_dir)
    cache_attr = f"_attr_{fmt}_texture_cache"
    cache_key = (attr_dir,)
    cached = getattr(pc, cache_attr, None)
    if cached is not None and cached[0] == cache_key:
        return cached[1], cached[2], cached[3]

    if fmt == "bc1":
        handle = load_bc1_texture(attr_dir, 0, 3)
    elif fmt == "bc7":
        handle = load_bc7_texture(attr_dir, 0, 3)
    else:
        raise ValueError(f"unsupported attr texture format {fmt}")
    block_cols = int(handle[4].item())
    norm_path = os.path.join(attr_dir, "normalization.json")
    with open(norm_path, "r", encoding="utf-8") as f:
        norm_meta = json.load(f)
    if int(norm_meta["start_coeff"]) != 0 or int(norm_meta["coeff_count"]) != 3:
        raise ValueError("attribute normalization metadata does not match expected 3-layer layout")
    mins = torch.tensor(norm_meta["mins"], dtype=torch.float32, device=pc.get_xyz.device)
    scales = torch.tensor(norm_meta["scales"], dtype=torch.float32, device=pc.get_xyz.device)
    norm = torch.stack((mins, scales), dim=1).contiguous()
    setattr(pc, cache_attr, (cache_key, handle, block_cols, norm))
    return handle, block_cols, norm

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, separate_sh = False, override_color = None, use_trained_exp=False):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    screenspace_points = torch.zeros_like(pc.get_xyz, requires_grad=True) + 0
    if screenspace_points.requires_grad:
        screenspace_points.retain_grad()

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        antialiasing=pipe.antialiasing,
        speedysplat_preprocess=getattr(pipe, "speedysplat_preprocess", False)
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    if pc.is_lightgaussian_vq_gpu:
        if torch.is_grad_enabled() or override_color is not None or pipe.convert_SHs_python or pipe.compute_cov3D_python:
            raise RuntimeError("LightGaussian GPU-fused VQ is inference-only and preprocesses in CUDA")
        rendered_image, radii, depth_image = rasterize_lightgaussian_vq_gpu(pc._lightgaussian_vq_gpu, raster_settings)
        rendered_image = rendered_image.clamp(0, 1)
        return {
            "render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter": (radii > 0).nonzero(),
            "radii": radii,
            "depth": depth_image,
        }

    if pc.is_rdo_vq_gpu:
        if torch.is_grad_enabled() or override_color is not None or pipe.convert_SHs_python or pipe.compute_cov3D_python:
            raise RuntimeError("RDO GPU-fused VQ is inference-only and preprocesses in CUDA")
        rendered_image, radii, depth_image = rasterize_rdo_vq_gpu(pc._rdo_vq_gpu, raster_settings)
        rendered_image = rendered_image.clamp(0, 1)
        return {
            "render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter": (radii > 0).nonzero(),
            "radii": radii,
            "depth": depth_image,
        }

    if pc.is_tmu_video_streaming:
        if torch.is_grad_enabled():
            raise RuntimeError("TMU video streaming is inference-only; render under torch.no_grad()")
        if override_color is not None or pipe.convert_SHs_python or pipe.compute_cov3D_python:
            raise RuntimeError("TMU video streaming performs its SH/covariance preprocessing in CUDA")
        if getattr(pipe, "sh_storage", "bc1_mixed") not in ("bc1_mixed", "tmu_video_stream"):
            raise RuntimeError("TMU video streaming requires --sh_storage bc1_mixed")
        source = pc._tmu_video_stream
        bc1_dir = getattr(pipe, "sh_bc6h_dir", "") or source["bc1_dir"]
        sh_texture, sh_texture_block_cols, sh_texture_norm = _get_cached_bc1_texture(pc, bc1_dir, 1, 15)
        if source.get("gpu_cache"):
            if getattr(pipe, "tmu_software_bc1", False):
                software_bc1_blocks = _get_cached_software_bc1_blocks(pc, bc1_dir, 15)
                rendered_image, radii, depth_image = rasterize_tmu_video_gpu_cache_software_bc1(
                    source, software_bc1_blocks, sh_texture_norm, raster_settings)
                rendered_image = rendered_image.clamp(0, 1)
                return {
                    "render": rendered_image,
                    "viewspace_points": screenspace_points,
                    "visibility_filter": (radii > 0).nonzero(),
                    "radii": radii,
                    "depth": depth_image,
                }
            stream_rasterize = rasterize_tmu_video_gpu_cache
        else:
            stream_rasterize = (
                rasterize_tmu_nvdec_stream if source.get("backend") == "nvdec"
                else rasterize_tmu_hevc_stream if source.get("backend") == "hevc"
                else rasterize_tmu_video_stream
            )
        rendered_image, radii, depth_image = stream_rasterize(
            source, sh_texture, sh_texture_norm, sh_texture_block_cols, raster_settings)
        rendered_image = rendered_image.clamp(0, 1)
        return {
            "render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter": (radii > 0).nonzero(),
            "radii": radii,
            "depth": depth_image,
        }

    sh_storage = getattr(pipe, "sh_storage", "global")
    if override_color is None and sh_storage in ("bc6h", "bc6h_mixed", "bc1_mixed", "bc7_mixed", "bc1_full", "bc7_full", "bc1_attr_mixed", "bc7_attr_mixed", "bc1_attr_full", "bc7_attr_full"):
        if torch.is_grad_enabled():
            raise RuntimeError(f"--sh_storage {sh_storage} is an inference-only prototype")
        if not getattr(pipe, "sh_bc6h_presorted", False):
            _apply_morton_order_once(pc, getattr(pipe, "sh_morton_order", ""))

    means3D = pc.get_xyz
    means2D = screenspace_points
    attr_texture = None
    attr_texture_norm = None
    attr_texture_block_cols = 0
    attr_storage_mode = 0
    uses_attr_texture = sh_storage in ("bc1_attr_mixed", "bc7_attr_mixed", "bc1_attr_full", "bc7_attr_full")
    opacity = None if uses_attr_texture else pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None

    if pipe.compute_cov3D_python:
        if uses_attr_texture:
            raise RuntimeError("--compute_cov3D_python is not supported when opacity/scaling/rotation are stored in compressed attribute textures")
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        if not uses_attr_texture:
            scales = pc.get_scaling
            rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    sh_texture = None
    sh_texture_norm = None
    sh_texture_block_cols = 0
    sh_storage_mode = 0
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            if getattr(pipe, "sh_storage", "global") in ("bc6h_mixed", "bc1_mixed", "bc7_mixed", "bc1_full", "bc7_full", "bc1_attr_mixed", "bc7_attr_mixed", "bc1_attr_full", "bc7_attr_full"):
                raise RuntimeError("--convert_SHs_python is not supported with mixed compressed SH storage because SH1-15 live only in the texture")
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            if separate_sh and getattr(pipe, "sh_storage", "global") == "global":
                dc, shs = pc.get_features_dc, pc.get_features_rest
            else:
                sh_storage = getattr(pipe, "sh_storage", "global")
                if sh_storage == "texture":
                    if torch.is_grad_enabled():
                        raise RuntimeError("--sh_storage texture is an inference-only prototype")
                    sh_texture, sh_texture_block_cols = _get_cached_sh_texture(pc)
                    sh_storage_mode = 1
                    shs = None
                elif sh_storage == "bc6h":
                    sh_texture, sh_texture_block_cols = _get_cached_bc6h_texture(pc, getattr(pipe, "sh_bc6h_dir", ""))
                    sh_storage_mode = 2
                    shs = None
                elif sh_storage == "bc6h_mixed":
                    sh_texture, sh_texture_block_cols = _get_cached_bc6h_texture(pc, getattr(pipe, "sh_bc6h_dir", ""), 1, 15)
                    sh_storage_mode = 3
                    shs = pc.get_features_dc
                elif sh_storage == "bc1_mixed":
                    sh_texture, sh_texture_block_cols, sh_texture_norm = _get_cached_bc1_texture(pc, getattr(pipe, "sh_bc6h_dir", ""), 1, 15)
                    sh_storage_mode = 4
                    shs = pc.get_features_dc
                elif sh_storage == "bc7_mixed":
                    sh_texture, sh_texture_block_cols, sh_texture_norm = _get_cached_bc7_texture(pc, getattr(pipe, "sh_bc6h_dir", ""), 1, 15)
                    sh_storage_mode = 4
                    shs = pc.get_features_dc
                elif sh_storage == "bc1_attr_mixed":
                    sh_texture, sh_texture_block_cols, sh_texture_norm = _get_cached_bc1_texture(pc, getattr(pipe, "sh_bc6h_dir", ""), 1, 15)
                    attr_texture, attr_texture_block_cols, attr_texture_norm = _get_cached_attr_texture(pc, getattr(pipe, "sh_attr_dir", ""), "bc1")
                    sh_storage_mode = 4
                    attr_storage_mode = 1
                    shs = pc.get_features_dc
                elif sh_storage == "bc7_attr_mixed":
                    sh_texture, sh_texture_block_cols, sh_texture_norm = _get_cached_bc7_texture(pc, getattr(pipe, "sh_bc6h_dir", ""), 1, 15)
                    attr_texture, attr_texture_block_cols, attr_texture_norm = _get_cached_attr_texture(pc, getattr(pipe, "sh_attr_dir", ""), "bc7")
                    sh_storage_mode = 4
                    attr_storage_mode = 1
                    shs = pc.get_features_dc
                elif sh_storage == "bc1_attr_full":
                    sh_texture, sh_texture_block_cols, sh_texture_norm = _get_cached_bc1_texture(pc, getattr(pipe, "sh_bc6h_dir", ""), 0, 16)
                    attr_texture, attr_texture_block_cols, attr_texture_norm = _get_cached_attr_texture(pc, getattr(pipe, "sh_attr_dir", ""), "bc1")
                    sh_storage_mode = 5
                    attr_storage_mode = 1
                    shs = None
                elif sh_storage == "bc7_attr_full":
                    sh_texture, sh_texture_block_cols, sh_texture_norm = _get_cached_bc7_texture(pc, getattr(pipe, "sh_bc6h_dir", ""), 0, 16)
                    attr_texture, attr_texture_block_cols, attr_texture_norm = _get_cached_attr_texture(pc, getattr(pipe, "sh_attr_dir", ""), "bc7")
                    sh_storage_mode = 5
                    attr_storage_mode = 1
                    shs = None
                elif sh_storage == "bc1_full":
                    sh_texture, sh_texture_block_cols, sh_texture_norm = _get_cached_bc1_texture(pc, getattr(pipe, "sh_bc6h_dir", ""), 0, 16)
                    sh_storage_mode = 5
                    shs = None
                elif sh_storage == "bc7_full":
                    sh_texture, sh_texture_block_cols, sh_texture_norm = _get_cached_bc7_texture(pc, getattr(pipe, "sh_bc6h_dir", ""), 0, 16)
                    sh_storage_mode = 5
                    shs = None
                else:
                    shs = pc.get_features
    else:
        colors_precomp = override_color

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    if separate_sh:
        rendered_image, radii, depth_image = rasterizer(
            means3D = means3D,
            means2D = means2D,
            dc = dc,
            shs = shs,
            sh_texture = sh_texture,
            sh_texture_norm = sh_texture_norm,
            sh_texture_block_cols = sh_texture_block_cols,
            sh_storage_mode = sh_storage_mode,
            colors_precomp = colors_precomp,
            opacities = opacity,
            scales = scales,
            rotations = rotations,
            attr_texture = attr_texture,
            attr_texture_norm = attr_texture_norm,
            attr_texture_block_cols = attr_texture_block_cols,
            attr_storage_mode = attr_storage_mode,
            cov3D_precomp = cov3D_precomp)
    else:
        rendered_image, radii, depth_image = rasterizer(
            means3D = means3D,
            means2D = means2D,
            shs = shs,
            sh_texture = sh_texture,
            sh_texture_norm = sh_texture_norm,
            sh_texture_block_cols = sh_texture_block_cols,
            sh_storage_mode = sh_storage_mode,
            colors_precomp = colors_precomp,
            opacities = opacity,
            scales = scales,
            rotations = rotations,
            attr_texture = attr_texture,
            attr_texture_norm = attr_texture_norm,
            attr_texture_block_cols = attr_texture_block_cols,
            attr_storage_mode = attr_storage_mode,
            cov3D_precomp = cov3D_precomp)
        
    # Apply exposure to rendered image (training only)
    if use_trained_exp:
        exposure = pc.get_exposure_from_name(viewpoint_camera.image_name)
        rendered_image = torch.matmul(rendered_image.permute(1, 2, 0), exposure[:3, :3]).permute(2, 0, 1) + exposure[:3, 3,   None, None]

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    rendered_image = rendered_image.clamp(0, 1)
    out = {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter" : (radii > 0).nonzero(),
        "radii": radii,
        "depth" : depth_image
        }
    
    return out

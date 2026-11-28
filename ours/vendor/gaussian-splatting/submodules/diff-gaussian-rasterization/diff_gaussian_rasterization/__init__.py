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

from typing import NamedTuple
import torch.nn as nn
import torch
from . import _C

def load_bc6h_texture(directory: str, first_coeff: int = 0, coeff_count: int = 16):
    return _C.load_bc6h_texture(directory, first_coeff, coeff_count)

def load_bc1_texture(directory: str, first_coeff: int = 0, coeff_count: int = 16):
    return _C.load_bc1_texture(directory, first_coeff, coeff_count)

def load_bc7_texture(directory: str, first_coeff: int = 0, coeff_count: int = 16):
    return _C.load_bc7_texture(directory, first_coeff, coeff_count)

def cpu_deep_copy_tuple(input_tuple):
    copied_tensors = [item.cpu().clone() if isinstance(item, torch.Tensor) else item for item in input_tuple]
    return tuple(copied_tensors)

def rasterize_gaussians(
    means3D,
    means2D,
    sh,
    sh_texture,
    sh_texture_norm,
    sh_texture_block_cols,
    sh_storage_mode,
    colors_precomp,
    opacities,
    scales,
    rotations,
    attr_texture,
    attr_texture_norm,
    attr_texture_block_cols,
    attr_storage_mode,
    cov3Ds_precomp,
    raster_settings,
):
    return _RasterizeGaussians.apply(
        means3D,
        means2D,
        sh,
        sh_texture,
        sh_texture_norm,
        sh_texture_block_cols,
        sh_storage_mode,
        colors_precomp,
        opacities,
        scales,
        rotations,
        attr_texture,
        attr_texture_norm,
        attr_texture_block_cols,
        attr_storage_mode,
        cov3Ds_precomp,
        raster_settings,
    )

def rasterize_tmu_video_stream(source, sh_texture, sh_texture_norm, sh_texture_block_cols, raster_settings):
    """Inference-only compact3 video path; source tensors must stay on CPU."""
    args = (
        raster_settings.bg, source["xyz"], source["sh0"], source["scale"],
        source["rotxyz"], source["packed"], source["ranges"],
        raster_settings.viewmatrix, raster_settings.projmatrix,
        raster_settings.scale_modifier, raster_settings.tanfovx, raster_settings.tanfovy,
        raster_settings.image_height, raster_settings.image_width, raster_settings.sh_degree,
        raster_settings.campos, sh_texture, sh_texture_norm, sh_texture_block_cols,
        source["frame_count"], source["frame_width"], source["frame_height"],
        source["gaussians_per_frame"], raster_settings.prefiltered,
        raster_settings.antialiasing, raster_settings.speedysplat_preprocess,
        raster_settings.debug, source["batch_size"],
    )
    _, color, radii, _, _, _, depth = _C.rasterize_gaussians_tmu_video_stream(*args)
    return color, radii, depth

def rasterize_tmu_video_gpu_cache(source, sh_texture, sh_texture_norm, sh_texture_block_cols, raster_settings):
    """Throughput path: quantized YUV and FP16 xyz stay on CUDA between views."""
    args = (
        raster_settings.bg, source["xyz"], source["sh0"], source["scale"],
        source["rotxyz"], source["packed"], source["ranges"],
        raster_settings.viewmatrix, raster_settings.projmatrix,
        raster_settings.scale_modifier, raster_settings.tanfovx, raster_settings.tanfovy,
        raster_settings.image_height, raster_settings.image_width, raster_settings.sh_degree,
        raster_settings.campos, sh_texture, sh_texture_norm, sh_texture_block_cols,
        source["frame_count"], source["frame_width"], source["frame_height"],
        source["gaussians_per_frame"], raster_settings.prefiltered,
        raster_settings.antialiasing, raster_settings.speedysplat_preprocess,
        raster_settings.debug,
    )
    _, color, radii, _, _, _, depth = _C.rasterize_gaussians_tmu_video_gpu_cache(*args)
    return color, radii, depth

def rasterize_tmu_video_gpu_cache_software_bc1(source, software_bc1_blocks, sh_texture_norm, raster_settings):
    """Controlled baseline: global-memory BC1 blocks with manual CUDA decode."""
    args = (
        raster_settings.bg, source["xyz"], source["sh0"], source["scale"],
        source["rotxyz"], source["packed"], source["ranges"],
        raster_settings.viewmatrix, raster_settings.projmatrix,
        raster_settings.scale_modifier, raster_settings.tanfovx, raster_settings.tanfovy,
        raster_settings.image_height, raster_settings.image_width, raster_settings.sh_degree,
        raster_settings.campos, software_bc1_blocks, sh_texture_norm,
        source["frame_count"], source["frame_width"], source["frame_height"],
        source["gaussians_per_frame"], raster_settings.prefiltered,
        raster_settings.antialiasing, raster_settings.speedysplat_preprocess,
        raster_settings.debug,
    )
    _, color, radii, _, _, _, depth = _C.rasterize_gaussians_tmu_video_gpu_cache_software_bc1(*args)
    return color, radii, depth

def rasterize_lightgaussian_vq_gpu(source, raster_settings):
    """GPU-fused LightGaussian VQ lookup; never expands dense SH on CUDA."""
    args = (
        raster_settings.bg, source["xyz"], source["other"], source["non_vq_mask"],
        source["packed_vq_indices"], source["codebook"], source["non_vq_feats"],
        source["non_vq_prefix_256"], raster_settings.viewmatrix, raster_settings.projmatrix,
        raster_settings.scale_modifier, raster_settings.tanfovx, raster_settings.tanfovy,
        raster_settings.image_height, raster_settings.image_width, raster_settings.sh_degree,
        raster_settings.campos, raster_settings.prefiltered, raster_settings.antialiasing,
        raster_settings.speedysplat_preprocess, raster_settings.debug,
    )
    _, color, radii, _, _, _, depth = _C.rasterize_gaussians_lightgaussian_vq_gpu(*args)
    return color, radii, depth

def rasterize_rdo_vq_gpu(source, raster_settings):
    """GPU-fused RDO VQ lookup from official entropy-decoded compact indexes."""
    args = (
        raster_settings.bg, source["xyz"], source["cb_scale"], source["cb_rot"],
        source["cb_dc"], source["cb_sh1"], source["cb_sh2"], source["cb_sh3"],
        source["idx_scale"], source["idx_rot"], source["idx_dc"], source["idx_sh1"],
        source["idx_sh2"], source["idx_sh3"], source["idx_opa"],
        source["opacity_step_size"], source["min_opacity"],
        raster_settings.viewmatrix, raster_settings.projmatrix,
        raster_settings.scale_modifier, raster_settings.tanfovx, raster_settings.tanfovy,
        raster_settings.image_height, raster_settings.image_width, raster_settings.sh_degree,
        raster_settings.campos, raster_settings.prefiltered, raster_settings.antialiasing,
        raster_settings.speedysplat_preprocess, raster_settings.debug,
    )
    _, color, radii, _, _, _, depth = _C.rasterize_gaussians_rdo_vq_gpu(*args)
    return color, radii, depth

def rasterize_tmu_hevc_stream(source, sh_texture, sh_texture_norm, sh_texture_block_cols, raster_settings):
    """Frame-streaming HEVC source; ffmpeg/NVDEC never materializes .raw files."""
    paths = source["bitstreams"]
    args = (
        raster_settings.bg, source["xyz"], source["ranges"], raster_settings.viewmatrix,
        raster_settings.projmatrix, raster_settings.scale_modifier, raster_settings.tanfovx,
        raster_settings.tanfovy, raster_settings.image_height, raster_settings.image_width,
        raster_settings.sh_degree, raster_settings.campos, sh_texture, sh_texture_norm,
        sh_texture_block_cols, paths["sh_coeff_00"], paths["scale_xyz"],
        paths["rotation_xyz"], paths["packed_attr"], source["decoder"],
        source["frame_count"], source["frame_width"], source["frame_height"],
        source["gaussians_per_frame"], raster_settings.prefiltered,
        raster_settings.antialiasing, raster_settings.speedysplat_preprocess,
        raster_settings.debug, source["batch_size"],
    )
    _, color, radii, _, _, _, depth = _C.rasterize_gaussians_tmu_hevc_stream(*args)
    return color, radii, depth

def rasterize_tmu_nvdec_stream(source, sh_texture, sh_texture_norm, sh_texture_block_cols, raster_settings):
    """Direct HEVC/NVDEC device-frame source; no rawvideo is materialized on CPU."""
    paths = source["bitstreams"]
    args = (
        raster_settings.bg, source["xyz"], source["ranges"], raster_settings.viewmatrix,
        raster_settings.projmatrix, raster_settings.scale_modifier, raster_settings.tanfovx,
        raster_settings.tanfovy, raster_settings.image_height, raster_settings.image_width,
        raster_settings.sh_degree, raster_settings.campos, sh_texture, sh_texture_norm,
        sh_texture_block_cols, paths["sh_coeff_00"], paths["scale_xyz"],
        paths["rotation_xyz"], paths["packed_attr"], source["frame_count"],
        source["frame_width"], source["frame_height"], source["gaussians_per_frame"],
        raster_settings.prefiltered, raster_settings.antialiasing,
        raster_settings.speedysplat_preprocess, raster_settings.debug, source["batch_size"],
    )
    _, color, radii, _, _, _, depth = _C.rasterize_gaussians_tmu_nvdec_stream(*args)
    return color, radii, depth

class _RasterizeGaussians(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        sh,
        sh_texture,
        sh_texture_norm,
        sh_texture_block_cols,
        sh_storage_mode,
        colors_precomp,
        opacities,
        scales,
        rotations,
        attr_texture,
        attr_texture_norm,
        attr_texture_block_cols,
        attr_storage_mode,
        cov3Ds_precomp,
        raster_settings,
    ):

        # Restructure arguments the way that the C++ lib expects them
        args = (
            raster_settings.bg, 
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.image_height,
            raster_settings.image_width,
            sh,
            sh_texture,
            sh_texture_norm,
            sh_texture_block_cols,
            sh_storage_mode,
            raster_settings.sh_degree,
            raster_settings.campos,
            attr_texture,
            attr_texture_norm,
            attr_texture_block_cols,
            attr_storage_mode,
            raster_settings.prefiltered,
            raster_settings.antialiasing,
            raster_settings.speedysplat_preprocess,
            raster_settings.debug
        )

        # Invoke C++/CUDA rasterizer
        num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer, invdepths = _C.rasterize_gaussians(*args)

        # Keep relevant tensors for backward
        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.save_for_backward(colors_precomp, means3D, scales, rotations, cov3Ds_precomp, radii, sh, opacities, geomBuffer, binningBuffer, imgBuffer)
        return color, radii, invdepths

    @staticmethod
    def backward(ctx, grad_out_color, _, grad_out_depth):

        # Restore necessary values from context
        num_rendered = ctx.num_rendered
        raster_settings = ctx.raster_settings
        colors_precomp, means3D, scales, rotations, cov3Ds_precomp, radii, sh, opacities, geomBuffer, binningBuffer, imgBuffer = ctx.saved_tensors

        # Restructure args as C++ method expects them
        args = (raster_settings.bg,
                means3D, 
                radii, 
                colors_precomp, 
                opacities,
                scales, 
                rotations, 
                raster_settings.scale_modifier, 
                cov3Ds_precomp, 
                raster_settings.viewmatrix, 
                raster_settings.projmatrix, 
                raster_settings.tanfovx, 
                raster_settings.tanfovy, 
                grad_out_color,
                grad_out_depth, 
                sh, 
                raster_settings.sh_degree, 
                raster_settings.campos,
                geomBuffer,
                num_rendered,
                binningBuffer,
                imgBuffer,
                raster_settings.antialiasing,
                raster_settings.debug)

        # Compute gradients for relevant tensors by invoking backward method
        grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations = _C.rasterize_gaussians_backward(*args)        

        grads = (
            grad_means3D,
            grad_means2D,
            grad_sh,
            None,
            None,
            None,
            None,
            grad_colors_precomp,
            grad_opacities,
            grad_scales,
            grad_rotations,
            None,
            None,
            None,
            None,
            grad_cov3Ds_precomp,
            None,
        )

        return grads

class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int 
    tanfovx : float
    tanfovy : float
    bg : torch.Tensor
    scale_modifier : float
    viewmatrix : torch.Tensor
    projmatrix : torch.Tensor
    sh_degree : int
    campos : torch.Tensor
    prefiltered : bool
    debug : bool
    antialiasing : bool
    speedysplat_preprocess : bool

class GaussianRasterizer(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def markVisible(self, positions):
        # Mark visible points (based on frustum culling for camera) with a boolean 
        with torch.no_grad():
            raster_settings = self.raster_settings
            visible = _C.mark_visible(
                positions,
                raster_settings.viewmatrix,
                raster_settings.projmatrix)
            
        return visible

    def forward(self, means3D, means2D, opacities, shs = None, sh_texture = None, sh_texture_norm = None, sh_texture_block_cols = 0, sh_storage_mode = 0, colors_precomp = None, scales = None, rotations = None, attr_texture = None, attr_texture_norm = None, attr_texture_block_cols = 0, attr_storage_mode = 0, cov3D_precomp = None):
        
        raster_settings = self.raster_settings

        use_texture_sh = sh_storage_mode != 0
        if ((shs is None and not use_texture_sh) and colors_precomp is None) or ((shs is not None or use_texture_sh) and colors_precomp is not None):
            raise Exception('Please provide excatly one of either SHs or precomputed colors!')
        
        use_texture_attr = attr_storage_mode != 0
        if (((scales is None or rotations is None) and cov3D_precomp is None and not use_texture_attr) or ((scales is not None or rotations is not None or use_texture_attr) and cov3D_precomp is not None)):
            raise Exception('Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!')
        
        if shs is None:
            shs = torch.Tensor([])
        if sh_texture is None:
            sh_texture = torch.Tensor([])
        if sh_texture_norm is None:
            sh_texture_norm = torch.Tensor([])
        if colors_precomp is None:
            colors_precomp = torch.Tensor([])
        if opacities is None:
            opacities = torch.Tensor([])

        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if attr_texture is None:
            attr_texture = torch.Tensor([])
        if attr_texture_norm is None:
            attr_texture_norm = torch.Tensor([])
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([])

        # Invoke C++/CUDA rasterization routine
        return rasterize_gaussians(
            means3D,
            means2D,
            shs,
            sh_texture,
            sh_texture_norm,
            sh_texture_block_cols,
            sh_storage_mode,
            colors_precomp,
            opacities,
            scales, 
            rotations,
            attr_texture,
            attr_texture_norm,
            attr_texture_block_cols,
            attr_storage_mode,
            cov3D_precomp,
            raster_settings, 
        )

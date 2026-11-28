/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#pragma once
#include <torch/extension.h>
#include <cstdio>
#include <tuple>
#include <string>
	
std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansCUDA(
	const torch::Tensor& background,
	const torch::Tensor& means3D,
    const torch::Tensor& colors,
    const torch::Tensor& opacity,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const float tan_fovx, 
	const float tan_fovy,
    const int image_height,
	const int image_width,
	const torch::Tensor& sh,
	const torch::Tensor& sh_texture,
	const torch::Tensor& sh_texture_norm,
	const int sh_texture_block_cols,
	const int sh_storage_mode,
	const int degree,
	const torch::Tensor& campos,
	const torch::Tensor& attr_texture,
	const torch::Tensor& attr_texture_norm,
	const int attr_texture_block_cols,
	const int attr_storage_mode,
	const bool prefiltered,
	const bool antialiasing,
	const bool speedysplat_preprocess,
	const bool debug);

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansTMUVideoStreamCUDA(
	const torch::Tensor& background, const torch::Tensor& xyz,
	const torch::Tensor& video_sh0, const torch::Tensor& video_scale,
	const torch::Tensor& video_rotxyz, const torch::Tensor& video_packed,
	const torch::Tensor& quant_minmax, const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix, const float scale_modifier,
	const float tan_fovx, const float tan_fovy, const int image_height,
	const int image_width, const int degree, const torch::Tensor& campos,
	const torch::Tensor& sh_texture, const torch::Tensor& sh_texture_norm,
	const int sh_texture_block_cols, const int frame_count, const int frame_width,
	const int frame_height, const int gaussians_per_frame, const bool prefiltered,
	const bool antialiasing, const bool speedysplat_preprocess, const bool debug,
	const int batch_size);

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansTMUVideoGPUCacheCUDA(
	const torch::Tensor& background, const torch::Tensor& xyz,
	const torch::Tensor& video_sh0, const torch::Tensor& video_scale,
	const torch::Tensor& video_rotxyz, const torch::Tensor& video_packed,
	const torch::Tensor& quant_minmax, const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix, const float scale_modifier,
	const float tan_fovx, const float tan_fovy, const int image_height,
	const int image_width, const int degree, const torch::Tensor& campos,
	const torch::Tensor& sh_texture, const torch::Tensor& sh_texture_norm,
	const int sh_texture_block_cols, const int frame_count, const int frame_width,
	const int frame_height, const int gaussians_per_frame, const bool prefiltered,
	const bool antialiasing, const bool speedysplat_preprocess, const bool debug);

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansTMUVideoGPUCacheSoftwareBC1CUDA(
	const torch::Tensor& background, const torch::Tensor& xyz,
	const torch::Tensor& video_sh0, const torch::Tensor& video_scale,
	const torch::Tensor& video_rotxyz, const torch::Tensor& video_packed,
	const torch::Tensor& quant_minmax, const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix, const float scale_modifier,
	const float tan_fovx, const float tan_fovy, const int image_height,
	const int image_width, const int degree, const torch::Tensor& campos,
	const torch::Tensor& software_bc1_blocks, const torch::Tensor& sh_texture_norm,
	const int frame_count, const int frame_width, const int frame_height,
	const int gaussians_per_frame, const bool prefiltered, const bool antialiasing,
	const bool speedysplat_preprocess, const bool debug);

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansLightGaussianVQGPUCUDA(
	const torch::Tensor& background, const torch::Tensor& xyz, const torch::Tensor& other,
	const torch::Tensor& non_vq_mask, const torch::Tensor& packed_vq_indices,
	const torch::Tensor& codebook, const torch::Tensor& non_vq_feats,
	const torch::Tensor& non_vq_prefix_256, const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix, const float scale_modifier, const float tan_fovx,
	const float tan_fovy, const int image_height, const int image_width, const int degree,
	const torch::Tensor& campos, const bool prefiltered, const bool antialiasing,
	const bool speedysplat_preprocess, const bool debug);

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansRDOVQGPUCUDA(
	const torch::Tensor& background, const torch::Tensor& xyz,
	const torch::Tensor& cb_scale, const torch::Tensor& cb_rot, const torch::Tensor& cb_dc,
	const torch::Tensor& cb_sh1, const torch::Tensor& cb_sh2, const torch::Tensor& cb_sh3,
	const torch::Tensor& idx_scale, const torch::Tensor& idx_rot, const torch::Tensor& idx_dc,
	const torch::Tensor& idx_sh1, const torch::Tensor& idx_sh2, const torch::Tensor& idx_sh3,
	const torch::Tensor& idx_opa, const float opacity_step, const float min_opacity,
	const torch::Tensor& viewmatrix, const torch::Tensor& projmatrix, const float scale_modifier,
	const float tan_fovx, const float tan_fovy, const int image_height, const int image_width,
	const int degree, const torch::Tensor& campos, const bool prefiltered,
	const bool antialiasing, const bool speedysplat_preprocess, const bool debug);

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansTMUHEVCStreamCUDA(
	const torch::Tensor& background, const torch::Tensor& xyz,
	const torch::Tensor& quant_minmax, const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix, const float scale_modifier, const float tan_fovx,
	const float tan_fovy, const int image_height, const int image_width, const int degree,
	const torch::Tensor& campos, const torch::Tensor& sh_texture,
	const torch::Tensor& sh_texture_norm, const int sh_texture_block_cols,
	const std::string& sh0_path, const std::string& scale_path,
	const std::string& rotxyz_path, const std::string& packed_path,
	const std::string& decoder, const int frame_count, const int frame_width,
	const int frame_height, const int gaussians_per_frame, const bool prefiltered,
	const bool antialiasing, const bool speedysplat_preprocess, const bool debug,
	const int batch_size);

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansTMUNVDECStreamCUDA(
	const torch::Tensor& background, const torch::Tensor& xyz,
	const torch::Tensor& quant_minmax, const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix, const float scale_modifier, const float tan_fovx,
	const float tan_fovy, const int image_height, const int image_width, const int degree,
	const torch::Tensor& campos, const torch::Tensor& sh_texture,
	const torch::Tensor& sh_texture_norm, const int sh_texture_block_cols,
	const std::string& sh0_path, const std::string& scale_path,
	const std::string& rotxyz_path, const std::string& packed_path,
	const int frame_count, const int frame_width, const int frame_height,
	const int gaussians_per_frame, const bool prefiltered, const bool antialiasing,
	const bool speedysplat_preprocess, const bool debug, const int batch_size);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
 RasterizeGaussiansBackwardCUDA(
 	const torch::Tensor& background,
	const torch::Tensor& means3D,
	const torch::Tensor& radii,
    const torch::Tensor& colors,
	const torch::Tensor& scales,
	const torch::Tensor& opacities,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
	const float tan_fovx, 
	const float tan_fovy,
    const torch::Tensor& dL_dout_color,
	const torch::Tensor& dL_dout_invdepth,
	const torch::Tensor& sh,
	const int degree,
	const torch::Tensor& campos,
	const torch::Tensor& geomBuffer,
	const int R,
	const torch::Tensor& binningBuffer,
	const torch::Tensor& imageBuffer,
	const bool antialiasing,
	const bool debug);
		
torch::Tensor markVisible(
		torch::Tensor& means3D,
		torch::Tensor& viewmatrix,
		torch::Tensor& projmatrix);

torch::Tensor LoadBC6HTextureCUDA(const std::string& directory, const int first_coeff = 0, const int coeff_count = 16);
torch::Tensor LoadBC1TextureCUDA(const std::string& directory, const int first_coeff = 0, const int coeff_count = 16);
torch::Tensor LoadBC7TextureCUDA(const std::string& directory, const int first_coeff = 0, const int coeff_count = 16);

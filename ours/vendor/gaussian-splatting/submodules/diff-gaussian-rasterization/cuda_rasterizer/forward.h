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

#ifndef CUDA_RASTERIZER_FORWARD_H_INCLUDED
#define CUDA_RASTERIZER_FORWARD_H_INCLUDED

#include <cuda.h>
#include "cuda_runtime.h"
#include <cuda_fp16.h>
#include "device_launch_parameters.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

namespace FORWARD
{
	// Perform initial steps for each Gaussian prior to rasterization.
	void preprocess(int P, int D, int M,
		const float* orig_points,
		const glm::vec3* scales,
		const float scale_modifier,
		const glm::vec4* rotations,
		const float* opacities,
		const float* shs,
		cudaTextureObject_t sh_texture,
		const float* sh_texture_norm,
		int sh_texture_block_cols,
		int sh_storage_mode,
		cudaTextureObject_t attr_texture,
		const float* attr_texture_norm,
		int attr_texture_block_cols,
		int attr_storage_mode,
		bool* clamped,
		const float* cov3D_precomp,
		const float* colors_precomp,
		const float* viewmatrix,
		const float* projmatrix,
		const glm::vec3* cam_pos,
		const int W, int H,
		const float focal_x, float focal_y,
		const float tan_fovx, float tan_fovy,
		int* radii,
		float2* points_xy_image,
		float* depths,
		float* cov3Ds,
		float* colors,
		float4* conic_opacity,
		const dim3 grid,
		uint32_t* tiles_touched,
		bool prefiltered,
		bool antialiasing,
		bool speedysplat_preprocess);

	// Batch inputs are decoded dynamic parameters.  Outputs use global Gaussian
	// indexing via batch_offset; high-order SH is fetched from the persistent
	// BC1 texture with that same global index.
	void preprocess_tmu_video_batch(
		int blocks, int batch_offset, int batch_count, int D,
		const float* xyz_batch, const float* sh0_batch, const float* raw_other_batch,
		float scale_modifier, cudaTextureObject_t sh_texture, const float* sh_texture_norm,
		int sh_texture_block_cols, bool* clamped, const float* viewmatrix,
		const float* projmatrix, const glm::vec3* cam_pos, int W, int H,
		float focal_x, float focal_y, float tan_fovx, float tan_fovy, int* radii,
		float2* means2D, float* depths, float* cov3Ds, float* rgb,
		float4* conic_opacity, dim3 grid, uint32_t* tiles_touched,
		bool prefiltered, bool antialiasing, bool speedysplat_preprocess,
		cudaStream_t stream);

	void preprocess_tmu_video_gpu_cache(
		int blocks, int P, int D, const void* xyz, bool xyz_fp16,
		const uint8_t* video_sh0, const uint8_t* video_scale,
		const uint8_t* video_rotxyz, const uint8_t* video_packed,
		const float* quant_minmax, int frame_width, int frame_height,
		int gaussians_per_frame, float scale_modifier,
		cudaTextureObject_t sh_texture, const float* sh_texture_norm,
		int sh_texture_block_cols, bool* clamped, const float* viewmatrix,
		const float* projmatrix, const glm::vec3* cam_pos, int W, int H,
		float focal_x, float focal_y, float tan_fovx, float tan_fovy, int* radii,
		float2* means2D, float* depths, float* cov3Ds, float* rgb,
		float4* conic_opacity, dim3 grid, uint32_t* tiles_touched,
		bool prefiltered, bool antialiasing, bool speedysplat_preprocess,
		cudaStream_t stream);

	// Same dynamic-attribute path, but SH1--15 are decoded manually from
	// ordinary global-memory BC1 blocks rather than a CUDA texture object.
	void preprocess_tmu_video_gpu_cache_software_bc1(
		int blocks, int P, int D, const void* xyz, bool xyz_fp16,
		const uint8_t* video_sh0, const uint8_t* video_scale,
		const uint8_t* video_rotxyz, const uint8_t* video_packed,
		const float* quant_minmax, int frame_width, int frame_height,
		int gaussians_per_frame, float scale_modifier, const uint8_t* software_bc1_blocks,
		int software_bc1_blocks_per_layer, const float* sh_texture_norm,
		bool* clamped, const float* viewmatrix, const float* projmatrix, const glm::vec3* cam_pos,
		int W, int H, float focal_x, float focal_y, float tan_fovx, float tan_fovy, int* radii,
		float2* means2D, float* depths, float* cov3Ds, float* rgb, float4* conic_opacity,
		dim3 grid, uint32_t* tiles_touched, bool prefiltered, bool antialiasing,
		bool speedysplat_preprocess, cudaStream_t stream);

	// LightGaussian VQ inference path. The packed 13-bit index stream, mask,
	// codebook and FP16 exception stream stay compressed on CUDA; no dense
	// [P,48] SH tensor is materialized.
	void preprocess_lightgaussian_vq_gpu(
		int blocks, int P, int D, const __half* xyz, const __half* other,
		const uint8_t* non_vq_mask, const uint8_t* packed_vq_indices,
		const __half* codebook, const __half* non_vq_feats,
		const int* non_vq_prefix_256, float scale_modifier, bool* clamped,
		const float* viewmatrix, const float* projmatrix, const glm::vec3* cam_pos,
		int W, int H, float focal_x, float focal_y, float tan_fovx, float tan_fovy,
		int* radii, float2* means2D, float* depths, float* cov3Ds, float* rgb,
		float4* conic_opacity, dim3 grid, uint32_t* tiles_touched,
		bool prefiltered, bool antialiasing, bool speedysplat_preprocess,
		cudaStream_t stream);

	// End-to-end HEVC/NVDEC path: the four pointers address only the currently
	// decoded YUV444 frame. Results are written at global Gaussian IDs.
	void preprocess_tmu_video_nvdec_batch(
		int blocks, int batch_offset, int batch_count, int frame_base, int D,
		const void* xyz, bool xyz_fp16, const uint8_t* video_sh0,
		const uint8_t* video_scale, const uint8_t* video_rotxyz,
		const uint8_t* video_packed, const float* quant_minmax, int frame_width,
		int frame_height, int gaussians_per_frame, float scale_modifier,
		cudaTextureObject_t sh_texture, const float* sh_texture_norm, int sh_texture_block_cols,
		bool* clamped, const float* viewmatrix, const float* projmatrix, const glm::vec3* cam_pos,
		int W, int H, float focal_x, float focal_y, float tan_fovx, float tan_fovy, int* radii,
		float2* means2D, float* depths, float* cov3Ds, float* rgb, float4* conic_opacity,
		dim3 grid, uint32_t* tiles_touched, bool prefiltered, bool antialiasing,
		bool speedysplat_preprocess, cudaStream_t stream);

	// RDO-Gaussian: all arithmetic coding is recovered once at load time into
	// compact index streams.  This path performs the multi-codebook VQ lookup
	// directly in preprocess and never materializes dense per-Gaussian SH.
	void preprocess_rdo_vq_gpu(
		int blocks, int P, int D, const __half* xyz,
		const float* cb_scale, const float* cb_rot, const float* cb_dc,
		const float* cb_sh1, const float* cb_sh2, const float* cb_sh3,
		const uint16_t* idx_scale, const uint16_t* idx_rot, const uint16_t* idx_dc,
		const uint16_t* idx_sh1, const uint16_t* idx_sh2, const uint16_t* idx_sh3,
		const uint8_t* idx_opa, float opacity_step, float min_opacity,
		float scale_modifier, bool* clamped, const float* viewmatrix,
		const float* projmatrix, const glm::vec3* cam_pos, int W, int H,
		float focal_x, float focal_y, float tan_fovx, float tan_fovy, int* radii,
		float2* means2D, float* depths, float* cov3Ds, float* rgb,
		float4* conic_opacity, dim3 grid, uint32_t* tiles_touched,
		bool prefiltered, bool antialiasing, bool speedysplat_preprocess,
		cudaStream_t stream);

	// Main rasterization method.
	void render(
		const dim3 grid, dim3 block,
		const uint2* ranges,
		const uint32_t* point_list,
		int W, int H,
		const float2* points_xy_image,
		const float* features,
		const float4* conic_opacity,
		float* final_T,
		uint32_t* n_contrib,
		const float* bg_color,
		float* out_color,
		float* depths,
		float* depth);
}


#endif

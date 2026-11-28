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

#ifndef CUDA_RASTERIZER_H_INCLUDED
#define CUDA_RASTERIZER_H_INCLUDED

#include <vector>
#include <functional>
#include <string>
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace CudaRasterizer
{
	class Rasterizer
	{
	public:

		static void markVisible(
			int P,
			float* means3D,
			float* viewmatrix,
			float* projmatrix,
			bool* present);

		static int forward(
			std::function<char* (size_t)> geometryBuffer,
			std::function<char* (size_t)> binningBuffer,
			std::function<char* (size_t)> imageBuffer,
			const int P, int D, int M,
			const float* background,
			const int width, int height,
			const float* means3D,
			const float* shs,
			cudaTextureObject_t sh_texture,
			const float* sh_texture_norm,
			int sh_texture_block_cols,
			int sh_storage_mode,
			cudaTextureObject_t attr_texture,
			const float* attr_texture_norm,
			int attr_texture_block_cols,
			int attr_storage_mode,
			const float* colors_precomp,
			const float* opacities,
			const float* scales,
			const float scale_modifier,
			const float* rotations,
			const float* cov3D_precomp,
			const float* viewmatrix,
			const float* projmatrix,
			const float* cam_pos,
			const float tan_fovx, float tan_fovy,
			const bool prefiltered,
			float* out_color,
			float* depth,
			bool antialiasing,
			bool speedysplat_preprocess,
			int* radii = nullptr,
			bool debug = false);

		// Inference-only TMU path.  xyz and the four YUV444 video sequences stay
		// in host memory; this function reconstructs and uploads only one batch
		// before writing its results into the global preprocess state.
		static int forwardTMUVideoStream(
			std::function<char* (size_t)> geometryBuffer,
			std::function<char* (size_t)> binningBuffer,
			std::function<char* (size_t)> imageBuffer,
			int P, int D, int batch_size,
			const float* background, int width, int height,
			const void* xyz, bool xyz_fp16,
			const uint8_t* video_sh0, const uint8_t* video_scale,
			const uint8_t* video_rotxyz, const uint8_t* video_packed,
			const float* quant_minmax, int frame_count, int frame_width,
			int frame_height, int gaussians_per_frame,
			cudaTextureObject_t sh_texture, const float* sh_texture_norm,
			int sh_texture_block_cols,
			const float* viewmatrix, const float* projmatrix, const float* cam_pos,
			float scale_modifier, float tan_fovx, float tan_fovy,
			bool prefiltered, float* out_color, float* depth, bool antialiasing,
			bool speedysplat_preprocess, int* radii = nullptr, bool debug = false);

		static int forwardTMUVideoGPUCache(
			std::function<char* (size_t)> geometryBuffer,
			std::function<char* (size_t)> binningBuffer,
			std::function<char* (size_t)> imageBuffer,
			int P, int D, const float* background, int width, int height,
			const void* xyz, bool xyz_fp16, const uint8_t* video_sh0,
			const uint8_t* video_scale, const uint8_t* video_rotxyz,
			const uint8_t* video_packed, const float* quant_minmax,
			int frame_count, int frame_width, int frame_height,
		int gaussians_per_frame, cudaTextureObject_t sh_texture,
		const float* sh_texture_norm, int sh_texture_block_cols,
		const uint8_t* software_bc1_blocks,
		int software_bc1_blocks_per_layer,
		const float* viewmatrix, const float* projmatrix, const float* cam_pos,
			float scale_modifier, float tan_fovx, float tan_fovy, bool prefiltered,
			float* out_color, float* depth, bool antialiasing,
			bool speedysplat_preprocess, int* radii = nullptr, bool debug = false);

		static int forwardLightGaussianVQGPU(
			std::function<char* (size_t)> geometryBuffer,
			std::function<char* (size_t)> binningBuffer,
			std::function<char* (size_t)> imageBuffer,
			int P, int D, const float* background, int width, int height,
			const __half* xyz, const __half* other, const uint8_t* non_vq_mask,
			const uint8_t* packed_vq_indices, const __half* codebook,
			const __half* non_vq_feats, const int* non_vq_prefix_256,
			const float* viewmatrix, const float* projmatrix, const float* cam_pos,
			float scale_modifier, float tan_fovx, float tan_fovy, bool prefiltered,
			float* out_color, float* depth, bool antialiasing,
			bool speedysplat_preprocess, int* radii = nullptr, bool debug = false);

		static int forwardRDOVQGPU(
			std::function<char* (size_t)> geometryBuffer,
			std::function<char* (size_t)> binningBuffer,
			std::function<char* (size_t)> imageBuffer,
			int P, int D, const float* background, int width, int height,
			const __half* xyz, const float* cb_scale, const float* cb_rot,
			const float* cb_dc, const float* cb_sh1, const float* cb_sh2,
			const float* cb_sh3, const uint16_t* idx_scale, const uint16_t* idx_rot,
			const uint16_t* idx_dc, const uint16_t* idx_sh1, const uint16_t* idx_sh2,
			const uint16_t* idx_sh3, const uint8_t* idx_opa, float opacity_step,
			float min_opacity, const float* viewmatrix, const float* projmatrix,
			const float* cam_pos, float scale_modifier, float tan_fovx, float tan_fovy,
			bool prefiltered, float* out_color, float* depth, bool antialiasing,
			bool speedysplat_preprocess, int* radii = nullptr, bool debug = false);

		static int forwardTMUHEVCStream(
			std::function<char* (size_t)> geometryBuffer,
			std::function<char* (size_t)> binningBuffer,
			std::function<char* (size_t)> imageBuffer,
			int P, int D, int batch_size, const float* background, int width, int height,
			const void* xyz, bool xyz_fp16, const std::string& sh0_path,
			const std::string& scale_path, const std::string& rotxyz_path,
			const std::string& packed_path, const std::string& decoder,
			const float* quant_minmax, int frame_count, int frame_width, int frame_height,
			int gaussians_per_frame, cudaTextureObject_t sh_texture,
			const float* sh_texture_norm, int sh_texture_block_cols, const float* viewmatrix,
			const float* projmatrix, const float* cam_pos, float scale_modifier,
			float tan_fovx, float tan_fovy, bool prefiltered, float* out_color,
			float* depth, bool antialiasing, bool speedysplat_preprocess,
			int* radii = nullptr, bool debug = false);

		static int forwardTMUNVDECStream(
			std::function<char* (size_t)> geometryBuffer,
			std::function<char* (size_t)> binningBuffer,
			std::function<char* (size_t)> imageBuffer,
			int P, int D, int batch_size, const float* background, int width, int height,
			const void* xyz, bool xyz_fp16, const std::string& sh0_path,
			const std::string& scale_path, const std::string& rotxyz_path,
			const std::string& packed_path, const float* quant_minmax,
			int frame_count, int frame_width, int frame_height, int gaussians_per_frame,
			cudaTextureObject_t sh_texture, const float* sh_texture_norm,
			int sh_texture_block_cols, const float* viewmatrix, const float* projmatrix,
			const float* cam_pos, float scale_modifier, float tan_fovx, float tan_fovy,
			bool prefiltered, float* out_color, float* depth, bool antialiasing,
			bool speedysplat_preprocess, int* radii = nullptr, bool debug = false);

		static void backward(
			const int P, int D, int M, int R,
			const float* background,
			const int width, int height,
			const float* means3D,
			const float* shs,
			const float* colors_precomp,
			const float* opacities,
			const float* scales,
			const float scale_modifier,
			const float* rotations,
			const float* cov3D_precomp,
			const float* viewmatrix,
			const float* projmatrix,
			const float* campos,
			const float tan_fovx, float tan_fovy,
			const int* radii,
			char* geom_buffer,
			char* binning_buffer,
			char* image_buffer,
			const float* dL_dpix,
			const float* dL_invdepths,
			float* dL_dmean2D,
			float* dL_dconic,
			float* dL_dopacity,
			float* dL_dcolor,
			float* dL_dinvdepth,
			float* dL_dmean3D,
			float* dL_dcov3D,
			float* dL_dsh,
			float* dL_dscale,
			float* dL_drot,
			bool antialiasing,
			bool debug);
	};
};

#endif

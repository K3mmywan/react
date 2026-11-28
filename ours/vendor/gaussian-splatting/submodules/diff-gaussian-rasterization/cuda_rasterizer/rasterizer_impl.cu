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

#include "rasterizer_impl.h"
#include "tmu_nvdec_stream.h"
#include <iostream>
#include <fstream>
#include <algorithm>
#include <numeric>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

#include "auxiliary.h"
#include "forward.h"
#include "backward.h"
#include "tcgs/tcgs.h"

namespace {
// Reusable host-pinned/device double buffer.  It bounds dynamic parameter
// residency to 2 * batch_size even when the source contains millions of
// Gaussians.  GeometryState is intentionally not streamed: global sorting
// still needs one record per Gaussian.
struct TMUVideoStreamCtx {
	cudaStream_t copy_stream = nullptr;
	cudaEvent_t copy_done[2] = {nullptr, nullptr};
	cudaEvent_t compute_done[2] = {nullptr, nullptr};
	float* host_xyz[2] = {nullptr, nullptr};
	float* host_sh0[2] = {nullptr, nullptr};
	float* host_other[2] = {nullptr, nullptr};
	float* dev_xyz[2] = {nullptr, nullptr};
	float* dev_sh0[2] = {nullptr, nullptr};
	float* dev_other[2] = {nullptr, nullptr};
	int capacity = 0;
	void ensure(int requested) {
		if (!copy_stream) {
			cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking);
			for (int i=0;i<2;++i) {
				cudaEventCreateWithFlags(&copy_done[i], cudaEventDisableTiming);
				cudaEventCreateWithFlags(&compute_done[i], cudaEventDisableTiming);
			}
		}
		if (requested <= capacity) return;
		for (int i=0;i<2;++i) {
			if (host_xyz[i]) cudaFreeHost(host_xyz[i]); if (host_sh0[i]) cudaFreeHost(host_sh0[i]); if (host_other[i]) cudaFreeHost(host_other[i]);
			if (dev_xyz[i]) cudaFree(dev_xyz[i]); if (dev_sh0[i]) cudaFree(dev_sh0[i]); if (dev_other[i]) cudaFree(dev_other[i]);
			cudaMallocHost(&host_xyz[i], (size_t)requested*3*sizeof(float));
			cudaMallocHost(&host_sh0[i], (size_t)requested*3*sizeof(float));
			cudaMallocHost(&host_other[i], (size_t)requested*8*sizeof(float));
			cudaMalloc(&dev_xyz[i], (size_t)requested*3*sizeof(float));
			cudaMalloc(&dev_sh0[i], (size_t)requested*3*sizeof(float));
			cudaMalloc(&dev_other[i], (size_t)requested*8*sizeof(float));
		}
		capacity = requested;
	}
};
TMUVideoStreamCtx& tmu_video_stream_ctx() { static TMUVideoStreamCtx ctx; return ctx; }
}

// Helper function to find the next-highest bit of the MSB
// on the CPU.
uint32_t getHigherMsb(uint32_t n)
{
	uint32_t msb = sizeof(n) * 4;
	uint32_t step = msb;
	while (step > 1)
	{
		step /= 2;
		if (n >> msb)
			msb += step;
		else
			msb -= step;
	}
	if (n >> msb)
		msb++;
	return msb;
}

// Wrapper method to call auxiliary coarse frustum containment test.
// Mark all Gaussians that pass it.
__global__ void checkFrustum(int P,
	const float* orig_points,
	const float* viewmatrix,
	const float* projmatrix,
	bool* present)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	float3 p_view;
	present[idx] = in_frustum(idx, orig_points, viewmatrix, projmatrix, false, p_view);
}

// Generates one key/value pair for all Gaussian / tile overlaps. 
// Run once per Gaussian (1:N mapping).
__global__ void duplicateWithKeys(
	int P,
	const float2* points_xy,
	const float* depths,
	const uint32_t* offsets,
	uint64_t* gaussian_keys_unsorted,
	uint32_t* gaussian_values_unsorted,
	int* radii,
	const float4* conic_opacity,
	const uint32_t* tiles_touched,
	bool speedysplat_preprocess,
	dim3 grid)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	if (speedysplat_preprocess)
	{
		if (tiles_touched[idx] > 0)
		{
			uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
			duplicateToTilesTouched(
				points_xy[idx],
				conic_opacity[idx],
				grid,
				idx,
				off,
				depths[idx],
				gaussian_keys_unsorted,
				gaussian_values_unsorted);
		}
		return;
	}

	// Generate no key/value pair for invisible Gaussians
	if (radii[idx] > 0)
	{
		// Find this Gaussian's offset in buffer for writing keys/values.
		uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
		uint2 rect_min, rect_max;

		getRect(points_xy[idx], radii[idx], rect_min, rect_max, grid);

		// For each tile that the bounding rect overlaps, emit a 
		// key/value pair. The key is |  tile ID  |      depth      |,
		// and the value is the ID of the Gaussian. Sorting the values 
		// with this key yields Gaussian IDs in a list, such that they
		// are first sorted by tile and then by depth. 
		for (int y = rect_min.y; y < rect_max.y; y++)
		{
			for (int x = rect_min.x; x < rect_max.x; x++)
			{
				uint64_t key = y * grid.x + x;
				key <<= 32;
				key |= *((uint32_t*)&depths[idx]);
				gaussian_keys_unsorted[off] = key;
				gaussian_values_unsorted[off] = idx;
				off++;
			}
		}
	}
}

// Check keys to see if it is at the start/end of one tile's range in 
// the full sorted list. If yes, write start/end of this tile. 
// Run once per instanced (duplicated) Gaussian ID.
__global__ void identifyTileRanges(int L, uint64_t* point_list_keys, uint2* ranges)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= L)
		return;

	// Read tile ID from key. Update start/end of tile range if at limit.
	uint64_t key = point_list_keys[idx];
	uint32_t currtile = key >> 32;
	if (idx == 0)
		ranges[currtile].x = 0;
	else
	{
		uint32_t prevtile = point_list_keys[idx - 1] >> 32;
		if (currtile != prevtile)
		{
			ranges[prevtile].y = idx;
			ranges[currtile].x = idx;
		}
	}
	if (idx == L - 1)
		ranges[currtile].y = L;
}

// Mark Gaussians as visible/invisible, based on view frustum testing
void CudaRasterizer::Rasterizer::markVisible(
	int P,
	float* means3D,
	float* viewmatrix,
	float* projmatrix,
	bool* present)
{
	checkFrustum << <(P + 255) / 256, 256 >> > (
		P,
		means3D,
		viewmatrix, projmatrix,
		present);
}

CudaRasterizer::GeometryState CudaRasterizer::GeometryState::fromChunk(char*& chunk, size_t P)
{
	GeometryState geom;
	obtain(chunk, geom.depths, P, 128);
	obtain(chunk, geom.clamped, P * 3, 128);
	obtain(chunk, geom.internal_radii, P, 128);
	obtain(chunk, geom.means2D, P, 128);
	obtain(chunk, geom.cov3D, P * 6, 128);
	obtain(chunk, geom.conic_opacity, P, 128);
	obtain(chunk, geom.rgb, P * 3, 128);
	obtain(chunk, geom.tiles_touched, P, 128);
	cub::DeviceScan::InclusiveSum(nullptr, geom.scan_size, geom.tiles_touched, geom.tiles_touched, P);
	obtain(chunk, geom.scanning_space, geom.scan_size, 128);
	obtain(chunk, geom.point_offsets, P, 128);
	return geom;
}

CudaRasterizer::ImageState CudaRasterizer::ImageState::fromChunk(char*& chunk, size_t N)
{
	ImageState img;
	obtain(chunk, img.accum_alpha, N, 128);
	obtain(chunk, img.n_contrib, N, 128);
	obtain(chunk, img.ranges, N, 128);
	return img;
}

CudaRasterizer::BinningState CudaRasterizer::BinningState::fromChunk(char*& chunk, size_t P)
{
	BinningState binning;
	obtain(chunk, binning.point_list, P, 128);
	obtain(chunk, binning.point_list_unsorted, P, 128);
	obtain(chunk, binning.point_list_keys, P, 128);
	obtain(chunk, binning.point_list_keys_unsorted, P, 128);
	cub::DeviceRadixSort::SortPairs(
		nullptr, binning.sorting_size,
		binning.point_list_keys_unsorted, binning.point_list_keys,
		binning.point_list_unsorted, binning.point_list, P);
	obtain(chunk, binning.list_sorting_space, binning.sorting_size, 128);
	return binning;
}

// Forward rendering procedure for differentiable rasterization
// of Gaussians.
int CudaRasterizer::Rasterizer::forward(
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
	int* radii,
	bool debug)
{
	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	size_t chunk_size = required<GeometryState>(P);
	char* chunkptr = geometryBuffer(chunk_size);
	GeometryState geomState = GeometryState::fromChunk(chunkptr, P);

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

	dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	dim3 block(BLOCK_X, BLOCK_Y, 1);

	// Dynamically resize image-based auxiliary buffers during training
	size_t img_chunk_size = required<ImageState>(width * height);
	char* img_chunkptr = imageBuffer(img_chunk_size);
	ImageState imgState = ImageState::fromChunk(img_chunkptr, width * height);

	if (NUM_CHANNELS != 3 && colors_precomp == nullptr)
	{
		throw std::runtime_error("For non-RGB, provide precomputed Gaussian colors!");
	}

	// Run preprocessing per-Gaussian (transformation, bounding, conversion of SHs to RGB)
	const bool profile_preprocess = std::getenv("TMU_PROFILE_PREPROCESS") != nullptr;
	cudaEvent_t preprocess_start;
	cudaEvent_t preprocess_end;
	if (profile_preprocess)
	{
		cudaEventCreate(&preprocess_start);
		cudaEventCreate(&preprocess_end);
		cudaEventRecord(preprocess_start);
	}
	CHECK_CUDA(FORWARD::preprocess(
		P, D, M,
		means3D,
		(glm::vec3*)scales,
		scale_modifier,
		(glm::vec4*)rotations,
		opacities,
		shs,
		sh_texture,
		sh_texture_norm,
		sh_texture_block_cols,
		sh_storage_mode,
		attr_texture,
		attr_texture_norm,
		attr_texture_block_cols,
		attr_storage_mode,
		geomState.clamped,
		cov3D_precomp,
		colors_precomp,
		viewmatrix, projmatrix,
		(glm::vec3*)cam_pos,
		width, height,
		focal_x, focal_y,
		tan_fovx, tan_fovy,
		radii,
		geomState.means2D,
		geomState.depths,
		geomState.cov3D,
		geomState.rgb,
		geomState.conic_opacity,
		tile_grid,
		geomState.tiles_touched,
		prefiltered,
		antialiasing,
		speedysplat_preprocess
	), debug)
	if (profile_preprocess)
	{
		cudaEventRecord(preprocess_end);
		cudaEventSynchronize(preprocess_end);
		float preprocess_ms = 0.0f;
		cudaEventElapsedTime(&preprocess_ms, preprocess_start, preprocess_end);
		std::cout << "TMU_PROFILE_PREPROCESS_MS " << preprocess_ms
			<< " P " << P
			<< " sh_storage_mode " << sh_storage_mode
			<< " M " << M
			<< std::endl;
		cudaEventDestroy(preprocess_start);
		cudaEventDestroy(preprocess_end);
	}

	// Compute prefix sum over full list of touched tile counts by Gaussians
	// E.g., [2, 3, 0, 2, 1] -> [2, 5, 5, 7, 8]
	CHECK_CUDA(cub::DeviceScan::InclusiveSum(geomState.scanning_space, geomState.scan_size, geomState.tiles_touched, geomState.point_offsets, P), debug)

	// Retrieve total number of Gaussian instances to launch and resize aux buffers
	int num_rendered;
	CHECK_CUDA(cudaMemcpy(&num_rendered, geomState.point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost), debug);

	size_t binning_chunk_size = required<BinningState>(num_rendered);
	char* binning_chunkptr = binningBuffer(binning_chunk_size);
	BinningState binningState = BinningState::fromChunk(binning_chunkptr, num_rendered);
	if (std::getenv("TMU_RASTER_WORKSPACE_TRACE") != nullptr)
	{
		std::cout << "RASTER_WORKSPACE"
			<< " P=" << P
			<< " R=" << num_rendered
			<< " geom_bytes=" << chunk_size
			<< " image_bytes=" << img_chunk_size
			<< " binning_bytes=" << binning_chunk_size
			<< " scan_bytes=" << geomState.scan_size
			<< " sort_bytes=" << binningState.sorting_size
			<< " width=" << width
			<< " height=" << height
			<< std::endl;
	}

	// For each instance to be rendered, produce adequate [ tile | depth ] key 
	// and corresponding dublicated Gaussian indices to be sorted
	duplicateWithKeys << <(P + 255) / 256, 256 >> > (
		P,
		geomState.means2D,
		geomState.depths,
		geomState.point_offsets,
		binningState.point_list_keys_unsorted,
		binningState.point_list_unsorted,
		radii,
		geomState.conic_opacity,
		geomState.tiles_touched,
		speedysplat_preprocess,
		tile_grid)
	CHECK_CUDA(, debug)

	int bit = getHigherMsb(tile_grid.x * tile_grid.y);

	// Sort complete list of (duplicated) Gaussian indices by keys
	CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
		binningState.list_sorting_space,
		binningState.sorting_size,
		binningState.point_list_keys_unsorted, binningState.point_list_keys,
		binningState.point_list_unsorted, binningState.point_list,
		num_rendered, 0, 32 + bit), debug)

	CHECK_CUDA(cudaMemset(imgState.ranges, 0, tile_grid.x * tile_grid.y * sizeof(uint2)), debug);

	// Identify start and end of per-tile workloads in sorted list
	if (num_rendered > 0)
		identifyTileRanges << <(num_rendered + 255) / 256, 256 >> > (
			num_rendered,
			binningState.point_list_keys,
			imgState.ranges);
	CHECK_CUDA(, debug)

	// Let each tile blend its range of Gaussians independently in parallel
	const float* feature_ptr = colors_precomp != nullptr ? colors_precomp : geomState.rgb;
	// Keep the BC1/attribute decode in preprocessCUDA.  Only replace the
	// independent final blend kernel when explicitly requested at runtime.
	if (std::getenv("TMU_USE_TCGS") != nullptr)
	{
		CHECK_CUDA(TCGS::renderCUDA_Forward(
			tile_grid, block,
			imgState.ranges,
			binningState.point_list,
			width, height, P,
			geomState.means2D,
			feature_ptr,
			geomState.conic_opacity,
			imgState.accum_alpha,
			imgState.n_contrib,
			background,
			out_color,
			geomState.depths,
			depth), debug)
	}
	else
	{
		CHECK_CUDA(FORWARD::render(
			tile_grid, block,
			imgState.ranges,
			binningState.point_list,
			width, height,
			geomState.means2D,
			feature_ptr,
			geomState.conic_opacity,
			imgState.accum_alpha,
			imgState.n_contrib,
			background,
			out_color,
			geomState.depths,
			depth), debug)
	}

	return num_rendered;
}

int CudaRasterizer::Rasterizer::forwardTMUVideoStream(
	std::function<char* (size_t)> geometryBuffer,
	std::function<char* (size_t)> binningBuffer,
	std::function<char* (size_t)> imageBuffer,
	int P, int D, int batch_size, const float* background, int width, int height,
	const void* xyz, bool xyz_fp16, const uint8_t* video_sh0, const uint8_t* video_scale,
	const uint8_t* video_rotxyz, const uint8_t* video_packed, const float* quant_minmax,
	int frame_count, int frame_width, int frame_height, int gaussians_per_frame,
	cudaTextureObject_t sh_texture, const float* sh_texture_norm, int sh_texture_block_cols,
	const float* viewmatrix, const float* projmatrix, const float* cam_pos,
	float scale_modifier, float tan_fovx, float tan_fovy, bool prefiltered,
	float* out_color, float* depth, bool antialiasing, bool speedysplat_preprocess,
	int* radii, bool debug)
{
	if (P <= 0 || batch_size <= 0 || frame_count <= 0 || frame_width <= 0 || frame_height <= 0 || gaussians_per_frame <= 0)
		throw std::runtime_error("invalid TMU streaming shape");
	if (NUM_CHANNELS != 3 || sh_texture == 0)
		throw std::runtime_error("TMU video streaming requires RGB and a BC1 SH texture");
	const float focal_y = height/(2.f*tan_fovy), focal_x = width/(2.f*tan_fovx);
	char* chunkptr = geometryBuffer(required<GeometryState>(P));
	GeometryState geomState = GeometryState::fromChunk(chunkptr, P);
	if (!radii) radii=geomState.internal_radii;
	dim3 tile_grid((width+BLOCK_X-1)/BLOCK_X,(height+BLOCK_Y-1)/BLOCK_Y,1), block(BLOCK_X,BLOCK_Y,1);
	char* img_chunkptr=imageBuffer(required<ImageState>(width*height));
	ImageState imgState=ImageState::fromChunk(img_chunkptr,width*height);
	TMUVideoStreamCtx& ctx=tmu_video_stream_ctx(); ctx.ensure(batch_size);
	const size_t pixels_per_frame=(size_t)frame_width*frame_height;
	const float* xyz_f32=static_cast<const float*>(xyz);
	const uint16_t* xyz_f16=static_cast<const uint16_t*>(xyz);
	for (int batch_offset=0; batch_offset<P; batch_offset+=batch_size) {
		const int count=std::min(batch_size,P-batch_offset), slot=(batch_offset/batch_size)&1;
		if (batch_offset>=2*batch_size) cudaEventSynchronize(ctx.copy_done[slot]);
		for (int local=0; local<count; ++local) {
			const int idx=batch_offset+local, frame=idx/gaussians_per_frame, pixel=idx%gaussians_per_frame;
			if (frame>=frame_count || pixel>=frame_width*frame_height) throw std::runtime_error("TMU stream index exceeds video layout");
			float* hx=ctx.host_xyz[slot]+3*local;
			if (xyz_fp16) {
				// IEEE-754 half conversion without requiring a host PyTorch dependency.
				for (int c=0;c<3;++c) { uint16_t h=xyz_f16[3*idx+c]; uint32_t s=(h>>15)&1,e=(h>>10)&31,m=h&1023; uint32_t bits; if(e==0) { if(m==0) bits=s<<31; else { e=113; while(!(m&1024)){m<<=1;--e;} m&=1023; bits=(s<<31)|(e<<23)|(m<<13); } } else if(e==31) bits=(s<<31)|0x7f800000|(m<<13); else bits=(s<<31)|((e+112)<<23)|(m<<13); std::memcpy(&hx[c],&bits,sizeof(float)); }
			} else std::memcpy(hx,xyz_f32+3*idx,3*sizeof(float));
			auto decode = [&](const uint8_t* video, int plane, int group) {
				const size_t off=((size_t)frame*3+plane)*pixels_per_frame+pixel;
				const float lo=quant_minmax[(group*3+plane)*2], hi=quant_minmax[(group*3+plane)*2+1];
				return lo + (float(video[off])*(hi-lo)/255.f);
			};
			float* hs=ctx.host_sh0[slot]+3*local;
			hs[0]=decode(video_sh0,0,0); hs[1]=decode(video_sh0,1,0); hs[2]=decode(video_sh0,2,0);
			float* ho=ctx.host_other[slot]+8*local;
			ho[0]=decode(video_packed,1,3);
			ho[1]=decode(video_scale,0,1); ho[2]=decode(video_scale,1,1); ho[3]=decode(video_scale,2,1);
			// compact3 stores rotation_0..2 in rotation_xyz and rotation_3
			// in packed_attr; retain the model's [rot_0, rot_1, rot_2, rot_3]
			// order before normalizing.
			ho[4]=decode(video_rotxyz,0,2); ho[5]=decode(video_rotxyz,1,2); ho[6]=decode(video_rotxyz,2,2); ho[7]=decode(video_packed,0,3);
			float qn=sqrtf(ho[4]*ho[4]+ho[5]*ho[5]+ho[6]*ho[6]+ho[7]*ho[7]); float qi=1.f/fmaxf(qn,1e-8f);
			ho[4]*=qi; ho[5]*=qi; ho[6]*=qi; ho[7]*=qi;
		}
		cudaStreamWaitEvent(ctx.copy_stream,ctx.compute_done[slot],0);
		cudaMemcpyAsync(ctx.dev_xyz[slot],ctx.host_xyz[slot],(size_t)count*3*sizeof(float),cudaMemcpyHostToDevice,ctx.copy_stream);
		cudaMemcpyAsync(ctx.dev_sh0[slot],ctx.host_sh0[slot],(size_t)count*3*sizeof(float),cudaMemcpyHostToDevice,ctx.copy_stream);
		cudaMemcpyAsync(ctx.dev_other[slot],ctx.host_other[slot],(size_t)count*8*sizeof(float),cudaMemcpyHostToDevice,ctx.copy_stream);
		cudaEventRecord(ctx.copy_done[slot],ctx.copy_stream); cudaStreamWaitEvent(0,ctx.copy_done[slot],0);
		CHECK_CUDA(FORWARD::preprocess_tmu_video_batch((count+255)/256,batch_offset,count,D,ctx.dev_xyz[slot],ctx.dev_sh0[slot],ctx.dev_other[slot],scale_modifier,sh_texture,sh_texture_norm,sh_texture_block_cols,geomState.clamped,viewmatrix,projmatrix,(glm::vec3*)cam_pos,width,height,focal_x,focal_y,tan_fovx,tan_fovy,radii,geomState.means2D,geomState.depths,geomState.cov3D,geomState.rgb,geomState.conic_opacity,tile_grid,geomState.tiles_touched,prefiltered,antialiasing,speedysplat_preprocess,0),debug)
		cudaEventRecord(ctx.compute_done[slot],0);
	}
	CHECK_CUDA(cub::DeviceScan::InclusiveSum(geomState.scanning_space,geomState.scan_size,geomState.tiles_touched,geomState.point_offsets,P),debug)
	int num_rendered; CHECK_CUDA(cudaMemcpy(&num_rendered,geomState.point_offsets+P-1,sizeof(int),cudaMemcpyDeviceToHost),debug);
	char* binning_chunkptr=binningBuffer(required<BinningState>(num_rendered)); BinningState binningState=BinningState::fromChunk(binning_chunkptr,num_rendered);
	duplicateWithKeys<<<(P+255)/256,256>>>(P,geomState.means2D,geomState.depths,geomState.point_offsets,binningState.point_list_keys_unsorted,binningState.point_list_unsorted,radii,geomState.conic_opacity,geomState.tiles_touched,speedysplat_preprocess,tile_grid); CHECK_CUDA(,debug)
	int bit=getHigherMsb(tile_grid.x*tile_grid.y);
	CHECK_CUDA(cub::DeviceRadixSort::SortPairs(binningState.list_sorting_space,binningState.sorting_size,binningState.point_list_keys_unsorted,binningState.point_list_keys,binningState.point_list_unsorted,binningState.point_list,num_rendered,0,32+bit),debug)
	CHECK_CUDA(cudaMemset(imgState.ranges,0,tile_grid.x*tile_grid.y*sizeof(uint2)),debug)
	if(num_rendered>0) identifyTileRanges<<<(num_rendered+255)/256,256>>>(num_rendered,binningState.point_list_keys,imgState.ranges); CHECK_CUDA(,debug)
	CHECK_CUDA(FORWARD::render(tile_grid,block,imgState.ranges,binningState.point_list,width,height,geomState.means2D,geomState.rgb,geomState.conic_opacity,imgState.accum_alpha,imgState.n_contrib,background,out_color,geomState.depths,depth),debug)
	return num_rendered;
}

int CudaRasterizer::Rasterizer::forwardTMUVideoGPUCache(
	std::function<char* (size_t)> geometryBuffer,
	std::function<char* (size_t)> binningBuffer,
	std::function<char* (size_t)> imageBuffer,
	int P, int D, const float* background, int width, int height,
	const void* xyz, bool xyz_fp16, const uint8_t* video_sh0,
	const uint8_t* video_scale, const uint8_t* video_rotxyz,
	const uint8_t* video_packed, const float* quant_minmax,
	int frame_count, int frame_width, int frame_height, int gaussians_per_frame,
	cudaTextureObject_t sh_texture, const float* sh_texture_norm, int sh_texture_block_cols,
	const uint8_t* software_bc1_blocks, int software_bc1_blocks_per_layer,
	const float* viewmatrix, const float* projmatrix, const float* cam_pos,
	float scale_modifier, float tan_fovx, float tan_fovy, bool prefiltered,
	float* out_color, float* depth, bool antialiasing, bool speedysplat_preprocess,
	int* radii, bool debug)
{
	if (P <= 0 || frame_count <= 0 || frame_width <= 0 || frame_height <= 0 || gaussians_per_frame <= 0)
		throw std::runtime_error("invalid TMU GPU-cache shape");
	if ((int64_t)frame_count * gaussians_per_frame < P || gaussians_per_frame > frame_width * frame_height)
		throw std::runtime_error("invalid TMU GPU-cache Gaussian/video layout");
	if (NUM_CHANNELS != 3 || (!sh_texture && !software_bc1_blocks))
		throw std::runtime_error("TMU GPU-cache requires RGB and either a BC1 texture or software BC1 blocks");
	const float focal_y = height / (2.f * tan_fovy), focal_x = width / (2.f * tan_fovx);
	char* chunkptr = geometryBuffer(required<GeometryState>(P));
	GeometryState geomState = GeometryState::fromChunk(chunkptr, P);
	if (!radii) radii = geomState.internal_radii;
	dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	dim3 block(BLOCK_X, BLOCK_Y, 1);
	char* img_chunkptr = imageBuffer(required<ImageState>(width * height));
	ImageState imgState = ImageState::fromChunk(img_chunkptr, width * height);

	if (software_bc1_blocks) {
		CHECK_CUDA(FORWARD::preprocess_tmu_video_gpu_cache_software_bc1(
			(P + 255) / 256, P, D, xyz, xyz_fp16, video_sh0, video_scale,
			video_rotxyz, video_packed, quant_minmax, frame_width, frame_height,
			gaussians_per_frame, scale_modifier, software_bc1_blocks, software_bc1_blocks_per_layer,
			sh_texture_norm, geomState.clamped, viewmatrix, projmatrix, (glm::vec3*)cam_pos,
			width, height, focal_x, focal_y, tan_fovx, tan_fovy, radii, geomState.means2D,
			geomState.depths, geomState.cov3D, geomState.rgb, geomState.conic_opacity, tile_grid,
			geomState.tiles_touched, prefiltered, antialiasing, speedysplat_preprocess, 0), debug)
	} else {
		CHECK_CUDA(FORWARD::preprocess_tmu_video_gpu_cache(
			(P + 255) / 256, P, D, xyz, xyz_fp16, video_sh0, video_scale,
			video_rotxyz, video_packed, quant_minmax, frame_width, frame_height,
			gaussians_per_frame, scale_modifier, sh_texture, sh_texture_norm,
			sh_texture_block_cols, geomState.clamped, viewmatrix, projmatrix,
			(glm::vec3*)cam_pos, width, height, focal_x, focal_y, tan_fovx, tan_fovy,
			radii, geomState.means2D, geomState.depths, geomState.cov3D, geomState.rgb,
			geomState.conic_opacity, tile_grid, geomState.tiles_touched, prefiltered,
			antialiasing, speedysplat_preprocess, 0), debug)
	}

	CHECK_CUDA(cub::DeviceScan::InclusiveSum(geomState.scanning_space, geomState.scan_size,
		geomState.tiles_touched, geomState.point_offsets, P), debug)
	int num_rendered;
	CHECK_CUDA(cudaMemcpy(&num_rendered, geomState.point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost), debug);
	char* binning_chunkptr = binningBuffer(required<BinningState>(num_rendered));
	BinningState binningState = BinningState::fromChunk(binning_chunkptr, num_rendered);
	duplicateWithKeys<<<(P + 255) / 256, 256>>>(P, geomState.means2D, geomState.depths,
		geomState.point_offsets, binningState.point_list_keys_unsorted,
		binningState.point_list_unsorted, radii, geomState.conic_opacity,
		geomState.tiles_touched, speedysplat_preprocess, tile_grid);
	CHECK_CUDA(, debug)
	int bit = getHigherMsb(tile_grid.x * tile_grid.y);
	CHECK_CUDA(cub::DeviceRadixSort::SortPairs(binningState.list_sorting_space,
		binningState.sorting_size, binningState.point_list_keys_unsorted,
		binningState.point_list_keys, binningState.point_list_unsorted,
		binningState.point_list, num_rendered, 0, 32 + bit), debug)
	CHECK_CUDA(cudaMemset(imgState.ranges, 0, tile_grid.x * tile_grid.y * sizeof(uint2)), debug)
	if (num_rendered > 0)
		identifyTileRanges<<<(num_rendered + 255) / 256, 256>>>(num_rendered,
			binningState.point_list_keys, imgState.ranges);
	CHECK_CUDA(, debug)
	CHECK_CUDA(FORWARD::render(tile_grid, block, imgState.ranges, binningState.point_list,
		width, height, geomState.means2D, geomState.rgb, geomState.conic_opacity,
		imgState.accum_alpha, imgState.n_contrib, background, out_color, geomState.depths, depth), debug)
	return num_rendered;
}

namespace {
std::string shellQuote(const std::string& value) {
	std::string out("'");
	for (char c : value) out += c == '\'' ? "'\\''" : std::string(1, c);
	return out + "'";
}

FILE* openHEVCPipe(const std::string& path, const std::string& decoder) {
	if (decoder != "hevc_cuvid" && decoder != "hevc")
		throw std::runtime_error("unsupported TMU HEVC decoder: " + decoder);
	std::string command = "ffmpeg -v error ";
	if (decoder == "hevc_cuvid") command += "-hwaccel cuda ";
	command += "-c:v " + decoder + " -i " + shellQuote(path) + " -f rawvideo -pix_fmt yuv444p -";
	FILE* pipe = popen(command.c_str(), "r");
	if (!pipe) throw std::runtime_error("failed to start ffmpeg decoder");
	return pipe;
}
}

int CudaRasterizer::Rasterizer::forwardLightGaussianVQGPU(
	std::function<char* (size_t)> geometryBuffer,
	std::function<char* (size_t)> binningBuffer,
	std::function<char* (size_t)> imageBuffer,
	int P, int D, const float* background, int width, int height,
	const __half* xyz, const __half* other, const uint8_t* non_vq_mask,
	const uint8_t* packed_vq_indices, const __half* codebook,
	const __half* non_vq_feats, const int* non_vq_prefix_256,
	const float* viewmatrix, const float* projmatrix, const float* cam_pos,
	float scale_modifier, float tan_fovx, float tan_fovy, bool prefiltered,
	float* out_color, float* depth, bool antialiasing, bool speedysplat_preprocess,
	int* radii, bool debug)
{
	if (P <= 0 || !xyz || !other || !non_vq_mask || !packed_vq_indices || !codebook || !non_vq_feats || !non_vq_prefix_256)
		throw std::runtime_error("invalid LightGaussian VQ GPU input");
	if (NUM_CHANNELS != 3) throw std::runtime_error("LightGaussian VQ GPU path requires RGB");
	const float focal_y=height/(2.f*tan_fovy), focal_x=width/(2.f*tan_fovx);
	char* chunkptr=geometryBuffer(required<GeometryState>(P)); GeometryState geomState=GeometryState::fromChunk(chunkptr,P);
	if(!radii) radii=geomState.internal_radii;
	dim3 tile_grid((width+BLOCK_X-1)/BLOCK_X,(height+BLOCK_Y-1)/BLOCK_Y,1), block(BLOCK_X,BLOCK_Y,1);
	char* img_chunkptr=imageBuffer(required<ImageState>(width*height)); ImageState imgState=ImageState::fromChunk(img_chunkptr,width*height);
	CHECK_CUDA(FORWARD::preprocess_lightgaussian_vq_gpu((P+255)/256,P,D,xyz,other,non_vq_mask,packed_vq_indices,codebook,non_vq_feats,non_vq_prefix_256,scale_modifier,geomState.clamped,viewmatrix,projmatrix,(glm::vec3*)cam_pos,width,height,focal_x,focal_y,tan_fovx,tan_fovy,radii,geomState.means2D,geomState.depths,geomState.cov3D,geomState.rgb,geomState.conic_opacity,tile_grid,geomState.tiles_touched,prefiltered,antialiasing,speedysplat_preprocess,0),debug)
	CHECK_CUDA(cub::DeviceScan::InclusiveSum(geomState.scanning_space,geomState.scan_size,geomState.tiles_touched,geomState.point_offsets,P),debug)
	int num_rendered; CHECK_CUDA(cudaMemcpy(&num_rendered,geomState.point_offsets+P-1,sizeof(int),cudaMemcpyDeviceToHost),debug);
	char* binning_chunkptr=binningBuffer(required<BinningState>(num_rendered)); BinningState binningState=BinningState::fromChunk(binning_chunkptr,num_rendered);
	duplicateWithKeys<<<(P+255)/256,256>>>(P,geomState.means2D,geomState.depths,geomState.point_offsets,binningState.point_list_keys_unsorted,binningState.point_list_unsorted,radii,geomState.conic_opacity,geomState.tiles_touched,speedysplat_preprocess,tile_grid); CHECK_CUDA(,debug)
	int bit=getHigherMsb(tile_grid.x*tile_grid.y);
	CHECK_CUDA(cub::DeviceRadixSort::SortPairs(binningState.list_sorting_space,binningState.sorting_size,binningState.point_list_keys_unsorted,binningState.point_list_keys,binningState.point_list_unsorted,binningState.point_list,num_rendered,0,32+bit),debug)
	CHECK_CUDA(cudaMemset(imgState.ranges,0,tile_grid.x*tile_grid.y*sizeof(uint2)),debug)
	if(num_rendered>0) identifyTileRanges<<<(num_rendered+255)/256,256>>>(num_rendered,binningState.point_list_keys,imgState.ranges); CHECK_CUDA(,debug)
	CHECK_CUDA(FORWARD::render(tile_grid,block,imgState.ranges,binningState.point_list,width,height,geomState.means2D,geomState.rgb,geomState.conic_opacity,imgState.accum_alpha,imgState.n_contrib,background,out_color,geomState.depths,depth),debug)
	return num_rendered;
}

int CudaRasterizer::Rasterizer::forwardRDOVQGPU(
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
	bool speedysplat_preprocess, int* radii, bool debug)
{
	if (P <= 0 || !xyz || !cb_scale || !cb_rot || !cb_dc || !cb_sh1 || !cb_sh2 || !cb_sh3 ||
		!idx_scale || !idx_rot || !idx_dc || !idx_sh1 || !idx_sh2 || !idx_sh3 || !idx_opa)
		throw std::runtime_error("invalid RDO VQ GPU input");
	if (NUM_CHANNELS != 3) throw std::runtime_error("RDO VQ GPU path requires RGB");
	const float focal_y=height/(2.f*tan_fovy), focal_x=width/(2.f*tan_fovx);
	char* chunkptr=geometryBuffer(required<GeometryState>(P)); GeometryState geomState=GeometryState::fromChunk(chunkptr,P);
	if(!radii) radii=geomState.internal_radii;
	dim3 tile_grid((width+BLOCK_X-1)/BLOCK_X,(height+BLOCK_Y-1)/BLOCK_Y,1), block(BLOCK_X,BLOCK_Y,1);
	char* img_chunkptr=imageBuffer(required<ImageState>(width*height)); ImageState imgState=ImageState::fromChunk(img_chunkptr,width*height);
	CHECK_CUDA(FORWARD::preprocess_rdo_vq_gpu((P+255)/256,P,D,xyz,cb_scale,cb_rot,cb_dc,cb_sh1,cb_sh2,cb_sh3,idx_scale,idx_rot,idx_dc,idx_sh1,idx_sh2,idx_sh3,idx_opa,opacity_step,min_opacity,scale_modifier,geomState.clamped,viewmatrix,projmatrix,(glm::vec3*)cam_pos,width,height,focal_x,focal_y,tan_fovx,tan_fovy,radii,geomState.means2D,geomState.depths,geomState.cov3D,geomState.rgb,geomState.conic_opacity,tile_grid,geomState.tiles_touched,prefiltered,antialiasing,speedysplat_preprocess,0),debug)
	CHECK_CUDA(cub::DeviceScan::InclusiveSum(geomState.scanning_space,geomState.scan_size,geomState.tiles_touched,geomState.point_offsets,P),debug)
	int num_rendered; CHECK_CUDA(cudaMemcpy(&num_rendered,geomState.point_offsets+P-1,sizeof(int),cudaMemcpyDeviceToHost),debug);
	char* binning_chunkptr=binningBuffer(required<BinningState>(num_rendered)); BinningState binningState=BinningState::fromChunk(binning_chunkptr,num_rendered);
	duplicateWithKeys<<<(P+255)/256,256>>>(P,geomState.means2D,geomState.depths,geomState.point_offsets,binningState.point_list_keys_unsorted,binningState.point_list_unsorted,radii,geomState.conic_opacity,geomState.tiles_touched,speedysplat_preprocess,tile_grid); CHECK_CUDA(,debug)
	int bit=getHigherMsb(tile_grid.x*tile_grid.y);
	CHECK_CUDA(cub::DeviceRadixSort::SortPairs(binningState.list_sorting_space,binningState.sorting_size,binningState.point_list_keys_unsorted,binningState.point_list_keys,binningState.point_list_unsorted,binningState.point_list,num_rendered,0,32+bit),debug)
	CHECK_CUDA(cudaMemset(imgState.ranges,0,tile_grid.x*tile_grid.y*sizeof(uint2)),debug)
	if(num_rendered>0) identifyTileRanges<<<(num_rendered+255)/256,256>>>(num_rendered,binningState.point_list_keys,imgState.ranges); CHECK_CUDA(,debug)
	CHECK_CUDA(FORWARD::render(tile_grid,block,imgState.ranges,binningState.point_list,width,height,geomState.means2D,geomState.rgb,geomState.conic_opacity,imgState.accum_alpha,imgState.n_contrib,background,out_color,geomState.depths,depth),debug)
	return num_rendered;
}

int CudaRasterizer::Rasterizer::forwardTMUHEVCStream(
	std::function<char* (size_t)> geometryBuffer,
	std::function<char* (size_t)> binningBuffer,
	std::function<char* (size_t)> imageBuffer,
	int P, int D, int batch_size, const float* background, int width, int height,
	const void* xyz, bool xyz_fp16, const std::string& sh0_path, const std::string& scale_path,
	const std::string& rotxyz_path, const std::string& packed_path, const std::string& decoder,
	const float* quant_minmax, int frame_count, int frame_width, int frame_height,
	int gaussians_per_frame, cudaTextureObject_t sh_texture, const float* sh_texture_norm,
	int sh_texture_block_cols, const float* viewmatrix, const float* projmatrix, const float* cam_pos,
	float scale_modifier, float tan_fovx, float tan_fovy, bool prefiltered, float* out_color,
	float* depth, bool antialiasing, bool speedysplat_preprocess, int* radii, bool debug)
{
	if (P <= 0 || batch_size <= 0 || frame_count <= 0 || frame_width <= 0 || frame_height <= 0 || gaussians_per_frame <= 0)
		throw std::runtime_error("invalid TMU HEVC streaming shape");
	if (NUM_CHANNELS != 3 || sh_texture == 0)
		throw std::runtime_error("TMU HEVC streaming requires RGB and a BC1 SH texture");
	const float focal_y=height/(2.f*tan_fovy), focal_x=width/(2.f*tan_fovx);
	char* chunkptr=geometryBuffer(required<GeometryState>(P)); GeometryState geomState=GeometryState::fromChunk(chunkptr,P);
	if (!radii) radii=geomState.internal_radii;
	dim3 tile_grid((width+BLOCK_X-1)/BLOCK_X,(height+BLOCK_Y-1)/BLOCK_Y,1), block(BLOCK_X,BLOCK_Y,1);
	char* img_chunkptr=imageBuffer(required<ImageState>(width*height)); ImageState imgState=ImageState::fromChunk(img_chunkptr,width*height);
	TMUVideoStreamCtx& ctx=tmu_video_stream_ctx(); ctx.ensure(batch_size);
	const size_t pixels=(size_t)frame_width*frame_height, frame_bytes=3*pixels;
	std::vector<uint8_t> frame_sh0(frame_bytes), frame_scale(frame_bytes), frame_rotxyz(frame_bytes), frame_packed(frame_bytes);
	FILE *sh0_pipe=openHEVCPipe(sh0_path,decoder), *scale_pipe=openHEVCPipe(scale_path,decoder), *rot_pipe=openHEVCPipe(rotxyz_path,decoder), *packed_pipe=openHEVCPipe(packed_path,decoder);
	const float* xyz_f32=static_cast<const float*>(xyz); const uint16_t* xyz_f16=static_cast<const uint16_t*>(xyz);
	try {
		for (int frame=0; frame<frame_count; ++frame) {
			if (fread(frame_sh0.data(),1,frame_bytes,sh0_pipe)!=frame_bytes || fread(frame_scale.data(),1,frame_bytes,scale_pipe)!=frame_bytes || fread(frame_rotxyz.data(),1,frame_bytes,rot_pipe)!=frame_bytes || fread(frame_packed.data(),1,frame_bytes,packed_pipe)!=frame_bytes)
				throw std::runtime_error("HEVC decoder returned fewer YUV444 frames than metadata");
			const int frame_base=frame*gaussians_per_frame;
			if (frame_base>=P) continue;
			const int frame_count_gauss=std::min(gaussians_per_frame,P-frame_base);
			for (int in_frame=0; in_frame<frame_count_gauss; in_frame+=batch_size) {
				const int count=std::min(batch_size,frame_count_gauss-in_frame), batch_offset=frame_base+in_frame, slot=(batch_offset/batch_size)&1;
				if (batch_offset>=2*batch_size) cudaEventSynchronize(ctx.copy_done[slot]);
				for (int local=0;local<count;++local) {
					const int idx=batch_offset+local, pixel=in_frame+local;
					float* hx=ctx.host_xyz[slot]+3*local;
					if (xyz_fp16) for (int c=0;c<3;++c) { uint16_t h=xyz_f16[3*idx+c]; uint32_t s=(h>>15)&1,e=(h>>10)&31,m=h&1023,bits; if(e==0){if(m==0)bits=s<<31;else{e=113;while(!(m&1024)){m<<=1;--e;}m&=1023;bits=(s<<31)|(e<<23)|(m<<13);}}else if(e==31)bits=(s<<31)|0x7f800000|(m<<13);else bits=(s<<31)|((e+112)<<23)|(m<<13);std::memcpy(&hx[c],&bits,sizeof(float)); } else std::memcpy(hx,xyz_f32+3*idx,3*sizeof(float));
					auto decode=[&](const std::vector<uint8_t>& data,int plane,int group){const float lo=quant_minmax[(group*3+plane)*2],hi=quant_minmax[(group*3+plane)*2+1];return lo+float(data[(size_t)plane*pixels+pixel])*(hi-lo)/255.f;};
					float* hs=ctx.host_sh0[slot]+3*local; hs[0]=decode(frame_sh0,0,0);hs[1]=decode(frame_sh0,1,0);hs[2]=decode(frame_sh0,2,0);
					float* ho=ctx.host_other[slot]+8*local; ho[0]=decode(frame_packed,1,3);ho[1]=decode(frame_scale,0,1);ho[2]=decode(frame_scale,1,1);ho[3]=decode(frame_scale,2,1);ho[4]=decode(frame_rotxyz,0,2);ho[5]=decode(frame_rotxyz,1,2);ho[6]=decode(frame_rotxyz,2,2);ho[7]=decode(frame_packed,0,3);float qn=sqrtf(ho[4]*ho[4]+ho[5]*ho[5]+ho[6]*ho[6]+ho[7]*ho[7]),qi=1.f/fmaxf(qn,1e-8f);ho[4]*=qi;ho[5]*=qi;ho[6]*=qi;ho[7]*=qi;
				}
				cudaStreamWaitEvent(ctx.copy_stream,ctx.compute_done[slot],0);
				cudaMemcpyAsync(ctx.dev_xyz[slot],ctx.host_xyz[slot],(size_t)count*3*sizeof(float),cudaMemcpyHostToDevice,ctx.copy_stream);cudaMemcpyAsync(ctx.dev_sh0[slot],ctx.host_sh0[slot],(size_t)count*3*sizeof(float),cudaMemcpyHostToDevice,ctx.copy_stream);cudaMemcpyAsync(ctx.dev_other[slot],ctx.host_other[slot],(size_t)count*8*sizeof(float),cudaMemcpyHostToDevice,ctx.copy_stream);cudaEventRecord(ctx.copy_done[slot],ctx.copy_stream);cudaStreamWaitEvent(0,ctx.copy_done[slot],0);
				CHECK_CUDA(FORWARD::preprocess_tmu_video_batch((count+255)/256,batch_offset,count,D,ctx.dev_xyz[slot],ctx.dev_sh0[slot],ctx.dev_other[slot],scale_modifier,sh_texture,sh_texture_norm,sh_texture_block_cols,geomState.clamped,viewmatrix,projmatrix,(glm::vec3*)cam_pos,width,height,focal_x,focal_y,tan_fovx,tan_fovy,radii,geomState.means2D,geomState.depths,geomState.cov3D,geomState.rgb,geomState.conic_opacity,tile_grid,geomState.tiles_touched,prefiltered,antialiasing,speedysplat_preprocess,0),debug); cudaEventRecord(ctx.compute_done[slot],0);
			}
		}
	} catch (...) { pclose(sh0_pipe);pclose(scale_pipe);pclose(rot_pipe);pclose(packed_pipe);throw; }
	if (pclose(sh0_pipe)||pclose(scale_pipe)||pclose(rot_pipe)||pclose(packed_pipe)) throw std::runtime_error("ffmpeg HEVC decode failed");
	CHECK_CUDA(cub::DeviceScan::InclusiveSum(geomState.scanning_space,geomState.scan_size,geomState.tiles_touched,geomState.point_offsets,P),debug)
	int num_rendered;CHECK_CUDA(cudaMemcpy(&num_rendered,geomState.point_offsets+P-1,sizeof(int),cudaMemcpyDeviceToHost),debug);
	char* binning_chunkptr=binningBuffer(required<BinningState>(num_rendered));BinningState binningState=BinningState::fromChunk(binning_chunkptr,num_rendered);
	duplicateWithKeys<<<(P+255)/256,256>>>(P,geomState.means2D,geomState.depths,geomState.point_offsets,binningState.point_list_keys_unsorted,binningState.point_list_unsorted,radii,geomState.conic_opacity,geomState.tiles_touched,speedysplat_preprocess,tile_grid);CHECK_CUDA(,debug)
	int bit=getHigherMsb(tile_grid.x*tile_grid.y);CHECK_CUDA(cub::DeviceRadixSort::SortPairs(binningState.list_sorting_space,binningState.sorting_size,binningState.point_list_keys_unsorted,binningState.point_list_keys,binningState.point_list_unsorted,binningState.point_list,num_rendered,0,32+bit),debug); CHECK_CUDA(cudaMemset(imgState.ranges,0,tile_grid.x*tile_grid.y*sizeof(uint2)),debug)
	if(num_rendered>0)identifyTileRanges<<<(num_rendered+255)/256,256>>>(num_rendered,binningState.point_list_keys,imgState.ranges);CHECK_CUDA(,debug)
	CHECK_CUDA(FORWARD::render(tile_grid,block,imgState.ranges,binningState.point_list,width,height,geomState.means2D,geomState.rgb,geomState.conic_opacity,imgState.accum_alpha,imgState.n_contrib,background,out_color,geomState.depths,depth),debug)
	return num_rendered;
}

int CudaRasterizer::Rasterizer::forwardTMUNVDECStream(
	std::function<char* (size_t)> geometryBuffer,
	std::function<char* (size_t)> binningBuffer,
	std::function<char* (size_t)> imageBuffer,
	int P, int D, int batch_size, const float* background, int width, int height,
	const void* xyz, bool xyz_fp16, const std::string& sh0_path,
	const std::string& scale_path, const std::string& rotxyz_path,
	const std::string& packed_path, const float* quant_minmax,
	int frame_count, int frame_width, int frame_height, int gaussians_per_frame,
	cudaTextureObject_t sh_texture, const float* sh_texture_norm, int sh_texture_block_cols,
	const float* viewmatrix, const float* projmatrix, const float* cam_pos,
	float scale_modifier, float tan_fovx, float tan_fovy, bool prefiltered,
	float* out_color, float* depth, bool antialiasing, bool speedysplat_preprocess,
	int* radii, bool debug)
{
	if (P <= 0 || batch_size <= 0 || frame_count <= 0 || frame_width <= 0 || frame_height <= 0 || gaussians_per_frame <= 0)
		throw std::runtime_error("invalid TMU NVDEC streaming shape");
	if ((int64_t)frame_count * gaussians_per_frame < P || gaussians_per_frame > frame_width * frame_height)
		throw std::runtime_error("invalid TMU NVDEC Gaussian/video layout");
	if (NUM_CHANNELS != 3 || sh_texture == 0)
		throw std::runtime_error("TMU NVDEC streaming requires RGB and a BC1 SH texture");

	CUcontext active_context = nullptr;
	CUresult context_result = cuCtxGetCurrent(&active_context);
	if (context_result != CUDA_SUCCESS || !active_context)
		throw std::runtime_error("TMU NVDEC streaming requires an active CUDA context");
	TMUNvdecFourStream decoder({sh0_path, scale_path, rotxyz_path, packed_path}, active_context);

	const float focal_y = height / (2.f * tan_fovy), focal_x = width / (2.f * tan_fovx);
	char* chunkptr = geometryBuffer(required<GeometryState>(P));
	GeometryState geomState = GeometryState::fromChunk(chunkptr, P);
	if (!radii) radii = geomState.internal_radii;
	dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	dim3 block(BLOCK_X, BLOCK_Y, 1);
	char* img_chunkptr = imageBuffer(required<ImageState>(width * height));
	ImageState imgState = ImageState::fromChunk(img_chunkptr, width * height);

	for (int frame = 0; frame < frame_count; ++frame) {
		TMUNvdecFrames decoded;
		if (!decoder.next(decoded)) throw std::runtime_error("NVDEC returned fewer frames than TMU metadata");
		if (decoded.width != frame_width || decoded.height != frame_height || decoded.pitch_bytes != frame_width)
			throw std::runtime_error("NVDEC YUV444 output layout differs from unpadded TMU metadata");
		const int frame_base = frame * gaussians_per_frame;
		if (frame_base >= P) continue;
		const int frame_gaussians = std::min(gaussians_per_frame, P - frame_base);
		for (int in_frame = 0; in_frame < frame_gaussians; in_frame += batch_size) {
			const int count = std::min(batch_size, frame_gaussians - in_frame);
			const int batch_offset = frame_base + in_frame;
			CHECK_CUDA(FORWARD::preprocess_tmu_video_nvdec_batch(
				(count + 255) / 256, batch_offset, count, frame_base, D, xyz, xyz_fp16,
				decoded.sh0, decoded.scale, decoded.rotxyz, decoded.packed, quant_minmax,
				frame_width, frame_height, gaussians_per_frame, scale_modifier, sh_texture,
				sh_texture_norm, sh_texture_block_cols, geomState.clamped, viewmatrix, projmatrix,
				(glm::vec3*)cam_pos, width, height, focal_x, focal_y, tan_fovx, tan_fovy, radii,
				geomState.means2D, geomState.depths, geomState.cov3D, geomState.rgb,
				geomState.conic_opacity, tile_grid, geomState.tiles_touched, prefiltered,
				antialiasing, speedysplat_preprocess, 0), debug)
		}
		// NvDecoder reuses its small device-frame pool.  The current frame must not
		// be overwritten by the next decode before all of its batch kernels finish.
		CHECK_CUDA(cudaStreamSynchronize(0), debug)
	}
	TMUNvdecFrames extra;
	if (decoder.next(extra)) throw std::runtime_error("NVDEC returned more frames than TMU metadata");

	CHECK_CUDA(cub::DeviceScan::InclusiveSum(geomState.scanning_space, geomState.scan_size,
		geomState.tiles_touched, geomState.point_offsets, P), debug)
	int num_rendered;
	CHECK_CUDA(cudaMemcpy(&num_rendered, geomState.point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost), debug);
	char* binning_chunkptr = binningBuffer(required<BinningState>(num_rendered));
	BinningState binningState = BinningState::fromChunk(binning_chunkptr, num_rendered);
	duplicateWithKeys<<<(P + 255) / 256, 256>>>(P, geomState.means2D, geomState.depths,
		geomState.point_offsets, binningState.point_list_keys_unsorted, binningState.point_list_unsorted,
		radii, geomState.conic_opacity, geomState.tiles_touched, speedysplat_preprocess, tile_grid);
	CHECK_CUDA(, debug)
	int bit = getHigherMsb(tile_grid.x * tile_grid.y);
	CHECK_CUDA(cub::DeviceRadixSort::SortPairs(binningState.list_sorting_space, binningState.sorting_size,
		binningState.point_list_keys_unsorted, binningState.point_list_keys,
		binningState.point_list_unsorted, binningState.point_list, num_rendered, 0, 32 + bit), debug)
	CHECK_CUDA(cudaMemset(imgState.ranges, 0, tile_grid.x * tile_grid.y * sizeof(uint2)), debug)
	if (num_rendered > 0)
		identifyTileRanges<<<(num_rendered + 255) / 256, 256>>>(num_rendered, binningState.point_list_keys, imgState.ranges);
	CHECK_CUDA(, debug)
	CHECK_CUDA(FORWARD::render(tile_grid, block, imgState.ranges, binningState.point_list, width, height,
		geomState.means2D, geomState.rgb, geomState.conic_opacity, imgState.accum_alpha,
		imgState.n_contrib, background, out_color, geomState.depths, depth), debug)
	return num_rendered;
}

// Produce necessary gradients for optimization, corresponding
// to forward render pass
void CudaRasterizer::Rasterizer::backward(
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
	char* img_buffer,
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
	bool debug)
{
	GeometryState geomState = GeometryState::fromChunk(geom_buffer, P);
	BinningState binningState = BinningState::fromChunk(binning_buffer, R);
	ImageState imgState = ImageState::fromChunk(img_buffer, width * height);

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	const dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	const dim3 block(BLOCK_X, BLOCK_Y, 1);

	// Compute loss gradients w.r.t. 2D mean position, conic matrix,
	// opacity and RGB of Gaussians from per-pixel loss gradients.
	// If we were given precomputed colors and not SHs, use them.
	const float* color_ptr = (colors_precomp != nullptr) ? colors_precomp : geomState.rgb;
	CHECK_CUDA(BACKWARD::render(
		tile_grid,
		block,
		imgState.ranges,
		binningState.point_list,
		width, height,
		background,
		geomState.means2D,
		geomState.conic_opacity,
		color_ptr,
		geomState.depths,
		imgState.accum_alpha,
		imgState.n_contrib,
		dL_dpix,
		dL_invdepths,
		(float3*)dL_dmean2D,
		(float4*)dL_dconic,
		dL_dopacity,
		dL_dcolor,
		dL_dinvdepth), debug);

	// Take care of the rest of preprocessing. Was the precomputed covariance
	// given to us or a scales/rot pair? If precomputed, pass that. If not,
	// use the one we computed ourselves.
	const float* cov3D_ptr = (cov3D_precomp != nullptr) ? cov3D_precomp : geomState.cov3D;
	CHECK_CUDA(BACKWARD::preprocess(P, D, M,
		(float3*)means3D,
		radii,
		shs,
		geomState.clamped,
		opacities,
		(glm::vec3*)scales,
		(glm::vec4*)rotations,
		scale_modifier,
		cov3D_ptr,
		viewmatrix,
		projmatrix,
		focal_x, focal_y,
		tan_fovx, tan_fovy,
		(glm::vec3*)campos,
		(float3*)dL_dmean2D,
		dL_dconic,
		dL_dinvdepth,
		dL_dopacity,
		(glm::vec3*)dL_dmean3D,
		dL_dcolor,
		dL_dcov3D,
		dL_dsh,
		(glm::vec3*)dL_dscale,
		(glm::vec4*)dL_drot,
		antialiasing), debug);
}

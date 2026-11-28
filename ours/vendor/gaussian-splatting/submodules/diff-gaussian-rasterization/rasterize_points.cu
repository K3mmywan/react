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

#include <math.h>
#include <torch/extension.h>
#include <cstdio>
#include <sstream>
#include <iostream>
#include <tuple>
#include <stdio.h>
#include <cuda_runtime_api.h>
#include <memory>
#include "cuda_rasterizer/config.h"
#include "cuda_rasterizer/rasterizer.h"
#include <fstream>
#include <string>
#include <functional>
#include <cstring>
#include <cstdint>
#include <vector>

std::function<char*(size_t N)> resizeFunctional(torch::Tensor& t) {
    auto lambda = [&t](size_t N) {
        t.resize_({(long long)N});
		return reinterpret_cast<char*>(t.contiguous().data_ptr());
    };
    return lambda;
}

namespace {

struct BCTextureOwner {
  cudaArray_t array = nullptr;
  cudaTextureObject_t texture = 0;
  int width = 0;
  int height = 0;
  int layers = 0;
  int block_cols = 0;
};

std::vector<std::unique_ptr<BCTextureOwner>> g_bc_textures;

int pack_texture_layout(const int block_cols, const int layer_stride)
{
  if (block_cols <= 0 || block_cols > 65535 || layer_stride <= 0 || layer_stride > 65535) {
    AT_ERROR("texture layout exceeds 16-bit packing limits");
  }
  return (layer_stride << 16) | block_cols;
}

template <typename T>
T read_le(const std::vector<uint8_t>& bytes, size_t offset) {
  T value;
  std::memcpy(&value, bytes.data() + offset, sizeof(T));
  return value;
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& bytes) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    return false;
  }
  const std::streamsize size = in.tellg();
  if (size < 0) {
    return false;
  }
  bytes.resize(static_cast<size_t>(size));
  in.seekg(0, std::ios::beg);
  return static_cast<bool>(in.read(reinterpret_cast<char*>(bytes.data()), size));
}

struct DdsHeader {
  int width = 0;
  int height = 0;
  int dxgi_format = 0;
  size_t payload_offset = 0;
};

bool parse_bc6h_dds(const std::vector<uint8_t>& bytes, DdsHeader& header) {
  if (bytes.size() < 148) {
    return false;
  }
  if (read_le<uint32_t>(bytes, 0) != 0x20534444u || read_le<uint32_t>(bytes, 4) != 124u) {
    return false;
  }
  const uint32_t pf_size = read_le<uint32_t>(bytes, 76);
  const uint32_t fourcc = read_le<uint32_t>(bytes, 84);
  if (pf_size != 32u || fourcc != 0x30315844u) {
    return false;
  }
  header.height = static_cast<int>(read_le<uint32_t>(bytes, 12));
  header.width = static_cast<int>(read_le<uint32_t>(bytes, 16));
  header.dxgi_format = static_cast<int>(read_le<uint32_t>(bytes, 128));
  header.payload_offset = 148;
  return header.width > 0 && header.height > 0 && (header.dxgi_format == 95 || header.dxgi_format == 96);
}

bool parse_bc1_dds(const std::vector<uint8_t>& bytes, DdsHeader& header) {
  if (bytes.size() < 148) {
    return false;
  }
  if (read_le<uint32_t>(bytes, 0) != 0x20534444u || read_le<uint32_t>(bytes, 4) != 124u) {
    return false;
  }
  const uint32_t pf_size = read_le<uint32_t>(bytes, 76);
  const uint32_t fourcc = read_le<uint32_t>(bytes, 84);
  if (pf_size != 32u || fourcc != 0x30315844u) {
    return false;
  }
  header.height = static_cast<int>(read_le<uint32_t>(bytes, 12));
  header.width = static_cast<int>(read_le<uint32_t>(bytes, 16));
  header.dxgi_format = static_cast<int>(read_le<uint32_t>(bytes, 128));
  header.payload_offset = 148;
  return header.width > 0 && header.height > 0 && header.dxgi_format == 71;
}

bool parse_bc7_dds(const std::vector<uint8_t>& bytes, DdsHeader& header) {
  if (bytes.size() < 148) {
    return false;
  }
  if (read_le<uint32_t>(bytes, 0) != 0x20534444u || read_le<uint32_t>(bytes, 4) != 124u) {
    return false;
  }
  const uint32_t pf_size = read_le<uint32_t>(bytes, 76);
  const uint32_t fourcc = read_le<uint32_t>(bytes, 84);
  if (pf_size != 32u || fourcc != 0x30315844u) {
    return false;
  }
  header.height = static_cast<int>(read_le<uint32_t>(bytes, 12));
  header.width = static_cast<int>(read_le<uint32_t>(bytes, 16));
  header.dxgi_format = static_cast<int>(read_le<uint32_t>(bytes, 128));
  header.payload_offset = 148;
  return header.width > 0 && header.height > 0 && header.dxgi_format == 98;
}

std::string coeff_dds_path(const std::string& directory, int coeff) {
  char name[64];
  std::snprintf(name, sizeof(name), "/coeff_%02d.dds", coeff);
  return directory + name;
}

}  // namespace

torch::Tensor LoadBC6HTextureCUDA(const std::string& directory, const int first_coeff, const int coeff_count) {
  if (first_coeff < 0 || coeff_count <= 0 || first_coeff + coeff_count > 16) {
    AT_ERROR("BC6H coeff range must be within [0, 16)");
  }
  const int kLayers = coeff_count;
  std::vector<std::vector<uint8_t>> files(kLayers);
  DdsHeader first_header;

  for (int layer = 0; layer < kLayers; ++layer) {
    const std::string path = coeff_dds_path(directory, first_coeff + layer);
    if (!read_file_bytes(path, files[layer])) {
      AT_ERROR("failed to read BC6H DDS file: " + path);
    }
    DdsHeader header;
    if (!parse_bc6h_dds(files[layer], header)) {
      AT_ERROR("invalid BC6H DDS file: " + path);
    }
    if (layer == 0) {
      first_header = header;
    } else if (header.width != first_header.width || header.height != first_header.height || header.dxgi_format != first_header.dxgi_format) {
      AT_ERROR("BC6H DDS files must have matching dimensions and DXGI format");
    }
  }

  const bool signed_bc6h = first_header.dxgi_format == 96;
  const int block_cols = (first_header.width + 3) / 4;
  const int block_rows = (first_header.height + 3) / 4;
  const size_t payload_size = static_cast<size_t>(block_cols) * block_rows * 16;

  auto owner = std::make_unique<BCTextureOwner>();
  owner->width = first_header.width;
  owner->height = first_header.height;
  owner->layers = kLayers;
  owner->block_cols = block_cols;

  cudaChannelFormatDesc desc = signed_bc6h
    ? cudaCreateChannelDesc<cudaChannelFormatKindSignedBlockCompressed6H>()
    : cudaCreateChannelDesc<cudaChannelFormatKindUnsignedBlockCompressed6H>();
  cudaError_t status = cudaMallocArray(&owner->array, &desc, first_header.width, first_header.height * kLayers, cudaArrayDefault);
  if (status != cudaSuccess) {
    AT_ERROR(std::string("cudaMallocArray BC6H stacked failed: ") + cudaGetErrorString(status));
  }

  for (int layer = 0; layer < kLayers; ++layer) {
    if (files[layer].size() < first_header.payload_offset + payload_size) {
      AT_ERROR("BC6H DDS payload is shorter than expected");
    }
    status = cudaMemcpy2DToArray(
      owner->array,
      0,
      static_cast<size_t>(layer) * block_rows,
      files[layer].data() + first_header.payload_offset,
      static_cast<size_t>(block_cols) * 16,
      static_cast<size_t>(block_cols) * 16,
      block_rows,
      cudaMemcpyHostToDevice);
    if (status != cudaSuccess) {
      AT_ERROR(std::string("cudaMemcpy2DToArray BC6H stacked layer failed: ") + cudaGetErrorString(status));
    }
  }

  cudaResourceDesc res_desc;
  std::memset(&res_desc, 0, sizeof(res_desc));
  res_desc.resType = cudaResourceTypeArray;
  res_desc.res.array.array = owner->array;

  cudaTextureDesc tex_desc;
  std::memset(&tex_desc, 0, sizeof(tex_desc));
  tex_desc.addressMode[0] = cudaAddressModeClamp;
  tex_desc.addressMode[1] = cudaAddressModeClamp;
  tex_desc.addressMode[2] = cudaAddressModeClamp;
  tex_desc.filterMode = cudaFilterModePoint;
  tex_desc.readMode = cudaReadModeElementType;
  tex_desc.normalizedCoords = 0;

  status = cudaCreateTextureObject(&owner->texture, &res_desc, &tex_desc, nullptr);
  if (status != cudaSuccess) {
    AT_ERROR(std::string("cudaCreateTextureObject BC6H stacked failed: ") + cudaGetErrorString(status));
  }

  int64_t texture_handle = static_cast<int64_t>(owner->texture);
  int64_t array_handle = reinterpret_cast<int64_t>(owner->array);
  g_bc_textures.push_back(std::move(owner));

  torch::Tensor handle = torch::empty({7}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
  auto ptr = handle.data_ptr<int64_t>();
  ptr[0] = texture_handle;
  ptr[1] = array_handle;
  ptr[2] = first_header.width;
  ptr[3] = first_header.height;
  ptr[4] = pack_texture_layout(block_cols, first_header.height);
  ptr[5] = first_coeff;
  ptr[6] = kLayers;
  return handle;
}

torch::Tensor LoadBC1TextureCUDA(const std::string& directory, const int first_coeff, const int coeff_count) {
  if (first_coeff < 0 || coeff_count <= 0 || first_coeff + coeff_count > 16) {
    AT_ERROR("BC1 coeff range must be within [0, 16)");
  }
  const int kLayers = coeff_count;
  std::vector<std::vector<uint8_t>> files(kLayers);
  DdsHeader first_header;

  for (int layer = 0; layer < kLayers; ++layer) {
    const std::string path = coeff_dds_path(directory, first_coeff + layer);
    if (!read_file_bytes(path, files[layer])) {
      AT_ERROR("failed to read BC1 DDS file: " + path);
    }
    DdsHeader header;
    if (!parse_bc1_dds(files[layer], header)) {
      AT_ERROR("invalid BC1 DDS file: " + path);
    }
    if (layer == 0) {
      first_header = header;
    } else if (header.width != first_header.width || header.height != first_header.height || header.dxgi_format != first_header.dxgi_format) {
      AT_ERROR("BC1 DDS files must have matching dimensions and DXGI format");
    }
  }

  const int block_cols = (first_header.width + 3) / 4;
  const int block_rows = (first_header.height + 3) / 4;
  const size_t payload_size = static_cast<size_t>(block_cols) * block_rows * 8;

  auto owner = std::make_unique<BCTextureOwner>();
  owner->width = first_header.width;
  owner->height = first_header.height;
  owner->layers = kLayers;
  owner->block_cols = block_cols;

  cudaChannelFormatDesc desc = cudaCreateChannelDesc<cudaChannelFormatKindUnsignedBlockCompressed1>();
  cudaError_t status = cudaMallocArray(&owner->array, &desc, first_header.width, first_header.height * kLayers, cudaArrayDefault);
  if (status != cudaSuccess) {
    AT_ERROR(std::string("cudaMallocArray BC1 stacked failed: ") + cudaGetErrorString(status));
  }

  for (int layer = 0; layer < kLayers; ++layer) {
    if (files[layer].size() < first_header.payload_offset + payload_size) {
      AT_ERROR("BC1 DDS payload is shorter than expected");
    }
    status = cudaMemcpy2DToArray(
      owner->array,
      0,
      static_cast<size_t>(layer) * block_rows,
      files[layer].data() + first_header.payload_offset,
      static_cast<size_t>(block_cols) * 8,
      static_cast<size_t>(block_cols) * 8,
      block_rows,
      cudaMemcpyHostToDevice);
    if (status != cudaSuccess) {
      AT_ERROR(std::string("cudaMemcpy2DToArray BC1 stacked layer failed: ") + cudaGetErrorString(status));
    }
  }

  cudaResourceDesc res_desc;
  std::memset(&res_desc, 0, sizeof(res_desc));
  res_desc.resType = cudaResourceTypeArray;
  res_desc.res.array.array = owner->array;

  cudaTextureDesc tex_desc;
  std::memset(&tex_desc, 0, sizeof(tex_desc));
  tex_desc.addressMode[0] = cudaAddressModeClamp;
  tex_desc.addressMode[1] = cudaAddressModeClamp;
  tex_desc.addressMode[2] = cudaAddressModeClamp;
  tex_desc.filterMode = cudaFilterModePoint;
  tex_desc.readMode = cudaReadModeNormalizedFloat;
  tex_desc.normalizedCoords = 0;

  status = cudaCreateTextureObject(&owner->texture, &res_desc, &tex_desc, nullptr);
  if (status != cudaSuccess) {
    AT_ERROR(std::string("cudaCreateTextureObject BC1 stacked failed: ") + cudaGetErrorString(status));
  }

  int64_t texture_handle = static_cast<int64_t>(owner->texture);
  int64_t array_handle = reinterpret_cast<int64_t>(owner->array);
  g_bc_textures.push_back(std::move(owner));

  torch::Tensor handle = torch::empty({7}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
  auto ptr = handle.data_ptr<int64_t>();
  ptr[0] = texture_handle;
  ptr[1] = array_handle;
  ptr[2] = first_header.width;
  ptr[3] = first_header.height;
  ptr[4] = pack_texture_layout(block_cols, first_header.height);
  ptr[5] = first_coeff;
  ptr[6] = kLayers;
  return handle;
}

torch::Tensor LoadBC7TextureCUDA(const std::string& directory, const int first_coeff, const int coeff_count) {
  if (first_coeff < 0 || coeff_count <= 0 || first_coeff + coeff_count > 16) {
    AT_ERROR("BC7 coeff range must be within [0, 16)");
  }
  const int kLayers = coeff_count;
  std::vector<std::vector<uint8_t>> files(kLayers);
  DdsHeader first_header;

  for (int layer = 0; layer < kLayers; ++layer) {
    const std::string path = coeff_dds_path(directory, first_coeff + layer);
    if (!read_file_bytes(path, files[layer])) {
      AT_ERROR("failed to read BC7 DDS file: " + path);
    }
    DdsHeader header;
    if (!parse_bc7_dds(files[layer], header)) {
      AT_ERROR("invalid BC7 DDS file: " + path);
    }
    if (layer == 0) {
      first_header = header;
    } else if (header.width != first_header.width || header.height != first_header.height || header.dxgi_format != first_header.dxgi_format) {
      AT_ERROR("BC7 DDS files must have matching dimensions and DXGI format");
    }
  }

  const int block_cols = (first_header.width + 3) / 4;
  const int block_rows = (first_header.height + 3) / 4;
  const size_t payload_size = static_cast<size_t>(block_cols) * block_rows * 16;

  auto owner = std::make_unique<BCTextureOwner>();
  owner->width = first_header.width;
  owner->height = first_header.height;
  owner->layers = kLayers;
  owner->block_cols = block_cols;

  cudaChannelFormatDesc desc = cudaCreateChannelDesc<cudaChannelFormatKindUnsignedBlockCompressed7>();
  cudaError_t status = cudaMallocArray(&owner->array, &desc, first_header.width, first_header.height * kLayers, cudaArrayDefault);
  if (status != cudaSuccess) {
    AT_ERROR(std::string("cudaMallocArray BC7 stacked failed: ") + cudaGetErrorString(status));
  }

  for (int layer = 0; layer < kLayers; ++layer) {
    if (files[layer].size() < first_header.payload_offset + payload_size) {
      AT_ERROR("BC7 DDS payload is shorter than expected");
    }
    status = cudaMemcpy2DToArray(
      owner->array,
      0,
      static_cast<size_t>(layer) * block_rows,
      files[layer].data() + first_header.payload_offset,
      static_cast<size_t>(block_cols) * 16,
      static_cast<size_t>(block_cols) * 16,
      block_rows,
      cudaMemcpyHostToDevice);
    if (status != cudaSuccess) {
      AT_ERROR(std::string("cudaMemcpy2DToArray BC7 stacked layer failed: ") + cudaGetErrorString(status));
    }
  }

  cudaResourceDesc res_desc;
  std::memset(&res_desc, 0, sizeof(res_desc));
  res_desc.resType = cudaResourceTypeArray;
  res_desc.res.array.array = owner->array;

  cudaTextureDesc tex_desc;
  std::memset(&tex_desc, 0, sizeof(tex_desc));
  tex_desc.addressMode[0] = cudaAddressModeClamp;
  tex_desc.addressMode[1] = cudaAddressModeClamp;
  tex_desc.addressMode[2] = cudaAddressModeClamp;
  tex_desc.filterMode = cudaFilterModePoint;
  tex_desc.readMode = cudaReadModeNormalizedFloat;
  tex_desc.normalizedCoords = 0;

  status = cudaCreateTextureObject(&owner->texture, &res_desc, &tex_desc, nullptr);
  if (status != cudaSuccess) {
    AT_ERROR(std::string("cudaCreateTextureObject BC7 stacked failed: ") + cudaGetErrorString(status));
  }

  int64_t texture_handle = static_cast<int64_t>(owner->texture);
  int64_t array_handle = reinterpret_cast<int64_t>(owner->array);
  g_bc_textures.push_back(std::move(owner));

  torch::Tensor handle = torch::empty({7}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
  auto ptr = handle.data_ptr<int64_t>();
  ptr[0] = texture_handle;
  ptr[1] = array_handle;
  ptr[2] = first_header.width;
  ptr[3] = first_header.height;
  ptr[4] = pack_texture_layout(block_cols, first_header.height);
  ptr[5] = first_coeff;
  ptr[6] = kLayers;
  return handle;
}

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
	const bool debug)
{
  if (means3D.ndimension() != 2 || means3D.size(1) != 3) {
    AT_ERROR("means3D must have dimensions (num_points, 3)");
  }
  
  const int P = means3D.size(0);
  const int H = image_height;
  const int W = image_width;

  auto int_opts = means3D.options().dtype(torch::kInt32);
  auto float_opts = means3D.options().dtype(torch::kFloat32);

  torch::Tensor out_color = torch::full({NUM_CHANNELS, H, W}, 0.0, float_opts);
  torch::Tensor out_invdepth = torch::full({0, H, W}, 0.0, float_opts);
  float* out_invdepthptr = nullptr;

  out_invdepth = torch::full({1, H, W}, 0.0, float_opts).contiguous();
  out_invdepthptr = out_invdepth.data<float>();

  torch::Tensor radii = torch::full({P}, 0, means3D.options().dtype(torch::kInt32));
  
  torch::Device device(torch::kCUDA);
  torch::TensorOptions options(torch::kByte);
  torch::Tensor geomBuffer = torch::empty({0}, options.device(device));
  torch::Tensor binningBuffer = torch::empty({0}, options.device(device));
  torch::Tensor imgBuffer = torch::empty({0}, options.device(device));
  std::function<char*(size_t)> geomFunc = resizeFunctional(geomBuffer);
  std::function<char*(size_t)> binningFunc = resizeFunctional(binningBuffer);
  std::function<char*(size_t)> imgFunc = resizeFunctional(imgBuffer);
  cudaTextureObject_t sh_texture_object = 0;
  bool owns_sh_texture_object = false;
  int effective_sh_texture_block_cols = sh_texture_block_cols;
  torch::Tensor sh_texture_contig;
  cudaTextureObject_t attr_texture_object = 0;
  int effective_attr_texture_block_cols = attr_texture_block_cols;

  if (sh_storage_mode == 1)
  {
    if (sh_texture.ndimension() != 3 || sh_texture.size(2) != 4) {
      AT_ERROR("sh_texture must have dimensions (height, width, 4)");
    }
    if (sh_texture.scalar_type() != torch::kFloat32) {
      AT_ERROR("sh_texture must be float32 for the uncompressed texture prototype");
    }
    sh_texture_contig = sh_texture.contiguous();
    cudaResourceDesc res_desc;
    memset(&res_desc, 0, sizeof(res_desc));
    res_desc.resType = cudaResourceTypePitch2D;
    res_desc.res.pitch2D.devPtr = sh_texture_contig.data_ptr<float>();
    res_desc.res.pitch2D.desc = cudaCreateChannelDesc<float4>();
    res_desc.res.pitch2D.width = sh_texture_contig.size(1);
    res_desc.res.pitch2D.height = sh_texture_contig.size(0);
    res_desc.res.pitch2D.pitchInBytes = sh_texture_contig.size(1) * 4 * sizeof(float);

    cudaTextureDesc tex_desc;
    memset(&tex_desc, 0, sizeof(tex_desc));
    tex_desc.addressMode[0] = cudaAddressModeClamp;
    tex_desc.addressMode[1] = cudaAddressModeClamp;
    tex_desc.filterMode = cudaFilterModePoint;
    tex_desc.readMode = cudaReadModeElementType;
    tex_desc.normalizedCoords = 0;

    cudaError_t tex_status = cudaCreateTextureObject(&sh_texture_object, &res_desc, &tex_desc, nullptr);
    if (tex_status != cudaSuccess) {
      AT_ERROR(cudaGetErrorString(tex_status));
    }
    owns_sh_texture_object = true;
  }
  else if (sh_storage_mode == 2 || sh_storage_mode == 3 || sh_storage_mode == 4 || sh_storage_mode == 5)
  {
    if (sh_texture.device().is_cuda() || sh_texture.scalar_type() != torch::kInt64 || sh_texture.numel() < 5) {
      AT_ERROR("BC sh_texture must be a CPU int64 handle tensor with 5 elements");
    }
    auto handle = sh_texture.contiguous();
    const int64_t* ptr = handle.data_ptr<int64_t>();
    sh_texture_object = static_cast<cudaTextureObject_t>(ptr[0]);
    if (sh_texture_object == 0) {
      AT_ERROR("BC texture object handle is null");
    }
    if (effective_sh_texture_block_cols == 0) {
      effective_sh_texture_block_cols = static_cast<int>(ptr[4]);
    }
  }
  if (attr_storage_mode != 0)
  {
    if (attr_texture.device().is_cuda() || attr_texture.scalar_type() != torch::kInt64 || attr_texture.numel() < 5) {
      AT_ERROR("attr_texture must be a CPU int64 handle tensor with 5 elements");
    }
    auto handle = attr_texture.contiguous();
    const int64_t* ptr = handle.data_ptr<int64_t>();
    attr_texture_object = static_cast<cudaTextureObject_t>(ptr[0]);
    if (attr_texture_object == 0) {
      AT_ERROR("attribute texture object handle is null");
    }
    if (effective_attr_texture_block_cols == 0) {
      effective_attr_texture_block_cols = static_cast<int>(ptr[4]);
    }
  }
  
  int rendered = 0;
  if(P != 0)
  {
	  int M = 0;
	  if(sh.size(0) != 0)
	  {
		M = sh.size(1);
      }
      else if(sh_storage_mode == 1)
      {
        M = (degree + 1) * (degree + 1);
      }
      else if(sh_storage_mode == 2 || sh_storage_mode == 3 || sh_storage_mode == 4 || sh_storage_mode == 5)
      {
        M = (degree + 1) * (degree + 1);
      }

	  rendered = CudaRasterizer::Rasterizer::forward(
	    geomFunc,
		binningFunc,
		imgFunc,
	    P, degree, M,
		background.contiguous().data<float>(),
		W, H,
		means3D.contiguous().data<float>(),
		sh.contiguous().data_ptr<float>(),
		sh_texture_object,
		sh_texture_norm.contiguous().data_ptr<float>(),
		effective_sh_texture_block_cols,
		sh_storage_mode,
		attr_texture_object,
		attr_texture_norm.contiguous().data_ptr<float>(),
		effective_attr_texture_block_cols,
		attr_storage_mode,
		colors.contiguous().data<float>(), 
		opacity.numel() ? opacity.contiguous().data<float>() : nullptr,
		scales.numel() ? scales.contiguous().data_ptr<float>() : nullptr,
		scale_modifier,
		rotations.numel() ? rotations.contiguous().data_ptr<float>() : nullptr,
		cov3D_precomp.numel() ? cov3D_precomp.contiguous().data<float>() : nullptr,
		viewmatrix.contiguous().data<float>(), 
		projmatrix.contiguous().data<float>(),
		campos.contiguous().data<float>(),
		tan_fovx,
		tan_fovy,
		prefiltered,
		out_color.contiguous().data<float>(),
		out_invdepthptr,
		antialiasing,
		speedysplat_preprocess,
		radii.contiguous().data<int>(),
		debug);
  }
  if (owns_sh_texture_object && sh_texture_object != 0)
  {
    cudaError_t tex_status = cudaDestroyTextureObject(sh_texture_object);
    if (tex_status != cudaSuccess) {
      AT_ERROR(cudaGetErrorString(tex_status));
    }
  }
  return std::make_tuple(rendered, out_color, radii, geomBuffer, binningBuffer, imgBuffer, out_invdepth);
}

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
	const int batch_size)
{
	TORCH_CHECK(xyz.device().is_cpu() && video_sh0.device().is_cpu() && video_scale.device().is_cpu() && video_rotxyz.device().is_cpu() && video_packed.device().is_cpu(), "TMU streaming source must be CPU-resident");
	TORCH_CHECK(xyz.dim()==2 && xyz.size(1)==3 && (xyz.scalar_type()==torch::kFloat16 || xyz.scalar_type()==torch::kFloat32), "TMU xyz must be CPU [P,3] float16/float32");
	TORCH_CHECK(video_sh0.scalar_type()==torch::kUInt8 && video_scale.scalar_type()==torch::kUInt8 && video_rotxyz.scalar_type()==torch::kUInt8 && video_packed.scalar_type()==torch::kUInt8, "TMU decoded video must be uint8 YUV444");
	TORCH_CHECK(quant_minmax.device().is_cpu() && quant_minmax.scalar_type()==torch::kFloat32 && quant_minmax.numel()==24, "TMU quant_minmax must be CPU float32 [4,3,2]");
	TORCH_CHECK(background.is_cuda() && viewmatrix.is_cuda() && projmatrix.is_cuda() && campos.is_cuda() && sh_texture_norm.is_cuda(), "TMU camera, background and SH normalization must be CUDA");
	TORCH_CHECK(sh_texture.device().is_cpu() && sh_texture.scalar_type()==torch::kInt64 && sh_texture.numel()>=5, "TMU BC1 texture must be a CPU int64 handle");
	TORCH_CHECK(batch_size>0 && degree>=0 && degree<=3, "invalid TMU streaming degree or batch size");
	const int P=xyz.size(0), H=image_height, W=image_width;
	const size_t expected=(size_t)frame_count*3*frame_width*frame_height;
	TORCH_CHECK(video_sh0.numel()==expected && video_scale.numel()==expected && video_rotxyz.numel()==expected && video_packed.numel()==expected, "decoded YUV444 sizes do not match metadata; padded raw video is not supported by this phase-1 path");
	TORCH_CHECK((int64_t)frame_count*gaussians_per_frame>=P && gaussians_per_frame<=frame_width*frame_height, "invalid TMU Gaussian/video layout");
	auto xyz_c=xyz.contiguous(), sh0_c=video_sh0.contiguous(), scale_c=video_scale.contiguous(), rot_c=video_rotxyz.contiguous(), packed_c=video_packed.contiguous(), range_c=quant_minmax.contiguous();
	auto float_opts=background.options().dtype(torch::kFloat32);
	auto out_color=torch::full({NUM_CHANNELS,H,W},0.0,float_opts);
	auto out_invdepth=torch::full({1,H,W},0.0,float_opts).contiguous();
	auto radii=torch::full({P},0,background.options().dtype(torch::kInt32));
	torch::TensorOptions byte_options(torch::kByte); byte_options=byte_options.device(background.device());
	torch::Tensor geomBuffer=torch::empty({0},byte_options), binningBuffer=torch::empty({0},byte_options), imgBuffer=torch::empty({0},byte_options);
	std::function<char*(size_t)> geomFunc=resizeFunctional(geomBuffer), binningFunc=resizeFunctional(binningBuffer), imgFunc=resizeFunctional(imgBuffer);
	auto handle=sh_texture.contiguous(); const int64_t* ptr=handle.data_ptr<int64_t>();
	cudaTextureObject_t texture=static_cast<cudaTextureObject_t>(ptr[0]); TORCH_CHECK(texture!=0,"TMU BC1 texture handle is null");
	int effective_cols=sh_texture_block_cols ? sh_texture_block_cols : static_cast<int>(ptr[4]);
	int rendered=CudaRasterizer::Rasterizer::forwardTMUVideoStream(geomFunc,binningFunc,imgFunc,P,degree,batch_size,background.contiguous().data_ptr<float>(),W,H,xyz_c.data_ptr(),xyz_c.scalar_type()==torch::kFloat16,sh0_c.data_ptr<uint8_t>(),scale_c.data_ptr<uint8_t>(),rot_c.data_ptr<uint8_t>(),packed_c.data_ptr<uint8_t>(),range_c.data_ptr<float>(),frame_count,frame_width,frame_height,gaussians_per_frame,texture,sh_texture_norm.contiguous().data_ptr<float>(),effective_cols,viewmatrix.contiguous().data_ptr<float>(),projmatrix.contiguous().data_ptr<float>(),campos.contiguous().data_ptr<float>(),scale_modifier,tan_fovx,tan_fovy,prefiltered,out_color.contiguous().data_ptr<float>(),out_invdepth.data_ptr<float>(),antialiasing,speedysplat_preprocess,radii.contiguous().data_ptr<int>(),debug);
	return std::make_tuple(rendered,out_color,radii,geomBuffer,binningBuffer,imgBuffer,out_invdepth);
}

// Throughput-oriented TMU path.  The quantized YUV444 parameter frames and
// FP16/FP32 xyz are retained in CUDA memory, so preprocessing can decode each
// Gaussian directly on the GPU.  Unlike TMUVideoStreamCUDA, no per-view CPU
// batch construction or host-to-device staging is performed.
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
	const bool antialiasing, const bool speedysplat_preprocess, const bool debug)
{
	TORCH_CHECK(xyz.is_cuda() && video_sh0.is_cuda() && video_scale.is_cuda() && video_rotxyz.is_cuda() && video_packed.is_cuda(), "TMU GPU-cache source must be CUDA-resident");
	TORCH_CHECK(xyz.dim()==2 && xyz.size(1)==3 && (xyz.scalar_type()==torch::kFloat16 || xyz.scalar_type()==torch::kFloat32), "TMU GPU-cache xyz must be CUDA [P,3] float16/float32");
	TORCH_CHECK(video_sh0.scalar_type()==torch::kUInt8 && video_scale.scalar_type()==torch::kUInt8 && video_rotxyz.scalar_type()==torch::kUInt8 && video_packed.scalar_type()==torch::kUInt8, "TMU GPU-cache video must be uint8 YUV444");
	TORCH_CHECK(quant_minmax.is_cuda() && quant_minmax.scalar_type()==torch::kFloat32 && quant_minmax.numel()==24, "TMU GPU-cache quant_minmax must be CUDA float32 [4,3,2]");
	TORCH_CHECK(background.is_cuda() && viewmatrix.is_cuda() && projmatrix.is_cuda() && campos.is_cuda() && sh_texture_norm.is_cuda(), "TMU GPU-cache camera, background and SH normalization must be CUDA");
	TORCH_CHECK(sh_texture.device().is_cpu() && sh_texture.scalar_type()==torch::kInt64 && sh_texture.numel()>=5, "TMU BC1 texture must be a CPU int64 handle");
	TORCH_CHECK(degree>=0 && degree<=3, "invalid TMU GPU-cache degree");
	const int P=xyz.size(0), H=image_height, W=image_width;
	const size_t expected=(size_t)frame_count*3*frame_width*frame_height;
	TORCH_CHECK(video_sh0.numel()==expected && video_scale.numel()==expected && video_rotxyz.numel()==expected && video_packed.numel()==expected, "GPU-cached YUV444 sizes do not match metadata; padded raw video is not supported by this path");
	TORCH_CHECK((int64_t)frame_count*gaussians_per_frame>=P && gaussians_per_frame<=frame_width*frame_height, "invalid TMU Gaussian/video layout");
	auto xyz_c=xyz.contiguous(), sh0_c=video_sh0.contiguous(), scale_c=video_scale.contiguous(), rot_c=video_rotxyz.contiguous(), packed_c=video_packed.contiguous(), range_c=quant_minmax.contiguous();
	auto float_opts=background.options().dtype(torch::kFloat32);
	auto out_color=torch::full({NUM_CHANNELS,H,W},0.0,float_opts);
	auto out_invdepth=torch::full({1,H,W},0.0,float_opts).contiguous();
	auto radii=torch::full({P},0,background.options().dtype(torch::kInt32));
	torch::TensorOptions byte_options(torch::kByte); byte_options=byte_options.device(background.device());
	torch::Tensor geomBuffer=torch::empty({0},byte_options), binningBuffer=torch::empty({0},byte_options), imgBuffer=torch::empty({0},byte_options);
	std::function<char*(size_t)> geomFunc=resizeFunctional(geomBuffer), binningFunc=resizeFunctional(binningBuffer), imgFunc=resizeFunctional(imgBuffer);
	auto handle=sh_texture.contiguous(); const int64_t* ptr=handle.data_ptr<int64_t>();
	cudaTextureObject_t texture=static_cast<cudaTextureObject_t>(ptr[0]); TORCH_CHECK(texture!=0,"TMU BC1 texture handle is null");
	int effective_cols=sh_texture_block_cols ? sh_texture_block_cols : static_cast<int>(ptr[4]);
	int rendered=CudaRasterizer::Rasterizer::forwardTMUVideoGPUCache(geomFunc,binningFunc,imgFunc,P,degree,background.contiguous().data_ptr<float>(),W,H,xyz_c.data_ptr(),xyz_c.scalar_type()==torch::kFloat16,sh0_c.data_ptr<uint8_t>(),scale_c.data_ptr<uint8_t>(),rot_c.data_ptr<uint8_t>(),packed_c.data_ptr<uint8_t>(),range_c.data_ptr<float>(),frame_count,frame_width,frame_height,gaussians_per_frame,texture,sh_texture_norm.contiguous().data_ptr<float>(),effective_cols,nullptr,0,viewmatrix.contiguous().data_ptr<float>(),projmatrix.contiguous().data_ptr<float>(),campos.contiguous().data_ptr<float>(),scale_modifier,tan_fovx,tan_fovy,prefiltered,out_color.contiguous().data_ptr<float>(),out_invdepth.data_ptr<float>(),antialiasing,speedysplat_preprocess,radii.contiguous().data_ptr<int>(),debug);
	return std::make_tuple(rendered,out_color,radii,geomBuffer,binningBuffer,imgBuffer,out_invdepth);
}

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
	const bool speedysplat_preprocess, const bool debug)
{
	TORCH_CHECK(xyz.is_cuda() && video_sh0.is_cuda() && video_scale.is_cuda() && video_rotxyz.is_cuda() && video_packed.is_cuda(), "TMU software BC1 source must be CUDA-resident");
	TORCH_CHECK(xyz.dim()==2 && xyz.size(1)==3 && (xyz.scalar_type()==torch::kFloat16 || xyz.scalar_type()==torch::kFloat32), "TMU software BC1 xyz must be CUDA [P,3] float16/float32");
	TORCH_CHECK(video_sh0.scalar_type()==torch::kUInt8 && video_scale.scalar_type()==torch::kUInt8 && video_rotxyz.scalar_type()==torch::kUInt8 && video_packed.scalar_type()==torch::kUInt8, "TMU software BC1 video must be uint8 YUV444");
	TORCH_CHECK(software_bc1_blocks.is_cuda() && software_bc1_blocks.scalar_type()==torch::kUInt8 && software_bc1_blocks.dim()==3 && software_bc1_blocks.size(0)==15 && software_bc1_blocks.size(2)==8, "software BC1 blocks must be CUDA [15, blocks, 8] uint8");
	TORCH_CHECK(quant_minmax.is_cuda() && quant_minmax.scalar_type()==torch::kFloat32 && quant_minmax.numel()==24, "TMU software BC1 quant_minmax must be CUDA float32 [4,3,2]");
	TORCH_CHECK(background.is_cuda() && viewmatrix.is_cuda() && projmatrix.is_cuda() && campos.is_cuda() && sh_texture_norm.is_cuda(), "TMU software BC1 camera and normalization tensors must be CUDA");
	TORCH_CHECK(degree>=0 && degree<=3, "invalid TMU software BC1 degree");
	const int P=xyz.size(0), H=image_height, W=image_width;
	const size_t expected=(size_t)frame_count*3*frame_width*frame_height;
	TORCH_CHECK(video_sh0.numel()==expected && video_scale.numel()==expected && video_rotxyz.numel()==expected && video_packed.numel()==expected, "GPU-cached YUV444 sizes do not match metadata");
	TORCH_CHECK((int64_t)frame_count*gaussians_per_frame>=P && gaussians_per_frame<=frame_width*frame_height, "invalid TMU software BC1 Gaussian/video layout");
	auto xyz_c=xyz.contiguous(), sh0_c=video_sh0.contiguous(), scale_c=video_scale.contiguous(), rot_c=video_rotxyz.contiguous(), packed_c=video_packed.contiguous(), range_c=quant_minmax.contiguous(), bc1_c=software_bc1_blocks.contiguous();
	auto float_opts=background.options().dtype(torch::kFloat32);
	auto out_color=torch::full({NUM_CHANNELS,H,W},0.0,float_opts);
	auto out_invdepth=torch::full({1,H,W},0.0,float_opts).contiguous();
	auto radii=torch::full({P},0,background.options().dtype(torch::kInt32));
	torch::TensorOptions byte_options(torch::kByte); byte_options=byte_options.device(background.device());
	torch::Tensor geomBuffer=torch::empty({0},byte_options), binningBuffer=torch::empty({0},byte_options), imgBuffer=torch::empty({0},byte_options);
	std::function<char*(size_t)> geomFunc=resizeFunctional(geomBuffer), binningFunc=resizeFunctional(binningBuffer), imgFunc=resizeFunctional(imgBuffer);
	int rendered=CudaRasterizer::Rasterizer::forwardTMUVideoGPUCache(geomFunc,binningFunc,imgFunc,P,degree,background.contiguous().data_ptr<float>(),W,H,xyz_c.data_ptr(),xyz_c.scalar_type()==torch::kFloat16,sh0_c.data_ptr<uint8_t>(),scale_c.data_ptr<uint8_t>(),rot_c.data_ptr<uint8_t>(),packed_c.data_ptr<uint8_t>(),range_c.data_ptr<float>(),frame_count,frame_width,frame_height,gaussians_per_frame,0,sh_texture_norm.contiguous().data_ptr<float>(),0,bc1_c.data_ptr<uint8_t>(),bc1_c.size(1),viewmatrix.contiguous().data_ptr<float>(),projmatrix.contiguous().data_ptr<float>(),campos.contiguous().data_ptr<float>(),scale_modifier,tan_fovx,tan_fovy,prefiltered,out_color.contiguous().data_ptr<float>(),out_invdepth.data_ptr<float>(),antialiasing,speedysplat_preprocess,radii.contiguous().data_ptr<int>(),debug);
	return std::make_tuple(rendered,out_color,radii,geomBuffer,binningBuffer,imgBuffer,out_invdepth);
}

// Compressed-resident LightGaussian VQ renderer.  Inputs are the exact
// bit-packed VQ package fields; the rasterizer decodes SH only in preprocess.
std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansLightGaussianVQGPUCUDA(
	const torch::Tensor& background, const torch::Tensor& xyz, const torch::Tensor& other,
	const torch::Tensor& non_vq_mask, const torch::Tensor& packed_vq_indices,
	const torch::Tensor& codebook, const torch::Tensor& non_vq_feats,
	const torch::Tensor& non_vq_prefix_256, const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix, const float scale_modifier, const float tan_fovx,
	const float tan_fovy, const int image_height, const int image_width, const int degree,
	const torch::Tensor& campos, const bool prefiltered, const bool antialiasing,
	const bool speedysplat_preprocess, const bool debug)
{
	TORCH_CHECK(xyz.is_cuda() && other.is_cuda() && non_vq_mask.is_cuda() && packed_vq_indices.is_cuda() && codebook.is_cuda() && non_vq_feats.is_cuda() && non_vq_prefix_256.is_cuda(), "LightGaussian VQ inputs must be CUDA-resident");
	TORCH_CHECK(xyz.scalar_type()==torch::kFloat16 && xyz.dim()==2 && xyz.size(1)==3, "xyz must be CUDA float16 [P,3]");
	TORCH_CHECK(other.scalar_type()==torch::kFloat16 && other.dim()==2 && other.size(0)==xyz.size(0) && other.size(1)==8, "other must be CUDA float16 [P,8]");
	TORCH_CHECK(non_vq_mask.scalar_type()==torch::kUInt8 && packed_vq_indices.scalar_type()==torch::kUInt8, "mask and VQ index stream must be uint8");
	TORCH_CHECK(codebook.scalar_type()==torch::kFloat16 && codebook.dim()==2 && codebook.size(1)==48, "codebook must be CUDA float16 [K,48]");
	TORCH_CHECK(non_vq_feats.scalar_type()==torch::kFloat16 && non_vq_feats.dim()==2 && non_vq_feats.size(1)==48, "non-VQ features must be CUDA float16 [M,48]");
	TORCH_CHECK(non_vq_prefix_256.scalar_type()==torch::kInt32 && non_vq_prefix_256.numel()==(xyz.size(0)+255)/256, "invalid 256-Gaussian rank prefix");
	TORCH_CHECK(background.is_cuda() && viewmatrix.is_cuda() && projmatrix.is_cuda() && campos.is_cuda(), "camera tensors must be CUDA");
	TORCH_CHECK(degree>=0 && degree<=3, "invalid SH degree");
	const int P=xyz.size(0), H=image_height, W=image_width;
	auto xyz_c=xyz.contiguous(), other_c=other.contiguous(), mask_c=non_vq_mask.contiguous(), index_c=packed_vq_indices.contiguous(), code_c=codebook.contiguous(), high_c=non_vq_feats.contiguous(), prefix_c=non_vq_prefix_256.contiguous();
	auto float_opts=background.options().dtype(torch::kFloat32);
	auto out_color=torch::full({NUM_CHANNELS,H,W},0.0,float_opts); auto out_invdepth=torch::full({1,H,W},0.0,float_opts).contiguous();
	auto radii=torch::full({P},0,background.options().dtype(torch::kInt32));
	torch::TensorOptions byte_options(torch::kByte); byte_options=byte_options.device(background.device()); torch::Tensor geomBuffer=torch::empty({0},byte_options), binningBuffer=torch::empty({0},byte_options), imgBuffer=torch::empty({0},byte_options);
	std::function<char*(size_t)> geomFunc=resizeFunctional(geomBuffer), binningFunc=resizeFunctional(binningBuffer), imgFunc=resizeFunctional(imgBuffer);
	int rendered=CudaRasterizer::Rasterizer::forwardLightGaussianVQGPU(geomFunc,binningFunc,imgFunc,P,degree,background.contiguous().data_ptr<float>(),W,H,reinterpret_cast<const __half*>(xyz_c.data_ptr<at::Half>()),reinterpret_cast<const __half*>(other_c.data_ptr<at::Half>()),mask_c.data_ptr<uint8_t>(),index_c.data_ptr<uint8_t>(),reinterpret_cast<const __half*>(code_c.data_ptr<at::Half>()),reinterpret_cast<const __half*>(high_c.data_ptr<at::Half>()),prefix_c.data_ptr<int>(),viewmatrix.contiguous().data_ptr<float>(),projmatrix.contiguous().data_ptr<float>(),campos.contiguous().data_ptr<float>(),scale_modifier,tan_fovx,tan_fovy,prefiltered,out_color.contiguous().data_ptr<float>(),out_invdepth.data_ptr<float>(),antialiasing,speedysplat_preprocess,radii.contiguous().data_ptr<int>(),debug);
	return std::make_tuple(rendered,out_color,radii,geomBuffer,binningBuffer,imgBuffer,out_invdepth);
}

// RDO's official arithmetic decoder runs before this inference path and emits
// the compact index streams.  The VQ lookup itself is fused into preprocess;
// no dense SH/attribute tensor is created by this wrapper.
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
	const bool antialiasing, const bool speedysplat_preprocess, const bool debug)
{
	TORCH_CHECK(xyz.is_cuda() && cb_scale.is_cuda() && cb_rot.is_cuda() && cb_dc.is_cuda() && cb_sh1.is_cuda() && cb_sh2.is_cuda() && cb_sh3.is_cuda(), "RDO VQ tensors must be CUDA-resident");
	TORCH_CHECK(idx_scale.is_cuda() && idx_rot.is_cuda() && idx_dc.is_cuda() && idx_sh1.is_cuda() && idx_sh2.is_cuda() && idx_sh3.is_cuda() && idx_opa.is_cuda(), "RDO VQ index tensors must be CUDA-resident");
	TORCH_CHECK(xyz.scalar_type()==torch::kFloat16 && xyz.dim()==2 && xyz.size(1)==3, "RDO xyz must be CUDA float16 [P,3]");
	TORCH_CHECK(cb_scale.scalar_type()==torch::kFloat32 && cb_rot.scalar_type()==torch::kFloat32 && cb_dc.scalar_type()==torch::kFloat32 && cb_sh1.scalar_type()==torch::kFloat32 && cb_sh2.scalar_type()==torch::kFloat32 && cb_sh3.scalar_type()==torch::kFloat32, "RDO codebooks must be CUDA float32");
	TORCH_CHECK(idx_scale.scalar_type()==torch::kUInt16 && idx_rot.scalar_type()==torch::kUInt16 && idx_dc.scalar_type()==torch::kUInt16 && idx_sh1.scalar_type()==torch::kUInt16 && idx_sh2.scalar_type()==torch::kUInt16 && idx_sh3.scalar_type()==torch::kUInt16 && idx_opa.scalar_type()==torch::kUInt8, "RDO index dtypes must be uint16/uint8");
	TORCH_CHECK(background.is_cuda() && viewmatrix.is_cuda() && projmatrix.is_cuda() && campos.is_cuda(), "RDO camera tensors must be CUDA");
	TORCH_CHECK(degree>=0 && degree<=3, "invalid RDO SH degree");
	const int P=xyz.size(0), H=image_height, W=image_width;
	TORCH_CHECK(idx_scale.numel()==P && idx_rot.numel()==P && idx_dc.numel()==P && idx_opa.numel()==P && idx_sh1.numel()==(int64_t)P*3 && idx_sh2.numel()==(int64_t)P*5 && idx_sh3.numel()==(int64_t)P*7, "RDO index shapes do not match P");
	auto xyz_c=xyz.contiguous(), sc_c=cb_scale.contiguous(), rot_c=cb_rot.contiguous(), dc_c=cb_dc.contiguous(), sh1_c=cb_sh1.contiguous(), sh2_c=cb_sh2.contiguous(), sh3_c=cb_sh3.contiguous();
	auto isc_c=idx_scale.contiguous(), irt_c=idx_rot.contiguous(), idc_c=idx_dc.contiguous(), i1_c=idx_sh1.contiguous(), i2_c=idx_sh2.contiguous(), i3_c=idx_sh3.contiguous(), io_c=idx_opa.contiguous();
	auto float_opts=background.options().dtype(torch::kFloat32);
	auto out_color=torch::full({NUM_CHANNELS,H,W},0.0,float_opts); auto out_invdepth=torch::full({1,H,W},0.0,float_opts).contiguous();
	auto radii=torch::full({P},0,background.options().dtype(torch::kInt32));
	torch::TensorOptions byte_options(torch::kByte); byte_options=byte_options.device(background.device()); torch::Tensor geomBuffer=torch::empty({0},byte_options), binningBuffer=torch::empty({0},byte_options), imgBuffer=torch::empty({0},byte_options);
	std::function<char*(size_t)> geomFunc=resizeFunctional(geomBuffer), binningFunc=resizeFunctional(binningBuffer), imgFunc=resizeFunctional(imgBuffer);
	int rendered=CudaRasterizer::Rasterizer::forwardRDOVQGPU(geomFunc,binningFunc,imgFunc,P,degree,background.contiguous().data_ptr<float>(),W,H,reinterpret_cast<const __half*>(xyz_c.data_ptr<at::Half>()),sc_c.data_ptr<float>(),rot_c.data_ptr<float>(),dc_c.data_ptr<float>(),sh1_c.data_ptr<float>(),sh2_c.data_ptr<float>(),sh3_c.data_ptr<float>(),isc_c.data_ptr<uint16_t>(),irt_c.data_ptr<uint16_t>(),idc_c.data_ptr<uint16_t>(),i1_c.data_ptr<uint16_t>(),i2_c.data_ptr<uint16_t>(),i3_c.data_ptr<uint16_t>(),io_c.data_ptr<uint8_t>(),opacity_step,min_opacity,viewmatrix.contiguous().data_ptr<float>(),projmatrix.contiguous().data_ptr<float>(),campos.contiguous().data_ptr<float>(),scale_modifier,tan_fovx,tan_fovy,prefiltered,out_color.contiguous().data_ptr<float>(),out_invdepth.data_ptr<float>(),antialiasing,speedysplat_preprocess,radii.contiguous().data_ptr<int>(),debug);
	return std::make_tuple(rendered,out_color,radii,geomBuffer,binningBuffer,imgBuffer,out_invdepth);
}

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansTMUHEVCStreamCUDA(
	const torch::Tensor& background, const torch::Tensor& xyz, const torch::Tensor& quant_minmax,
	const torch::Tensor& viewmatrix, const torch::Tensor& projmatrix, const float scale_modifier,
	const float tan_fovx, const float tan_fovy, const int image_height, const int image_width,
	const int degree, const torch::Tensor& campos, const torch::Tensor& sh_texture,
	const torch::Tensor& sh_texture_norm, const int sh_texture_block_cols,
	const std::string& sh0_path, const std::string& scale_path, const std::string& rotxyz_path,
	const std::string& packed_path, const std::string& decoder, const int frame_count,
	const int frame_width, const int frame_height, const int gaussians_per_frame,
	const bool prefiltered, const bool antialiasing, const bool speedysplat_preprocess,
	const bool debug, const int batch_size)
{
	TORCH_CHECK(xyz.device().is_cpu() && xyz.dim()==2 && xyz.size(1)==3 && (xyz.scalar_type()==torch::kFloat16 || xyz.scalar_type()==torch::kFloat32), "TMU HEVC stream xyz must be CPU [P,3] float16/float32");
	TORCH_CHECK(quant_minmax.device().is_cpu() && quant_minmax.scalar_type()==torch::kFloat32 && quant_minmax.numel()==24, "TMU HEVC quant ranges must be CPU [4,3,2] float32");
	TORCH_CHECK(background.is_cuda() && viewmatrix.is_cuda() && projmatrix.is_cuda() && campos.is_cuda() && sh_texture_norm.is_cuda(), "TMU HEVC camera and normalization tensors must be CUDA");
	TORCH_CHECK(sh_texture.device().is_cpu() && sh_texture.scalar_type()==torch::kInt64 && sh_texture.numel()>=5 && batch_size>0 && degree>=0 && degree<=3, "invalid TMU HEVC streaming inputs");
	auto xyz_c=xyz.contiguous(), ranges=quant_minmax.contiguous(); auto float_opts=background.options().dtype(torch::kFloat32);
	auto out_color=torch::full({NUM_CHANNELS,image_height,image_width},0.0,float_opts); auto out_invdepth=torch::full({1,image_height,image_width},0.0,float_opts).contiguous(); auto radii=torch::full({xyz.size(0)},0,background.options().dtype(torch::kInt32));
	torch::TensorOptions byte_options(torch::kByte);byte_options=byte_options.device(background.device());torch::Tensor geomBuffer=torch::empty({0},byte_options),binningBuffer=torch::empty({0},byte_options),imgBuffer=torch::empty({0},byte_options);std::function<char*(size_t)> geomFunc=resizeFunctional(geomBuffer),binningFunc=resizeFunctional(binningBuffer),imgFunc=resizeFunctional(imgBuffer);
	auto handle=sh_texture.contiguous();const int64_t* ptr=handle.data_ptr<int64_t>();cudaTextureObject_t texture=static_cast<cudaTextureObject_t>(ptr[0]);TORCH_CHECK(texture!=0,"TMU BC1 texture handle is null");int effective_cols=sh_texture_block_cols?sh_texture_block_cols:static_cast<int>(ptr[4]);
	int rendered=CudaRasterizer::Rasterizer::forwardTMUHEVCStream(geomFunc,binningFunc,imgFunc,xyz.size(0),degree,batch_size,background.contiguous().data_ptr<float>(),image_width,image_height,xyz_c.data_ptr(),xyz_c.scalar_type()==torch::kFloat16,sh0_path,scale_path,rotxyz_path,packed_path,decoder,ranges.data_ptr<float>(),frame_count,frame_width,frame_height,gaussians_per_frame,texture,sh_texture_norm.contiguous().data_ptr<float>(),effective_cols,viewmatrix.contiguous().data_ptr<float>(),projmatrix.contiguous().data_ptr<float>(),campos.contiguous().data_ptr<float>(),scale_modifier,tan_fovx,tan_fovy,prefiltered,out_color.contiguous().data_ptr<float>(),out_invdepth.data_ptr<float>(),antialiasing,speedysplat_preprocess,radii.contiguous().data_ptr<int>(),debug);
	return std::make_tuple(rendered,out_color,radii,geomBuffer,binningBuffer,imgBuffer,out_invdepth);
}

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansTMUNVDECStreamCUDA(
	const torch::Tensor& background, const torch::Tensor& xyz, const torch::Tensor& quant_minmax,
	const torch::Tensor& viewmatrix, const torch::Tensor& projmatrix, const float scale_modifier,
	const float tan_fovx, const float tan_fovy, const int image_height, const int image_width,
	const int degree, const torch::Tensor& campos, const torch::Tensor& sh_texture,
	const torch::Tensor& sh_texture_norm, const int sh_texture_block_cols,
	const std::string& sh0_path, const std::string& scale_path, const std::string& rotxyz_path,
	const std::string& packed_path, const int frame_count, const int frame_width,
	const int frame_height, const int gaussians_per_frame, const bool prefiltered,
	const bool antialiasing, const bool speedysplat_preprocess, const bool debug, const int batch_size)
{
	TORCH_CHECK(xyz.is_cuda() && xyz.dim()==2 && xyz.size(1)==3 && (xyz.scalar_type()==torch::kFloat16 || xyz.scalar_type()==torch::kFloat32), "TMU NVDEC stream xyz must be CUDA [P,3] float16/float32");
	TORCH_CHECK(quant_minmax.is_cuda() && quant_minmax.scalar_type()==torch::kFloat32 && quant_minmax.numel()==24, "TMU NVDEC quant ranges must be CUDA [4,3,2] float32");
	TORCH_CHECK(background.is_cuda() && viewmatrix.is_cuda() && projmatrix.is_cuda() && campos.is_cuda() && sh_texture_norm.is_cuda(), "TMU NVDEC camera and normalization tensors must be CUDA");
	TORCH_CHECK(sh_texture.device().is_cpu() && sh_texture.scalar_type()==torch::kInt64 && sh_texture.numel()>=5 && batch_size>0 && degree>=0 && degree<=3, "invalid TMU NVDEC streaming inputs");
	auto xyz_c=xyz.contiguous(), ranges=quant_minmax.contiguous(); auto float_opts=background.options().dtype(torch::kFloat32);
	auto out_color=torch::full({NUM_CHANNELS,image_height,image_width},0.0,float_opts); auto out_invdepth=torch::full({1,image_height,image_width},0.0,float_opts).contiguous(); auto radii=torch::full({xyz.size(0)},0,background.options().dtype(torch::kInt32));
	torch::TensorOptions byte_options(torch::kByte); byte_options=byte_options.device(background.device()); torch::Tensor geomBuffer=torch::empty({0},byte_options),binningBuffer=torch::empty({0},byte_options),imgBuffer=torch::empty({0},byte_options); std::function<char*(size_t)> geomFunc=resizeFunctional(geomBuffer),binningFunc=resizeFunctional(binningBuffer),imgFunc=resizeFunctional(imgBuffer);
	auto handle=sh_texture.contiguous(); const int64_t* ptr=handle.data_ptr<int64_t>(); cudaTextureObject_t texture=static_cast<cudaTextureObject_t>(ptr[0]); TORCH_CHECK(texture!=0,"TMU BC1 texture handle is null"); int effective_cols=sh_texture_block_cols?sh_texture_block_cols:static_cast<int>(ptr[4]);
	int rendered=CudaRasterizer::Rasterizer::forwardTMUNVDECStream(geomFunc,binningFunc,imgFunc,xyz.size(0),degree,batch_size,background.contiguous().data_ptr<float>(),image_width,image_height,xyz_c.data_ptr(),xyz_c.scalar_type()==torch::kFloat16,sh0_path,scale_path,rotxyz_path,packed_path,ranges.data_ptr<float>(),frame_count,frame_width,frame_height,gaussians_per_frame,texture,sh_texture_norm.contiguous().data_ptr<float>(),effective_cols,viewmatrix.contiguous().data_ptr<float>(),projmatrix.contiguous().data_ptr<float>(),campos.contiguous().data_ptr<float>(),scale_modifier,tan_fovx,tan_fovy,prefiltered,out_color.contiguous().data_ptr<float>(),out_invdepth.data_ptr<float>(),antialiasing,speedysplat_preprocess,radii.contiguous().data_ptr<int>(),debug);
	return std::make_tuple(rendered,out_color,radii,geomBuffer,binningBuffer,imgBuffer,out_invdepth);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
 RasterizeGaussiansBackwardCUDA(
 	const torch::Tensor& background,
	const torch::Tensor& means3D,
	const torch::Tensor& radii,
    const torch::Tensor& colors,
	const torch::Tensor& opacities,
	const torch::Tensor& scales,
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
	const bool debug)
{
  const int P = means3D.size(0);
  const int H = dL_dout_color.size(1);
  const int W = dL_dout_color.size(2);
  
  int M = 0;
  if(sh.size(0) != 0)
  {	
	M = sh.size(1);
  }

  torch::Tensor dL_dmeans3D = torch::zeros({P, 3}, means3D.options());
  torch::Tensor dL_dmeans2D = torch::zeros({P, 3}, means3D.options());
  torch::Tensor dL_dcolors = torch::zeros({P, NUM_CHANNELS}, means3D.options());
  torch::Tensor dL_dconic = torch::zeros({P, 2, 2}, means3D.options());
  torch::Tensor dL_dopacity = torch::zeros({P, 1}, means3D.options());
  torch::Tensor dL_dcov3D = torch::zeros({P, 6}, means3D.options());
  torch::Tensor dL_dsh = torch::zeros({P, M, 3}, means3D.options());
  torch::Tensor dL_dscales = torch::zeros({P, 3}, means3D.options());
  torch::Tensor dL_drotations = torch::zeros({P, 4}, means3D.options());
  torch::Tensor dL_dinvdepths = torch::zeros({0, 1}, means3D.options());
  
  float* dL_dinvdepthsptr = nullptr;
  float* dL_dout_invdepthptr = nullptr;
  if(dL_dout_invdepth.size(0) != 0)
  {
	dL_dinvdepths = torch::zeros({P, 1}, means3D.options());
	dL_dinvdepths = dL_dinvdepths.contiguous();
	dL_dinvdepthsptr = dL_dinvdepths.data<float>();
	dL_dout_invdepthptr = dL_dout_invdepth.data<float>();
  }

  if(P != 0)
  {  
	  CudaRasterizer::Rasterizer::backward(P, degree, M, R,
	  background.contiguous().data<float>(),
	  W, H, 
	  means3D.contiguous().data<float>(),
	  sh.contiguous().data<float>(),
	  colors.contiguous().data<float>(),
	  opacities.contiguous().data<float>(),
	  scales.data_ptr<float>(),
	  scale_modifier,
	  rotations.data_ptr<float>(),
	  cov3D_precomp.contiguous().data<float>(),
	  viewmatrix.contiguous().data<float>(),
	  projmatrix.contiguous().data<float>(),
	  campos.contiguous().data<float>(),
	  tan_fovx,
	  tan_fovy,
	  radii.contiguous().data<int>(),
	  reinterpret_cast<char*>(geomBuffer.contiguous().data_ptr()),
	  reinterpret_cast<char*>(binningBuffer.contiguous().data_ptr()),
	  reinterpret_cast<char*>(imageBuffer.contiguous().data_ptr()),
	  dL_dout_color.contiguous().data<float>(),
	  dL_dout_invdepthptr,
	  dL_dmeans2D.contiguous().data<float>(),
	  dL_dconic.contiguous().data<float>(),  
	  dL_dopacity.contiguous().data<float>(),
	  dL_dcolors.contiguous().data<float>(),
	  dL_dinvdepthsptr,
	  dL_dmeans3D.contiguous().data<float>(),
	  dL_dcov3D.contiguous().data<float>(),
	  dL_dsh.contiguous().data<float>(),
	  dL_dscales.contiguous().data<float>(),
	  dL_drotations.contiguous().data<float>(),
	  antialiasing,
	  debug);
  }

  return std::make_tuple(dL_dmeans2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dcov3D, dL_dsh, dL_dscales, dL_drotations);
}

torch::Tensor markVisible(
		torch::Tensor& means3D,
		torch::Tensor& viewmatrix,
		torch::Tensor& projmatrix)
{ 
  const int P = means3D.size(0);
  
  torch::Tensor present = torch::full({P}, false, means3D.options().dtype(at::kBool));
 
  if(P != 0)
  {
	CudaRasterizer::Rasterizer::markVisible(P,
		means3D.contiguous().data<float>(),
		viewmatrix.contiguous().data<float>(),
		projmatrix.contiguous().data<float>(),
		present.contiguous().data<bool>());
  }
  
  return present;
}

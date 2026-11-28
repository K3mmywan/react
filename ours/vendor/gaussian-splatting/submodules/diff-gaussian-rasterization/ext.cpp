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

#include <torch/extension.h>
#include "rasterize_points.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rasterize_gaussians", &RasterizeGaussiansCUDA);
  m.def("rasterize_gaussians_tmu_video_stream", &RasterizeGaussiansTMUVideoStreamCUDA);
  // GPU-resident quantized-video preprocess entry point.
  m.def("rasterize_gaussians_tmu_video_gpu_cache", &RasterizeGaussiansTMUVideoGPUCacheCUDA);
  m.def("rasterize_gaussians_tmu_video_gpu_cache_software_bc1", &RasterizeGaussiansTMUVideoGPUCacheSoftwareBC1CUDA);
  m.def("rasterize_gaussians_lightgaussian_vq_gpu", &RasterizeGaussiansLightGaussianVQGPUCUDA);
  m.def("rasterize_gaussians_rdo_vq_gpu", &RasterizeGaussiansRDOVQGPUCUDA);
  m.def("rasterize_gaussians_tmu_hevc_stream", &RasterizeGaussiansTMUHEVCStreamCUDA);
  m.def("rasterize_gaussians_tmu_nvdec_stream", &RasterizeGaussiansTMUNVDECStreamCUDA);
  m.def("rasterize_gaussians_backward", &RasterizeGaussiansBackwardCUDA);
  m.def("mark_visible", &markVisible);
  m.def("load_bc6h_texture", &LoadBC6HTextureCUDA);
  m.def("load_bc1_texture", &LoadBC1TextureCUDA);
  m.def("load_bc7_texture", &LoadBC7TextureCUDA);
}

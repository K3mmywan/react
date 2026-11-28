#pragma once

#include <cuda_runtime.h>
#include <torch/extension.h>

void launch_bc1_speedy_dequantize(
    const torch::Tensor& raw0,
    const torch::Tensor& raw1,
    const torch::Tensor& raw2,
    const torch::Tensor& raw3,
    const torch::Tensor& mins,
    const torch::Tensor& maxs,
    torch::Tensor& sh0,
    torch::Tensor& opacity,
    torch::Tensor& scaling,
    torch::Tensor& rotation,
    int64_t count,
    int64_t frame_count,
    int64_t height,
    int64_t width,
    int64_t gaussians_per_frame);

void launch_nvdec_surface_dequantize(
    unsigned long long surface,
    unsigned int pitch,
    const torch::Tensor& mins,
    const torch::Tensor& maxs,
    torch::Tensor& sh0,
    torch::Tensor& opacity,
    torch::Tensor& scaling,
    torch::Tensor& rotation,
    int stream_index,
    int frame_index,
    int64_t count,
    int64_t height,
    int64_t width,
    int64_t gaussians_per_frame,
    cudaStream_t stream = nullptr);

void launch_normalize_rotation(
    torch::Tensor& rotation,
    int64_t count);

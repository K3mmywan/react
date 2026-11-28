#include "dequantize_kernel.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

namespace {

__device__ inline float dequant_u8(unsigned char q, float lo, float hi) {
    if (hi <= lo) {
        return lo;
    }
    return lo + (static_cast<float>(q) * (hi - lo) / 255.0f);
}

__device__ inline unsigned char sample_raw(
    const unsigned char* raw,
    int64_t frame,
    int64_t plane,
    int64_t local,
    int64_t height,
    int64_t width) {
    const int64_t frame_pixels = height * width;
    return raw[(frame * 3 + plane) * frame_pixels + local];
}

__global__ void dequantize_kernel(
    const unsigned char* __restrict__ raw0,
    const unsigned char* __restrict__ raw1,
    const unsigned char* __restrict__ raw2,
    const unsigned char* __restrict__ raw3,
    const float* __restrict__ mins,
    const float* __restrict__ maxs,
    float* __restrict__ sh0,
    float* __restrict__ opacity,
    float* __restrict__ scaling,
    float* __restrict__ rotation,
    int64_t count,
    int64_t height,
    int64_t width,
    int64_t gaussians_per_frame) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }

    const int64_t frame = idx / gaussians_per_frame;
    const int64_t local = idx - frame * gaussians_per_frame;

    const float sh0_0 = dequant_u8(sample_raw(raw0, frame, 0, local, height, width), mins[0], maxs[0]);
    const float sh0_1 = dequant_u8(sample_raw(raw0, frame, 1, local, height, width), mins[1], maxs[1]);
    const float sh0_2 = dequant_u8(sample_raw(raw0, frame, 2, local, height, width), mins[2], maxs[2]);
    sh0[idx * 3 + 0] = sh0_0;
    sh0[idx * 3 + 1] = sh0_1;
    sh0[idx * 3 + 2] = sh0_2;

    scaling[idx * 3 + 0] = dequant_u8(sample_raw(raw1, frame, 0, local, height, width), mins[3], maxs[3]);
    scaling[idx * 3 + 1] = dequant_u8(sample_raw(raw1, frame, 1, local, height, width), mins[4], maxs[4]);
    scaling[idx * 3 + 2] = dequant_u8(sample_raw(raw1, frame, 2, local, height, width), mins[5], maxs[5]);

    float r0 = dequant_u8(sample_raw(raw2, frame, 0, local, height, width), mins[6], maxs[6]);
    float r1 = dequant_u8(sample_raw(raw2, frame, 1, local, height, width), mins[7], maxs[7]);
    float r2 = dequant_u8(sample_raw(raw2, frame, 2, local, height, width), mins[8], maxs[8]);
    float r3 = dequant_u8(sample_raw(raw3, frame, 0, local, height, width), mins[9], maxs[9]);
    const float inv_norm = rsqrtf(fmaxf(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3, 1.0e-16f));
    rotation[idx * 4 + 0] = r0 * inv_norm;
    rotation[idx * 4 + 1] = r1 * inv_norm;
    rotation[idx * 4 + 2] = r2 * inv_norm;
    rotation[idx * 4 + 3] = r3 * inv_norm;

    opacity[idx] = dequant_u8(sample_raw(raw3, frame, 1, local, height, width), mins[10], maxs[10]);
}

}  // namespace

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
    int64_t gaussians_per_frame) {
    (void)frame_count;
    const int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);
    dequantize_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        raw0.data_ptr<unsigned char>(),
        raw1.data_ptr<unsigned char>(),
        raw2.data_ptr<unsigned char>(),
        raw3.data_ptr<unsigned char>(),
        mins.data_ptr<float>(),
        maxs.data_ptr<float>(),
        sh0.data_ptr<float>(),
        opacity.data_ptr<float>(),
        scaling.data_ptr<float>(),
        rotation.data_ptr<float>(),
        count,
        height,
        width,
        gaussians_per_frame);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {

__global__ void nvdec_surface_dequantize_kernel(
    const unsigned char* __restrict__ surface,
    unsigned int pitch,
    const float* __restrict__ mins,
    const float* __restrict__ maxs,
    float* __restrict__ sh0,
    float* __restrict__ opacity,
    float* __restrict__ scaling,
    float* __restrict__ rotation,
    int stream_index,
    int frame_index,
    int64_t count,
    int64_t height,
    int64_t width,
    int64_t gaussians_per_frame) {
    const int64_t local = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t frame_pixels = height * width;
    if (local >= frame_pixels || local >= gaussians_per_frame) {
        return;
    }
    const int64_t idx = static_cast<int64_t>(frame_index) * gaussians_per_frame + local;
    if (idx >= count) {
        return;
    }

    const int64_t y = local / width;
    const int64_t x = local - y * width;
    const int64_t offset = y * static_cast<int64_t>(pitch) + x;
    const unsigned char q0 = surface[offset];
    const unsigned char q1 = surface[static_cast<int64_t>(pitch) * height + offset];
    const unsigned char q2 = surface[static_cast<int64_t>(pitch) * height * 2 + offset];

    if (stream_index == 0) {
        sh0[idx * 3 + 0] = dequant_u8(q0, mins[0], maxs[0]);
        sh0[idx * 3 + 1] = dequant_u8(q1, mins[1], maxs[1]);
        sh0[idx * 3 + 2] = dequant_u8(q2, mins[2], maxs[2]);
    } else if (stream_index == 1) {
        scaling[idx * 3 + 0] = dequant_u8(q0, mins[3], maxs[3]);
        scaling[idx * 3 + 1] = dequant_u8(q1, mins[4], maxs[4]);
        scaling[idx * 3 + 2] = dequant_u8(q2, mins[5], maxs[5]);
    } else if (stream_index == 2) {
        rotation[idx * 4 + 0] = dequant_u8(q0, mins[6], maxs[6]);
        rotation[idx * 4 + 1] = dequant_u8(q1, mins[7], maxs[7]);
        rotation[idx * 4 + 2] = dequant_u8(q2, mins[8], maxs[8]);
    } else if (stream_index == 3) {
        rotation[idx * 4 + 3] = dequant_u8(q0, mins[9], maxs[9]);
        opacity[idx] = dequant_u8(q1, mins[10], maxs[10]);
    }
}

__global__ void normalize_rotation_kernel(float* __restrict__ rotation, int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    float* r = rotation + idx * 4;
    const float inv_norm = rsqrtf(fmaxf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3], 1.0e-16f));
    r[0] *= inv_norm;
    r[1] *= inv_norm;
    r[2] *= inv_norm;
    r[3] *= inv_norm;
}

}  // namespace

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
    cudaStream_t stream) {
    const int threads = 256;
    const int64_t frame_pixels = height * width;
    const int blocks = static_cast<int>((frame_pixels + threads - 1) / threads);
    if (!stream) {
        stream = at::cuda::getCurrentCUDAStream();
    }
    nvdec_surface_dequantize_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const unsigned char*>(surface),
        pitch,
        mins.data_ptr<float>(),
        maxs.data_ptr<float>(),
        sh0.data_ptr<float>(),
        opacity.data_ptr<float>(),
        scaling.data_ptr<float>(),
        rotation.data_ptr<float>(),
        stream_index,
        frame_index,
        count,
        height,
        width,
        gaussians_per_frame);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_normalize_rotation(torch::Tensor& rotation, int64_t count) {
    const int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);
    normalize_rotation_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        rotation.data_ptr<float>(),
        count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

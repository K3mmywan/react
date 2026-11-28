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

#include "forward.h"
#include "auxiliary.h"
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// Forward method for converting the input spherical harmonics
// coefficients of each Gaussian to a simple RGB color.
__device__ glm::vec3 computeColorFromSH(int idx, int deg, int max_coeffs, const glm::vec3* means, glm::vec3 campos, const float* shs, bool* clamped)
{
	// The implementation is loosely based on code for 
	// "Differentiable Point-Based Radiance Fields for 
	// Efficient View Synthesis" by Zhang et al. (2022)
	glm::vec3 pos = means[idx];
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);

	glm::vec3* sh = ((glm::vec3*)shs) + idx * max_coeffs;
	glm::vec3 result = SH_C0 * sh[0];

	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;
		result = result - SH_C1 * y * sh[1] + SH_C1 * z * sh[2] - SH_C1 * x * sh[3];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;
			result = result +
				SH_C2[0] * xy * sh[4] +
				SH_C2[1] * yz * sh[5] +
				SH_C2[2] * (2.0f * zz - xx - yy) * sh[6] +
				SH_C2[3] * xz * sh[7] +
				SH_C2[4] * (xx - yy) * sh[8];

			if (deg > 2)
			{
				result = result +
					SH_C3[0] * y * (3.0f * xx - yy) * sh[9] +
					SH_C3[1] * xy * z * sh[10] +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * sh[11] +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh[12] +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * sh[13] +
					SH_C3[5] * z * (xx - yy) * sh[14] +
					SH_C3[6] * x * (xx - 3.0f * yy) * sh[15];
			}
		}
	}
	result += 0.5f;

	// RGB colors are clamped to positive values. If values are
	// clamped, we need to keep track of this for the backward pass.
	clamped[3 * idx + 0] = (result.x < 0);
	clamped[3 * idx + 1] = (result.y < 0);
	clamped[3 * idx + 2] = (result.z < 0);
	return glm::max(result, 0.0f);
}

__device__ glm::vec3 fetchSHCoeff(cudaTextureObject_t sh_texture, int idx, int coeff, int block_cols)
{
	int block_x = idx % block_cols;
	int block_y = idx / block_cols;
	int tex_x = block_x * 4 + (coeff & 3);
	int tex_y = block_y * 4 + (coeff >> 2);
	float4 v = tex2D<float4>(sh_texture, tex_x + 0.5f, tex_y + 0.5f);
	return glm::vec3(v.x, v.y, v.z);
}

__device__ glm::vec3 computeColorFromSHTexture(int idx, int deg, const glm::vec3* means, glm::vec3 campos, cudaTextureObject_t sh_texture, int block_cols, bool* clamped)
{
	glm::vec3 pos = means[idx];
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);

	glm::vec3 result = SH_C0 * fetchSHCoeff(sh_texture, idx, 0, block_cols);

	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;
		result = result
			- SH_C1 * y * fetchSHCoeff(sh_texture, idx, 1, block_cols)
			+ SH_C1 * z * fetchSHCoeff(sh_texture, idx, 2, block_cols)
			- SH_C1 * x * fetchSHCoeff(sh_texture, idx, 3, block_cols);

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;
			result = result +
				SH_C2[0] * xy * fetchSHCoeff(sh_texture, idx, 4, block_cols) +
				SH_C2[1] * yz * fetchSHCoeff(sh_texture, idx, 5, block_cols) +
				SH_C2[2] * (2.0f * zz - xx - yy) * fetchSHCoeff(sh_texture, idx, 6, block_cols) +
				SH_C2[3] * xz * fetchSHCoeff(sh_texture, idx, 7, block_cols) +
				SH_C2[4] * (xx - yy) * fetchSHCoeff(sh_texture, idx, 8, block_cols);

			if (deg > 2)
			{
				result = result +
					SH_C3[0] * y * (3.0f * xx - yy) * fetchSHCoeff(sh_texture, idx, 9, block_cols) +
					SH_C3[1] * xy * z * fetchSHCoeff(sh_texture, idx, 10, block_cols) +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * fetchSHCoeff(sh_texture, idx, 11, block_cols) +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * fetchSHCoeff(sh_texture, idx, 12, block_cols) +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * fetchSHCoeff(sh_texture, idx, 13, block_cols) +
					SH_C3[5] * z * (xx - yy) * fetchSHCoeff(sh_texture, idx, 14, block_cols) +
					SH_C3[6] * x * (xx - 3.0f * yy) * fetchSHCoeff(sh_texture, idx, 15, block_cols);
			}
		}
	}
	result += 0.5f;

	clamped[3 * idx + 0] = (result.x < 0);
	clamped[3 * idx + 1] = (result.y < 0);
	clamped[3 * idx + 2] = (result.z < 0);
	return glm::max(result, 0.0f);
}

__device__ glm::vec3 fetchSHCoeffBC6HLayer(cudaTextureObject_t sh_texture, int idx, int layer, int block_cols)
{
	int layer_stride = block_cols > 65535 ? (block_cols >> 16) : (block_cols * 4);
	block_cols = block_cols > 65535 ? (block_cols & 65535) : block_cols;
	int block_id = idx >> 4;   // block_id = idx / 16; 表示当前 Gaussian 属于第几个 4x4 block。
	int lane = idx & 15;      // 当前 Gaussian 在这个 4x4 block 内部的第几个位置
	int block_x = block_id % block_cols;   //DDS 图像不是一维 block 数组，而是二维 block 网格
	int block_y = block_id / block_cols;    //   Gaussian 所在 block 在第 几 列、第 几 行
	int tex_x = block_x * 4 + (lane & 3);  // tex_x 和 tex_y 是 block 内 texel 坐标
	int tex_y = block_y * 4 + (lane >> 2);
	float4 v = tex2D<float4>(sh_texture, tex_x + 0.5f, tex_y + layer * layer_stride + 0.5f);
	return glm::vec3(v.x, v.y, v.z);
}

__device__ glm::vec3 fetchSHCoeffBC6H(cudaTextureObject_t sh_texture, int idx, int coeff, int block_cols)
{
	return fetchSHCoeffBC6HLayer(sh_texture, idx, coeff, block_cols);
}

__device__ glm::vec3 computeColorFromSHBC6H(int idx, int deg, const glm::vec3* means, glm::vec3 campos, cudaTextureObject_t sh_texture, int block_cols, bool* clamped)
{
	glm::vec3 pos = means[idx];
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);

	glm::vec3 result = SH_C0 * fetchSHCoeffBC6H(sh_texture, idx, 0, block_cols);

	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;
		result = result
			- SH_C1 * y * fetchSHCoeffBC6H(sh_texture, idx, 1, block_cols)
			+ SH_C1 * z * fetchSHCoeffBC6H(sh_texture, idx, 2, block_cols)
			- SH_C1 * x * fetchSHCoeffBC6H(sh_texture, idx, 3, block_cols);

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;
			result = result +
				SH_C2[0] * xy * fetchSHCoeffBC6H(sh_texture, idx, 4, block_cols) +
				SH_C2[1] * yz * fetchSHCoeffBC6H(sh_texture, idx, 5, block_cols) +
				SH_C2[2] * (2.0f * zz - xx - yy) * fetchSHCoeffBC6H(sh_texture, idx, 6, block_cols) +
				SH_C2[3] * xz * fetchSHCoeffBC6H(sh_texture, idx, 7, block_cols) +
				SH_C2[4] * (xx - yy) * fetchSHCoeffBC6H(sh_texture, idx, 8, block_cols);

			if (deg > 2)
			{
				result = result +
					SH_C3[0] * y * (3.0f * xx - yy) * fetchSHCoeffBC6H(sh_texture, idx, 9, block_cols) +
					SH_C3[1] * xy * z * fetchSHCoeffBC6H(sh_texture, idx, 10, block_cols) +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * fetchSHCoeffBC6H(sh_texture, idx, 11, block_cols) +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * fetchSHCoeffBC6H(sh_texture, idx, 12, block_cols) +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * fetchSHCoeffBC6H(sh_texture, idx, 13, block_cols) +
					SH_C3[5] * z * (xx - yy) * fetchSHCoeffBC6H(sh_texture, idx, 14, block_cols) +
					SH_C3[6] * x * (xx - 3.0f * yy) * fetchSHCoeffBC6H(sh_texture, idx, 15, block_cols);
			}
		}
	}
	result += 0.5f;

	clamped[3 * idx + 0] = (result.x < 0);
	clamped[3 * idx + 1] = (result.y < 0);
	clamped[3 * idx + 2] = (result.z < 0);
	return glm::max(result, 0.0f);
}

__device__ glm::vec3 computeColorFromSHBC6HMixed(int idx, int deg, const glm::vec3* means, glm::vec3 campos, const float* sh0s, cudaTextureObject_t sh_texture, int block_cols, bool* clamped)
{
	glm::vec3 pos = means[idx];
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);

	glm::vec3 sh0 = ((glm::vec3*)sh0s)[idx];
	glm::vec3 result = SH_C0 * sh0;

	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;
		result = result
			- SH_C1 * y * fetchSHCoeffBC6HLayer(sh_texture, idx, 0, block_cols)
			+ SH_C1 * z * fetchSHCoeffBC6HLayer(sh_texture, idx, 1, block_cols)
			- SH_C1 * x * fetchSHCoeffBC6HLayer(sh_texture, idx, 2, block_cols);

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;
			result = result +
				SH_C2[0] * xy * fetchSHCoeffBC6HLayer(sh_texture, idx, 3, block_cols) +
				SH_C2[1] * yz * fetchSHCoeffBC6HLayer(sh_texture, idx, 4, block_cols) +
				SH_C2[2] * (2.0f * zz - xx - yy) * fetchSHCoeffBC6HLayer(sh_texture, idx, 5, block_cols) +
				SH_C2[3] * xz * fetchSHCoeffBC6HLayer(sh_texture, idx, 6, block_cols) +
				SH_C2[4] * (xx - yy) * fetchSHCoeffBC6HLayer(sh_texture, idx, 7, block_cols);

			if (deg > 2)
			{
				result = result +
					SH_C3[0] * y * (3.0f * xx - yy) * fetchSHCoeffBC6HLayer(sh_texture, idx, 8, block_cols) +
					SH_C3[1] * xy * z * fetchSHCoeffBC6HLayer(sh_texture, idx, 9, block_cols) +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * fetchSHCoeffBC6HLayer(sh_texture, idx, 10, block_cols) +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * fetchSHCoeffBC6HLayer(sh_texture, idx, 11, block_cols) +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * fetchSHCoeffBC6HLayer(sh_texture, idx, 12, block_cols) +
					SH_C3[5] * z * (xx - yy) * fetchSHCoeffBC6HLayer(sh_texture, idx, 13, block_cols) +
					SH_C3[6] * x * (xx - 3.0f * yy) * fetchSHCoeffBC6HLayer(sh_texture, idx, 14, block_cols);
			}
		}
	}
	result += 0.5f;

	clamped[3 * idx + 0] = (result.x < 0);
	clamped[3 * idx + 1] = (result.y < 0);
	clamped[3 * idx + 2] = (result.z < 0);
	return glm::max(result, 0.0f);
}

__device__ glm::vec3 fetchSHCoeffBC1Layer(cudaTextureObject_t sh_texture, const float* sh_texture_norm, int idx, int layer, int block_cols)
{
	glm::vec3 n = fetchSHCoeffBC6HLayer(sh_texture, idx, layer, block_cols);
	const float* norm = sh_texture_norm + layer * 6;
	glm::vec3 minv(norm[0], norm[1], norm[2]);
	glm::vec3 scale(norm[3], norm[4], norm[5]);
	return n * scale + minv;
}

__device__ glm::vec3 fetchAttrBC1Layer(cudaTextureObject_t attr_texture, const float* attr_texture_norm, int idx, int layer, int block_cols)
{
	glm::vec3 n = fetchSHCoeffBC6HLayer(attr_texture, idx, layer, block_cols);
	const float* norm = attr_texture_norm + layer * 6;
	glm::vec3 minv(norm[0], norm[1], norm[2]);
	glm::vec3 scale(norm[3], norm[4], norm[5]);
	return n * scale + minv;
}

__device__ glm::vec3 computeColorFromSHBC1Mixed(int idx, int deg, const glm::vec3* means, glm::vec3 campos, const float* sh0s, cudaTextureObject_t sh_texture, const float* sh_texture_norm, int block_cols, bool* clamped)
{
	glm::vec3 pos = means[idx];
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);

	glm::vec3 sh0 = ((glm::vec3*)sh0s)[idx];
	glm::vec3 result = SH_C0 * sh0;

	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;
		result = result
			- SH_C1 * y * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 0, block_cols)
			+ SH_C1 * z * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 1, block_cols)
			- SH_C1 * x * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 2, block_cols);

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;
			result = result +
				SH_C2[0] * xy * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 3, block_cols) +
				SH_C2[1] * yz * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 4, block_cols) +
				SH_C2[2] * (2.0f * zz - xx - yy) * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 5, block_cols) +
				SH_C2[3] * xz * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 6, block_cols) +
				SH_C2[4] * (xx - yy) * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 7, block_cols);

			if (deg > 2)
			{
				result = result +
					SH_C3[0] * y * (3.0f * xx - yy) * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 8, block_cols) +
					SH_C3[1] * xy * z * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 9, block_cols) +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 10, block_cols) +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 11, block_cols) +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 12, block_cols) +
					SH_C3[5] * z * (xx - yy) * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 13, block_cols) +
					SH_C3[6] * x * (xx - 3.0f * yy) * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 14, block_cols);
			}
		}
	}
	result += 0.5f;

	clamped[3 * idx + 0] = (result.x < 0);
	clamped[3 * idx + 1] = (result.y < 0);
	clamped[3 * idx + 2] = (result.z < 0);
	return glm::max(result, 0.0f);
}

__device__ glm::vec3 computeColorFromSHBC1Full(int idx, int deg, const glm::vec3* means, glm::vec3 campos, cudaTextureObject_t sh_texture, const float* sh_texture_norm, int block_cols, bool* clamped)
{
	glm::vec3 pos = means[idx];
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);

	glm::vec3 result = SH_C0 * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 0, block_cols);

	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;
		result = result
			- SH_C1 * y * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 1, block_cols)
			+ SH_C1 * z * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 2, block_cols)
			- SH_C1 * x * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 3, block_cols);

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;
			result = result +
				SH_C2[0] * xy * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 4, block_cols) +
				SH_C2[1] * yz * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 5, block_cols) +
				SH_C2[2] * (2.0f * zz - xx - yy) * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 6, block_cols) +
				SH_C2[3] * xz * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 7, block_cols) +
				SH_C2[4] * (xx - yy) * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 8, block_cols);

			if (deg > 2)
			{
				result = result +
					SH_C3[0] * y * (3.0f * xx - yy) * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 9, block_cols) +
					SH_C3[1] * xy * z * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 10, block_cols) +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 11, block_cols) +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 12, block_cols) +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 13, block_cols) +
					SH_C3[5] * z * (xx - yy) * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 14, block_cols) +
					SH_C3[6] * x * (xx - 3.0f * yy) * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, idx, 15, block_cols);
			}
		}
	}
	result += 0.5f;

	clamped[3 * idx + 0] = (result.x < 0);
	clamped[3 * idx + 1] = (result.y < 0);
	clamped[3 * idx + 2] = (result.z < 0);
	return glm::max(result, 0.0f);
}

// Forward version of 2D covariance matrix computation
__device__ float3 computeCov2D(const float3& mean, float focal_x, float focal_y, float tan_fovx, float tan_fovy, const float* cov3D, const float* viewmatrix)
{
	// The following models the steps outlined by equations 29
	// and 31 in "EWA Splatting" (Zwicker et al., 2002). 
	// Additionally considers aspect / scaling of viewport.
	// Transposes used to account for row-/column-major conventions.
	float3 t = transformPoint4x3(mean, viewmatrix);

	const float limx = 1.3f * tan_fovx;
	const float limy = 1.3f * tan_fovy;
	const float txtz = t.x / t.z;
	const float tytz = t.y / t.z;
	t.x = min(limx, max(-limx, txtz)) * t.z;
	t.y = min(limy, max(-limy, tytz)) * t.z;

	glm::mat3 J = glm::mat3(
		focal_x / t.z, 0.0f, -(focal_x * t.x) / (t.z * t.z),
		0.0f, focal_y / t.z, -(focal_y * t.y) / (t.z * t.z),
		0, 0, 0);

	glm::mat3 W = glm::mat3(
		viewmatrix[0], viewmatrix[4], viewmatrix[8],
		viewmatrix[1], viewmatrix[5], viewmatrix[9],
		viewmatrix[2], viewmatrix[6], viewmatrix[10]);

	glm::mat3 T = W * J;

	glm::mat3 Vrk = glm::mat3(
		cov3D[0], cov3D[1], cov3D[2],
		cov3D[1], cov3D[3], cov3D[4],
		cov3D[2], cov3D[4], cov3D[5]);

	glm::mat3 cov = glm::transpose(T) * glm::transpose(Vrk) * T;

	return { float(cov[0][0]), float(cov[0][1]), float(cov[1][1]) };
}

// Forward method for converting scale and rotation properties of each
// Gaussian to a 3D covariance matrix in world space. Also takes care
// of quaternion normalization.
__device__ void computeCov3D(const glm::vec3 scale, float mod, const glm::vec4 rot, float* cov3D)
{
	// Create scaling matrix
	glm::mat3 S = glm::mat3(1.0f);
	S[0][0] = mod * scale.x;
	S[1][1] = mod * scale.y;
	S[2][2] = mod * scale.z;

	// Normalize quaternion to get valid rotation
	glm::vec4 q = rot;// / glm::length(rot);
	float r = q.x;
	float x = q.y;
	float y = q.z;
	float z = q.w;

	// Compute rotation matrix from quaternion
	glm::mat3 R = glm::mat3(
		1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
		2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
		2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
	);

	glm::mat3 M = S * R;

	// Compute 3D world covariance matrix Sigma
	glm::mat3 Sigma = glm::transpose(M) * M;

	// Covariance is symmetric, only store upper right
	cov3D[0] = Sigma[0][0];
	cov3D[1] = Sigma[0][1];
	cov3D[2] = Sigma[0][2];
	cov3D[3] = Sigma[1][1];
	cov3D[4] = Sigma[1][2];
	cov3D[5] = Sigma[2][2];
}

// Perform initial steps for each Gaussian prior to rasterization.
template<int C>
__global__ void preprocessCUDA(int P, int D, int M,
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
	const float tan_fovx, float tan_fovy,
	const float focal_x, float focal_y,
	int* radii,
	float2* points_xy_image,
	float* depths,
	float* cov3Ds,
	float* rgb,
	float4* conic_opacity,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered,
	bool antialiasing,
	bool speedysplat_preprocess)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	// Initialize radius and touched tiles to 0. If this isn't changed,
	// this Gaussian will not be processed further.
	radii[idx] = 0;
	tiles_touched[idx] = 0;

	// Perform near culling, quit if outside.
	float3 p_view;
	if (!in_frustum(idx, orig_points, viewmatrix, projmatrix, prefiltered, p_view))
		return;

	// Transform point by projecting
	float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
	float4 p_hom = transformPoint4x4(p_orig, projmatrix);
	float p_w = 1.0f / (p_hom.w + 0.0000001f);
	float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };

	// If 3D covariance matrix is precomputed, use it, otherwise compute
	// from scaling and rotation parameters. 
	const float* cov3D;
	if (cov3D_precomp != nullptr)
	{
		cov3D = cov3D_precomp + idx * 6;
	}
	else
	{
		glm::vec3 scale;
		glm::vec4 rotation;
		if (attr_storage_mode != 0)
		{
			glm::vec3 scale_rgb = fetchAttrBC1Layer(attr_texture, attr_texture_norm, idx, 0, attr_texture_block_cols);
			glm::vec3 rotation_rgb = fetchAttrBC1Layer(attr_texture, attr_texture_norm, idx, 1, attr_texture_block_cols);
			glm::vec3 extra_rgb = fetchAttrBC1Layer(attr_texture, attr_texture_norm, idx, 2, attr_texture_block_cols);
			scale = scale_rgb;
			rotation = glm::vec4(rotation_rgb.x, rotation_rgb.y, rotation_rgb.z, extra_rgb.x);
			float rot_len = glm::length(rotation);
			rotation = rot_len > 1e-8f ? rotation / rot_len : glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
		}
		else
		{
			scale = scales[idx];
			rotation = rotations[idx];
		}
		computeCov3D(scale, scale_modifier, rotation, cov3Ds + idx * 6);
		cov3D = cov3Ds + idx * 6;
	}

	// Compute 2D screen-space covariance matrix
	float3 cov = computeCov2D(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix);

	constexpr float h_var = 0.3f;
	const float det_cov = cov.x * cov.z - cov.y * cov.y;
	cov.x += h_var;
	cov.z += h_var;
	const float det_cov_plus_h_cov = cov.x * cov.z - cov.y * cov.y;
	float h_convolution_scaling = 1.0f;

	if(antialiasing)
		h_convolution_scaling = sqrt(max(0.000025f, det_cov / det_cov_plus_h_cov)); // max for numerical stability

	// Invert covariance (EWA algorithm)
	const float det = det_cov_plus_h_cov;

	if (det == 0.0f)
		return;
	float det_inv = 1.f / det;
	float3 conic = { cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv };

	// Compute extent in screen space (by finding eigenvalues of
	// 2D covariance matrix). Use extent to compute a bounding rectangle
	// of screen-space tiles that this Gaussian overlaps with. Quit if
	// rectangle covers 0 tiles. 
	float mid = 0.5f * (cov.x + cov.z);
	float lambda1 = mid + sqrt(max(0.1f, mid * mid - det));
	float lambda2 = mid - sqrt(max(0.1f, mid * mid - det));
	float my_radius = ceil(3.f * sqrt(max(lambda1, lambda2)));
	float2 point_image = { ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H) };

	float opacity = attr_storage_mode != 0
		? fetchAttrBC1Layer(attr_texture, attr_texture_norm, idx, 2, attr_texture_block_cols).y
		: opacities[idx];
	float4 con_o = { conic.x, conic.y, conic.z, opacity * h_convolution_scaling };
	uint32_t touched = 0;
	if (speedysplat_preprocess)
	{
		touched = duplicateToTilesTouched(point_image, con_o, grid, 0, 0, 0, nullptr, nullptr);
		if (touched == 0)
			return;
	}
	else
	{
		uint2 rect_min, rect_max;
		getRect(point_image, my_radius, rect_min, rect_max, grid);
		touched = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
		if (touched == 0)
			return;
	}

	// If colors have been precomputed, use them, otherwise convert
	// spherical harmonics coefficients to RGB color.
	if (colors_precomp == nullptr)
	{
			glm::vec3 result = sh_storage_mode == 5
				? computeColorFromSHBC1Full(idx, D, (glm::vec3*)orig_points, *cam_pos, sh_texture, sh_texture_norm, sh_texture_block_cols, clamped)
				: (sh_storage_mode == 4
				? computeColorFromSHBC1Mixed(idx, D, (glm::vec3*)orig_points, *cam_pos, shs, sh_texture, sh_texture_norm, sh_texture_block_cols, clamped)
				: (sh_storage_mode == 3
					? computeColorFromSHBC6HMixed(idx, D, (glm::vec3*)orig_points, *cam_pos, shs, sh_texture, sh_texture_block_cols, clamped)
				: (sh_storage_mode == 2
					? computeColorFromSHBC6H(idx, D, (glm::vec3*)orig_points, *cam_pos, sh_texture, sh_texture_block_cols, clamped)
					: (sh_storage_mode == 1
							? computeColorFromSHTexture(idx, D, (glm::vec3*)orig_points, *cam_pos, sh_texture, sh_texture_block_cols, clamped)
							: computeColorFromSH(idx, D, M, (glm::vec3*)orig_points, *cam_pos, shs, clamped)))));
		rgb[idx * C + 0] = result.x;
		rgb[idx * C + 1] = result.y;
		rgb[idx * C + 2] = result.z;
	}

	// Store some useful helper data for the next steps.
	depths[idx] = p_view.z;
	radii[idx] = my_radius;
	points_xy_image[idx] = point_image;
	conic_opacity[idx] = con_o;
	tiles_touched[idx] = touched;
}

// Main rasterization method. Collaboratively works on one tile per
// block, each thread treats one pixel. Alternates between fetching 
// and rasterizing data.
template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ features,
	const float4* __restrict__ conic_opacity,
	float* __restrict__ final_T,
	uint32_t* __restrict__ n_contrib,
	const float* __restrict__ bg_color,
	float* __restrict__ out_color,
	const float* __restrict__ depths,
	float* __restrict__ invdepth)
{
	// Identify current tile and associated min/max pixel range.
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x, (float)pix.y };

	// Check if this thread is associated with a valid pixel or outside.
	bool inside = pix.x < W&& pix.y < H;
	// Done threads can help with fetching, but don't rasterize
	bool done = !inside;

	// Load start/end range of IDs to process in bit sorted list.
	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	// Allocate storage for batches of collectively fetched data.
	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];

	// Initialize helper variables
	float T = 1.0f;
	uint32_t contributor = 0;
	uint32_t last_contributor = 0;
	float C[CHANNELS] = { 0 };

	float expected_invdepth = 0.0f;

	// Iterate over batches until all done or range is complete
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// End if entire block votes that it is done rasterizing
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;

		// Collectively fetch per-Gaussian data from global to shared
		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
		}
		block.sync();

		// Iterate over current batch
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// Keep track of current position in range
			contributor++;

			// Resample using conic matrix (cf. "Surface 
			// Splatting" by Zwicker et al., 2001)
			float2 xy = collected_xy[j];
			float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			float4 con_o = collected_conic_opacity[j];
			float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
			if (power > 0.0f)
				continue;

			// Eq. (2) from 3D Gaussian splatting paper.
			// Obtain alpha by multiplying with Gaussian opacity
			// and its exponential falloff from mean.
			// Avoid numerical instabilities (see paper appendix). 
			float alpha = min(0.99f, con_o.w * exp(power));
			if (alpha < 1.0f / 255.0f)
				continue;
			float test_T = T * (1 - alpha);
			if (test_T < 0.0001f)
			{
				done = true;
				continue;
			}

			// Eq. (3) from 3D Gaussian splatting paper.
			for (int ch = 0; ch < CHANNELS; ch++)
				C[ch] += features[collected_id[j] * CHANNELS + ch] * alpha * T;

			if(invdepth)
			expected_invdepth += (1 / depths[collected_id[j]]) * alpha * T;

			T = test_T;

			// Keep track of last range entry to update this
			// pixel.
			last_contributor = contributor;
		}
	}

	// All threads that treat valid pixel write out their final
	// rendering data to the frame and auxiliary buffers.
	if (inside)
	{
		final_T[pix_id] = T;
		n_contrib[pix_id] = last_contributor;
		for (int ch = 0; ch < CHANNELS; ch++)
			out_color[ch * H * W + pix_id] = C[ch] + T * bg_color[ch];

		if (invdepth)
		invdepth[pix_id] = expected_invdepth;// 1. / (expected_depth + T * 1e3);
	}
}

void FORWARD::render(
	const dim3 grid, dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	int W, int H,
	const float2* means2D,
	const float* colors,
	const float4* conic_opacity,
	float* final_T,
	uint32_t* n_contrib,
	const float* bg_color,
	float* out_color,
	float* depths,
	float* depth)
{
	renderCUDA<NUM_CHANNELS> << <grid, block >> > (
		ranges,
		point_list,
		W, H,
		means2D,
		colors,
		conic_opacity,
		final_T,
		n_contrib,
		bg_color,
		out_color,
		depths, 
		depth);
}

void FORWARD::preprocess(int P, int D, int M,
	const float* means3D,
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
	float2* means2D,
	float* depths,
	float* cov3Ds,
	float* rgb,
	float4* conic_opacity,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered,
	bool antialiasing,
	bool speedysplat_preprocess)
{
	preprocessCUDA<NUM_CHANNELS> << <(P + 255) / 256, 256 >> > (
		P, D, M,
		means3D,
		scales,
		scale_modifier,
		rotations,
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
		clamped,
		cov3D_precomp,
		colors_precomp,
		viewmatrix, 
		projmatrix,
		cam_pos,
		W, H,
		tan_fovx, tan_fovy,
		focal_x, focal_y,
		radii,
		means2D,
		depths,
		cov3Ds,
		rgb,
		conic_opacity,
		grid,
		tiles_touched,
		prefiltered,
		antialiasing,
		speedysplat_preprocess
		);
}

// Streaming counterpart of BC1-mixed SH evaluation: xyz and SH0 are batch
// local, whereas the BC1 texture remains indexed by the global Gaussian id.
__device__ glm::vec3 computeColorFromSHBC1MixedBatch(
	int global_idx, int local_idx, int deg, const float* xyz_batch,
	glm::vec3 campos, const float* sh0_batch, cudaTextureObject_t sh_texture,
	const float* sh_texture_norm, int block_cols, bool* clamped)
{
	const float* xyz = xyz_batch + 3 * local_idx;
	glm::vec3 pos(xyz[0], xyz[1], xyz[2]);
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);
	glm::vec3 sh0(sh0_batch[3 * local_idx], sh0_batch[3 * local_idx + 1], sh0_batch[3 * local_idx + 2]);
	glm::vec3 result = SH_C0 * sh0;
	if (deg > 0) {
		float x = dir.x, y = dir.y, z = dir.z;
		result = result
			- SH_C1 * y * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, global_idx, 0, block_cols)
			+ SH_C1 * z * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, global_idx, 1, block_cols)
			- SH_C1 * x * fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, global_idx, 2, block_cols);
		if (deg > 1) {
			float xx=x*x, yy=y*y, zz=z*z, xy=x*y, yz=y*z, xz=x*z;
			result = result + SH_C2[0]*xy*fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, global_idx, 3, block_cols)
				+ SH_C2[1]*yz*fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, global_idx, 4, block_cols)
				+ SH_C2[2]*(2.f*zz-xx-yy)*fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, global_idx, 5, block_cols)
				+ SH_C2[3]*xz*fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, global_idx, 6, block_cols)
				+ SH_C2[4]*(xx-yy)*fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, global_idx, 7, block_cols);
			if (deg > 2) result = result
				+ SH_C3[0]*y*(3.f*xx-yy)*fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, global_idx, 8, block_cols)
				+ SH_C3[1]*xy*z*fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, global_idx, 9, block_cols)
				+ SH_C3[2]*y*(4.f*zz-xx-yy)*fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, global_idx, 10, block_cols)
				+ SH_C3[3]*z*(2.f*zz-3.f*xx-3.f*yy)*fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, global_idx, 11, block_cols)
				+ SH_C3[4]*x*(4.f*zz-xx-yy)*fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, global_idx, 12, block_cols)
				+ SH_C3[5]*z*(xx-yy)*fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, global_idx, 13, block_cols)
				+ SH_C3[6]*x*(xx-3.f*yy)*fetchSHCoeffBC1Layer(sh_texture, sh_texture_norm, global_idx, 14, block_cols);
		}
	}
	result += 0.5f;
	clamped[3*global_idx] = result.x < 0;
	clamped[3*global_idx+1] = result.y < 0;
	clamped[3*global_idx+2] = result.z < 0;
	return glm::max(result, 0.0f);
}

// Software counterpart of the BC1 texture fetch. Each entry is an ordinary
// global-memory 8-byte BC1 block, so no CUDA texture object or texture unit is
// used. Block/lane mapping intentionally matches fetchSHCoeffBC6HLayer.
__device__ __forceinline__ glm::vec3 fetchSHCoeffBC1SoftwareLayer(
	const uint8_t* blocks, int blocks_per_layer, const float* sh_texture_norm,
	int idx, int layer)
{
	const uint8_t* b = blocks + ((size_t)layer * blocks_per_layer + (idx >> 4)) * 8;
	const uint16_t c0 = uint16_t(b[0]) | (uint16_t(b[1]) << 8);
	const uint16_t c1 = uint16_t(b[2]) | (uint16_t(b[3]) << 8);
	const glm::vec3 p0(float((c0 >> 11) & 31) / 31.f,
		float((c0 >> 5) & 63) / 63.f, float(c0 & 31) / 31.f);
	const glm::vec3 p1(float((c1 >> 11) & 31) / 31.f,
		float((c1 >> 5) & 63) / 63.f, float(c1 & 31) / 31.f);
	const uint32_t bits = uint32_t(b[4]) | (uint32_t(b[5]) << 8) |
		(uint32_t(b[6]) << 16) | (uint32_t(b[7]) << 24);
	const int code = (bits >> (2 * (idx & 15))) & 3;
	glm::vec3 n;
	if (code == 0) n = p0;
	else if (code == 1) n = p1;
	else if (c0 > c1) n = code == 2 ? (2.f * p0 + p1) / 3.f : (p0 + 2.f * p1) / 3.f;
	else n = code == 2 ? (p0 + p1) * .5f : glm::vec3(0.f);
	const float* norm = sh_texture_norm + layer * 6;
	return n * glm::vec3(norm[3], norm[4], norm[5]) + glm::vec3(norm[0], norm[1], norm[2]);
}

__device__ glm::vec3 computeColorFromSHBC1SoftwareMixedBatch(
	int global_idx, int local_idx, int deg, const float* xyz_batch,
	glm::vec3 campos, const float* sh0_batch, const uint8_t* blocks,
	int blocks_per_layer, const float* sh_texture_norm, bool* clamped)
{
	const float* xyz = xyz_batch + 3 * local_idx;
	glm::vec3 pos(xyz[0], xyz[1], xyz[2]);
	glm::vec3 dir = pos - campos; dir = dir / glm::length(dir);
	glm::vec3 sh0(sh0_batch[3 * local_idx], sh0_batch[3 * local_idx + 1], sh0_batch[3 * local_idx + 2]);
	glm::vec3 result = SH_C0 * sh0;
	if (deg > 0) {
		float x=dir.x, y=dir.y, z=dir.z;
		result = result - SH_C1*y*fetchSHCoeffBC1SoftwareLayer(blocks,blocks_per_layer,sh_texture_norm,global_idx,0)
			+ SH_C1*z*fetchSHCoeffBC1SoftwareLayer(blocks,blocks_per_layer,sh_texture_norm,global_idx,1)
			- SH_C1*x*fetchSHCoeffBC1SoftwareLayer(blocks,blocks_per_layer,sh_texture_norm,global_idx,2);
		if (deg > 1) {
			float xx=x*x,yy=y*y,zz=z*z,xy=x*y,yz=y*z,xz=x*z;
			result = result + SH_C2[0]*xy*fetchSHCoeffBC1SoftwareLayer(blocks,blocks_per_layer,sh_texture_norm,global_idx,3)
				+ SH_C2[1]*yz*fetchSHCoeffBC1SoftwareLayer(blocks,blocks_per_layer,sh_texture_norm,global_idx,4)
				+ SH_C2[2]*(2.f*zz-xx-yy)*fetchSHCoeffBC1SoftwareLayer(blocks,blocks_per_layer,sh_texture_norm,global_idx,5)
				+ SH_C2[3]*xz*fetchSHCoeffBC1SoftwareLayer(blocks,blocks_per_layer,sh_texture_norm,global_idx,6)
				+ SH_C2[4]*(xx-yy)*fetchSHCoeffBC1SoftwareLayer(blocks,blocks_per_layer,sh_texture_norm,global_idx,7);
			if (deg > 2) result = result
				+ SH_C3[0]*y*(3.f*xx-yy)*fetchSHCoeffBC1SoftwareLayer(blocks,blocks_per_layer,sh_texture_norm,global_idx,8)
				+ SH_C3[1]*xy*z*fetchSHCoeffBC1SoftwareLayer(blocks,blocks_per_layer,sh_texture_norm,global_idx,9)
				+ SH_C3[2]*y*(4.f*zz-xx-yy)*fetchSHCoeffBC1SoftwareLayer(blocks,blocks_per_layer,sh_texture_norm,global_idx,10)
				+ SH_C3[3]*z*(2.f*zz-3.f*xx-3.f*yy)*fetchSHCoeffBC1SoftwareLayer(blocks,blocks_per_layer,sh_texture_norm,global_idx,11)
				+ SH_C3[4]*x*(4.f*zz-xx-yy)*fetchSHCoeffBC1SoftwareLayer(blocks,blocks_per_layer,sh_texture_norm,global_idx,12)
				+ SH_C3[5]*z*(xx-yy)*fetchSHCoeffBC1SoftwareLayer(blocks,blocks_per_layer,sh_texture_norm,global_idx,13)
				+ SH_C3[6]*x*(xx-3.f*yy)*fetchSHCoeffBC1SoftwareLayer(blocks,blocks_per_layer,sh_texture_norm,global_idx,14);
		}
	}
	result += .5f;
	clamped[3*global_idx] = result.x < 0; clamped[3*global_idx+1] = result.y < 0; clamped[3*global_idx+2] = result.z < 0;
	return glm::max(result, 0.f);
}

template<int C>
__global__ void preprocessTMUVideoBatchCUDA(
	int batch_offset, int batch_count, int D, const float* xyz_batch,
	const float* sh0_batch, const float* raw_other_batch, float scale_modifier,
	cudaTextureObject_t sh_texture, const float* sh_texture_norm, int sh_texture_block_cols,
	bool* clamped, const float* viewmatrix, const float* projmatrix, const glm::vec3* cam_pos,
	int W, int H, float tan_fovx, float tan_fovy, float focal_x, float focal_y,
	int* radii, float2* points_xy_image, float* depths, float* cov3Ds, float* rgb,
	float4* conic_opacity, dim3 grid, uint32_t* tiles_touched, bool prefiltered,
	bool antialiasing, bool speedysplat_preprocess)
{
	int local = blockIdx.x * blockDim.x + threadIdx.x;
	if (local >= batch_count) return;
	int idx = batch_offset + local;
	radii[idx] = 0; tiles_touched[idx] = 0;
	float3 p_view;
	if (!in_frustum(local, xyz_batch, viewmatrix, projmatrix, prefiltered, p_view)) return;
	const float* xyz = xyz_batch + 3*local;
	float3 p_orig = {xyz[0], xyz[1], xyz[2]};
	float4 p_hom = transformPoint4x4(p_orig, projmatrix);
	float p_w = 1.f/(p_hom.w + 0.0000001f);
	float3 p_proj = {p_hom.x*p_w, p_hom.y*p_w, p_hom.z*p_w};
	const float* raw = raw_other_batch + 8*local;
	glm::vec3 scale(expf(raw[1]), expf(raw[2]), expf(raw[3]));
	glm::vec4 rotation(raw[4], raw[5], raw[6], raw[7]);
	computeCov3D(scale, scale_modifier, rotation, cov3Ds + 6*idx);
	float3 cov = computeCov2D(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3Ds + 6*idx, viewmatrix);
	const float det_cov = cov.x*cov.z-cov.y*cov.y;
	cov.x += 0.3f; cov.z += 0.3f;
	const float det = cov.x*cov.z-cov.y*cov.y;
	if (det == 0.f) return;
	float h_scale = antialiasing ? sqrt(max(0.000025f, det_cov/det)) : 1.f;
	float inv_det = 1.f/det;
	float3 conic = {cov.z*inv_det, -cov.y*inv_det, cov.x*inv_det};
	float mid=.5f*(cov.x+cov.z);
	float lambda1=mid+sqrt(max(.1f, mid*mid-det));
	float lambda2=mid-sqrt(max(.1f, mid*mid-det));
	float radius=ceil(3.f*sqrt(max(lambda1,lambda2)));
	float2 point = {ndc2Pix(p_proj.x,W), ndc2Pix(p_proj.y,H)};
	float opacity=1.f/(1.f+expf(-raw[0]));
	float4 con_o={conic.x,conic.y,conic.z,opacity*h_scale};
	uint32_t touched=0;
	if (speedysplat_preprocess) {
		touched=duplicateToTilesTouched(point, con_o, grid, 0, 0, 0, nullptr, nullptr);
		if (!touched) return;
	} else {
		uint2 rect_min, rect_max; getRect(point, radius, rect_min, rect_max, grid);
		touched=(rect_max.y-rect_min.y)*(rect_max.x-rect_min.x);
		if (!touched) return;
	}
	glm::vec3 result=computeColorFromSHBC1MixedBatch(idx,local,D,xyz_batch,*cam_pos,sh0_batch,sh_texture,sh_texture_norm,sh_texture_block_cols,clamped);
	rgb[idx*C]=result.x; rgb[idx*C+1]=result.y; rgb[idx*C+2]=result.z;
	depths[idx]=p_view.z; radii[idx]=radius; points_xy_image[idx]=point;
	conic_opacity[idx]=con_o; tiles_touched[idx]=touched;
}

void FORWARD::preprocess_tmu_video_batch(
	int blocks, int batch_offset, int batch_count, int D, const float* xyz_batch,
	const float* sh0_batch, const float* raw_other_batch, float scale_modifier,
	cudaTextureObject_t sh_texture, const float* sh_texture_norm, int sh_texture_block_cols,
	bool* clamped, const float* viewmatrix, const float* projmatrix, const glm::vec3* cam_pos,
	int W, int H, float focal_x, float focal_y, float tan_fovx, float tan_fovy, int* radii,
	float2* means2D, float* depths, float* cov3Ds, float* rgb, float4* conic_opacity,
	dim3 grid, uint32_t* tiles_touched, bool prefiltered, bool antialiasing,
	bool speedysplat_preprocess, cudaStream_t stream)
{
	preprocessTMUVideoBatchCUDA<NUM_CHANNELS><<<blocks,256,0,stream>>>(batch_offset,batch_count,D,xyz_batch,sh0_batch,raw_other_batch,scale_modifier,sh_texture,sh_texture_norm,sh_texture_block_cols,clamped,viewmatrix,projmatrix,cam_pos,W,H,tan_fovx,tan_fovy,focal_x,focal_y,radii,means2D,depths,cov3Ds,rgb,conic_opacity,grid,tiles_touched,prefiltered,antialiasing,speedysplat_preprocess);
}

__device__ __forceinline__ float decodeTMUVideoCacheValue(
	const uint8_t* video, int frame, int plane, int pixel, int pixels_per_frame,
	const float* quant_minmax, int group)
{
	const size_t video_offset = ((size_t)frame * 3 + plane) * pixels_per_frame + pixel;
	const float lo = quant_minmax[(group * 3 + plane) * 2];
	const float hi = quant_minmax[(group * 3 + plane) * 2 + 1];
	return lo + float(video[video_offset]) * (hi - lo) / 255.f;
}

// LightGaussian VQ: decode one SH vector directly from its codebook/exception
// entry.  The vector is consumed immediately for color evaluation; it is never
// expanded into a dense per-Gaussian CUDA tensor.
__device__ __forceinline__ glm::vec3 loadVQSH(const __half* sh, int c)
{
	const __half* p = sh + 3 * c;
	return glm::vec3(__half2float(p[0]), __half2float(p[1]), __half2float(p[2]));
}

__device__ glm::vec3 computeColorFromSHVQ(int idx, int deg, const float3& pos,
	glm::vec3 campos, const __half* sh, bool* clamped)
{
	glm::vec3 dir(pos.x - campos.x, pos.y - campos.y, pos.z - campos.z);
	dir = dir / glm::length(dir);
	glm::vec3 result = SH_C0 * loadVQSH(sh, 0);
	if (deg > 0) {
		float x=dir.x, y=dir.y, z=dir.z;
		result = result - SH_C1*y*loadVQSH(sh,1) + SH_C1*z*loadVQSH(sh,2) - SH_C1*x*loadVQSH(sh,3);
		if (deg > 1) {
			float xx=x*x, yy=y*y, zz=z*z, xy=x*y, yz=y*z, xz=x*z;
			result = result + SH_C2[0]*xy*loadVQSH(sh,4) + SH_C2[1]*yz*loadVQSH(sh,5)
				+ SH_C2[2]*(2.f*zz-xx-yy)*loadVQSH(sh,6) + SH_C2[3]*xz*loadVQSH(sh,7)
				+ SH_C2[4]*(xx-yy)*loadVQSH(sh,8);
			if (deg > 2) result = result
				+ SH_C3[0]*y*(3.f*xx-yy)*loadVQSH(sh,9) + SH_C3[1]*xy*z*loadVQSH(sh,10)
				+ SH_C3[2]*y*(4.f*zz-xx-yy)*loadVQSH(sh,11)
				+ SH_C3[3]*z*(2.f*zz-3.f*xx-3.f*yy)*loadVQSH(sh,12)
				+ SH_C3[4]*x*(4.f*zz-xx-yy)*loadVQSH(sh,13) + SH_C3[5]*z*(xx-yy)*loadVQSH(sh,14)
				+ SH_C3[6]*x*(xx-3.f*yy)*loadVQSH(sh,15);
		}
	}
	result += .5f;
	clamped[3*idx+0]=(result.x<0); clamped[3*idx+1]=(result.y<0); clamped[3*idx+2]=(result.z<0);
	return glm::max(result,0.f);
}

__device__ __forceinline__ bool packedMaskBit(const uint8_t* mask, int idx)
{
	return (mask[idx >> 3] >> (7 - (idx & 7))) & 1;
}

__device__ __forceinline__ int unpackVQ13(const uint8_t* packed, int index)
{
	const int bit = index * 13, byte = bit >> 3, shift = bit & 7;
	const uint32_t word = (uint32_t(packed[byte]) << 16) | (uint32_t(packed[byte+1]) << 8) | uint32_t(packed[byte+2]);
	return int((word >> (11 - shift)) & 0x1fffu);
}

template<int C>
__global__ void preprocessLightGaussianVQCUDA(
	int P, int D, const __half* xyz, const __half* other, const uint8_t* non_vq_mask,
	const uint8_t* packed_vq_indices, const __half* codebook, const __half* non_vq_feats,
	const int* non_vq_prefix_256, float scale_modifier, bool* clamped,
	const float* viewmatrix, const float* projmatrix, const glm::vec3* cam_pos,
	int W, int H, float tan_fovx, float tan_fovy, float focal_x, float focal_y,
	int* radii, float2* points_xy_image, float* depths, float* cov3Ds, float* rgb,
	float4* conic_opacity, dim3 grid, uint32_t* tiles_touched, bool prefiltered,
	bool antialiasing, bool speedysplat_preprocess)
{
	// A CUDA block is exactly 256 consecutive Gaussian IDs.  The prefix plus
	// warp ballots implements rank/select on the packed exception mask without
	// a dense per-Gaussian offset array.
	__shared__ int warp_non_count[8];
	const int idx = blockIdx.x * blockDim.x + threadIdx.x;
	const bool valid = idx < P;
	const bool is_non = valid && packedMaskBit(non_vq_mask, idx);
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
	const unsigned bits = __ballot_sync(0xffffffff, is_non);
	if (lane == 0) warp_non_count[warp] = __popc(bits);
	__syncthreads();
	if (!valid) return;
	int non_before = non_vq_prefix_256[blockIdx.x];
	#pragma unroll
	for (int w=0; w<8; ++w) if (w < warp) non_before += warp_non_count[w];
	non_before += __popc(bits & ((lane == 0) ? 0u : ((1u << lane) - 1u)));
	const __half* sh = is_non ? (non_vq_feats + size_t(non_before)*48)
		: (codebook + size_t(unpackVQ13(packed_vq_indices, idx - non_before))*48);

	radii[idx]=0; tiles_touched[idx]=0;
	const __half* x=xyz+3*idx;
	float3 p_orig={__half2float(x[0]),__half2float(x[1]),__half2float(x[2])};
	float3 p_view=transformPoint4x3(p_orig,viewmatrix);
	if(p_view.z<=.2f){ if(prefiltered){ printf("Point is filtered although prefiltered is set. This shouldn't happen!"); __trap(); } return; }
	const __half* a=other+8*idx;
	const float opacity_raw=__half2float(a[0]);
	const float scale_x=__half2float(a[1]), scale_y=__half2float(a[2]), scale_z=__half2float(a[3]);
	float qr=__half2float(a[4]), qx=__half2float(a[5]), qy=__half2float(a[6]), qz=__half2float(a[7]);
	const float q_inv=rsqrtf(fmaxf(qr*qr+qx*qx+qy*qy+qz*qz,1e-16f)); qr*=q_inv; qx*=q_inv; qy*=q_inv; qz*=q_inv;
	float4 p_hom=transformPoint4x4(p_orig,projmatrix); float iw=1.f/(p_hom.w+1e-7f);
	float3 p_proj={p_hom.x*iw,p_hom.y*iw,p_hom.z*iw};
	glm::vec3 scale(expf(scale_x),expf(scale_y),expf(scale_z));
	computeCov3D(scale,scale_modifier,glm::vec4(qr,qx,qy,qz),cov3Ds+6*idx);
	float3 cov=computeCov2D(p_orig,focal_x,focal_y,tan_fovx,tan_fovy,cov3Ds+6*idx,viewmatrix);
	float det_cov=cov.x*cov.z-cov.y*cov.y; cov.x+=.3f; cov.z+=.3f; float det=cov.x*cov.z-cov.y*cov.y; if(det==0.f)return;
	float h_scale=antialiasing?sqrtf(fmaxf(.000025f,det_cov/det)):1.f, inv_det=1.f/det;
	float3 conic={cov.z*inv_det,-cov.y*inv_det,cov.x*inv_det}; float mid=.5f*(cov.x+cov.z);
	float l1=mid+sqrtf(fmaxf(.1f,mid*mid-det)), l2=mid-sqrtf(fmaxf(.1f,mid*mid-det)); float radius=ceilf(3.f*sqrtf(fmaxf(l1,l2)));
	float2 point={ndc2Pix(p_proj.x,W),ndc2Pix(p_proj.y,H)}; float4 con_o={conic.x,conic.y,conic.z,sigmoid(opacity_raw)*h_scale};
	uint32_t touched=0;
	if(speedysplat_preprocess){ touched=duplicateToTilesTouched(point,con_o,grid,0,0,0,nullptr,nullptr); if(!touched)return; }
	else { uint2 rmin,rmax; getRect(point,radius,rmin,rmax,grid); touched=(rmax.y-rmin.y)*(rmax.x-rmin.x); if(!touched)return; }
	glm::vec3 result=computeColorFromSHVQ(idx,D,p_orig,*cam_pos,sh,clamped);
	rgb[idx*C]=result.x; rgb[idx*C+1]=result.y; rgb[idx*C+2]=result.z; depths[idx]=p_view.z; radii[idx]=radius; points_xy_image[idx]=point; conic_opacity[idx]=con_o; tiles_touched[idx]=touched;
}

void FORWARD::preprocess_lightgaussian_vq_gpu(
	int blocks,int P,int D,const __half* xyz,const __half* other,const uint8_t* non_vq_mask,
	const uint8_t* packed_vq_indices,const __half* codebook,const __half* non_vq_feats,const int* non_vq_prefix_256,
	float scale_modifier,bool* clamped,const float* viewmatrix,const float* projmatrix,const glm::vec3* cam_pos,
	int W,int H,float focal_x,float focal_y,float tan_fovx,float tan_fovy,int* radii,float2* means2D,float* depths,float* cov3Ds,float* rgb,float4* conic_opacity,
	dim3 grid,uint32_t* tiles_touched,bool prefiltered,bool antialiasing,bool speedysplat_preprocess,cudaStream_t stream)
{
	preprocessLightGaussianVQCUDA<NUM_CHANNELS><<<blocks,256,0,stream>>>(P,D,xyz,other,non_vq_mask,packed_vq_indices,codebook,non_vq_feats,non_vq_prefix_256,scale_modifier,clamped,viewmatrix,projmatrix,cam_pos,W,H,tan_fovx,tan_fovy,focal_x,focal_y,radii,means2D,depths,cov3Ds,rgb,conic_opacity,grid,tiles_touched,prefiltered,antialiasing,speedysplat_preprocess);
}

// RDO-Gaussian's codebooks are split by attribute and SH degree.  The arrays
// below are the output of its official entropy decoder, retained compactly on
// GPU.  A thread reads only the entries needed for its Gaussian and evaluates
// SH directly; no P x 48 intermediate is written to global memory.
__device__ __forceinline__ glm::vec3 loadRDO3(const float* codebook, int index)
{
	const float* p = codebook + size_t(index) * 3;
	return glm::vec3(p[0], p[1], p[2]);
}

__device__ __forceinline__ glm::vec3 loadRDOShCoeff(int coeff,
	const float* cb_dc, const float* cb_sh1, const float* cb_sh2, const float* cb_sh3,
	const uint16_t* idx_dc, const uint16_t* idx_sh1, const uint16_t* idx_sh2,
	const uint16_t* idx_sh3, int idx)
{
	if (coeff == 0) return loadRDO3(cb_dc, int(idx_dc[idx]));
	if (coeff <= 3) {
		const int band = coeff - 1;
		return loadRDO3(cb_sh1 + size_t(band) * 2048 * 3, int(idx_sh1[size_t(idx) * 3 + band]));
	}
	if (coeff <= 8) {
		const int band = coeff - 4;
		return loadRDO3(cb_sh2 + size_t(band) * 2048 * 3, int(idx_sh2[size_t(idx) * 5 + band]));
	}
	const int band = coeff - 9;
	return loadRDO3(cb_sh3 + size_t(band) * 2048 * 3, int(idx_sh3[size_t(idx) * 7 + band]));
}

__device__ glm::vec3 computeColorFromSHRDO(int idx, int deg, const float3& pos,
	glm::vec3 campos, const float* cb_dc, const float* cb_sh1, const float* cb_sh2,
	const float* cb_sh3, const uint16_t* idx_dc, const uint16_t* idx_sh1,
	const uint16_t* idx_sh2, const uint16_t* idx_sh3, bool* clamped)
{
	glm::vec3 dir(pos.x - campos.x, pos.y - campos.y, pos.z - campos.z);
	dir = dir / glm::length(dir);
	glm::vec3 result = SH_C0 * loadRDOShCoeff(0, cb_dc, cb_sh1, cb_sh2, cb_sh3, idx_dc, idx_sh1, idx_sh2, idx_sh3, idx);
	if (deg > 0) {
		float x=dir.x, y=dir.y, z=dir.z;
		result = result - SH_C1*y*loadRDOShCoeff(1,cb_dc,cb_sh1,cb_sh2,cb_sh3,idx_dc,idx_sh1,idx_sh2,idx_sh3,idx)
			+ SH_C1*z*loadRDOShCoeff(2,cb_dc,cb_sh1,cb_sh2,cb_sh3,idx_dc,idx_sh1,idx_sh2,idx_sh3,idx)
			- SH_C1*x*loadRDOShCoeff(3,cb_dc,cb_sh1,cb_sh2,cb_sh3,idx_dc,idx_sh1,idx_sh2,idx_sh3,idx);
		if (deg > 1) {
			float xx=x*x, yy=y*y, zz=z*z, xy=x*y, yz=y*z, xz=x*z;
			result = result + SH_C2[0]*xy*loadRDOShCoeff(4,cb_dc,cb_sh1,cb_sh2,cb_sh3,idx_dc,idx_sh1,idx_sh2,idx_sh3,idx)
				+ SH_C2[1]*yz*loadRDOShCoeff(5,cb_dc,cb_sh1,cb_sh2,cb_sh3,idx_dc,idx_sh1,idx_sh2,idx_sh3,idx)
				+ SH_C2[2]*(2.f*zz-xx-yy)*loadRDOShCoeff(6,cb_dc,cb_sh1,cb_sh2,cb_sh3,idx_dc,idx_sh1,idx_sh2,idx_sh3,idx)
				+ SH_C2[3]*xz*loadRDOShCoeff(7,cb_dc,cb_sh1,cb_sh2,cb_sh3,idx_dc,idx_sh1,idx_sh2,idx_sh3,idx)
				+ SH_C2[4]*(xx-yy)*loadRDOShCoeff(8,cb_dc,cb_sh1,cb_sh2,cb_sh3,idx_dc,idx_sh1,idx_sh2,idx_sh3,idx);
			if (deg > 2) result = result
				+ SH_C3[0]*y*(3.f*xx-yy)*loadRDOShCoeff(9,cb_dc,cb_sh1,cb_sh2,cb_sh3,idx_dc,idx_sh1,idx_sh2,idx_sh3,idx)
				+ SH_C3[1]*xy*z*loadRDOShCoeff(10,cb_dc,cb_sh1,cb_sh2,cb_sh3,idx_dc,idx_sh1,idx_sh2,idx_sh3,idx)
				+ SH_C3[2]*y*(4.f*zz-xx-yy)*loadRDOShCoeff(11,cb_dc,cb_sh1,cb_sh2,cb_sh3,idx_dc,idx_sh1,idx_sh2,idx_sh3,idx)
				+ SH_C3[3]*z*(2.f*zz-3.f*xx-3.f*yy)*loadRDOShCoeff(12,cb_dc,cb_sh1,cb_sh2,cb_sh3,idx_dc,idx_sh1,idx_sh2,idx_sh3,idx)
				+ SH_C3[4]*x*(4.f*zz-xx-yy)*loadRDOShCoeff(13,cb_dc,cb_sh1,cb_sh2,cb_sh3,idx_dc,idx_sh1,idx_sh2,idx_sh3,idx)
				+ SH_C3[5]*z*(xx-yy)*loadRDOShCoeff(14,cb_dc,cb_sh1,cb_sh2,cb_sh3,idx_dc,idx_sh1,idx_sh2,idx_sh3,idx)
				+ SH_C3[6]*x*(xx-3.f*yy)*loadRDOShCoeff(15,cb_dc,cb_sh1,cb_sh2,cb_sh3,idx_dc,idx_sh1,idx_sh2,idx_sh3,idx);
		}
	}
	result += .5f;
	clamped[3*idx+0]=(result.x<0); clamped[3*idx+1]=(result.y<0); clamped[3*idx+2]=(result.z<0);
	return glm::max(result,0.f);
}

template<int C>
__global__ void preprocessRDOVQCUDA(
	int P, int D, const __half* xyz, const float* cb_scale, const float* cb_rot,
	const float* cb_dc, const float* cb_sh1, const float* cb_sh2, const float* cb_sh3,
	const uint16_t* idx_scale, const uint16_t* idx_rot, const uint16_t* idx_dc,
	const uint16_t* idx_sh1, const uint16_t* idx_sh2, const uint16_t* idx_sh3,
	const uint8_t* idx_opa, float opacity_step, float min_opacity, float scale_modifier,
	bool* clamped, const float* viewmatrix, const float* projmatrix, const glm::vec3* cam_pos,
	int W, int H, float tan_fovx, float tan_fovy, float focal_x, float focal_y,
	int* radii, float2* points_xy_image, float* depths, float* cov3Ds, float* rgb,
	float4* conic_opacity, dim3 grid, uint32_t* tiles_touched, bool prefiltered,
	bool antialiasing, bool speedysplat_preprocess)
{
	const int idx=blockIdx.x*blockDim.x+threadIdx.x; if(idx>=P) return;
	radii[idx]=0; tiles_touched[idx]=0;
	const __half* x=xyz+3*idx;
	float3 p_orig={__half2float(x[0]),__half2float(x[1]),__half2float(x[2])};
	float3 p_view=transformPoint4x3(p_orig,viewmatrix);
	if(p_view.z<=.2f){ if(prefiltered){ printf("Point is filtered although prefiltered is set. This shouldn't happen!"); __trap(); } return; }
	glm::vec3 scale=loadRDO3(cb_scale,int(idx_scale[idx]));
	const float* qrptr=cb_rot+size_t(int(idx_rot[idx]))*4;
	float qr=qrptr[0], qx=qrptr[1], qy=qrptr[2], qz=qrptr[3];
	float q_inv=rsqrtf(fmaxf(qr*qr+qx*qx+qy*qy+qz*qz,1e-16f)); qr*=q_inv; qx*=q_inv; qy*=q_inv; qz*=q_inv;
	float4 p_hom=transformPoint4x4(p_orig,projmatrix); float iw=1.f/(p_hom.w+1e-7f);
	float3 p_proj={p_hom.x*iw,p_hom.y*iw,p_hom.z*iw};
	computeCov3D(scale,scale_modifier,glm::vec4(qr,qx,qy,qz),cov3Ds+6*idx);
	float3 cov=computeCov2D(p_orig,focal_x,focal_y,tan_fovx,tan_fovy,cov3Ds+6*idx,viewmatrix);
	float det_cov=cov.x*cov.z-cov.y*cov.y; cov.x+=.3f; cov.z+=.3f; float det=cov.x*cov.z-cov.y*cov.y; if(det==0.f)return;
	float h_scale=antialiasing?sqrtf(fmaxf(.000025f,det_cov/det)):1.f, inv_det=1.f/det;
	float3 conic={cov.z*inv_det,-cov.y*inv_det,cov.x*inv_det}; float mid=.5f*(cov.x+cov.z);
	float l1=mid+sqrtf(fmaxf(.1f,mid*mid-det)), l2=mid-sqrtf(fmaxf(.1f,mid*mid-det)); float radius=ceilf(3.f*sqrtf(fmaxf(l1,l2)));
	float2 point={ndc2Pix(p_proj.x,W),ndc2Pix(p_proj.y,H)};
	const float opacity_raw=float(idx_opa[idx])*opacity_step+min_opacity;
	float4 con_o={conic.x,conic.y,conic.z,sigmoid(opacity_raw)*h_scale};
	uint32_t touched=0;
	if(speedysplat_preprocess){ touched=duplicateToTilesTouched(point,con_o,grid,0,0,0,nullptr,nullptr); if(!touched)return; }
	else { uint2 rmin,rmax; getRect(point,radius,rmin,rmax,grid); touched=(rmax.y-rmin.y)*(rmax.x-rmin.x); if(!touched)return; }
	glm::vec3 result=computeColorFromSHRDO(idx,D,p_orig,*cam_pos,cb_dc,cb_sh1,cb_sh2,cb_sh3,idx_dc,idx_sh1,idx_sh2,idx_sh3,clamped);
	rgb[idx*C]=result.x; rgb[idx*C+1]=result.y; rgb[idx*C+2]=result.z; depths[idx]=p_view.z; radii[idx]=radius; points_xy_image[idx]=point; conic_opacity[idx]=con_o; tiles_touched[idx]=touched;
}

void FORWARD::preprocess_rdo_vq_gpu(
	int blocks,int P,int D,const __half* xyz,const float* cb_scale,const float* cb_rot,const float* cb_dc,
	const float* cb_sh1,const float* cb_sh2,const float* cb_sh3,const uint16_t* idx_scale,const uint16_t* idx_rot,
	const uint16_t* idx_dc,const uint16_t* idx_sh1,const uint16_t* idx_sh2,const uint16_t* idx_sh3,const uint8_t* idx_opa,
	float opacity_step,float min_opacity,float scale_modifier,bool* clamped,const float* viewmatrix,const float* projmatrix,
	const glm::vec3* cam_pos,int W,int H,float focal_x,float focal_y,float tan_fovx,float tan_fovy,int* radii,float2* means2D,
	float* depths,float* cov3Ds,float* rgb,float4* conic_opacity,dim3 grid,uint32_t* tiles_touched,bool prefiltered,bool antialiasing,
	bool speedysplat_preprocess,cudaStream_t stream)
{
	preprocessRDOVQCUDA<NUM_CHANNELS><<<blocks,256,0,stream>>>(P,D,xyz,cb_scale,cb_rot,cb_dc,cb_sh1,cb_sh2,cb_sh3,idx_scale,idx_rot,idx_dc,idx_sh1,idx_sh2,idx_sh3,idx_opa,opacity_step,min_opacity,scale_modifier,clamped,viewmatrix,projmatrix,cam_pos,W,H,tan_fovx,tan_fovy,focal_x,focal_y,radii,means2D,depths,cov3Ds,rgb,conic_opacity,grid,tiles_touched,prefiltered,antialiasing,speedysplat_preprocess);
}

// Throughput-oriented counterpart of preprocessTMUVideoBatchCUDA.  Quantized
// YUV444 and xyz live on CUDA for the lifetime of the model, so this kernel
// removes the CPU reconstruction loop and the per-view H2D staging copies.
template<int C, bool SOFTWARE_BC1>
__global__ void preprocessTMUVideoGPUCacheCUDA(
	int P, int D, const void* xyz, bool xyz_fp16,
	const uint8_t* video_sh0, const uint8_t* video_scale,
	const uint8_t* video_rotxyz, const uint8_t* video_packed,
	const float* quant_minmax, int frame_width, int frame_height,
	int gaussians_per_frame, float scale_modifier,
	cudaTextureObject_t sh_texture, const float* sh_texture_norm, int sh_texture_block_cols,
	const uint8_t* software_bc1_blocks, int software_bc1_blocks_per_layer,
	bool* clamped, const float* viewmatrix, const float* projmatrix, const glm::vec3* cam_pos,
	int W, int H, float tan_fovx, float tan_fovy, float focal_x, float focal_y,
	int* radii, float2* points_xy_image, float* depths, float* cov3Ds, float* rgb,
	float4* conic_opacity, dim3 grid, uint32_t* tiles_touched, bool prefiltered,
	bool antialiasing, bool speedysplat_preprocess, int global_offset,
	int frame_base, bool input_is_single_frame)
{
	const int local_idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (local_idx >= P) return;
	const int idx = global_offset + local_idx;
	radii[idx] = 0;
	tiles_touched[idx] = 0;

	float3 p_orig;
	if (xyz_fp16) {
		const __half* xyz_half = reinterpret_cast<const __half*>(xyz) + 3 * idx;
		p_orig = {__half2float(xyz_half[0]), __half2float(xyz_half[1]), __half2float(xyz_half[2])};
	} else {
		const float* xyz_float = reinterpret_cast<const float*>(xyz) + 3 * idx;
		p_orig = {xyz_float[0], xyz_float[1], xyz_float[2]};
	}
	float3 p_view = transformPoint4x3(p_orig, viewmatrix);
	if (p_view.z <= 0.2f) {
		if (prefiltered) { printf("Point is filtered although prefiltered is set. This shouldn't happen!"); __trap(); }
		return;
	}

	const int frame = input_is_single_frame ? 0 : idx / gaussians_per_frame;
	const int pixel = input_is_single_frame ? idx - frame_base : idx % gaussians_per_frame;
	const int pixels_per_frame = frame_width * frame_height;
	const float sh0_r = decodeTMUVideoCacheValue(video_sh0, frame, 0, pixel, pixels_per_frame, quant_minmax, 0);
	const float sh0_g = decodeTMUVideoCacheValue(video_sh0, frame, 1, pixel, pixels_per_frame, quant_minmax, 0);
	const float sh0_b = decodeTMUVideoCacheValue(video_sh0, frame, 2, pixel, pixels_per_frame, quant_minmax, 0);
	const float opacity_raw = decodeTMUVideoCacheValue(video_packed, frame, 1, pixel, pixels_per_frame, quant_minmax, 3);
	const float scale_x = decodeTMUVideoCacheValue(video_scale, frame, 0, pixel, pixels_per_frame, quant_minmax, 1);
	const float scale_y = decodeTMUVideoCacheValue(video_scale, frame, 1, pixel, pixels_per_frame, quant_minmax, 1);
	const float scale_z = decodeTMUVideoCacheValue(video_scale, frame, 2, pixel, pixels_per_frame, quant_minmax, 1);
	float qr = decodeTMUVideoCacheValue(video_rotxyz, frame, 0, pixel, pixels_per_frame, quant_minmax, 2);
	float qx = decodeTMUVideoCacheValue(video_rotxyz, frame, 1, pixel, pixels_per_frame, quant_minmax, 2);
	float qy = decodeTMUVideoCacheValue(video_rotxyz, frame, 2, pixel, pixels_per_frame, quant_minmax, 2);
	float qz = decodeTMUVideoCacheValue(video_packed, frame, 0, pixel, pixels_per_frame, quant_minmax, 3);
	const float q_inv_norm = rsqrtf(fmaxf(qr*qr + qx*qx + qy*qy + qz*qz, 1e-16f));
	qr *= q_inv_norm; qx *= q_inv_norm; qy *= q_inv_norm; qz *= q_inv_norm;

	float4 p_hom = transformPoint4x4(p_orig, projmatrix);
	const float p_w = 1.f / (p_hom.w + 0.0000001f);
	float3 p_proj = {p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w};
	glm::vec3 scale(expf(scale_x), expf(scale_y), expf(scale_z));
	computeCov3D(scale, scale_modifier, glm::vec4(qr, qx, qy, qz), cov3Ds + 6 * idx);
	float3 cov = computeCov2D(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3Ds + 6 * idx, viewmatrix);
	const float det_cov = cov.x * cov.z - cov.y * cov.y;
	cov.x += 0.3f; cov.z += 0.3f;
	const float det = cov.x * cov.z - cov.y * cov.y;
	if (det == 0.f) return;
	const float h_scale = antialiasing ? sqrtf(fmaxf(0.000025f, det_cov / det)) : 1.f;
	const float inv_det = 1.f / det;
	const float3 conic = {cov.z * inv_det, -cov.y * inv_det, cov.x * inv_det};
	const float mid = .5f * (cov.x + cov.z);
	const float lambda1 = mid + sqrtf(fmaxf(.1f, mid * mid - det));
	const float lambda2 = mid - sqrtf(fmaxf(.1f, mid * mid - det));
	const float radius = ceilf(3.f * sqrtf(fmaxf(lambda1, lambda2)));
	const float2 point = {ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H)};
	const float4 con_o = {conic.x, conic.y, conic.z, sigmoid(opacity_raw) * h_scale};
	uint32_t touched = 0;
	if (speedysplat_preprocess) {
		touched = duplicateToTilesTouched(point, con_o, grid, 0, 0, 0, nullptr, nullptr);
		if (!touched) return;
	} else {
		uint2 rect_min, rect_max;
		getRect(point, radius, rect_min, rect_max, grid);
		touched = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
		if (!touched) return;
	}

	float xyz_local[3] = {p_orig.x, p_orig.y, p_orig.z};
	float sh0_local[3] = {sh0_r, sh0_g, sh0_b};
	glm::vec3 result;
	if constexpr (SOFTWARE_BC1) {
		result = computeColorFromSHBC1SoftwareMixedBatch(idx, 0, D, xyz_local, *cam_pos,
			sh0_local, software_bc1_blocks, software_bc1_blocks_per_layer, sh_texture_norm, clamped);
	} else {
		result = computeColorFromSHBC1MixedBatch(idx, 0, D, xyz_local, *cam_pos, sh0_local,
			sh_texture, sh_texture_norm, sh_texture_block_cols, clamped);
	}
	rgb[idx*C] = result.x; rgb[idx*C + 1] = result.y; rgb[idx*C + 2] = result.z;
	depths[idx] = p_view.z; radii[idx] = radius; points_xy_image[idx] = point;
	conic_opacity[idx] = con_o; tiles_touched[idx] = touched;
}

void FORWARD::preprocess_tmu_video_gpu_cache(
	int blocks, int P, int D, const void* xyz, bool xyz_fp16,
	const uint8_t* video_sh0, const uint8_t* video_scale,
	const uint8_t* video_rotxyz, const uint8_t* video_packed,
	const float* quant_minmax, int frame_width, int frame_height,
	int gaussians_per_frame, float scale_modifier,
	cudaTextureObject_t sh_texture, const float* sh_texture_norm, int sh_texture_block_cols,
	bool* clamped, const float* viewmatrix, const float* projmatrix, const glm::vec3* cam_pos,
	int W, int H, float focal_x, float focal_y, float tan_fovx, float tan_fovy, int* radii,
	float2* means2D, float* depths, float* cov3Ds, float* rgb, float4* conic_opacity,
	dim3 grid, uint32_t* tiles_touched, bool prefiltered, bool antialiasing,
	bool speedysplat_preprocess, cudaStream_t stream)
{
	preprocessTMUVideoGPUCacheCUDA<NUM_CHANNELS, false><<<blocks, 256, 0, stream>>>(
		P, D, xyz, xyz_fp16, video_sh0, video_scale, video_rotxyz, video_packed,
		quant_minmax, frame_width, frame_height, gaussians_per_frame, scale_modifier,
		sh_texture, sh_texture_norm, sh_texture_block_cols, nullptr, 0, clamped, viewmatrix, projmatrix,
		cam_pos, W, H, tan_fovx, tan_fovy, focal_x, focal_y, radii, means2D, depths,
		cov3Ds, rgb, conic_opacity, grid, tiles_touched, prefiltered, antialiasing,
		speedysplat_preprocess, 0, 0, false);
}

void FORWARD::preprocess_tmu_video_gpu_cache_software_bc1(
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
	bool speedysplat_preprocess, cudaStream_t stream)
{
	preprocessTMUVideoGPUCacheCUDA<NUM_CHANNELS, true><<<blocks, 256, 0, stream>>>(
		P, D, xyz, xyz_fp16, video_sh0, video_scale, video_rotxyz, video_packed,
		quant_minmax, frame_width, frame_height, gaussians_per_frame, scale_modifier,
		0, sh_texture_norm, 0, software_bc1_blocks, software_bc1_blocks_per_layer,
		clamped, viewmatrix, projmatrix, cam_pos, W, H, tan_fovx, tan_fovy, focal_x, focal_y,
		radii, means2D, depths, cov3Ds, rgb, conic_opacity, grid, tiles_touched, prefiltered,
		antialiasing, speedysplat_preprocess, 0, 0, false);
}

void FORWARD::preprocess_tmu_video_nvdec_batch(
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
	bool speedysplat_preprocess, cudaStream_t stream)
{
	// NVDEC supplies one contiguous YUV444 frame per video.  Reusing the GPU-cache
	// kernel with a global output offset avoids any CPU reconstruction or full-video cache.
	preprocessTMUVideoGPUCacheCUDA<NUM_CHANNELS, false><<<blocks, 256, 0, stream>>>(
		batch_count, D, xyz, xyz_fp16, video_sh0, video_scale, video_rotxyz, video_packed,
		quant_minmax, frame_width, frame_height, gaussians_per_frame, scale_modifier,
		sh_texture, sh_texture_norm, sh_texture_block_cols, nullptr, 0, clamped, viewmatrix, projmatrix,
		cam_pos, W, H, tan_fovx, tan_fovy, focal_x, focal_y, radii, means2D, depths,
		cov3Ds, rgb, conic_opacity, grid, tiles_touched, prefiltered, antialiasing,
		speedysplat_preprocess, batch_offset, frame_base, true);
}

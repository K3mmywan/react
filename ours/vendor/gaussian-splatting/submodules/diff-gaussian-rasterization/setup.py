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

from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os
os.path.dirname(os.path.abspath(__file__))

ROOT = os.path.dirname(os.path.abspath(__file__))
SDK = os.environ.get("VIDEO_CODEC_SDK_ROOT")
if not SDK:
    raise RuntimeError("Set VIDEO_CODEC_SDK_ROOT to the NVIDIA Video Codec SDK")

setup(
    name="diff_gaussian_rasterization",
    packages=['diff_gaussian_rasterization'],
    ext_modules=[
        CUDAExtension(
            name="diff_gaussian_rasterization._C",
            sources=[
            "cuda_rasterizer/rasterizer_impl.cu",
            "cuda_rasterizer/forward.cu",
            "cuda_rasterizer/backward.cu",
	    "cuda_rasterizer/tmu_nvdec_stream.cpp",
	    os.path.join(SDK, "Samples/NvCodec/NvDecoder/NvDecoder.cpp"),
	    "cuda_rasterizer/tcgs/tcgs_forward.cu",
            "rasterize_points.cu",
            "ext.cpp"],
            include_dirs=[
                os.path.join(SDK, "Samples/NvCodec/NvDecoder"),
                os.path.join(SDK, "Samples/NvCodec"),
                os.path.join(SDK, "Samples/Utils"),
                os.path.join(SDK, "Interface"),
            ],
	    libraries=["cuda", "nvcuvid", "avcodec", "avformat", "avutil", "swresample"],
	    extra_compile_args={"cxx": ["-std=c++17"], "nvcc": ["-I" + os.path.join(ROOT, "third_party/glm/"), "--expt-relaxed-constexpr"]})
        ],
    cmdclass={
        'build_ext': BuildExtension
    }
)

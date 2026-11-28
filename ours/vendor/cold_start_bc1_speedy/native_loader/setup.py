import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

sdk_root = os.environ.get("VIDEO_CODEC_SDK_ROOT")
if not sdk_root:
    raise RuntimeError("Set VIDEO_CODEC_SDK_ROOT to the extracted NVIDIA Video Codec SDK")
sdk_interface = Path(sdk_root).resolve() / "Interface"
if not (sdk_interface / "nvcuvid.h").is_file():
    raise RuntimeError(f"NVIDIA Video Codec SDK headers not found under {sdk_interface}")

setup(
    name="bc1_speedy_native_loader",
    ext_modules=[
        CUDAExtension(
            name="bc1_speedy_native_loader",
            sources=["native_loader.cpp", "dequantize_kernel.cu"],
            include_dirs=[str(sdk_interface)],
            libraries=["avformat", "avcodec", "avutil", "nvcuvid", "cuda"],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)

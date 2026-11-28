# NVDEC native loader

This PyTorch CUDA extension decodes the four lossless HEVC attribute streams
with NVDEC and dequantizes them directly into CUDA tensors used by REACT.

It is built automatically by `environment/install_react_codecs.sh`. For a
standalone build inside the `react` environment:

```bash
export VIDEO_CODEC_SDK_ROOT=/path/to/Video_Codec_SDK
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
python -m pip install -v --no-build-isolation .
python -c 'import torch; import bc1_speedy_native_loader'
```

The build also requires the FFmpeg `libavcodec`, `libavformat`, and `libavutil`
development packages and a driver providing `libnvcuvid`.

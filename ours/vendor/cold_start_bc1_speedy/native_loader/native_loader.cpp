#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <future>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "dequantize_kernel.cuh"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include "cuviddec.h"
#include "nvcuvid.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/error.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixdesc.h>
}

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void check_cu(CUresult result, const char* what) {
    if (result != CUDA_SUCCESS) {
        const char* name = nullptr;
        const char* text = nullptr;
        cuGetErrorName(result, &name);
        cuGetErrorString(result, &text);
        throw std::runtime_error(std::string(what) + " failed: " +
                                 (name ? name : "unknown") + " " +
                                 (text ? text : ""));
    }
}

void check_cuda(cudaError_t result, const char* what) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(what) + " failed: " + cudaGetErrorString(result));
    }
}

std::string av_error(int err) {
    char buf[AV_ERROR_MAX_STRING_SIZE] = {0};
    av_strerror(err, buf, sizeof(buf));
    return std::string(buf);
}

struct FormatCloser {
    void operator()(AVFormatContext* ctx) const {
        if (ctx) {
            avformat_close_input(&ctx);
        }
    }
};

struct CodecCloser {
    void operator()(AVCodecContext* ctx) const {
        if (ctx) {
            avcodec_free_context(&ctx);
        }
    }
};

std::vector<uint8_t> decode_hevc_yuv444p(const std::string& path, const std::string& decoder_name) {
    AVFormatContext* raw_fmt = nullptr;
    int ret = avformat_open_input(&raw_fmt, path.c_str(), nullptr, nullptr);
    if (ret < 0) {
        throw std::runtime_error("avformat_open_input failed for " + path + ": " + av_error(ret));
    }
    std::unique_ptr<AVFormatContext, FormatCloser> fmt(raw_fmt);

    ret = avformat_find_stream_info(fmt.get(), nullptr);
    if (ret < 0) {
        throw std::runtime_error("avformat_find_stream_info failed for " + path + ": " + av_error(ret));
    }

    const int stream_index = av_find_best_stream(fmt.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (stream_index < 0) {
        throw std::runtime_error("no video stream found in " + path);
    }
    AVStream* stream = fmt->streams[stream_index];

    const AVCodec* codec = nullptr;
    if (!decoder_name.empty() && decoder_name != "auto") {
        codec = avcodec_find_decoder_by_name(decoder_name.c_str());
    }
    if (!codec) {
        codec = avcodec_find_decoder(stream->codecpar->codec_id);
    }
    if (!codec) {
        throw std::runtime_error("no decoder found for " + path);
    }

    AVCodecContext* raw_codec_ctx = avcodec_alloc_context3(codec);
    if (!raw_codec_ctx) {
        throw std::runtime_error("avcodec_alloc_context3 failed");
    }
    std::unique_ptr<AVCodecContext, CodecCloser> codec_ctx(raw_codec_ctx);

    ret = avcodec_parameters_to_context(codec_ctx.get(), stream->codecpar);
    if (ret < 0) {
        throw std::runtime_error("avcodec_parameters_to_context failed: " + av_error(ret));
    }
    codec_ctx->thread_count = 1;
    codec_ctx->thread_type = FF_THREAD_FRAME;

    ret = avcodec_open2(codec_ctx.get(), codec, nullptr);
    if (ret < 0) {
        throw std::runtime_error("avcodec_open2 failed for decoder " + std::string(codec->name) + ": " + av_error(ret));
    }

    AVPacket* pkt = av_packet_alloc();
    AVFrame* frame = av_frame_alloc();
    if (!pkt || !frame) {
        av_packet_free(&pkt);
        av_frame_free(&frame);
        throw std::runtime_error("failed to allocate AVPacket/AVFrame");
    }

    std::vector<uint8_t> output;
    auto receive_frames = [&]() {
        while (true) {
            int r = avcodec_receive_frame(codec_ctx.get(), frame);
            if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) {
                break;
            }
            if (r < 0) {
                av_packet_free(&pkt);
                av_frame_free(&frame);
                throw std::runtime_error("avcodec_receive_frame failed: " + av_error(r));
            }
            if (frame->format != AV_PIX_FMT_YUV444P) {
                const char* fmt_name = av_get_pix_fmt_name(static_cast<AVPixelFormat>(frame->format));
                av_packet_free(&pkt);
                av_frame_free(&frame);
                throw std::runtime_error("expected yuv444p, got " + std::string(fmt_name ? fmt_name : "unknown"));
            }
            const int plane_bytes = frame->width * frame->height;
            const size_t old_size = output.size();
            output.resize(old_size + static_cast<size_t>(plane_bytes) * 3);
            for (int plane = 0; plane < 3; ++plane) {
                uint8_t* dst = output.data() + old_size + static_cast<size_t>(plane) * plane_bytes;
                for (int y = 0; y < frame->height; ++y) {
                    std::memcpy(dst + static_cast<size_t>(y) * frame->width,
                                frame->data[plane] + static_cast<size_t>(y) * frame->linesize[plane],
                                frame->width);
                }
            }
            av_frame_unref(frame);
        }
    };

    while ((ret = av_read_frame(fmt.get(), pkt)) >= 0) {
        if (pkt->stream_index == stream_index) {
            ret = avcodec_send_packet(codec_ctx.get(), pkt);
            if (ret < 0) {
                av_packet_unref(pkt);
                av_packet_free(&pkt);
                av_frame_free(&frame);
                throw std::runtime_error("avcodec_send_packet failed: " + av_error(ret));
            }
            receive_frames();
        }
        av_packet_unref(pkt);
    }
    if (ret != AVERROR_EOF) {
        av_packet_free(&pkt);
        av_frame_free(&frame);
        throw std::runtime_error("av_read_frame failed: " + av_error(ret));
    }
    ret = avcodec_send_packet(codec_ctx.get(), nullptr);
    if (ret < 0) {
        av_packet_free(&pkt);
        av_frame_free(&frame);
        throw std::runtime_error("avcodec_send_packet flush failed: " + av_error(ret));
    }
    receive_frames();

    av_packet_free(&pkt);
    av_frame_free(&frame);
    return output;
}

torch::Tensor raw_vector_to_cuda_tensor(
    const std::vector<uint8_t>& raw,
    int64_t frame_count,
    int64_t height,
    int64_t width) {
    const int64_t expected = frame_count * 3 * height * width;
    if (static_cast<int64_t>(raw.size()) != expected) {
        throw std::runtime_error("decoded raw size mismatch: expected " + std::to_string(expected) +
                                 ", got " + std::to_string(raw.size()));
    }
    auto cpu = torch::empty({expected}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU).pinned_memory(true));
    std::memcpy(cpu.data_ptr<uint8_t>(), raw.data(), raw.size());
    return cpu.to(torch::kCUDA, /*non_blocking=*/true).view({frame_count, 3, height, width}).contiguous();
}

std::vector<uint8_t> read_binary_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("failed to open " + path);
    }
    const std::streamsize size = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> data(static_cast<size_t>(size));
    if (size > 0 && !f.read(reinterpret_cast<char*>(data.data()), size)) {
        throw std::runtime_error("failed to read " + path);
    }
    return data;
}

int64_t align_up(int64_t value, int64_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

struct PendingNvdecFrame {
    CUdeviceptr ptr;
    unsigned int pitch;
    int frame_index;
    cudaEvent_t done;
};

class NvdecSurfaceDecoder {
public:
    NvdecSurfaceDecoder(
        int stream_index,
        int64_t count,
        int64_t frame_count,
        int64_t height,
        int64_t width,
        int64_t gaussians_per_frame,
        int64_t output_surfaces,
        bool deferred_dequant,
        CUcontext context,
        const torch::Tensor& mins,
        const torch::Tensor& maxs,
        torch::Tensor& sh0,
        torch::Tensor& opacity,
        torch::Tensor& scaling,
        torch::Tensor& rotation)
        : stream_index_(stream_index),
          count_(count),
          frame_count_(frame_count),
          height_(height),
          width_(width),
          gaussians_per_frame_(gaussians_per_frame),
          deferred_dequant_(deferred_dequant),
          output_surfaces_(static_cast<unsigned long>(
              deferred_dequant ? frame_count : std::max<int64_t>(1, std::min<int64_t>(frame_count, output_surfaces)))),
          context_(context),
          mins_(mins),
          maxs_(maxs),
          sh0_(sh0),
          opacity_(opacity),
          scaling_(scaling),
          rotation_(rotation) {
        CUcontext prev = nullptr;
        check_cu(cuCtxPushCurrent(context_), "cuCtxPushCurrent stream create");
        cudaError_t stream_result = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
        cuCtxPopCurrent(&prev);
        check_cuda(stream_result, "cudaStreamCreateWithFlags");

        CUVIDPARSERPARAMS params = {};
        params.CodecType = cudaVideoCodec_HEVC;
        params.ulMaxNumDecodeSurfaces = 8;
        params.ulMaxDisplayDelay = 0;
        params.pUserData = this;
        params.pfnSequenceCallback = &NvdecSurfaceDecoder::HandleSequence;
        params.pfnDecodePicture = &NvdecSurfaceDecoder::HandleDecode;
        params.pfnDisplayPicture = &NvdecSurfaceDecoder::HandleDisplay;
        check_cu(cuvidCreateVideoParser(&parser_, &params), "cuvidCreateVideoParser");
    }

    ~NvdecSurfaceDecoder() {
        try {
            finish_stream_and_unmap();
            if (parser_) {
                cuvidDestroyVideoParser(parser_);
            }
            if (decoder_) {
                CUcontext prev = nullptr;
                cuCtxPushCurrent(context_);
                cuvidDestroyDecoder(decoder_);
                cuCtxPopCurrent(&prev);
            }
            if (stream_) {
                CUcontext prev = nullptr;
                cuCtxPushCurrent(context_);
                cudaStreamDestroy(stream_);
                cuCtxPopCurrent(&prev);
            }
        } catch (...) {
        }
    }

    void decode_file(const std::string& path) {
        const std::vector<uint8_t> payload = read_binary_file(path);
        CUVIDSOURCEDATAPACKET packet = {};
        packet.payload = payload.data();
        packet.payload_size = static_cast<unsigned long>(payload.size());
        packet.flags = CUVID_PKT_TIMESTAMP;
        packet.timestamp = 0;
        check_cu(cuvidParseVideoData(parser_, &packet), "cuvidParseVideoData payload");

        CUVIDSOURCEDATAPACKET flush = {};
        flush.flags = CUVID_PKT_ENDOFSTREAM;
        check_cu(cuvidParseVideoData(parser_, &flush), "cuvidParseVideoData flush");
        if (deferred_dequant_) {
            launch_deferred_dequant();
        }
        finish_stream_and_unmap();
        if (displayed_frames_ != frame_count_) {
            throw std::runtime_error("NVDEC decoded " + std::to_string(displayed_frames_) +
                                     " frames for stream " + std::to_string(stream_index_) +
                                     ", expected " + std::to_string(frame_count_));
        }
    }

private:
    static int CUDAAPI HandleSequence(void* user, CUVIDEOFORMAT* format) {
        return reinterpret_cast<NvdecSurfaceDecoder*>(user)->on_sequence(format);
    }

    static int CUDAAPI HandleDecode(void* user, CUVIDPICPARAMS* pic) {
        return reinterpret_cast<NvdecSurfaceDecoder*>(user)->on_decode(pic);
    }

    static int CUDAAPI HandleDisplay(void* user, CUVIDPARSERDISPINFO* disp) {
        return reinterpret_cast<NvdecSurfaceDecoder*>(user)->on_display(disp);
    }

    int on_sequence(CUVIDEOFORMAT* format) {
        if (decoder_) {
            return static_cast<int>(decode_surfaces_);
        }
        if (format->chroma_format != cudaVideoChromaFormat_444) {
            return 0;
        }
        if (format->bit_depth_luma_minus8 != 0 || format->bit_depth_chroma_minus8 != 0) {
            return 0;
        }

        CUVIDDECODECAPS caps = {};
        caps.eCodecType = cudaVideoCodec_HEVC;
        caps.eChromaFormat = cudaVideoChromaFormat_444;
        caps.nBitDepthMinus8 = 0;
        check_cu(cuvidGetDecoderCaps(&caps), "cuvidGetDecoderCaps");
        if (!caps.bIsSupported || !(caps.nOutputFormatMask & (1 << cudaVideoSurfaceFormat_YUV444))) {
            return 0;
        }

        return create_decoder(
            format->coded_width,
            format->coded_height,
            std::max(2u, static_cast<unsigned int>(format->min_num_decode_surfaces)));
    }

    int create_decoder(int64_t coded_width, int64_t coded_height, unsigned int decode_surfaces) {
        if (decoder_) {
            return static_cast<int>(decode_surfaces_);
        }

        CUVIDDECODECREATEINFO info = {};
        info.CodecType = cudaVideoCodec_HEVC;
        info.ChromaFormat = cudaVideoChromaFormat_444;
        info.OutputFormat = cudaVideoSurfaceFormat_YUV444;
        info.DeinterlaceMode = cudaVideoDeinterlaceMode_Weave;
        info.bitDepthMinus8 = 0;
        info.ulCreationFlags = cudaVideoCreate_PreferCUDA;
        info.ulNumDecodeSurfaces = decode_surfaces;
        info.ulNumOutputSurfaces = output_surfaces_;
        info.ulWidth = static_cast<unsigned long>(coded_width);
        info.ulHeight = static_cast<unsigned long>(coded_height);
        info.ulMaxWidth = static_cast<unsigned long>(coded_width);
        info.ulMaxHeight = static_cast<unsigned long>(coded_height);
        info.display_area.left = 0;
        info.display_area.top = 0;
        info.display_area.right = static_cast<short>(width_);
        info.display_area.bottom = static_cast<short>(height_);
        info.ulTargetWidth = static_cast<unsigned long>(width_);
        info.ulTargetHeight = static_cast<unsigned long>(height_);
        info.target_rect.left = 0;
        info.target_rect.top = 0;
        info.target_rect.right = static_cast<short>(width_);
        info.target_rect.bottom = static_cast<short>(height_);

        CUcontext prev = nullptr;
        check_cu(cuCtxPushCurrent(context_), "cuCtxPushCurrent");
        CUresult r = cuvidCreateDecoder(&decoder_, &info);
        cuCtxPopCurrent(&prev);
        check_cu(r, "cuvidCreateDecoder");
        decode_surfaces_ = info.ulNumDecodeSurfaces;
        return static_cast<int>(decode_surfaces_);
    }

public:
    void precreate_decoder() {
        const int64_t coded_width = align_up(width_, 16);
        const int64_t coded_height = align_up(height_, 16);
        create_decoder(coded_width, coded_height, 8);
    }

private:

    int on_decode(CUVIDPICPARAMS* pic) {
        if (!decoder_) {
            return 0;
        }
        CUcontext prev = nullptr;
        check_cu(cuCtxPushCurrent(context_), "cuCtxPushCurrent");
        CUresult r = cuvidDecodePicture(decoder_, pic);
        cuCtxPopCurrent(&prev);
        check_cu(r, "cuvidDecodePicture");
        return 1;
    }

    int on_display(CUVIDPARSERDISPINFO* disp) {
        if (!decoder_) {
            return 0;
        }
        if (displayed_frames_ >= frame_count_) {
            return 0;
        }

        CUVIDPROCPARAMS proc = {};
        proc.progressive_frame = disp->progressive_frame;
        proc.top_field_first = disp->top_field_first;
        proc.output_stream = reinterpret_cast<CUstream>(stream_);

        CUdeviceptr mapped = 0;
        unsigned int pitch = 0;
        CUcontext prev = nullptr;
        check_cu(cuCtxPushCurrent(context_), "cuCtxPushCurrent");
        CUresult r = cuvidMapVideoFrame(decoder_, disp->picture_index, &mapped, &pitch, &proc);
        cuCtxPopCurrent(&prev);
        check_cu(r, "cuvidMapVideoFrame");

        if (deferred_dequant_) {
            pending_frames_.push_back({mapped, pitch, static_cast<int>(displayed_frames_), nullptr});
        } else {
            launch_surface_dequant(mapped, pitch, static_cast<int>(displayed_frames_));
            cudaEvent_t done = nullptr;
            check_cuda(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "cudaEventCreateWithFlags");
            check_cuda(cudaEventRecord(done, stream_), "cudaEventRecord");
            pending_frames_.push_back({mapped, pitch, static_cast<int>(displayed_frames_), done});
            reap_completed(false);
        }
        ++displayed_frames_;
        return 1;
    }

    void launch_surface_dequant(CUdeviceptr mapped, unsigned int pitch, int frame_index) {
        launch_nvdec_surface_dequantize(
            static_cast<unsigned long long>(mapped),
            pitch,
            mins_,
            maxs_,
            sh0_,
            opacity_,
            scaling_,
            rotation_,
            stream_index_,
            frame_index,
            count_,
            height_,
            width_,
            gaussians_per_frame_,
            stream_);
    }

    void launch_deferred_dequant() {
        for (PendingNvdecFrame& frame : pending_frames_) {
            if (frame.done) {
                continue;
            }
            launch_surface_dequant(frame.ptr, frame.pitch, frame.frame_index);
            check_cuda(cudaEventCreateWithFlags(&frame.done, cudaEventDisableTiming), "cudaEventCreateWithFlags");
            check_cuda(cudaEventRecord(frame.done, stream_), "cudaEventRecord");
        }
    }

    void reap_completed(bool wait) {
        if (!decoder_ || pending_frames_.empty()) {
            return;
        }
        CUcontext prev = nullptr;
        check_cu(cuCtxPushCurrent(context_), "cuCtxPushCurrent");
        for (size_t i = 0; i < pending_frames_.size();) {
            PendingNvdecFrame& frame = pending_frames_[i];
            if (frame.done) {
                cudaError_t event_status = wait ? cudaEventSynchronize(frame.done) : cudaEventQuery(frame.done);
                if (event_status == cudaErrorNotReady) {
                    ++i;
                    continue;
                }
                check_cuda(event_status, wait ? "cudaEventSynchronize" : "cudaEventQuery");
            }
            check_cu(cuvidUnmapVideoFrame(decoder_, frame.ptr), "cuvidUnmapVideoFrame");
            if (frame.done) {
                check_cuda(cudaEventDestroy(frame.done), "cudaEventDestroy");
            }
            pending_frames_[i] = pending_frames_.back();
            pending_frames_.pop_back();
        }
        cuCtxPopCurrent(&prev);
    }

    void finish_stream_and_unmap() {
        if (!stream_) {
            return;
        }
        CUcontext prev = nullptr;
        check_cu(cuCtxPushCurrent(context_), "cuCtxPushCurrent stream sync");
        cudaError_t sync_result = cudaStreamSynchronize(stream_);
        cuCtxPopCurrent(&prev);
        check_cuda(sync_result, "cudaStreamSynchronize");
        reap_completed(true);
    }

    int stream_index_;
    int64_t count_;
    int64_t frame_count_;
    int64_t height_;
    int64_t width_;
    int64_t gaussians_per_frame_;
    bool deferred_dequant_;
    unsigned long output_surfaces_;
    CUcontext context_;
    torch::Tensor mins_;
    torch::Tensor maxs_;
    torch::Tensor sh0_;
    torch::Tensor opacity_;
    torch::Tensor scaling_;
    torch::Tensor rotation_;
    CUvideoparser parser_ = nullptr;
    CUvideodecoder decoder_ = nullptr;
    cudaStream_t stream_ = nullptr;
    unsigned long decode_surfaces_ = 8;
    int64_t displayed_frames_ = 0;
    std::vector<PendingNvdecFrame> pending_frames_;
};

}  // namespace

py::dict decode_and_dequantize(
    const std::vector<std::string>& bitstreams,
    const torch::Tensor& mins_cpu,
    const torch::Tensor& maxs_cpu,
    int64_t count,
    int64_t frame_count,
    int64_t height,
    int64_t width,
    int64_t gaussians_per_frame,
    const std::string& decoder_name) {
    if (bitstreams.size() != 4) {
        throw std::runtime_error("expected exactly four bitstreams");
    }
    if (mins_cpu.numel() != 11 || maxs_cpu.numel() != 11) {
        throw std::runtime_error("mins/maxs must have 11 values");
    }

    std::array<std::future<std::vector<uint8_t>>, 4> futures;
    for (int i = 0; i < 4; ++i) {
        futures[i] = std::async(std::launch::async, [&, i]() {
            return decode_hevc_yuv444p(bitstreams[i], decoder_name);
        });
    }
    std::array<std::vector<uint8_t>, 4> decoded;
    for (int i = 0; i < 4; ++i) {
        decoded[i] = futures[i].get();
    }

    torch::Tensor raw0 = raw_vector_to_cuda_tensor(decoded[0], frame_count, height, width);
    torch::Tensor raw1 = raw_vector_to_cuda_tensor(decoded[1], frame_count, height, width);
    torch::Tensor raw2 = raw_vector_to_cuda_tensor(decoded[2], frame_count, height, width);
    torch::Tensor raw3 = raw_vector_to_cuda_tensor(decoded[3], frame_count, height, width);

    auto f32_cuda = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto mins = mins_cpu.to(f32_cuda, /*non_blocking=*/true).contiguous();
    auto maxs = maxs_cpu.to(f32_cuda, /*non_blocking=*/true).contiguous();

    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto sh0 = torch::empty({count, 1, 3}, opts);
    auto opacity = torch::empty({count, 1}, opts);
    auto scaling = torch::empty({count, 3}, opts);
    auto rotation = torch::empty({count, 4}, opts);

    launch_bc1_speedy_dequantize(
        raw0,
        raw1,
        raw2,
        raw3,
        mins,
        maxs,
        sh0,
        opacity,
        scaling,
        rotation,
        count,
        frame_count,
        height,
        width,
        gaussians_per_frame);

    py::dict out;
    out["sh0"] = sh0;
    out["opacity"] = opacity;
    out["scaling"] = scaling;
    out["rotation"] = rotation;
    return out;
}

py::dict decode_and_dequantize_nvdec(
    const std::vector<std::string>& bitstreams,
    const torch::Tensor& mins_cpu,
    const torch::Tensor& maxs_cpu,
    int64_t count,
    int64_t frame_count,
    int64_t height,
    int64_t width,
    int64_t gaussians_per_frame,
    int64_t parallelism,
    int64_t output_surfaces,
    bool deferred_dequant,
    bool preinit_decoder) {
    const auto setup_start = Clock::now();
    if (bitstreams.size() != 4) {
        throw std::runtime_error("expected exactly four bitstreams");
    }
    if (mins_cpu.numel() != 11 || maxs_cpu.numel() != 11) {
        throw std::runtime_error("mins/maxs must have 11 values");
    }

    check_cu(cuInit(0), "cuInit");
    CUcontext context = nullptr;
    check_cu(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
    bool retained_primary_context = false;
    if (!context) {
        // A Python worker thread has no CUDA context bound even when Torch has
        // initialized the device on the calling thread.  Retain the same
        // device-0 primary context so NVDEC can run in a worker while Python
        // uploads XYZ on the caller thread.
        CUdevice device = 0;
        check_cu(cuDeviceGet(&device, 0), "cuDeviceGet");
        check_cu(cuDevicePrimaryCtxRetain(&context, device), "cuDevicePrimaryCtxRetain");
        check_cu(cuCtxSetCurrent(context), "cuCtxSetCurrent worker");
        retained_primary_context = true;
    }

    auto f32_cuda = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto mins = mins_cpu.to(f32_cuda, /*non_blocking=*/true).contiguous();
    auto maxs = maxs_cpu.to(f32_cuda, /*non_blocking=*/true).contiguous();

    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto sh0 = torch::empty({count, 1, 3}, opts);
    auto opacity = torch::empty({count, 1}, opts);
    auto scaling = torch::empty({count, 3}, opts);
    auto rotation = torch::empty({count, 4}, opts);

    auto make_decoder = [&](int stream_index) {
        return std::make_unique<NvdecSurfaceDecoder>(
            stream_index,
            count,
            frame_count,
            height,
            width,
            gaussians_per_frame,
            output_surfaces,
            deferred_dequant,
            context,
            mins,
            maxs,
            sh0,
            opacity,
            scaling,
            rotation);
    };

    std::array<std::unique_ptr<NvdecSurfaceDecoder>, 4> precreated_decoders;
    if (preinit_decoder) {
        for (int i = 0; i < 4; ++i) {
            precreated_decoders[i] = make_decoder(i);
            precreated_decoders[i]->precreate_decoder();
        }
    }

    const double setup_ms = ms_since(setup_start);
    const auto decode_start = Clock::now();

    auto decode_one = [&](int stream_index) {
        if (preinit_decoder) {
            precreated_decoders[stream_index]->decode_file(bitstreams[stream_index]);
        } else {
            auto decoder = make_decoder(stream_index);
            decoder->decode_file(bitstreams[stream_index]);
        }
    };

    // The decoder and CUDA work do not need the Python GIL.  Releasing it here
    // lets the caller use another Python thread to read/upload the independent
    // FP16 XYZ array while NVDEC runs.  The GIL is automatically reacquired
    // before the py::dict below is constructed.
    {
        py::gil_scoped_release release;
        const int group_size = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(4, parallelism)));
        if (group_size > 1) {
            for (int begin = 0; begin < 4; begin += group_size) {
                std::vector<std::future<void>> futures;
                const int end = std::min(4, begin + group_size);
                futures.reserve(end - begin);
                for (int i = begin; i < end; ++i) {
                    futures.emplace_back(std::async(std::launch::async, [&, i]() {
                        CUcontext prev = nullptr;
                        check_cu(cuCtxPushCurrent(context), "cuCtxPushCurrent worker");
                        decode_one(i);
                        cuCtxPopCurrent(&prev);
                    }));
                }
                for (auto& future : futures) {
                    future.get();
                }
            }
        } else {
            for (int i = 0; i < 4; ++i) {
                decode_one(i);
            }
        }

        launch_normalize_rotation(rotation, count);
        cudaStreamSynchronize(at::cuda::getCurrentCUDAStream());
    }
    const double warm_decode_ms = ms_since(decode_start);

    py::dict out;
    out["sh0"] = sh0;
    out["opacity"] = opacity;
    out["scaling"] = scaling;
    out["rotation"] = rotation;
    out["nvdec_setup_ms"] = setup_ms;
    out["nvdec_warm_decode_ms"] = warm_decode_ms;
    if (retained_primary_context) {
        check_cu(cuCtxSetCurrent(nullptr), "cuCtxSetCurrent clear worker");
        CUdevice device = 0;
        check_cu(cuDeviceGet(&device, 0), "cuDeviceGet release");
        check_cu(cuDevicePrimaryCtxRelease(device), "cuDevicePrimaryCtxRelease");
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode_and_dequantize", &decode_and_dequantize, "Decode four HEVC streams and dequantize BC1 speedy attributes to CUDA tensors");
    m.def("decode_and_dequantize_nvdec", &decode_and_dequantize_nvdec, "Decode four HEVC streams with NVDEC mapped surfaces and dequantize directly to CUDA tensors");
}

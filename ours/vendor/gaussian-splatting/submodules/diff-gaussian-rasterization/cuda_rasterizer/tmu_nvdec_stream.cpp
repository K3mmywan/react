#include "tmu_nvdec_stream.h"

#include <array>
#include <deque>
#include <memory>
#include <stdexcept>
#include <utility>

#include "NvDecoder.h"
#include "FFmpegDemuxer.h"
#include "NvCodecUtils.h"

// NvDecoder's utility layer expects this application-level logger symbol.
simplelogger::Logger* logger = simplelogger::LoggerFactory::CreateConsoleLogger();

namespace {

struct DecoderStream {
	std::unique_ptr<FFmpegDemuxer> demuxer;
	std::unique_ptr<NvDecoder> decoder;
	std::deque<uint8_t*> ready;

	DecoderStream(const std::string& path, CUcontext context) {
		demuxer = std::make_unique<FFmpegDemuxer>(path.c_str());
		decoder = std::make_unique<NvDecoder>(
			context, true, FFmpeg2NvCodecId(demuxer->GetVideoCodec()),
			false, false, nullptr, nullptr, false, 0, 0, 1000, false, 0, nullptr);
	}

	uint8_t* next_frame() {
		while (ready.empty()) {
			uint8_t* packet = nullptr;
			int packet_bytes = 0;
			demuxer->Demux(&packet, &packet_bytes);
			const int decoded = decoder->Decode(packet, packet_bytes);
			for (int i = 0; i < decoded; ++i) {
				uint8_t* frame = decoder->GetFrame();
				if (!frame) throw std::runtime_error("NVDEC returned a null device frame");
				ready.push_back(frame);
			}
			if (packet_bytes == 0 && ready.empty())
				return nullptr;
		}
		uint8_t* result = ready.front();
		ready.pop_front();
		return result;
	}
};

} // namespace

struct TMUNvdecFourStream::Impl {
	std::array<std::unique_ptr<DecoderStream>, 4> streams;
	int width = 0;
	int height = 0;
	int pitch_bytes = 0;
	bool initialized = false;
};

TMUNvdecFourStream::TMUNvdecFourStream(const std::array<std::string, 4>& paths, CUcontext context)
	: impl_(std::make_unique<Impl>()) {
	if (!context) throw std::runtime_error("NVDEC stream requires PyTorch's active CUDA context");
	for (size_t i = 0; i < paths.size(); ++i)
		impl_->streams[i] = std::make_unique<DecoderStream>(paths[i], context);
}

TMUNvdecFourStream::~TMUNvdecFourStream() = default;

bool TMUNvdecFourStream::next(TMUNvdecFrames& frames) {
	std::array<uint8_t*, 4> decoded{};
	for (size_t i = 0; i < impl_->streams.size(); ++i) {
		decoded[i] = impl_->streams[i]->next_frame();
		if (!decoded[i]) {
			if (i != 0) throw std::runtime_error("TMU HEVC streams have unequal frame counts");
			return false;
		}
	}

	const int width = impl_->streams[0]->decoder->GetDecodeWidth();
	const int height = impl_->streams[0]->decoder->GetHeight();
	const int pitch = impl_->streams[0]->decoder->GetDeviceFramePitch();
	for (size_t i = 1; i < impl_->streams.size(); ++i) {
		if (impl_->streams[i]->decoder->GetDecodeWidth() != width ||
			impl_->streams[i]->decoder->GetHeight() != height ||
			impl_->streams[i]->decoder->GetDeviceFramePitch() != pitch)
			throw std::runtime_error("TMU HEVC streams have inconsistent decoded layouts");
	}
	if (!impl_->initialized) {
		impl_->width = width;
		impl_->height = height;
		impl_->pitch_bytes = pitch;
		impl_->initialized = true;
	}
	frames = {decoded[0], decoded[1], decoded[2], decoded[3], width, height, pitch};
	return true;
}

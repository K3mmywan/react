#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>

#include <cuda.h>

// Owns four HEVC demuxer/NVDEC decoder pairs.  `next` returns one decoded
// YUV444 frame per stream in CUDA memory.  No rawvideo is copied to host.
// The returned buffers remain valid until the next call to `next`.
struct TMUNvdecFrames {
	const uint8_t* sh0 = nullptr;
	const uint8_t* scale = nullptr;
	const uint8_t* rotxyz = nullptr;
	const uint8_t* packed = nullptr;
	int width = 0;
	int height = 0;
	int pitch_bytes = 0;
};

class TMUNvdecFourStream {
public:
	TMUNvdecFourStream(const std::array<std::string, 4>& paths, CUcontext context);
	~TMUNvdecFourStream();
	TMUNvdecFourStream(const TMUNvdecFourStream&) = delete;
	TMUNvdecFourStream& operator=(const TMUNvdecFourStream&) = delete;

	bool next(TMUNvdecFrames& frames);

private:
	struct Impl;
	std::unique_ptr<Impl> impl_;
};

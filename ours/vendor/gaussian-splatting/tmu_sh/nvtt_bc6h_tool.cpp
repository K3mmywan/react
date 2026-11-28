#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "nvtt/nvtt.h"
#include "nvtt/nvtt_lowlevel.h"

namespace {

void usage() {
	    std::cerr
	        << "Usage:\n"
        << "  nvtt_bc6h_tool encode <rgb_raw> <width> <height> <f16|f32> <bc6s|bc6u|bc1|bc2|bc3|bc4|bc5|bc7> <fastest|normal|production|highest> <cuda|cpu> <out.dds>\n"
        << "  nvtt_bc6h_tool decode <in.dds> <signed|unsigned> <rgb_f32_raw>\n";
}

bool read_file(const std::string& path, std::vector<std::uint8_t>& bytes) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        std::cerr << "Failed to open input file: " << path << "\n";
        return false;
    }
    const std::streamsize size = in.tellg();
    if (size < 0) {
        std::cerr << "Failed to stat input file: " << path << "\n";
        return false;
    }
    bytes.resize(static_cast<std::size_t>(size));
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char*>(bytes.data()), size)) {
        std::cerr << "Failed to read input file: " << path << "\n";
        return false;
    }
    return true;
}

bool write_file(const std::string& path, const void* data, std::size_t size) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        std::cerr << "Failed to open output file: " << path << "\n";
        return false;
    }
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    if (!out) {
        std::cerr << "Failed to write output file: " << path << "\n";
        return false;
    }
    return true;
}

bool parse_int(const std::string& text, int& value) {
    char* end = nullptr;
    const long parsed = std::strtol(text.c_str(), &end, 10);
    if (end == text.c_str() || *end != '\0' || parsed <= 0 || parsed > 65535) {
        return false;
    }
    value = static_cast<int>(parsed);
    return true;
}

nvtt::Quality parse_quality(const std::string& text) {
    if (text == "fastest") return nvtt::Quality_Fastest;
    if (text == "normal") return nvtt::Quality_Normal;
    if (text == "production") return nvtt::Quality_Production;
    if (text == "highest") return nvtt::Quality_Highest;
    std::cerr << "Unknown quality: " << text << "\n";
    std::exit(2);
}

bool encode(int argc, char** argv) {
    if (argc != 10) {
        usage();
        return false;
    }

    const std::string input_path = argv[2];
    int width = 0;
    int height = 0;
    if (!parse_int(argv[3], width) || !parse_int(argv[4], height)) {
        std::cerr << "Width and height must be positive integers <= 65535\n";
        return false;
    }

    const std::string dtype = argv[5];
    const std::string format = argv[6];
    const std::string quality_arg = argv[7];
    const std::string device_arg = argv[8];
    const std::string output_path = argv[9];

    nvtt::InputFormat input_format;
    std::size_t bytes_per_component = 0;
    if (dtype == "f16") {
        input_format = nvtt::InputFormat_RGBA_16F;
        bytes_per_component = 2;
    } else if (dtype == "f32") {
        input_format = nvtt::InputFormat_RGBA_32F;
        bytes_per_component = 4;
    } else {
        std::cerr << "Unsupported dtype: " << dtype << "\n";
        return false;
    }

    nvtt::Format bc_format;
	    if (format == "bc6s") {
	        bc_format = nvtt::Format_BC6S;
	    } else if (format == "bc6u") {
	        bc_format = nvtt::Format_BC6U;
	    } else if (format == "bc1") {
	        bc_format = nvtt::Format_BC1;
	    } else if (format == "bc2") {
	        bc_format = nvtt::Format_BC2;
	    } else if (format == "bc3") {
	        bc_format = nvtt::Format_BC3;
	    } else if (format == "bc4") {
	        bc_format = nvtt::Format_BC4;
	    } else if (format == "bc5") {
	        bc_format = nvtt::Format_BC5;
	    } else if (format == "bc7") {
	        bc_format = nvtt::Format_BC7;
	    } else {
        std::cerr << "Unsupported BC format: " << format << "\n";
        return false;
    }

    const bool use_cuda = device_arg == "cuda";
    if (!use_cuda && device_arg != "cpu") {
        std::cerr << "Device must be cuda or cpu\n";
        return false;
    }

    std::vector<std::uint8_t> rgb;
    if (!read_file(input_path, rgb)) {
        return false;
    }
    const std::size_t expected = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3 * bytes_per_component;
    if (rgb.size() != expected) {
        std::cerr << "Unexpected raw input size: got " << rgb.size() << ", expected " << expected << "\n";
        return false;
    }

    nvtt::CompressionOptions compression;
    compression.setFormat(bc_format);
    compression.setQuality(parse_quality(quality_arg));

    FILE* fp = std::fopen(output_path.c_str(), "wb");
    if (fp == nullptr) {
        std::cerr << "Failed to open output DDS: " << output_path << "\n";
        return false;
    }

    nvtt::OutputOptions output;
    output.setFileHandle(fp);
    output.setContainer(nvtt::Container_DDS10);

    nvtt::Context context(use_cuda);
    context.enableCudaAcceleration(use_cuda);
    output.setOutputHeader(true);
    if (!context.outputHeader(nvtt::TextureType_2D, width, height, 1, 1, false, compression, output)) {
        std::cerr << "NVTT failed to write DDS header\n";
        std::fclose(fp);
        return false;
    }

    nvtt::RefImage ref;
    ref.data = rgb.data();
    ref.width = width;
    ref.height = height;
    ref.depth = 1;
    ref.num_channels = 3;
    ref.channel_swizzle[0] = nvtt::Red;
    ref.channel_swizzle[1] = nvtt::Green;
    ref.channel_swizzle[2] = nvtt::Blue;
    ref.channel_swizzle[3] = nvtt::One;
    ref.channel_interleave = true;

    const nvtt::ValueType value_type = dtype == "f16" ? nvtt::FLOAT16 : nvtt::FLOAT32;
    nvtt::CPUInputBuffer input(&ref, value_type, 1, 4, 4);
    const std::size_t block_count =
        static_cast<std::size_t>((width + 3) / 4) * static_cast<std::size_t>((height + 3) / 4);
    const bool slow_mode = quality_arg == "production" || quality_arg == "highest";
    const bool fast_mode = quality_arg == "fastest";
	    const std::size_t bytes_per_block = (bc_format == nvtt::Format_BC1 || bc_format == nvtt::Format_BC4) ? 8 : 16;
	    std::vector<std::uint8_t> payload(block_count * bytes_per_block);
	    if (bc_format == nvtt::Format_BC1) {
	        nvtt::nvtt_encode_bc1(input, fast_mode, payload.data(), use_cuda, false);
	    } else if (bc_format == nvtt::Format_BC2) {
	        nvtt::nvtt_encode_bc2(input, fast_mode, payload.data(), use_cuda, false);
	    } else if (bc_format == nvtt::Format_BC3) {
	        nvtt::nvtt_encode_bc3(input, fast_mode, payload.data(), use_cuda, false);
	    } else if (bc_format == nvtt::Format_BC4) {
	        nvtt::nvtt_encode_bc4(input, slow_mode, payload.data(), use_cuda, false);
	    } else if (bc_format == nvtt::Format_BC5) {
	        nvtt::nvtt_encode_bc5(input, slow_mode, payload.data(), use_cuda, false);
	    } else if (bc_format == nvtt::Format_BC7) {
	        nvtt::nvtt_encode_bc7(input, slow_mode, false, payload.data(), use_cuda, false);
	    } else {
        nvtt::nvtt_encode_bc6h(input, slow_mode, bc_format == nvtt::Format_BC6S, payload.data(), use_cuda, false);
    }
    if (std::fwrite(payload.data(), 1, payload.size(), fp) != payload.size()) {
        std::cerr << "Failed to write BC payload\n";
        std::fclose(fp);
        return false;
    }
    std::fclose(fp);
    return true;
}

bool decode(int argc, char** argv) {
    if (argc != 5) {
        usage();
        return false;
    }

    const std::string input_path = argv[2];
    const std::string signed_arg = argv[3];
    const std::string output_path = argv[4];
    const bool expect_signed = signed_arg == "signed";
    if (!expect_signed && signed_arg != "unsigned") {
        std::cerr << "Decode mode must be signed or unsigned\n";
        return false;
    }

    nvtt::SurfaceSet set;
    if (!set.loadDDS(input_path.c_str(), false)) {
        std::cerr << "Failed to load DDS: " << input_path << "\n";
        return false;
    }

    nvtt::Surface surface;
    set.GetSurface(0, 0, surface, expect_signed);
    const int width = surface.width();
    const int height = surface.height();
    const int depth = surface.depth();
    if (width <= 0 || height <= 0 || depth != 1) {
        std::cerr << "Decoded surface has unsupported dimensions: "
                  << width << "x" << height << "x" << depth << "\n";
        return false;
    }

    const float* r = surface.channel(0);
    const float* g = surface.channel(1);
    const float* b = surface.channel(2);
    const std::size_t pixel_count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    std::vector<float> rgb(pixel_count * 3);
    for (std::size_t i = 0; i < pixel_count; ++i) {
        rgb[i * 3 + 0] = r[i];
        rgb[i * 3 + 1] = g[i];
        rgb[i * 3 + 2] = b[i];
    }

    return write_file(output_path, rgb.data(), rgb.size() * sizeof(float));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        usage();
        return 2;
    }

    const std::string command = argv[1];
    if (command == "encode") {
        return encode(argc, argv) ? 0 : 1;
    }
    if (command == "decode") {
        return decode(argc, argv) ? 0 : 1;
    }

    usage();
    return 2;
}

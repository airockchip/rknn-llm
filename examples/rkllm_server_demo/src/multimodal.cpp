// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#include "multimodal.h"
#include "qwen3_asr.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb_image.h"
#include "pocketfft_hdronly.h"
#include "rknn_api.h"

namespace rkllm_server {

namespace {

std::string lower_copy(const std::string& value) {
    std::string result = value;
    std::transform(result.begin(), result.end(), result.begin(),
                   [](unsigned char ch) {
                       return static_cast<char>(std::tolower(ch));
                   });
    return result;
}

std::string directory_of(const std::string& path) {
    const std::size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? "." : path.substr(0, slash);
}

std::string join_path(const std::string& directory,
                      const std::string& name) {
    if (directory.empty() || directory == ".") return name;
    const char last = directory[directory.size() - 1];
    return directory + (last == '/' || last == '\\' ? "" : "/") + name;
}

bool file_readable(const std::string& path) {
    std::ifstream input(path.c_str(), std::ios::binary);
    return static_cast<bool>(input);
}

int base64_value(char ch) {
    if (ch >= 'A' && ch <= 'Z') return ch - 'A';
    if (ch >= 'a' && ch <= 'z') return ch - 'a' + 26;
    if (ch >= '0' && ch <= '9') return ch - '0' + 52;
    if (ch == '+') return 62;
    if (ch == '/') return 63;
    return -1;
}

bool base64_decode(const std::string& input, std::string* output,
                   std::string* error) {
    output->clear();
    output->reserve(input.size() * 3 / 4);
    std::uint32_t accumulator = 0;
    int bits = 0;
    std::size_t useful = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        const char ch = input[i];
        if (ch == '=') break;
        if (ch == '\r' || ch == '\n' || ch == ' ' || ch == '\t') continue;
        const int value = base64_value(ch);
        if (value < 0) {
            *error = "invalid base64 data";
            return false;
        }
        ++useful;
        accumulator = (accumulator << 6) |
                      static_cast<std::uint32_t>(value);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            output->push_back(
                static_cast<char>((accumulator >> bits) & 0xffu));
        }
        accumulator = bits == 0 ? 0u : accumulator & ((1u << bits) - 1u);
    }
    if (useful == 0) {
        *error = "base64 data is empty";
        return false;
    }
    return true;
}

void rgb_resize_nhwc(
    const unsigned char* rgb, int src_width, int src_height,
    int dst_width, int dst_height, std::vector<unsigned char>* out) {
    out->resize(static_cast<std::size_t>(dst_width) *
                static_cast<std::size_t>(dst_height) * 3u);
    const float scale_x =
        static_cast<float>(src_width) / static_cast<float>(dst_width);
    const float scale_y =
        static_cast<float>(src_height) / static_cast<float>(dst_height);
    for (int y = 0; y < dst_height; ++y) {
        const float sy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        const int y0 = std::max(0, static_cast<int>(std::floor(sy)));
        const int y1 = std::min(src_height - 1, y0 + 1);
        const float wy = std::max(0.0f, sy - static_cast<float>(y0));
        for (int x = 0; x < dst_width; ++x) {
            const float sx =
                (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            const int x0 = std::max(0, static_cast<int>(std::floor(sx)));
            const int x1 = std::min(src_width - 1, x0 + 1);
            const float wx = std::max(0.0f, sx - static_cast<float>(x0));
            for (int c = 0; c < 3; ++c) {
                const float p00 =
                    rgb[(static_cast<std::size_t>(y0) * src_width + x0) * 3 + c];
                const float p10 =
                    rgb[(static_cast<std::size_t>(y0) * src_width + x1) * 3 + c];
                const float p01 =
                    rgb[(static_cast<std::size_t>(y1) * src_width + x0) * 3 + c];
                const float p11 =
                    rgb[(static_cast<std::size_t>(y1) * src_width + x1) * 3 + c];
                const float top = p00 * (1.0f - wx) + p10 * wx;
                const float bottom = p01 * (1.0f - wx) + p11 * wx;
                const float value = top * (1.0f - wy) + bottom * wy;
                (*out)[(static_cast<std::size_t>(y) * dst_width + x) * 3 +
                       static_cast<std::size_t>(c)] =
                    static_cast<unsigned char>(
                        std::max(0.0f, std::min(255.0f, value + 0.5f)));
            }
        }
    }
}

std::uint16_t read_le16(const std::string& data, std::size_t offset) {
    return static_cast<std::uint16_t>(
        static_cast<unsigned char>(data[offset]) |
        (static_cast<std::uint16_t>(
             static_cast<unsigned char>(data[offset + 1])) << 8));
}

std::uint32_t read_le32(const std::string& data, std::size_t offset) {
    return static_cast<std::uint32_t>(
        static_cast<unsigned char>(data[offset]) |
        (static_cast<std::uint32_t>(
             static_cast<unsigned char>(data[offset + 1])) << 8) |
        (static_cast<std::uint32_t>(
             static_cast<unsigned char>(data[offset + 2])) << 16) |
        (static_cast<std::uint32_t>(
             static_cast<unsigned char>(data[offset + 3])) << 24));
}

bool decode_wav(const std::string& data, std::vector<float>* samples,
                std::string* error) {
    if (data.size() < 44 || data.compare(0, 4, "RIFF") != 0 ||
        data.compare(8, 4, "WAVE") != 0) {
        *error = "audio must be a RIFF/WAVE file";
        return false;
    }
    std::uint16_t channels = 0;
    std::uint32_t sample_rate = 0;
    std::uint16_t bits = 0;
    std::uint16_t format = 0;
    std::size_t offset = 12;
    std::size_t pcm_offset = 0;
    std::size_t pcm_size = 0;
    while (offset + 8 <= data.size()) {
        const std::string chunk = data.substr(offset, 4);
        const std::uint32_t size = read_le32(data, offset + 4);
        offset += 8;
        if (offset + size > data.size()) {
            *error = "truncated WAVE chunk";
            return false;
        }
        if (chunk == "fmt " && size >= 16) {
            format = read_le16(data, offset);
            channels = read_le16(data, offset + 2);
            sample_rate = read_le32(data, offset + 4);
            bits = read_le16(data, offset + 14);
        } else if (chunk == "data") {
            pcm_offset = offset;
            pcm_size = size;
        }
        offset += size + (size & 1u);
    }
    if (channels == 0 || sample_rate == 0 || pcm_offset == 0 ||
        pcm_size == 0) {
        *error = "WAVE file is missing fmt or data";
        return false;
    }
    if (format != 1 && format != 3) {
        *error = "only PCM or IEEE-float WAVE is supported";
        return false;
    }
    const int bytes_per_sample = bits / 8;
    if (bytes_per_sample <= 0) {
        *error = "unsupported WAVE sample size";
        return false;
    }
    const std::size_t frame_size =
        static_cast<std::size_t>(channels) * bytes_per_sample;
    const std::size_t frames = pcm_size / frame_size;
    std::vector<float> mono(frames, 0.0f);
    for (std::size_t i = 0; i < frames; ++i) {
        float sum = 0.0f;
        for (std::uint16_t c = 0; c < channels; ++c) {
            const std::size_t p = pcm_offset + i * frame_size +
                                  static_cast<std::size_t>(c) * bytes_per_sample;
            float value = 0.0f;
            if (format == 3 && bits == 32) {
                float f = 0.0f;
                std::memcpy(&f, data.data() + p, sizeof(float));
                value = f;
            } else if (bits == 8) {
                value = (static_cast<int>(
                    static_cast<unsigned char>(data[p])) - 128) / 128.0f;
            } else if (bits == 16) {
                const std::int16_t v = static_cast<std::int16_t>(
                    read_le16(data, p));
                value = static_cast<float>(v) / 32768.0f;
            } else if (bits == 24) {
                std::int32_t v =
                    static_cast<unsigned char>(data[p]) |
                    (static_cast<std::int32_t>(
                         static_cast<unsigned char>(data[p + 1])) << 8) |
                    (static_cast<std::int32_t>(
                         static_cast<unsigned char>(data[p + 2])) << 16);
                if (v & 0x800000) v |= ~0xffffff;
                value = static_cast<float>(v) / 8388608.0f;
            } else if (bits == 32) {
                const std::int32_t v = static_cast<std::int32_t>(
                    read_le32(data, p));
                value = static_cast<float>(
                    static_cast<double>(v) / 2147483648.0);
            } else {
                *error = "unsupported WAVE bit depth";
                return false;
            }
            sum += value;
        }
        mono[i] = sum / static_cast<float>(channels);
    }

    const int target_rate = 16000;
    if (static_cast<int>(sample_rate) == target_rate) {
        *samples = mono;
        return true;
    }
    const std::size_t target_frames = static_cast<std::size_t>(
        std::ceil(static_cast<double>(mono.size()) * target_rate /
                  static_cast<double>(sample_rate)));
    samples->resize(target_frames);
    for (std::size_t i = 0; i < target_frames; ++i) {
        const double source =
            static_cast<double>(i) * sample_rate / target_rate;
        const std::size_t left = static_cast<std::size_t>(source);
        const std::size_t right = std::min(left + 1, mono.size() - 1);
        const float fraction =
            static_cast<float>(source - static_cast<double>(left));
        (*samples)[i] =
            mono[left] * (1.0f - fraction) + mono[right] * fraction;
    }
    return true;
}

void build_mel_filters(float* fb, int n_freqs, int n_mels,
                       float f_min, float f_max, int sample_rate,
                       int fft_length) {
    const float bin_hz = static_cast<float>(sample_rate) / fft_length;
    const float m_min = 2595.0f * std::log10(1.0f + f_min / 700.0f);
    const float m_max = 2595.0f * std::log10(1.0f + f_max / 700.0f);
    std::vector<float> points(n_mels + 2);
    for (int i = 0; i < n_mels + 2; ++i) {
        const float m =
            m_min + (m_max - m_min) * i / static_cast<float>(n_mels + 1);
        points[i] = 700.0f * (std::pow(10.0f, m / 2595.0f) - 1.0f);
    }
    for (int k = 0; k < n_freqs; ++k) {
        const float freq = k * bin_hz;
        for (int m = 0; m < n_mels; ++m) {
            const float down = (freq - points[m]) /
                               (points[m + 1] - points[m]);
            const float up = (points[m + 2] - freq) /
                             (points[m + 2] - points[m + 1]);
            fb[k * n_mels + m] = std::max(0.0f, std::min(down, up));
        }
    }
}

bool gemma_audio_features(const std::vector<float>& audio, int n_mels,
                          int max_frames, std::vector<float>* features,
                          std::vector<float>* mask, int* actual_frames,
                          std::string* error) {
    const int frame_length = 320;
    const int hop_length = 160;
    const int fft_length = 512;
    const int n_freqs = fft_length / 2 + 1;
    const int left_pad = frame_length / 2;
    const int valid = audio.empty() ? 0 :
        static_cast<int>((audio.size() + left_pad - frame_length +
                          hop_length - 1) / hop_length);
    *actual_frames = std::min(max_frames, std::max(0, valid));
    if (*actual_frames == 0) {
        *error = "audio is too short";
        return false;
    }
    std::vector<float> padded(audio.size() + left_pad + hop_length, 0.0f);
    std::copy(audio.begin(), audio.end(), padded.begin() + left_pad);
    std::vector<float> mel(static_cast<std::size_t>(n_freqs) * n_mels);
    build_mel_filters(mel.data(), n_freqs, n_mels, 0.0f, 8000.0f,
                      16000, fft_length);
    std::vector<float> window(frame_length);
    for (int i = 0; i < frame_length; ++i) {
        window[i] = 0.5f -
            0.5f * std::cos(2.0f * 3.14159265358979323846f * i /
                            frame_length);
    }
    std::vector<float> input(fft_length, 0.0f);
    std::vector<std::complex<float> > output(n_freqs);
    pocketfft::shape_t shape = {static_cast<std::size_t>(fft_length)};
    pocketfft::stride_t stride_in = {sizeof(float)};
    pocketfft::stride_t stride_out = {sizeof(std::complex<float>)};
    features->assign(static_cast<std::size_t>(max_frames) * n_mels, 0.0f);
    mask->assign(max_frames, 0.0f);
    for (int frame = 0; frame < *actual_frames; ++frame) {
        const std::size_t start = static_cast<std::size_t>(frame) * hop_length;
        for (int i = 0; i < frame_length; ++i) {
            input[i] = padded[start + i] * window[i];
        }
        std::fill(input.begin() + frame_length, input.end(), 0.0f);
        pocketfft::r2c(shape, stride_in, stride_out, 0, true,
                       input.data(), output.data(), 1.0f);
        for (int m = 0; m < n_mels; ++m) {
            float sum = 0.0f;
            for (int k = 0; k < n_freqs; ++k) {
                sum += std::abs(output[k]) * mel[k * n_mels + m];
            }
            (*features)[static_cast<std::size_t>(frame) * n_mels + m] =
                std::log(sum + 1e-3f);
        }
        (*mask)[frame] = 1.0f;
    }
    return true;
}

std::uint16_t float_to_half(float f) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    int exponent = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
    std::uint32_t mantissa = bits & 0x7fffffu;
    if (exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (exponent <= 0) {
        if (exponent < -10) return static_cast<std::uint16_t>(sign);
        mantissa |= 0x800000u;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - exponent);
        const std::uint32_t half = mantissa >> shift;
        const std::uint32_t remainder = mantissa & ((1u << shift) - 1u);
        const std::uint32_t round =
            remainder > (1u << (shift - 1)) ||
            (remainder == (1u << (shift - 1)) && (half & 1u));
        return static_cast<std::uint16_t>(sign | (half + round));
    }
    const std::uint32_t half = mantissa >> 13;
    const std::uint32_t remainder = mantissa & 0x1fffu;
    const std::uint32_t round =
        remainder > 0x1000u ||
        (remainder == 0x1000u && (half & 1u));
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(exponent) << 10) |
        (half + round));
}

}  // namespace

MultimodalFeatures::MultimodalFeatures()
    : image_tokens(0),
      image_count(0),
      image_width(0),
      image_height(0),
      audio_tokens(0),
      audio_count(0),
      input_tokens(0),
      uses_embedding_input(false) {}

bool MultimodalFeatures::has_image() const {
    return image_tokens > 0 && !image_embedding.empty();
}

bool MultimodalFeatures::has_audio() const {
    return audio_tokens > 0 && !audio_embedding.empty();
}

bool MultimodalFeatures::has_embedding_input() const {
    return uses_embedding_input && input_tokens > 0 &&
           !input_embedding.empty();
}

bool decode_data_uri(const std::string& uri, std::string* bytes,
                     std::string* mime, std::string* error) {
    if (uri.compare(0, 5, "data:") == 0) {
        const std::size_t comma = uri.find(',');
        if (comma == std::string::npos) {
            *error = "invalid data URI";
            return false;
        }
        const std::string metadata = uri.substr(5, comma - 5);
        if (metadata.find(";base64") == std::string::npos) {
            *error = "only base64 data URIs are supported";
            return false;
        }
        *mime = metadata.substr(0, metadata.find(';'));
        return base64_decode(uri.substr(comma + 1), bytes, error);
    }
    if (uri.compare(0, 7, "file://") == 0) {
        *mime = "application/octet-stream";
        return read_binary_file(uri.substr(7), bytes, error);
    }
    if (uri.find("://") == std::string::npos) {
        *mime = "application/octet-stream";
        return read_binary_file(uri, bytes, error);
    }
    *error = "remote URL input is not supported; use a data URI or file path";
    return false;
}

bool read_binary_file(const std::string& path, std::string* bytes,
                      std::string* error) {
    std::ifstream input(path.c_str(), std::ios::binary);
    if (!input) {
        *error = "cannot open file: " + path;
        return false;
    }
    std::ostringstream content;
    content << input.rdbuf();
    *bytes = content.str();
    return true;
}

struct MultimodalEncoder::Impl {
    Config config;
    rknn_context vision;
    rknn_context audio;
    int vision_width;
    int vision_height;
    int vision_tokens;
    int vision_embed;
    int vision_outputs;
    int audio_frames;
    int audio_mels;
    int audio_tokens;
    int audio_embed;
    int audio_inputs;
    int audio_outputs;
    bool qwen3_asr;
    int qwen3_asr_batch;
    int qwen3_asr_window;
    bool qwen3_asr_nchw;
    std::vector<float> qwen3_asr_filters;
    Qwen3AsrEmbeddingTable qwen3_asr_embedding;

    explicit Impl(const Config& value)
        : config(value),
          vision(0),
          audio(0),
          vision_width(0),
          vision_height(0),
          vision_tokens(0),
          vision_embed(0),
          vision_outputs(0),
          audio_frames(0),
          audio_mels(0),
          audio_tokens(0),
          audio_embed(0),
          audio_inputs(0),
          audio_outputs(0),
          qwen3_asr(false),
          qwen3_asr_batch(0),
          qwen3_asr_window(0),
          qwen3_asr_nchw(false) {}

    ~Impl() {
        if (vision) rknn_destroy(vision);
        if (audio) rknn_destroy(audio);
    }

    bool init_vision(std::string* error) {
        if (config.vision_model_path.empty()) return true;
        if (rknn_init(&vision, const_cast<char*>(
                config.vision_model_path.c_str()), 0, 0, NULL) != RKNN_SUCC) {
            *error = "failed to load vision RKNN model: " +
                     config.vision_model_path;
            return false;
        }
        const rknn_core_mask vision_core_mask =
            static_cast<rknn_core_mask>(config.vision_cpu_mask);
        if (config.vision_cpu_mask != 0 &&
            rknn_set_core_mask(vision, vision_core_mask) != RKNN_SUCC) {
            *error = "--core-mask2 is not supported by this vision model/platform";
            return false;
        }
        rknn_input_output_num io;
        if (rknn_query(vision, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)) !=
            RKNN_SUCC) {
            *error = "failed to query vision model IO";
            return false;
        }
        if (io.n_input != 1 || io.n_output == 0) {
            *error = "vision encoder must have one RGB image input and at least one output";
            return false;
        }
        vision_outputs = io.n_output;
        rknn_tensor_attr input;
        std::memset(&input, 0, sizeof(input));
        input.index = 0;
        if (rknn_query(vision, RKNN_QUERY_INPUT_ATTR, &input,
                       sizeof(input)) != RKNN_SUCC) {
            *error = "failed to query vision input";
            return false;
        }
        if (input.n_dims != 4 || input.dims[0] != 1 ||
            (input.fmt != RKNN_TENSOR_NCHW && input.fmt != RKNN_TENSOR_NHWC) ||
            (input.fmt == RKNN_TENSOR_NCHW ? input.dims[1] : input.dims[3]) != 3) {
            *error = "vision encoder input must be a fixed NCHW/NHWC RGB image with batch=1";
            return false;
        }
        if (input.fmt == RKNN_TENSOR_NCHW) {
            vision_height = input.dims[2];
            vision_width = input.dims[3];
        } else {
            vision_height = input.dims[1];
            vision_width = input.dims[2];
        }
        if (vision_width <= 0 || vision_height <= 0 ||
            (config.image_width > 0 && config.image_width != vision_width) ||
            (config.image_height > 0 && config.image_height != vision_height)) {
            std::ostringstream message;
            message << "vision encoder expects " << vision_width << 'x' << vision_height
                    << "; omit --img-width/--img-height or use those exact dimensions";
            *error = message.str();
            return false;
        }

        rknn_tensor_attr output;
        std::memset(&output, 0, sizeof(output));
        output.index = 0;
        if (rknn_query(vision, RKNN_QUERY_OUTPUT_ATTR, &output,
                       sizeof(output)) != RKNN_SUCC) {
            *error = "failed to query vision output";
            return false;
        }
        if (output.n_dims == 0 || output.n_dims > RKNN_MAX_DIMS) {
            *error = "invalid vision output dimensions";
            return false;
        }
        int last = output.n_dims - 1;
        while (last > 0 && output.dims[last] <= 1) --last;
        vision_embed = output.dims[last];
        if (vision_embed <= 0 || output.n_elems == 0 ||
            output.n_elems % vision_embed != 0) {
            *error = "invalid vision token embedding shape";
            return false;
        }
        vision_tokens = output.n_elems / vision_embed;
        if (vision_tokens <= 0 || vision_embed <= 0) {
            *error = "cannot infer vision token embedding shape";
            return false;
        }
        for (int i = 1; i < vision_outputs; ++i) {
            rknn_tensor_attr extra;
            std::memset(&extra, 0, sizeof(extra));
            extra.index = i;
            if (rknn_query(vision, RKNN_QUERY_OUTPUT_ATTR, &extra, sizeof(extra)) != RKNN_SUCC ||
                extra.n_dims != output.n_dims || extra.n_elems != output.n_elems ||
                !std::equal(output.dims, output.dims + output.n_dims, extra.dims)) {
                *error = "vision encoder outputs must have matching embedding shapes";
                return false;
            }
        }
        return true;
    }

    bool init_audio(std::string* error) {
        if (config.audio_model_path.empty()) return true;
        if (rknn_init(&audio, const_cast<char*>(
                config.audio_model_path.c_str()), 0, 0, NULL) != RKNN_SUCC) {
            *error = "failed to load audio RKNN model: " +
                     config.audio_model_path;
            return false;
        }
        const rknn_core_mask audio_core_mask =
            static_cast<rknn_core_mask>(config.audio_cpu_mask);
        if (config.audio_cpu_mask != 0 &&
            rknn_set_core_mask(audio, audio_core_mask) != RKNN_SUCC) {
            *error = "--core-mask3 is not supported by this audio model/platform";
            return false;
        }
        rknn_input_output_num io;
        if (rknn_query(audio, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)) !=
            RKNN_SUCC) {
            *error = "failed to query audio model IO";
            return false;
        }
        if (io.n_input == 0 || io.n_output == 0) {
            *error = "audio encoder has no input or output";
            return false;
        }
        audio_inputs = io.n_input;
        audio_outputs = io.n_output;
        rknn_tensor_attr input;
        std::memset(&input, 0, sizeof(input));
        input.index = 0;
        if (rknn_query(audio, RKNN_QUERY_INPUT_ATTR, &input,
                       sizeof(input)) != RKNN_SUCC) {
            *error = "failed to query audio input";
            return false;
        }
        if (input.n_dims < 3 || input.n_dims > RKNN_MAX_DIMS) {
            *error = "unsupported audio encoder input dimensions";
            return false;
        }
        audio_frames = input.dims[1];
        audio_mels = input.dims[2];
        const std::string lower_model =
            lower_copy(config.audio_model_path);
        const bool looks_qwen3_asr =
            lower_model.find("qwen3-asr") != std::string::npos ||
            lower_model.find("qwen3_asr") != std::string::npos ||
            lower_model.find("qwen3asr") != std::string::npos ||
            (input.n_dims == 4 && input.dims[0] > 1 &&
             ((input.dims[1] == 1 && input.dims[2] == 128) ||
              (input.dims[3] == 1 && input.dims[1] == 128)));
        if (config.audio_backend == "qwen3-asr") {
            qwen3_asr = true;
        } else if (config.audio_backend == "gemma4") {
            qwen3_asr = false;
        } else {
            qwen3_asr = looks_qwen3_asr;
        }
        rknn_tensor_attr output;
        std::memset(&output, 0, sizeof(output));
        output.index = 0;
        if (rknn_query(audio, RKNN_QUERY_OUTPUT_ATTR, &output,
                       sizeof(output)) != RKNN_SUCC) {
            *error = "failed to query audio output";
            return false;
        }
        if (output.n_dims == 0 || output.n_dims > RKNN_MAX_DIMS) {
            *error = "invalid audio output dimensions";
            return false;
        }
        int last = output.n_dims - 1;
        while (last > 0 && output.dims[last] <= 1) --last;
        audio_embed = output.dims[last];
        if (audio_embed <= 0 || output.n_elems == 0 ||
            output.n_elems % audio_embed != 0) {
            *error = "invalid audio token embedding shape";
            return false;
        }
        audio_tokens = output.n_elems / audio_embed;
        if (audio_frames <= 0 || audio_mels <= 0 ||
            audio_tokens <= 0 || audio_embed <= 0) {
            *error = "cannot infer audio model shape";
            return false;
        }
        if (qwen3_asr) {
            if (config.audio_start != "<|audio>" || config.audio_end != "<audio|>" ||
                config.audio_content != "<|audio|>") {
                *error = "qwen3-asr uses fixed audio embeddings; audio label overrides are not supported";
                return false;
            }
            qwen3_asr_nchw =
                input.n_dims == 4 && input.dims[0] > 0 &&
                input.dims[1] == 1 && input.dims[2] > 1 &&
                input.dims[3] > 1;
            const bool qwen3_asr_nhwc =
                input.n_dims == 4 && input.dims[0] > 0 &&
                input.dims[1] > 1 && input.dims[2] > 1 &&
                input.dims[3] == 1;
            if (audio_inputs != 1 || (!qwen3_asr_nchw && !qwen3_asr_nhwc)) {
                std::ostringstream message;
                message << "unsupported Qwen3-ASR audio encoder shape: "
                        << "inputs=" << audio_inputs
                        << " dims=" << input.n_dims
                        << " shape=[" << input.dims[0] << ','
                        << input.dims[1] << ',' << input.dims[2] << ','
                        << input.dims[3] << ']';
                *error = message.str();
                return false;
            }
            qwen3_asr_batch = input.dims[0];
            audio_mels = qwen3_asr_nchw ? input.dims[2] : input.dims[1];
            qwen3_asr_window =
                qwen3_asr_nchw ? input.dims[3] : input.dims[2];
            audio_frames = 1;

            std::string filter_path = config.asr_mel_filter_path;
            if (filter_path.empty()) {
                const std::string model_dir =
                    directory_of(config.audio_model_path);
                const char* candidates[] = {
                    "Qwen3-ASR-0.6B-mel_128_filters.txt",
                    "mel_128_filters.txt"
                };
                for (std::size_t i = 0;
                     i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
                    const std::string candidate =
                        join_path(model_dir, candidates[i]);
                    if (file_readable(candidate)) {
                        filter_path = candidate;
                        break;
                    }
                }
            }
            if (filter_path.empty()) {
                *error = "Qwen3-ASR Mel filter not found; use "
                         "--asr-mel-filter";
                return false;
            }
            if (!qwen3_asr_read_mel_filters(
                    filter_path, audio_mels, 201,
                    &qwen3_asr_filters, error)) {
                return false;
            }

            std::string embed_path = config.asr_embed_path;
            if (embed_path.empty()) {
                const std::string model_dir =
                    directory_of(config.audio_model_path);
                const char* candidates[] = {
                    "Qwen3-ASR-0.6B.embed.bin",
                    "model.embed.bin",
                    "embed.bin"
                };
                for (std::size_t i = 0;
                     i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
                    const std::string candidate =
                        join_path(model_dir, candidates[i]);
                    if (file_readable(candidate)) {
                        embed_path = candidate;
                        break;
                    }
                }
            }
            if (embed_path.empty() ||
                !qwen3_asr_embedding.load(embed_path, error)) {
                if (error->empty()) {
                    *error = "Qwen3-ASR embedding table not found; use "
                             "--asr-embed";
                }
                return false;
            }
            if (qwen3_asr_embedding.hidden_size !=
                static_cast<std::uint32_t>(audio_embed)) {
                *error = "Qwen3-ASR embedding table hidden size does not "
                         "match the audio encoder output";
                return false;
            }
        } else if (!config.asr_embed_path.empty() || !config.asr_mel_filter_path.empty()) {
            *error = "--asr-embed and --asr-mel-filter require the qwen3-asr backend";
            return false;
        }
        return true;
    }

    bool run_vision(const std::string& bytes, MultimodalFeatures* features,
                    std::string* error) {
        int width = 0;
        int height = 0;
        int channels = 0;
        unsigned char* image = stbi_load_from_memory(
            reinterpret_cast<const stbi_uc*>(bytes.data()),
            static_cast<int>(bytes.size()), &width, &height, &channels, 3);
        if (!image) {
            *error = std::string("cannot decode image: ") +
                     (stbi_failure_reason() ? stbi_failure_reason() : "unknown");
            return false;
        }

        const int side = std::max(width, height);
        const int margin_x = (side - width) / 2;
        const int margin_y = (side - height) / 2;
        std::vector<unsigned char> square(
            static_cast<std::size_t>(side) * side * 3, 128);
        for (int y = 0; y < height; ++y) {
            std::memcpy(
                square.data() +
                    (static_cast<std::size_t>(y + margin_y) * side +
                     margin_x) * 3,
                image + static_cast<std::size_t>(y) * width * 3,
                static_cast<std::size_t>(width) * 3);
        }
        stbi_image_free(image);

        std::vector<unsigned char> input;
        rgb_resize_nhwc(square.data(), side, side, vision_width,
                        vision_height, &input);
        rknn_input rk_input;
        std::memset(&rk_input, 0, sizeof(rk_input));
        rk_input.index = 0;
        rk_input.type = RKNN_TENSOR_UINT8;
        rk_input.fmt = RKNN_TENSOR_NHWC;
        rk_input.size = input.size();
        rk_input.buf = input.data();
        if (rknn_inputs_set(vision, 1, &rk_input) != RKNN_SUCC ||
            rknn_run(vision, NULL) != RKNN_SUCC) {
            *error = "vision RKNN inference failed";
            return false;
        }
        std::vector<rknn_output> outputs(vision_outputs);
        std::memset(outputs.data(), 0,
                    sizeof(rknn_output) * outputs.size());
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            outputs[i].want_float = 1;
        }
        if (rknn_outputs_get(vision, vision_outputs, outputs.data(), NULL) !=
            RKNN_SUCC) {
            *error = "cannot read vision RKNN outputs";
            return false;
        }
        const std::size_t token_stride =
            static_cast<std::size_t>(vision_embed) * vision_outputs;
        features->image_embedding.resize(
            static_cast<std::size_t>(vision_tokens) * token_stride);
        for (int token = 0; token < vision_tokens; ++token) {
            for (int output = 0; output < vision_outputs; ++output) {
                const float* source =
                    static_cast<const float*>(outputs[output].buf) +
                    static_cast<std::size_t>(token) * vision_embed;
                std::copy(source, source + vision_embed,
                    features->image_embedding.begin() +
                        static_cast<std::size_t>(token) * token_stride +
                        static_cast<std::size_t>(output) * vision_embed);
            }
        }
        rknn_outputs_release(vision, vision_outputs, outputs.data());
        features->image_tokens = static_cast<std::size_t>(vision_tokens);
        features->image_count = 1;
        features->image_width = static_cast<std::size_t>(vision_width);
        features->image_height = static_cast<std::size_t>(vision_height);
        return true;
    }

    bool run_audio(const std::string& bytes, const std::string& format,
                   MultimodalFeatures* features, std::string* error) {
        if (qwen3_asr) {
            return run_qwen3_asr(bytes, format, features, error);
        }
        if (!format.empty() && format != "wav" && format != "wave" &&
            format != "pcm") {
            *error = "audio format must be wav in this build";
            return false;
        }
        std::vector<float> samples;
        if (!decode_wav(bytes, &samples, error)) return false;
        std::vector<float> mel;
        std::vector<float> mask;
        int actual_frames = 0;
        if (!gemma_audio_features(samples, audio_mels, audio_frames,
                                  &mel, &mask, &actual_frames, error)) {
            return false;
        }
        std::vector<std::uint16_t> mel_half(mel.size());
        std::vector<std::uint16_t> mask_half(mask.size());
        for (std::size_t i = 0; i < mel.size(); ++i) {
            mel_half[i] = float_to_half(mel[i]);
        }
        for (std::size_t i = 0; i < mask.size(); ++i) {
            mask_half[i] = float_to_half(mask[i]);
        }
        rknn_input inputs[2];
        std::memset(inputs, 0, sizeof(inputs));
        inputs[0].index = 0;
        inputs[0].type = RKNN_TENSOR_FLOAT16;
        inputs[0].fmt = RKNN_TENSOR_UNDEFINED;
        inputs[0].size = mel_half.size() * sizeof(std::uint16_t);
        inputs[0].buf = mel_half.data();
        inputs[1].index = 1;
        inputs[1].type = RKNN_TENSOR_FLOAT16;
        inputs[1].fmt = RKNN_TENSOR_UNDEFINED;
        inputs[1].size = mask_half.size() * sizeof(std::uint16_t);
        inputs[1].buf = mask_half.data();
        if (audio_inputs < 2 ||
            rknn_inputs_set(audio, audio_inputs, inputs) != RKNN_SUCC ||
            rknn_run(audio, NULL) != RKNN_SUCC) {
            *error = "audio RKNN inference failed";
            return false;
        }
        std::vector<rknn_output> outputs(audio_outputs);
        std::memset(outputs.data(), 0,
                    sizeof(rknn_output) * outputs.size());
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            outputs[i].want_float = 1;
        }
        if (rknn_outputs_get(audio, audio_outputs, outputs.data(), NULL) !=
            RKNN_SUCC) {
            *error = "cannot read audio RKNN outputs";
            return false;
        }
        int valid_tokens = ((actual_frames + 1) / 2 + 1) / 2;
        valid_tokens = std::min(audio_tokens, std::max(1, valid_tokens));
        const std::size_t stride =
            static_cast<std::size_t>(audio_embed) * audio_outputs;
        features->audio_embedding.resize(
            static_cast<std::size_t>(valid_tokens) * stride);
        for (int token = 0; token < valid_tokens; ++token) {
            for (int output = 0; output < audio_outputs; ++output) {
                const float* source =
                    static_cast<const float*>(outputs[output].buf) +
                    static_cast<std::size_t>(token) * audio_embed;
                std::copy(source, source + audio_embed,
                    features->audio_embedding.begin() +
                        static_cast<std::size_t>(token) * stride +
                        static_cast<std::size_t>(output) * audio_embed);
            }
        }
        rknn_outputs_release(audio, audio_outputs, outputs.data());
        features->audio_tokens = static_cast<std::size_t>(valid_tokens);
        features->audio_count = 1;
        return true;
    }

    bool run_qwen3_asr(const std::string& bytes,
                       const std::string& format,
                       MultimodalFeatures* features,
                       std::string* error) {
        if (!format.empty() && format != "wav" && format != "wave") {
            *error = "Qwen3-ASR audio format must be wav";
            return false;
        }
        std::vector<float> samples;
        if (!decode_wav(bytes, &samples, error)) return false;

        std::vector<float> mel;
        int n_frames = 0;
        if (!qwen3_asr_mel_spectrogram(
                samples, qwen3_asr_filters, audio_mels,
                &mel, &n_frames, error)) {
            return false;
        }
        if (n_frames <= 0) {
            *error = "Qwen3-ASR produced no Mel frames";
            return false;
        }

        const int downsample_rate = 8;
        const int tokens_per_window =
            (qwen3_asr_window + downsample_rate - 1) / downsample_rate;
        const int full_window_tokens = qwen3_asr_batch * tokens_per_window;
        const int complete_windows = n_frames / qwen3_asr_window;
        const int left_frames = n_frames % qwen3_asr_window;
        const std::size_t expected_tokens =
            static_cast<std::size_t>(complete_windows) *
                tokens_per_window +
            static_cast<std::size_t>(
                (left_frames + downsample_rate - 1) / downsample_rate);
        std::vector<float> audio_embedding(
            expected_tokens * static_cast<std::size_t>(audio_embed));

        const int window_span =
            qwen3_asr_batch * qwen3_asr_window;
        std::size_t copied_tokens = 0;
        for (int chunk = 0; chunk < n_frames; chunk += window_span) {
            const int real_data_len =
                std::min(window_span, n_frames - chunk);
            int chunk_tokens = full_window_tokens;
            if (real_data_len < window_span) {
                chunk_tokens =
                    real_data_len / qwen3_asr_window *
                        tokens_per_window +
                    (real_data_len % qwen3_asr_window +
                     downsample_rate - 1) / downsample_rate;
            }
            if (copied_tokens + chunk_tokens > expected_tokens) {
                *error = "Qwen3-ASR audio token count overflow";
                return false;
            }

            std::vector<float> input(
                static_cast<std::size_t>(qwen3_asr_batch) *
                    audio_mels * qwen3_asr_window,
                0.0f);
            for (int batch = 0; batch < qwen3_asr_batch; ++batch) {
                const int source_start =
                    chunk + batch * qwen3_asr_window;
                const int batch_real_len = std::max(
                    0, std::min(qwen3_asr_window,
                                real_data_len -
                                    batch * qwen3_asr_window));
                if (batch_real_len <= 0) continue;
                for (int m = 0; m < audio_mels; ++m) {
                    float* destination =
                        input.data() +
                        static_cast<std::size_t>(batch) *
                            audio_mels * qwen3_asr_window +
                        static_cast<std::size_t>(m) * qwen3_asr_window;
                    const float* source =
                        mel.data() +
                        static_cast<std::size_t>(m) * n_frames +
                        source_start;
                    std::copy(source, source + batch_real_len, destination);
                }
            }

            rknn_input rk_input;
            std::memset(&rk_input, 0, sizeof(rk_input));
            rk_input.index = 0;
            rk_input.type = RKNN_TENSOR_FLOAT32;
            rk_input.fmt =
                qwen3_asr_nchw ? RKNN_TENSOR_NCHW : RKNN_TENSOR_NHWC;
            rk_input.size = input.size() * sizeof(float);
            rk_input.buf = input.data();
            if (rknn_inputs_set(audio, 1, &rk_input) != RKNN_SUCC ||
                rknn_run(audio, NULL) != RKNN_SUCC) {
                *error = "Qwen3-ASR audio RKNN inference failed";
                return false;
            }

            std::vector<rknn_output> outputs(audio_outputs);
            std::memset(outputs.data(), 0,
                        sizeof(rknn_output) * outputs.size());
            for (std::size_t i = 0; i < outputs.size(); ++i) {
                outputs[i].want_float = 1;
            }
            if (rknn_outputs_get(
                    audio, audio_outputs, outputs.data(), NULL) !=
                RKNN_SUCC) {
                *error = "cannot read Qwen3-ASR audio RKNN output";
                return false;
            }
            const std::size_t required =
                static_cast<std::size_t>(chunk_tokens) * audio_embed;
            if (static_cast<std::size_t>(outputs[0].size) <
                required * sizeof(float)) {
                rknn_outputs_release(
                    audio, audio_outputs, outputs.data());
                *error = "Qwen3-ASR audio RKNN output is too small";
                return false;
            }
            std::copy(
                static_cast<const float*>(outputs[0].buf),
                static_cast<const float*>(outputs[0].buf) + required,
                audio_embedding.begin() +
                    static_cast<std::ptrdiff_t>(
                        copied_tokens * audio_embed));
            rknn_outputs_release(audio, audio_outputs, outputs.data());
            copied_tokens += static_cast<std::size_t>(chunk_tokens);
        }
        if (copied_tokens != expected_tokens) {
            *error = "Qwen3-ASR audio token count mismatch";
            return false;
        }

        // Qwen3-ASR needs the tokenizer embedding for its fixed chat prefix
        // and assistant postfix around the encoder output. RKLLM's generic
        // multimodal audio expansion supplies only the audio block.
        std::vector<float> full_embedding;
        std::size_t full_tokens = 0;
        if (!qwen3_asr_build_embeddings(
                qwen3_asr_embedding, audio_embedding, copied_tokens,
                &full_embedding, &full_tokens, error)) {
            return false;
        }
        features->audio_embedding.clear();
        features->audio_tokens = 0;
        features->audio_count = 0;
        features->input_embedding.swap(full_embedding);
        features->input_tokens = full_tokens;
        features->uses_embedding_input = true;
        return true;
    }
};

MultimodalEncoder::MultimodalEncoder(const Config& config)
    : impl_(new Impl(config)) {}

MultimodalEncoder::~MultimodalEncoder() {
    delete impl_;
}

bool MultimodalEncoder::initialize(std::string* error) {
    return impl_->init_vision(error) && impl_->init_audio(error);
}

bool MultimodalEncoder::vision_available() const {
    return impl_->vision != 0;
}

bool MultimodalEncoder::audio_available() const {
    return impl_->audio != 0;
}

bool MultimodalEncoder::qwen3_asr_backend() const {
    return impl_->qwen3_asr;
}

std::string MultimodalEncoder::audio_backend_name() const {
    if (!audio_available()) return "none";
    return qwen3_asr_backend() ? "qwen3-asr" : "gemma4";
}

bool MultimodalEncoder::encode_image(const std::string& bytes,
                                     MultimodalFeatures* features,
                                     std::string* error) {
    if (!vision_available()) {
        *error = "vision model is not configured (--model2/--vision-model)";
        return false;
    }
    return impl_->run_vision(bytes, features, error);
}

bool MultimodalEncoder::encode_audio(
    const std::string& bytes, const std::string& format,
    MultimodalFeatures* features, std::string* error) {
    if (!audio_available()) {
        *error = "audio model is not configured (--model3/--audio-model)";
        return false;
    }
    return impl_->run_audio(bytes, format, features, error);
}

}  // namespace rkllm_server

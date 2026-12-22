// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#include "qwen3_asr.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

#include "pocketfft_hdronly.h"

namespace rkllm_server {

namespace {

const char kEmbedMagic[8] = {'R', 'K', 'A', 'S', 'R', 'E', 'M', 'B'};
const std::uint32_t kEmbedVersion = 1;
const std::uint32_t kEmbedDtypeFloat16 = 1;

std::uint32_t read_u32(const unsigned char* p) {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}

std::uint16_t read_u16(const unsigned char* p) {
    return static_cast<std::uint16_t>(
        static_cast<std::uint16_t>(p[0]) |
        (static_cast<std::uint16_t>(p[1]) << 8));
}

float half_to_float(std::uint16_t value) {
    const std::uint32_t sign =
        static_cast<std::uint32_t>(value & 0x8000u) << 16;
    std::uint32_t exponent = (value >> 10) & 0x1fu;
    std::uint32_t mantissa = value & 0x3ffu;
    std::uint32_t bits = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int shift = 0;
            while ((mantissa & 0x400u) == 0) {
                mantissa <<= 1;
                ++shift;
            }
            mantissa &= 0x3ffu;
            const std::uint32_t exp = 127 - 15 - shift;
            bits = sign | (exp << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        exponent = exponent + 127 - 15;
        bits = sign | (exponent << 23) | (mantissa << 13);
    }
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

void reflect_pad(const std::vector<float>& input, int pad,
                 std::vector<float>* output, std::string* error) {
    if (input.empty()) {
        *error = "audio samples are empty";
        return;
    }
    if (pad > static_cast<int>(input.size())) {
        *error = "audio is too short for reflect padding";
        return;
    }
    output->resize(input.size() + static_cast<std::size_t>(pad) * 2u);
    for (int i = 0; i < pad; ++i) {
        (*output)[static_cast<std::size_t>(i)] =
            input[static_cast<std::size_t>(pad - 1 - i)];
    }
    std::copy(input.begin(), input.end(),
              output->begin() + static_cast<std::ptrdiff_t>(pad));
    for (int i = 0; i < pad; ++i) {
        (*output)[output->size() - static_cast<std::size_t>(pad) + i] =
            input[input.size() - 1 - static_cast<std::size_t>(i)];
    }
}

}  // namespace

Qwen3AsrEmbeddingTable::Qwen3AsrEmbeddingTable()
    : vocab_size(0), hidden_size(0) {}

bool Qwen3AsrEmbeddingTable::load(
    const std::string& path, std::string* error) {
    std::ifstream input(path.c_str(), std::ios::binary);
    if (!input) {
        *error = "cannot open Qwen3-ASR embedding table: " + path;
        return false;
    }
    unsigned char header[24];
    input.read(reinterpret_cast<char*>(header), sizeof(header));
    if (input.gcount() != static_cast<std::streamsize>(sizeof(header)) ||
        std::memcmp(header, kEmbedMagic, sizeof(kEmbedMagic)) != 0) {
        *error = "invalid Qwen3-ASR embedding header: " + path;
        return false;
    }
    const std::uint32_t version = read_u32(header + 8);
    vocab_size = read_u32(header + 12);
    hidden_size = read_u32(header + 16);
    const std::uint32_t dtype = read_u32(header + 20);
    if (version != kEmbedVersion || dtype != kEmbedDtypeFloat16 ||
        vocab_size == 0 || hidden_size == 0) {
        *error = "unsupported Qwen3-ASR embedding table format: " + path;
        return false;
    }
    const std::size_t count =
        static_cast<std::size_t>(vocab_size) * hidden_size;
    if (count > std::numeric_limits<std::size_t>::max() / 2u) {
        *error = "Qwen3-ASR embedding table is too large";
        return false;
    }
    std::vector<unsigned char> raw(count * 2u);
    input.read(reinterpret_cast<char*>(raw.data()), raw.size());
    if (input.gcount() != static_cast<std::streamsize>(raw.size())) {
        *error = "truncated Qwen3-ASR embedding table: " + path;
        return false;
    }
    values.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        values[i] = read_u16(raw.data() + i * 2u);
    }
    return true;
}

bool Qwen3AsrEmbeddingTable::has_token(std::int32_t token) const {
    return token >= 0 &&
           static_cast<std::uint32_t>(token) < vocab_size;
}

bool qwen3_asr_read_mel_filters(
    const std::string& path, int n_mels, int n_freqs,
    std::vector<float>* filters, std::string* error) {
    std::ifstream input(path.c_str());
    if (!input) {
        *error = "cannot open Qwen3-ASR Mel filter: " + path;
        return false;
    }
    const std::size_t count =
        static_cast<std::size_t>(n_mels) * n_freqs;
    filters->resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (!(input >> (*filters)[i])) {
            *error = "invalid or truncated Qwen3-ASR Mel filter: " + path;
            return false;
        }
    }
    return true;
}

bool qwen3_asr_mel_spectrogram(
    const std::vector<float>& samples,
    const std::vector<float>& filters,
    int n_mels,
    std::vector<float>* mel,
    int* n_frames,
    std::string* error) {
    const int n_fft = 400;
    const int hop_length = 160;
    const int n_freqs = n_fft / 2 + 1;
    if (samples.size() < static_cast<std::size_t>(n_fft)) {
        *error = "audio is shorter than the Qwen3-ASR FFT window";
        return false;
    }
    if (filters.size() !=
        static_cast<std::size_t>(n_mels) * n_freqs) {
        *error = "Qwen3-ASR Mel filter has an unexpected size";
        return false;
    }

    std::vector<float> padded;
    reflect_pad(samples, n_fft / 2, &padded, error);
    if (!error->empty()) return false;

    std::vector<float> window(n_fft);
    for (int i = 0; i < n_fft; ++i) {
        window[i] = 0.5f -
            0.5f * std::cos(2.0f * 3.14159265358979323846f * i /
                            static_cast<float>(n_fft - 1));
    }

    const int stft_frames =
        static_cast<int>(samples.size()) / hop_length + 1;
    *n_frames = std::max(0, stft_frames - 1);
    mel->assign(static_cast<std::size_t>(n_mels) * *n_frames, 0.0f);

    std::vector<float> fft_input(n_fft, 0.0f);
    std::vector<std::complex<float> > fft_output(n_freqs);
    pocketfft::shape_t shape = {static_cast<std::size_t>(n_fft)};
    pocketfft::stride_t stride_in = {sizeof(float)};
    pocketfft::stride_t stride_out = {sizeof(std::complex<float>)};
    for (int frame = 0; frame < *n_frames; ++frame) {
        const std::size_t offset =
            static_cast<std::size_t>(frame) * hop_length;
        for (int i = 0; i < n_fft; ++i) {
            fft_input[i] = padded[offset + i] * window[i];
        }
        pocketfft::r2c(shape, stride_in, stride_out, 0, true,
                       fft_input.data(), fft_output.data(), 1.0f);
        for (int m = 0; m < n_mels; ++m) {
            float value = 0.0f;
            for (int k = 0; k < n_freqs; ++k) {
                const float real = fft_output[k].real();
                const float imag = fft_output[k].imag();
                value += (real * real + imag * imag) *
                         filters[static_cast<std::size_t>(m) * n_freqs + k];
            }
            (*mel)[static_cast<std::size_t>(m) * *n_frames + frame] =
                std::log10(std::max(value, 1e-10f));
        }
    }
    if (*n_frames > 0) {
        float maximum = (*mel)[0];
        for (std::size_t i = 1; i < mel->size(); ++i) {
            maximum = std::max(maximum, (*mel)[i]);
        }
        const float floor = maximum - 8.0f;
        for (std::size_t i = 0; i < mel->size(); ++i) {
            (*mel)[i] = (std::max((*mel)[i], floor) + 4.0f) / 4.0f;
        }
    }
    return true;
}

bool qwen3_asr_build_embeddings(
    const Qwen3AsrEmbeddingTable& table,
    const std::vector<float>& audio_embedding,
    std::size_t audio_tokens,
    std::vector<float>* output,
    std::size_t* output_tokens,
    std::string* error) {
    const std::int32_t prefix[] = {
        151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669
    };
    const std::int32_t postfix[] = {
        151670, 151645, 198, 151644, 77091, 198
    };
    const std::size_t prefix_count = sizeof(prefix) / sizeof(prefix[0]);
    const std::size_t postfix_count = sizeof(postfix) / sizeof(postfix[0]);
    if (table.hidden_size == 0 ||
        audio_embedding.size() != audio_tokens * table.hidden_size) {
        *error = "Qwen3-ASR audio embedding shape does not match table";
        return false;
    }
    *output_tokens = prefix_count + audio_tokens + postfix_count;
    output->assign(*output_tokens * table.hidden_size, 0.0f);

    std::size_t row = 0;
    for (std::size_t i = 0; i < prefix_count; ++i, ++row) {
        if (!table.has_token(prefix[i])) {
            *error = "Qwen3-ASR embedding table misses a prefix token";
            return false;
        }
        const std::size_t source =
            static_cast<std::size_t>(prefix[i]) * table.hidden_size;
        for (std::size_t j = 0; j < table.hidden_size; ++j) {
            (*output)[row * table.hidden_size + j] =
                half_to_float(table.values[source + j]);
        }
    }
    std::copy(audio_embedding.begin(), audio_embedding.end(),
              output->begin() +
                  static_cast<std::ptrdiff_t>(row * table.hidden_size));
    row += audio_tokens;
    for (std::size_t i = 0; i < postfix_count; ++i, ++row) {
        if (!table.has_token(postfix[i])) {
            *error = "Qwen3-ASR embedding table misses a postfix token";
            return false;
        }
        const std::size_t source =
            static_cast<std::size_t>(postfix[i]) * table.hidden_size;
        for (std::size_t j = 0; j < table.hidden_size; ++j) {
            (*output)[row * table.hidden_size + j] =
                half_to_float(table.values[source + j]);
        }
    }
    return true;
}

}  // namespace rkllm_server

// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#pragma once

#include "config.h"

#include <cstddef>
#include <string>
#include <vector>

namespace rkllm_server {

struct MultimodalFeatures {
    std::vector<float> image_embedding;
    // RKLLM's n_image_tokens is the token count for one image. The total
    // embedding length is image_count * image_tokens * output_stride.
    std::size_t image_tokens;
    std::size_t image_count;
    std::size_t image_width;
    std::size_t image_height;
    std::vector<float> audio_embedding;
    // RKLLM's n_audio_tokens is likewise the token count for one audio item.
    std::size_t audio_tokens;
    std::size_t audio_count;
    std::vector<float> input_embedding;
    std::size_t input_tokens;
    bool uses_embedding_input;

    MultimodalFeatures();
    bool has_image() const;
    bool has_audio() const;
    bool has_embedding_input() const;
};

bool decode_data_uri(const std::string& uri, std::string* bytes,
                     std::string* mime, std::string* error);
bool read_binary_file(const std::string& path, std::string* bytes,
                      std::string* error);

class MultimodalEncoder {
public:
    explicit MultimodalEncoder(const Config& config);
    ~MultimodalEncoder();

    bool initialize(std::string* error);
    bool vision_available() const;
    bool audio_available() const;
    bool qwen3_asr_backend() const;
    std::string audio_backend_name() const;

    bool encode_image(const std::string& bytes, MultimodalFeatures* features,
                      std::string* error);
    bool encode_audio(const std::string& bytes, const std::string& format,
                      MultimodalFeatures* features, std::string* error);

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace rkllm_server

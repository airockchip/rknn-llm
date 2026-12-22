// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rkllm_server {

struct Qwen3AsrEmbeddingTable {
    std::uint32_t vocab_size;
    std::uint32_t hidden_size;
    std::vector<std::uint16_t> values;

    Qwen3AsrEmbeddingTable();
    bool load(const std::string& path, std::string* error);
    bool has_token(std::int32_t token) const;
};

bool qwen3_asr_read_mel_filters(
    const std::string& path, int n_mels, int n_freqs,
    std::vector<float>* filters, std::string* error);

bool qwen3_asr_mel_spectrogram(
    const std::vector<float>& samples,
    const std::vector<float>& filters,
    int n_mels,
    std::vector<float>* mel,
    int* n_frames,
    std::string* error);

bool qwen3_asr_build_embeddings(
    const Qwen3AsrEmbeddingTable& table,
    const std::vector<float>& audio_embedding,
    std::size_t audio_tokens,
    std::vector<float>* output,
    std::size_t* output_tokens,
    std::string* error);

}  // namespace rkllm_server

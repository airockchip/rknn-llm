// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#pragma once

#include <cstdint>
#include <string>

namespace rkllm_server {

struct Config {
    std::string model_alias;
    std::string model_path;
    std::string lora_path;
    std::string vision_model_path;
    std::string audio_model_path;
    std::string audio_backend;
    std::string asr_embed_path;
    std::string asr_mel_filter_path;
    std::string pointer_head_path;
    std::string pointer_meta_path;
    std::string temperature_path;
    std::string tokenizer_dir;
    std::string prompt_cache_path;
    std::string chat_template;

    std::string host;
    int port;
    int max_context_len;
    int max_new_tokens;
    int n_batch;
    int threads;
    std::uint32_t cpu_mask;
    // RKNN core masks. 0 is RKNN_NPU_CORE_AUTO.
    std::uint32_t vision_cpu_mask;
    std::uint32_t audio_cpu_mask;
    int n_session;
    int queue_size;
    int request_timeout;
    int log_level;
    int realtime_idle_timeout;
    int realtime_max_chunk_bytes;
    int realtime_max_chunks;
    int checkpoint_start_pos;
    int checkpoint_interval;
    int checkpoint_max_count;
    bool checkpoint_tail_overwrite;

    float temperature;
    float top_p;
    int top_k;
    float repeat_penalty;
    float presence_penalty;
    float frequency_penalty;

    std::string image_start;
    std::string image_end;
    std::string image_content;
    std::string audio_start;
    std::string audio_end;
    std::string audio_content;
    int image_width;
    int image_height;

    bool systemone_enabled;
    bool systemone_preload;
    bool metrics_enabled;
    bool debug_api;
    bool realtime_enabled;

    std::string target_platform;
    std::string build_type;

    Config();
};

void print_usage(const char* argv0);
bool parse_args(int argc, char** argv, Config* config, std::string* error);
bool validate_files(const Config& config, std::string* error);

}  // namespace rkllm_server

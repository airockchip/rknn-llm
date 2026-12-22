// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#pragma once

#include "config.h"
#include "multimodal.h"
#include "rkllm_capabilities.h"

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "rkllm.h"

namespace rkllm_server {

struct GenerationResult {
    bool ok;
    std::string text;
    std::string error;
    // SDK counters describe compute. The API reports the full prompt and
    // sampled tokens, including partial UTF-8 pieces but excluding a hidden EOS.
    RKLLMPerfStat perf;
    int prompt_tokens;
    int completion_tokens;
    bool stopped;

    GenerationResult();
};

struct HiddenRowsResult {
    bool ok;
    std::string error;
    int num_tokens;
    int embd_size;
    std::vector<std::vector<float> > rows;
    RKLLMPerfStat perf;

    HiddenRowsResult();
};

struct PromptCachePrefillResult {
    bool ok;
    int prefilled_tokens;
    int kv_cache_size;
    RKLLMPerfStat perf;
    std::string error;

    PromptCachePrefillResult();
};

struct GenerationOptions {
    int max_new_tokens;
    int top_k;
    float top_p;
    float temperature;
    float repeat_penalty;
    float frequency_penalty;
    float presence_penalty;
    bool enable_thinking;
    std::string system_prompt;
    std::string tools_json;
    const MultimodalFeatures* multimodal;

    GenerationOptions();
};

class RkllmRuntime {
public:
    explicit RkllmRuntime(const Config& config);
    ~RkllmRuntime();

    bool initialize(std::string* error);
    bool is_ready() const;
    std::uint32_t effective_cpu_mask() const;

    GenerationResult generate(
        const std::string& prompt,
        const std::string& role,
        const GenerationOptions& options,
        const std::function<void(const std::string&)>& on_chunk);

    HiddenRowsResult get_hidden_rows(
        const std::vector<std::int32_t>& input_ids,
        const std::vector<std::size_t>& row_positions);

    bool prompt_cache_begin(
        const std::string& owner_id, std::string* error);
    PromptCachePrefillResult prompt_cache_prefill(
        const std::string& owner_id,
        const std::string& prompt,
        bool enable_thinking);
    GenerationResult prompt_cache_generate(
        const std::string& owner_id,
        const std::string& prompt,
        const GenerationOptions& options,
        const std::function<void(const std::string&)>& on_chunk);
    bool prompt_cache_finish(
        const std::string& owner_id, std::string* error);

    void abort();
    bool clear_kv_cache(bool keep_system_prompt, std::string* error);
    int kv_cache_size() const;
    void shutdown();

private:
    struct ResultContext;
    bool load_prompt_prefix(std::string* error);
    static int result_callback(RKLLMResult* result, void* userdata, LLMCallState state);

    Config config_;
    LLMHandle handle_;
    bool ready_;
    bool file_prefix_ready_;
    std::uint32_t effective_cpu_mask_;
    RKLLMLoraParam lora_param_;
#if RKLLM_CHECKPOINT_API
    RKLLMCheckpointParam checkpoint_param_;
#endif
    std::string lora_name_;
    std::string prompt_cache_owner_;
    bool prompt_cache_active_;
    std::mutex run_mutex_;
    std::mutex state_mutex_;
};

}  // namespace rkllm_server

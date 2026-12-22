// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#include "runtime.h"
#include "prompt.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <iostream>
#include <sstream>

namespace rkllm_server {

GenerationOptions::GenerationOptions()
    : max_new_tokens(4096),
      top_k(1),
      top_p(0.9f),
      temperature(0.8f),
      repeat_penalty(1.1f),
      frequency_penalty(0.0f),
      presence_penalty(0.0f),
      enable_thinking(false),
      multimodal(NULL) {}

GenerationResult::GenerationResult()
    : ok(false), prompt_tokens(0), completion_tokens(0), stopped(false) {
    std::memset(&perf, 0, sizeof(perf));
}

HiddenRowsResult::HiddenRowsResult()
    : ok(false), num_tokens(0), embd_size(0) {
    std::memset(&perf, 0, sizeof(perf));
}

PromptCachePrefillResult::PromptCachePrefillResult()
    : ok(false),
      prefilled_tokens(0),
      kv_cache_size(0) {
    std::memset(&perf, 0, sizeof(perf));
}

struct RkllmRuntime::ResultContext {
    std::function<int(RKLLMResult*, LLMCallState)> handler;
};

std::uint32_t select_cpu_mask(std::uint32_t mask, int count) {
    std::uint32_t selected = 0;
    int found = 0;
    for (int cpu = 0; cpu < 32 && found < count; ++cpu) {
        const std::uint32_t bit = 1u << cpu;
        if ((mask & bit) != 0) {
            selected |= bit;
            ++found;
        }
    }
    return selected;
}

int RkllmRuntime::result_callback(
    RKLLMResult* result, void* userdata, LLMCallState state) {
    if (!userdata) return 0;
    ResultContext* context = static_cast<ResultContext*>(userdata);
    if (!context->handler) return 0;
    return context->handler(result, state);
}

RkllmRuntime::RkllmRuntime(const Config& config)
    : config_(config),
      handle_(NULL),
      ready_(false),
      file_prefix_ready_(false),
      effective_cpu_mask_(0),
      prompt_cache_active_(false) {
    std::memset(&lora_param_, 0, sizeof(lora_param_));
#if RKLLM_CHECKPOINT_API
    std::memset(&checkpoint_param_, 0, sizeof(checkpoint_param_));
    checkpoint_param_.checkpoint_start_pos =
        config_.checkpoint_start_pos;
    checkpoint_param_.checkpoint_interval =
        config_.checkpoint_interval;
    checkpoint_param_.max_checkpoint_count =
        config_.checkpoint_max_count;
    checkpoint_param_.checkpoint_tail_overwrite =
        config_.checkpoint_tail_overwrite;
#endif
}

RkllmRuntime::~RkllmRuntime() {
    shutdown();
}

bool RkllmRuntime::initialize(std::string* error) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (ready_) return true;

    RKLLMParam param = rkllm_createDefaultParam();
    param.model_path = config_.model_path.c_str();
    param.max_context_len = config_.max_context_len;
    param.max_new_tokens = config_.max_new_tokens;
    param.n_keep = -1;
    param.skip_special_token = true;
    param.is_async = false;
    const bool multimodal_runtime =
        !config_.vision_model_path.empty() ||
        !config_.audio_model_path.empty();
    // Multimodal RKLLM Runtime uses domain 1 on RK3588/RK3576. RK3562,
    // RV1126B and text-only inference use the default domain 0.
    param.extend_param.base_domain_id =
        ((config_.target_platform == "rk3588" ||
          config_.target_platform == "rk3576") &&
         multimodal_runtime) ? 1 : 0;
    param.extend_param.enabled_cpus_num =
        static_cast<std::int8_t>(config_.threads);
    effective_cpu_mask_ =
        select_cpu_mask(config_.cpu_mask, config_.threads);
    param.extend_param.enabled_cpus_mask = effective_cpu_mask_;
    param.extend_param.n_batch = static_cast<std::uint8_t>(config_.n_batch);

    RKLLMCallback callback;
    std::memset(&callback, 0, sizeof(callback));
    callback.result_callback = &RkllmRuntime::result_callback;
    callback.result_userdata = NULL;

    const int init_status = rkllm_init(&handle_, &param, &callback);
    if (init_status != 0 || handle_ == NULL) {
        std::ostringstream message;
        message << "rkllm_init failed: " << init_status;
        *error = message.str();
        handle_ = NULL;
        return false;
    }

    if (resolve_chat_template(config_.chat_template, config_.model_path) != "runtime" ||
        config_.audio_backend == "qwen3-asr" ||
        is_qwen3_asr_model(config_.model_path)) {
        // The server renders complete role-delimited prompts for known
        // templates. Disable Runtime wrapping so history is not one user turn.
        const int template_status =
            rkllm_set_chat_template(handle_, "", "", "");
        if (template_status != 0) {
            std::ostringstream message;
            message << "rkllm_set_chat_template failed: "
                    << template_status;
            *error = message.str();
            rkllm_destroy(handle_);
            handle_ = NULL;
            return false;
        }
    }

    if (!config_.lora_path.empty()) {
        lora_name_ = "runtime_lora";
        lora_param_.lora_adapter_name = lora_name_.c_str();
        RKLLMLoraAdapter adapter;
        std::memset(&adapter, 0, sizeof(adapter));
        adapter.lora_adapter_path = config_.lora_path.c_str();
        adapter.lora_adapter_name = lora_name_.c_str();
        adapter.scale = 1.0f;
        const int lora_status = rkllm_load_lora(handle_, &adapter);
        if (lora_status != 0) {
            std::ostringstream message;
            message << "rkllm_load_lora failed: " << lora_status;
            *error = message.str();
            rkllm_destroy(handle_);
            handle_ = NULL;
            lora_param_.lora_adapter_name = NULL;
            return false;
        }
    } else {
        lora_param_.lora_adapter_name = NULL;
    }

    if (!load_prompt_prefix(error)) {
        rkllm_destroy(handle_);
        handle_ = NULL;
        lora_param_.lora_adapter_name = NULL;
        return false;
    }

    ready_ = true;
    return true;
}

// rkllm_load_prompt_cache arms just the next matching request. Validate
// the file at startup, then re-arm once per independent prompt. In a WS
// session the appended chunks must instead share the live in-memory KV.
bool RkllmRuntime::load_prompt_prefix(std::string* error) {
    if (config_.prompt_cache_path.empty() || file_prefix_ready_) return true;
    const int status = rkllm_load_prompt_cache(handle_, config_.prompt_cache_path.c_str());
    if (status != 0) {
        if (error) *error = "rkllm_load_prompt_cache failed: " + std::to_string(status);
        return false;
    }
    file_prefix_ready_ = true;
    return true;
}

bool RkllmRuntime::is_ready() const {
    return ready_;
}

std::uint32_t RkllmRuntime::effective_cpu_mask() const {
    return effective_cpu_mask_;
}

namespace {

// A token can be sampled before the first decode and multiple token IDs
// can form one UTF-8 chunk. Use the same accounting for HTTP, SSE and WS.
class GenerationReceiver {
public:
    GenerationReceiver(GenerationResult& result,
                       const std::function<void(const std::string&)>& on_chunk)
        : result_(result), on_chunk_(on_chunk), samples_(0), finished_(false) {}

    int receive(RKLLMResult* raw, LLMCallState state) {
        if (state == RKLLM_RUN_ERROR) {
            // The SDK may report errors with a null result.
            result_.error = "RKLLM inference failed";
        } else if (state == RKLLM_RUN_FINISH) {
            if (raw) result_.perf = raw->perf;
            finished_ = true;
        } else if (raw && (state == RKLLM_RUN_NORMAL || state == RKLLM_RUN_WAITING)) {
            if (raw->last_hidden_layer.hidden_states) {
                result_.error = "model returned hidden states instead of text; "
                                "use a model with an LM head for generation";
                return 0;
            }
            if (raw->token_id < 0) return 0;
            ++samples_;
            // With skip_special_token, the final stop token has empty
            // text. WAITING carries a real token ID and no complete text yet.
            result_.stopped = state == RKLLM_RUN_NORMAL && raw->text && !*raw->text;
            if (state == RKLLM_RUN_NORMAL && raw->text && *raw->text) {
                const std::string chunk(raw->text);
                result_.text += chunk;
                if (on_chunk_) on_chunk_(chunk);
            }
        }
        return 0;
    }

    void finish(int cache_positions) {
        // A sampled token enters KV only when the *next* token is sampled.
        // prefill_tokens only counts the work after prefix reuse.
        result_.prompt_tokens = std::max(result_.perf.prefill_tokens,
            cache_positions - std::max(0, samples_ - 1));
        result_.completion_tokens = samples_ - (result_.stopped ? 1 : 0);
        if (!finished_ && result_.error.empty()) {
            result_.error = "RKLLM inference finished without RUN_FINISH";
        }
        result_.ok = result_.error.empty();
    }

private:
    GenerationResult& result_;
    const std::function<void(const std::string&)>& on_chunk_;
    int samples_;
    bool finished_;
};

}  // namespace

GenerationResult RkllmRuntime::generate(
    const std::string& prompt,
    const std::string& role,
    const GenerationOptions& options,
    const std::function<void(const std::string&)>& on_chunk) {
    GenerationResult result;
    if (!ready_) {
        result.error = "runtime is not initialized";
        return result;
    }

    std::lock_guard<std::mutex> lock(run_mutex_);
    if (prompt_cache_active_) {
        result.error =
            "runtime is owned by realtime session " +
            prompt_cache_owner_;
        return result;
    }
    const std::string format = resolve_chat_template(config_.chat_template, config_.model_path);
    const bool tools_active =
        !options.tools_json.empty() || role == "tool";
    const bool runtime_tools = tools_active && format == "runtime";
    const std::string runtime_prompt = prepare_generation_prompt(
        prompt, options.system_prompt, config_, options.enable_thinking, options.tools_json);
    RKLLMInput input;
    std::memset(&input, 0, sizeof(input));
    input.role = role.c_str();
    input.enable_thinking = options.enable_thinking;
    bool multimodal_active = false;
    if (options.multimodal &&
        options.multimodal->has_embedding_input()) {
        input.input_type = RKLLM_INPUT_EMBED;
        input.embed_input.embed =
            const_cast<float*>(options.multimodal->input_embedding.data());
        input.embed_input.n_tokens = options.multimodal->input_tokens;
        multimodal_active = true;
    } else if (options.multimodal &&
        (options.multimodal->has_image() || options.multimodal->has_audio())) {
        input.input_type = RKLLM_INPUT_MULTIMODAL;
        input.multimodal_input.prompt =
            const_cast<char*>(runtime_prompt.c_str());
        if (options.multimodal->has_image()) {
            input.multimodal_input.image.image_embed =
                const_cast<float*>(options.multimodal->image_embedding.data());
            input.multimodal_input.image.n_image_tokens =
                options.multimodal->image_tokens;
            input.multimodal_input.image.n_image =
                options.multimodal->image_count;
            input.multimodal_input.image.image_start = config_.image_start.c_str();
            input.multimodal_input.image.image_end = config_.image_end.c_str();
            input.multimodal_input.image.image_content = config_.image_content.c_str();
            input.multimodal_input.image.image_width =
                options.multimodal->image_width;
            input.multimodal_input.image.image_height =
                options.multimodal->image_height;
        }
        if (options.multimodal->has_audio()) {
            input.multimodal_input.audio.audio_embed =
                const_cast<float*>(options.multimodal->audio_embedding.data());
            input.multimodal_input.audio.n_audio_tokens =
                options.multimodal->audio_tokens;
            input.multimodal_input.audio.n_audio =
                options.multimodal->audio_count;
            input.multimodal_input.audio.audio_start =
                config_.audio_start.c_str();
            input.multimodal_input.audio.audio_end =
                config_.audio_end.c_str();
            input.multimodal_input.audio.audio_content =
                config_.audio_content.c_str();
        }
        multimodal_active = true;
    } else {
        input.input_type = RKLLM_INPUT_PROMPT;
        input.prompt_input = runtime_prompt.c_str();
    }
    if (config_.log_level >= 2) {
        std::cerr << "[runtime] input_type="
                  << static_cast<int>(input.input_type);
        if (input.input_type == RKLLM_INPUT_EMBED) {
            std::cerr << " embedding_tokens=" << input.embed_input.n_tokens;
        } else if (input.input_type == RKLLM_INPUT_PROMPT) {
            std::cerr << " prompt_chars=" << runtime_prompt.size();
        }
        std::cerr << std::endl;
        if (input.input_type != RKLLM_INPUT_EMBED)
            std::cerr << "[runtime] template=" << format << " prompt=" << runtime_prompt << std::endl;
    }

    // Only text requests may opt into checkpoint reuse. Two images can
    // have identical placeholders but completely different embeddings.
    const bool checkpoint = config_.checkpoint_max_count > 0 && !multimodal_active;
    if (multimodal_active ||
        (format != "runtime" && config_.prompt_cache_path.empty() && !checkpoint)) {
        // Complete prompts replay session history. Clear residual model state
        // between independent turns, including multimodal inputs with equal
        // text but different embeddings. Explicit Prompt Cache remains opt-in.
        const int clear_status =
            rkllm_clear_kv_cache(handle_, 0, NULL, NULL);
        if (clear_status != 0) {
            std::ostringstream message;
            message << "rkllm_clear_kv_cache before inference failed: "
                    << clear_status;
            result.error = message.str();
            return result;
        }
    }

    if (!multimodal_active && !load_prompt_prefix(&result.error)) return result;
    if (runtime_tools) {
        const std::string tools_json =
            options.tools_json.empty() ? "[]" : options.tools_json;
        const int tools_status = rkllm_set_function_tools(
            handle_, options.system_prompt.c_str(),
            tools_json.c_str(), "tool_response");
        if (tools_status != 0) {
            std::ostringstream message;
            message << "rkllm_set_function_tools failed: " << tools_status;
            result.error = message.str();
            return result;
        }
    }

    RKLLMSamplingParam sampling;
    std::memset(&sampling, 0, sizeof(sampling));
    sampling.top_k = options.top_k;
    sampling.top_p = options.top_p;
    sampling.temperature = options.temperature;
    sampling.repeat_penalty = options.repeat_penalty;
    sampling.frequency_penalty = options.frequency_penalty;
    sampling.presence_penalty = options.presence_penalty;
    sampling.mirostat = 0;
    sampling.mirostat_tau = 5.0f;
    sampling.mirostat_eta = 0.1f;

    RKLLMInferParam params;
    std::memset(&params, 0, sizeof(params));
    params.mode = RKLLM_INFER_GENERATE;
    params.keep_history = 0;
    params.sampling_params = &sampling;
#if RKLLM_CHECKPOINT_API
    if (checkpoint) params.save_checkpoint = &checkpoint_param_;
#endif
    params.max_new_tokens = options.max_new_tokens;
    if (lora_param_.lora_adapter_name) params.lora_params = &lora_param_;

    GenerationReceiver receiver(result, on_chunk);
    ResultContext context;
    context.handler = [&receiver](RKLLMResult* raw, LLMCallState state) {
        return receiver.receive(raw, state);
    };
    file_prefix_ready_ = false;
    const int run_status = rkllm_run(
        handle_, &input, &params, static_cast<void*>(&context));
    int reset_status = 0;
    if (runtime_tools) {
        reset_status = rkllm_set_function_tools(
            handle_, "", "[]", "tool_response");
    }
    if (run_status != 0) {
        std::ostringstream message;
        message << "rkllm_run failed: " << run_status;
        result.error = message.str();
        return result;
    }
    if (reset_status != 0) {
        std::ostringstream message;
        message << "rkllm reset function tools failed: " << reset_status;
        result.error = message.str();
        return result;
    }
    receiver.finish(kv_cache_size());
    return result;
}

HiddenRowsResult RkllmRuntime::get_hidden_rows(
    const std::vector<std::int32_t>& input_ids,
    const std::vector<std::size_t>& row_positions) {
    HiddenRowsResult result;
    result.rows.resize(row_positions.size());
    if (!ready_) {
        result.error = "runtime is not initialized";
        return result;
    }
    if (input_ids.empty()) {
        result.error = "input ids are empty";
        return result;
    }

    std::lock_guard<std::mutex> lock(run_mutex_);
    if (prompt_cache_active_) {
        result.error =
            "runtime is owned by realtime session " +
            prompt_cache_owner_;
        return result;
    }
    // System One uses absolute marker rows. A shared prefix can make
    // GET_LAST_HIDDEN_LAYER return only the suffix even with keep_history=0.
    // The caller already holds run_mutex_, so call the SDK directly.
    file_prefix_ready_ = false;
    const int clear_status = rkllm_clear_kv_cache(handle_, 0, NULL, NULL);
    if (clear_status != 0) {
        result.error = "rkllm_clear_kv_cache before hidden inference failed: " +
                       std::to_string(clear_status);
        return result;
    }
    RKLLMInput input;
    std::memset(&input, 0, sizeof(input));
    input.role = "user";
    input.enable_thinking = false;
    input.input_type = RKLLM_INPUT_TOKEN;
    input.token_input.input_ids =
        const_cast<std::int32_t*>(input_ids.data());
    input.token_input.n_tokens = input_ids.size();

    RKLLMInferParam params;
    std::memset(&params, 0, sizeof(params));
    params.mode = RKLLM_INFER_GET_LAST_HIDDEN_LAYER;
    params.keep_history = 0;
    params.max_new_tokens = 0;
    if (lora_param_.lora_adapter_name) params.lora_params = &lora_param_;

    bool finished = false;
    bool received = false;
    ResultContext context;
    context.handler = [&result, &finished, &received, &input_ids, &row_positions](
        RKLLMResult* raw, LLMCallState state) -> int {
        if (state == RKLLM_RUN_ERROR) {
            result.error = "RKLLM hidden-layer inference failed";
            return 0;
        }
        if (!raw) return 0;
        if (state == RKLLM_RUN_FINISH) {
            result.perf = raw->perf;
            finished = true;
        }
        const RKLLMResultLastHiddenLayer& hidden = raw->last_hidden_layer;
        if (hidden.hidden_states && hidden.num_tokens > 0 &&
            hidden.embd_size > 0) {
            const int offset = hidden.num_tokens -
                               static_cast<int>(input_ids.size());
            if (offset < 0) {
                result.error = "runtime returned fewer rows than input tokens";
                return 0;
            }
            result.num_tokens = hidden.num_tokens;
            result.embd_size = hidden.embd_size;
            for (std::size_t i = 0; i < row_positions.size(); ++i) {
                const std::size_t absolute =
                    row_positions[i] + static_cast<std::size_t>(offset);
                if (absolute >= static_cast<std::size_t>(hidden.num_tokens)) {
                    result.error = "requested hidden row is out of range";
                    return 0;
                }
                const float* row =
                    hidden.hidden_states + absolute * hidden.embd_size;
                result.rows[i].assign(row, row + hidden.embd_size);
            }
            received = true;
        }
        return 0;
    };

    const int run_status = rkllm_run(
        handle_, &input, &params, static_cast<void*>(&context));
    if (run_status != 0) {
        std::ostringstream message;
        message << "rkllm_run hidden failed: " << run_status;
        result.error = message.str();
        return result;
    }
    if (!received && result.error.empty()) {
        result.error = "runtime returned no hidden states";
    }
    if (!finished && result.error.empty()) {
        result.error = "hidden inference finished without RUN_FINISH";
    }
    result.ok = result.error.empty();
    return result;
}

namespace {

RKLLMSamplingParam sampling_param(const GenerationOptions& options) {
    RKLLMSamplingParam sampling;
    std::memset(&sampling, 0, sizeof(sampling));
    sampling.top_k = options.top_k;
    sampling.top_p = options.top_p;
    sampling.temperature = options.temperature;
    sampling.repeat_penalty = options.repeat_penalty;
    sampling.frequency_penalty = options.frequency_penalty;
    sampling.presence_penalty = options.presence_penalty;
    sampling.mirostat = 0;
    sampling.mirostat_tau = 5.0f;
    sampling.mirostat_eta = 0.1f;
    return sampling;
}

}  // namespace

bool RkllmRuntime::prompt_cache_begin(
    const std::string& owner_id, std::string* error) {
    if (error) error->clear();
    std::lock_guard<std::mutex> lock(run_mutex_);
    if (!ready_ || !handle_) {
        if (error) *error = "runtime is not initialized";
        return false;
    }
    if (prompt_cache_active_) {
        if (error) {
            *error = "runtime is already owned by realtime session " +
                     prompt_cache_owner_;
        }
        return false;
    }
    if (owner_id.empty()) {
        if (error) *error = "realtime owner id must not be empty";
        return false;
    }
    file_prefix_ready_ = false;
    const int clear_status = rkllm_clear_kv_cache(handle_, 0, NULL, NULL);
    if (clear_status != 0) {
        if (error) {
            *error = "rkllm_clear_kv_cache before realtime failed: " +
                     std::to_string(clear_status);
        }
        return false;
    }
    if (!load_prompt_prefix(error)) return false;
    prompt_cache_owner_ = owner_id;
    prompt_cache_active_ = true;
    return true;
}

PromptCachePrefillResult RkllmRuntime::prompt_cache_prefill(
    const std::string& owner_id,
    const std::string& prompt,
    bool enable_thinking) {
    PromptCachePrefillResult result;
    if (!ready_ || !handle_) {
        result.error = "runtime is not initialized";
        return result;
    }
    if (prompt.empty()) {
        result.error = "prompt-cache prefill input is empty";
        return result;
    }

    std::lock_guard<std::mutex> lock(run_mutex_);
    if (!prompt_cache_active_ || prompt_cache_owner_ != owner_id) {
        result.error = "prompt-cache prefill does not own the runtime";
        return result;
    }
    RKLLMInput input;
    std::memset(&input, 0, sizeof(input));
    input.role = "user";
    input.enable_thinking = enable_thinking;
    input.input_type = RKLLM_INPUT_PROMPT;
    input.prompt_input = prompt.c_str();

    RKLLMInferParam params;
    std::memset(&params, 0, sizeof(params));
    params.mode = RKLLM_INFER_GENERATE;
    params.keep_history = 0;
    params.max_new_tokens = 1;
    if (lora_param_.lora_adapter_name) params.lora_params = &lora_param_;
#if RKLLM_CHECKPOINT_API
    if (config_.checkpoint_max_count > 0) {
        params.save_checkpoint = &checkpoint_param_;
    }
#endif

    bool finished = false;
    ResultContext context;
    context.handler = [&result, &finished](
        RKLLMResult* raw, LLMCallState state) -> int {
        if (state == RKLLM_RUN_ERROR) {
            result.error = "RKLLM prompt-cache prefill failed";
            return 0;
        }
        if (!raw) return 0;
        if (state == RKLLM_RUN_FINISH) {
            result.perf = raw->perf;
            result.prefilled_tokens = raw->perf.prefill_tokens;
            finished = true;
            return 0;
        }
        // max_new_tokens=1 populates the prompt KV and samples a token.
        // Discard that token; generation will use the complete final prompt.
        return 0;
    };
    file_prefix_ready_ = false;
    const int run_status = rkllm_run(
        handle_, &input, &params, static_cast<void*>(&context));
    result.kv_cache_size = kv_cache_size();
    if (run_status != 0) {
        result.error = "rkllm_run prompt-cache prefill failed: " +
                       std::to_string(run_status);
        return result;
    }
    if (!finished && result.error.empty()) {
        result.error =
            "prompt-cache prefill finished without RKLLM_RUN_FINISH";
    }
    result.ok = result.error.empty();
    return result;
}

GenerationResult RkllmRuntime::prompt_cache_generate(
    const std::string& owner_id,
    const std::string& prompt,
    const GenerationOptions& options,
    const std::function<void(const std::string&)>& on_chunk) {
    GenerationResult result;
    if (!ready_ || !handle_) {
        result.error = "runtime is not initialized";
        return result;
    }
    if (prompt.empty()) {
        result.error = "prompt-cache generation input is empty";
        return result;
    }

    std::lock_guard<std::mutex> lock(run_mutex_);
    if (!prompt_cache_active_ || prompt_cache_owner_ != owner_id) {
        result.error = "prompt-cache generation does not own the runtime";
        return result;
    }
    RKLLMInput input;
    std::memset(&input, 0, sizeof(input));
    input.role = "user";
    input.enable_thinking = options.enable_thinking;
    input.input_type = RKLLM_INPUT_PROMPT;
    input.prompt_input = prompt.c_str();

    RKLLMSamplingParam sampling = sampling_param(options);
    RKLLMInferParam params;
    std::memset(&params, 0, sizeof(params));
    params.mode = RKLLM_INFER_GENERATE;
    params.keep_history = 0;
    params.sampling_params = &sampling;
    params.max_new_tokens = options.max_new_tokens;
    if (lora_param_.lora_adapter_name) params.lora_params = &lora_param_;
#if RKLLM_CHECKPOINT_API
    if (config_.checkpoint_max_count > 0) {
        params.save_checkpoint = &checkpoint_param_;
    }
#endif

    GenerationReceiver receiver(result, on_chunk);
    ResultContext context;
    context.handler = [&receiver](RKLLMResult* raw, LLMCallState state) {
        return receiver.receive(raw, state);
    };
    file_prefix_ready_ = false;
    const int run_status = rkllm_run(
        handle_, &input, &params, static_cast<void*>(&context));
    if (run_status != 0) {
        result.error = "rkllm_run prompt-cache generation failed: " +
                       std::to_string(run_status);
        return result;
    }
    receiver.finish(kv_cache_size());
    return result;
}

bool RkllmRuntime::prompt_cache_finish(
    const std::string& owner_id, std::string* error) {
    if (error) error->clear();
    std::lock_guard<std::mutex> lock(run_mutex_);
    if (!prompt_cache_active_ || prompt_cache_owner_ != owner_id) {
        if (error) *error = "realtime finish does not own the runtime";
        return false;
    }
    file_prefix_ready_ = false;
    const int status = rkllm_clear_kv_cache(handle_, 0, NULL, NULL);
    prompt_cache_owner_.clear();
    prompt_cache_active_ = false;
    if (status != 0) {
        if (error) {
            *error = "rkllm_clear_kv_cache after realtime failed: " +
                     std::to_string(status);
        }
        return false;
    }
    return true;
}

void RkllmRuntime::abort() {
    if (handle_) rkllm_abort(handle_);
}

bool RkllmRuntime::clear_kv_cache(
    bool keep_system_prompt, std::string* error) {
    std::lock_guard<std::mutex> lock(run_mutex_);
    if (!handle_) {
        *error = "runtime is not initialized";
        return false;
    }
    if (prompt_cache_active_) {
        if (error) {
            *error = "runtime is owned by realtime session " +
                     prompt_cache_owner_;
        }
        return false;
    }
    file_prefix_ready_ = false;
    const int status = rkllm_clear_kv_cache(
        handle_, keep_system_prompt ? 1 : 0, NULL, NULL);
    if (status != 0) {
        std::ostringstream message;
        message << "rkllm_clear_kv_cache failed: " << status;
        *error = message.str();
        return false;
    }
    return true;
}

int RkllmRuntime::kv_cache_size() const {
    if (!handle_) return 0;
    int size = 0;
    return rkllm_get_kv_cache_size(handle_, &size) == 0 ? size : 0;
}

void RkllmRuntime::shutdown() {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (handle_) {
        if (!config_.prompt_cache_path.empty()) rkllm_release_prompt_cache(handle_);
        rkllm_destroy(handle_);
        handle_ = NULL;
    }
    ready_ = false;
    file_prefix_ready_ = false;
    prompt_cache_owner_.clear();
    prompt_cache_active_ = false;
    effective_cpu_mask_ = 0;
    lora_param_.lora_adapter_name = NULL;
}

}  // namespace rkllm_server

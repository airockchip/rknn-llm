// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#include "config.h"
#include "prompt.h"
#include "rkllm_capabilities.h"

#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <fstream>
#include <set>
#include <sys/stat.h>

#ifndef RK_TARGET_PLATFORM
#define RK_TARGET_PLATFORM "rk3588"
#endif

#ifndef RK_BUILD_TYPE
#define RK_BUILD_TYPE "Release"
#endif

namespace rkllm_server {

Config::Config()
    : audio_backend("auto"),
      chat_template("auto"),
      host("0.0.0.0"),
      port(8080),
      max_context_len(4096),
      max_new_tokens(4096),
      n_batch(1),
      threads(4),
      cpu_mask(0xF0u),
      vision_cpu_mask(0),
      audio_cpu_mask(0),
      n_session(1),
      queue_size(8),
      request_timeout(600),
      log_level(0),
      realtime_idle_timeout(60),
      realtime_max_chunk_bytes(16384),
      realtime_max_chunks(512),
      checkpoint_start_pos(0),
      checkpoint_interval(128),
      checkpoint_max_count(0),
      checkpoint_tail_overwrite(false),
      temperature(0.8f),
      top_p(0.9f),
      top_k(1),
      repeat_penalty(1.1f),
      presence_penalty(0.0f),
      frequency_penalty(0.0f),
      image_start("<|vision_start|>"),
      image_end("<|vision_end|>"),
      image_content("<|image_pad|>"),
      audio_start("<|audio>"),
      audio_end("<audio|>"),
      audio_content("<|audio|>"),
      image_width(0),
      image_height(0),
      systemone_enabled(true),
      systemone_preload(false),
      metrics_enabled(true),
      debug_api(false),
      realtime_enabled(false),
      target_platform(RK_TARGET_PLATFORM),
      build_type(RK_BUILD_TYPE) {
    // RK3588/RK3576 default to the high-performance CPU group. RK3562 and
    // RV1126B use the low-numbered CPU group used by their runtime profile.
    if (target_platform == "rk3562" || target_platform == "rv1126b") {
        cpu_mask = 0x0Fu;
    }
}

void print_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " -m FILE [options]\n\n"
        << R"(Common:
  -m, --model FILE          RKLLM model file (required)
  -a, --alias NAME          API model name (default: model filename)
  --chat-template TYPE     auto, chatml, gemma4 or runtime (default: auto)
  --host ADDR              listen address (default: 0.0.0.0)
  --port N                 HTTP port (default: 8080)
  -c, --ctx-size N         context tokens (default: 4096)
  -n, --predict N          default generation limit (default: 4096)
  --n-session N            in-memory session slots, 1..16 (default: 1)
  --queue-size N           waiting inference requests, 1..1024 (default: 8)
  -to, --timeout N         queue/HTTP read timeout seconds (default: 600)
  --log-level N            0=startup/errors, 1=HTTP, 2=prompts, 3=Runtime diagnostics (default: 0)
  --lora FILE              exported Runtime LoRA container
  --prompt-cache FILE      precomputed prompt cache for this model
  --no-metrics             disable /metrics
  -h, --help               show this help
  --version                show build information

Sampling and CPU:
  --temp N                 sampling temperature (default: 0.8)
  --top-k N                top-k (default: 1)
  --top-p N                top-p, 0<N<=1 (default: 0.9)
  --repeat-penalty N       repeat penalty, N>0 (default: 1.1)
  --presence-penalty N     presence penalty (default: 0)
  --frequency-penalty N    frequency penalty (default: 0)
  --threads N              CPUs selected within --cpu-mask (default: 4)
  --cpu-mask N             RKLLM CPU mask (hex accepted; platform default)

Images (require --vision-model):
  --vision-model FILE      RKNN vision encoder (alias: --model2)
  --core-mask2 N           vision RKNN NPU mask (default: 0, automatic)
  --img-start STR          override model-specific image start label
  --img-end STR            override image end label
  --img-content STR        override image content label
  --img-width N            optional width check against RKNN input (0=auto)
  --img-height N           optional height check against RKNN input (0=auto)

Audio (require --audio-model):
  --audio-model FILE       RKNN audio encoder (alias: --model3)
  --audio-backend TYPE     auto (default), gemma4, qwen3-asr
  --core-mask3 N           audio RKNN NPU mask (default: 0, automatic)
  --audio-start STR        Gemma4 audio start label
  --audio-end STR          Gemma4 audio end label
  --audio-content STR      Gemma4 audio content label
  --asr-embed FILE          Qwen3-ASR FP16 token embedding table
  --asr-mel-filter FILE     Qwen3-ASR Mel filter

System One (provide all four assets together):
  --pointer-head FILE       PointerHead binary weights
  --pointer-meta FILE       PointerHead metadata JSON
  --temperature FILE        fitted temperature JSON (sampling uses --temp)
  --tokenizer-dir DIR       directory containing tokenizer.json
  --systemone-preload       load assets at startup instead of first request
  --debug-api               include trace in every System One response
  --no-systemone            disable configured System One endpoints

Input streaming:
  --realtime                enable WebSocket GET /v1/realtime (text ChatML only)
  --realtime-idle-timeout N idle seconds while waiting for input (default: 60)
  --realtime-max-chunk-bytes N maximum UTF-8 bytes per append (default: 16384)
  --realtime-max-chunks N   maximum appended chunks per connection (default: 512)
  --checkpoint-start-pos N  checkpoint origin (default: 0)
  --checkpoint-interval N   checkpoint interval, multiple of 128 (default: 128)
  --checkpoint-max-count N  resident slots; 0 disables (default: 4 when enabled)
  --checkpoint-tail-overwrite BOOL
                            rolling tail checkpoint (default: on with checkpoint)

Checkpoint is enabled by default only with --realtime and a Qwen3.5 model.
Set --checkpoint-max-count 0 to disable it explicitly.

Compatibility aliases: --max-context, --max-new-tokens, --n-predict,
--max-queue and --prompt_cache_path.
)";
}

namespace {

bool parse_int(const char* text, int min_value, int max_value, int* out) {
    if (!text || !*text) return false;
    errno = 0;
    char* end = NULL;
    long value = std::strtol(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0' ||
        value < min_value || value > max_value) {
        return false;
    }
    *out = static_cast<int>(value);
    return true;
}

bool parse_u32(const char* text, std::uint32_t* out) {
    if (!text || *text < '0' || *text > '9') return false;
    errno = 0;
    char* end = NULL;
    unsigned long value = std::strtoul(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0' || value > 0xFFFFFFFFul) {
        return false;
    }
    *out = static_cast<std::uint32_t>(value);
    return true;
}

bool parse_float(const char* text, float* out) {
    if (!text || !*text) return false;
    errno = 0;
    char* end = NULL;
    const float value = std::strtof(text, &end);
    if (errno != 0 || end == text || *end != '\0' ||
        !std::isfinite(value)) {
        return false;
    }
    *out = value;
    return true;
}

bool parse_bool(const char* text, bool* out) {
    if (!text || !out) return false;
    const std::string value(text);
    if (value == "1" || value == "true" || value == "on") {
        *out = true;
        return true;
    }
    if (value == "0" || value == "false" || value == "off") {
        *out = false;
        return true;
    }
    return false;
}

bool valid_core_mask(std::uint32_t mask) {
    return mask == 0 || mask == 1 || mask == 2 || mask == 3 || mask == 4 ||
           mask == 7 || mask == 65535;
}

bool check_file(const std::string& path, const char* option, std::string* error) {
    struct stat info;
    if (stat(path.c_str(), &info) != 0 || !S_ISREG(info.st_mode) ||
        !std::ifstream(path.c_str(), std::ios::binary)) {
        *error = std::string(option) + ": file does not exist or is not readable: " + path;
        return false;
    }
    return true;
}

}  // namespace

bool parse_args(int argc, char** argv, Config* config, std::string* error) {
    if (!config) return false;
    std::string ignored_error;
    if (!error) error = &ignored_error;
    error->clear();
    std::set<std::string> supplied;

    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        const char* value = (i + 1 < argc) ? argv[i + 1] : NULL;
        supplied.insert(arg);
        if (value && (std::strncmp(value, "--", 2) == 0 ||
                      std::strcmp(value, "-m") == 0 ||
                      std::strcmp(value, "-a") == 0 ||
                      std::strcmp(value, "-c") == 0 ||
                      std::strcmp(value, "-n") == 0 ||
                      std::strcmp(value, "-to") == 0 ||
                      std::strcmp(value, "-h") == 0)) {
            value = NULL;
        }

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--version") {
            std::cout << "rkllm-server target=" << config->target_platform
                      << " build=" << config->build_type << " cxx=11\n";
            std::exit(0);
        } else if ((arg == "-m" || arg == "--model") && value) {
            config->model_path = value;
            ++i;
        } else if ((arg == "-a" || arg == "--alias") && value) {
            config->model_alias = value;
            ++i;
        } else if (arg == "--chat-template" && value) {
            config->chat_template = value;
            if (config->chat_template != "auto" && config->chat_template != "chatml" &&
                config->chat_template != "gemma4" && config->chat_template != "runtime") {
                *error = "--chat-template must be auto, chatml, gemma4 or runtime";
                return false;
            }
            ++i;
        } else if (arg == "--lora" && value) {
            config->lora_path = value;
            ++i;
        } else if ((arg == "--model2" || arg == "--vision-model") && value) {
            config->vision_model_path = value;
            ++i;
        } else if ((arg == "--model3" || arg == "--audio-model") && value) {
            config->audio_model_path = value;
            ++i;
        } else if (arg == "--audio-backend" && value) {
            config->audio_backend = value;
            if (config->audio_backend != "auto" &&
                config->audio_backend != "gemma4" &&
                config->audio_backend != "qwen3-asr") {
                *error = "invalid --audio-backend";
                return false;
            }
            ++i;
        } else if (arg == "--asr-embed" && value) {
            config->asr_embed_path = value;
            ++i;
        } else if (arg == "--asr-mel-filter" && value) {
            config->asr_mel_filter_path = value;
            ++i;
        } else if (arg == "--img-start" && value) {
            config->image_start = value;
            ++i;
        } else if (arg == "--img-end" && value) {
            config->image_end = value;
            ++i;
        } else if (arg == "--img-content" && value) {
            config->image_content = value;
            ++i;
        } else if (arg == "--audio-start" && value) {
            config->audio_start = value;
            ++i;
        } else if (arg == "--audio-end" && value) {
            config->audio_end = value;
            ++i;
        } else if (arg == "--audio-content" && value) {
            config->audio_content = value;
            ++i;
        } else if (arg == "--img-width" && value) {
            if (!parse_int(value, 0, 16384, &config->image_width)) {
                *error = "invalid --img-width";
                return false;
            }
            ++i;
        } else if (arg == "--img-height" && value) {
            if (!parse_int(value, 0, 16384, &config->image_height)) {
                *error = "invalid --img-height";
                return false;
            }
            ++i;
        } else if ((arg == "--prompt-cache" ||
                    arg == "--prompt_cache_path") && value) {
            config->prompt_cache_path = value;
            ++i;
        } else if (arg == "--pointer-head" && value) {
            config->pointer_head_path = value;
            ++i;
        } else if (arg == "--pointer-meta" && value) {
            config->pointer_meta_path = value;
            ++i;
        } else if (arg == "--temperature" && value) {
            config->temperature_path = value;
            ++i;
        } else if (arg == "--tokenizer-dir" && value) {
            config->tokenizer_dir = value;
            ++i;
        } else if (arg == "--host" && value) {
            config->host = value;
            ++i;
        } else if (arg == "--port" && value) {
            if (!parse_int(value, 1, 65535, &config->port)) {
                *error = "invalid --port";
                return false;
            }
            ++i;
        } else if ((arg == "-c" || arg == "--ctx-size" ||
                    arg == "--max-context") && value) {
            if (!parse_int(value, 1, INT_MAX, &config->max_context_len)) {
                *error = "invalid context size";
                return false;
            }
            ++i;
        } else if ((arg == "-n" || arg == "--predict" ||
                    arg == "--n-predict" ||
                    arg == "--max-new-tokens") && value) {
            if (!parse_int(value, 1, INT_MAX, &config->max_new_tokens)) {
                *error = "invalid prediction length";
                return false;
            }
            ++i;
        } else if (arg == "--n-session" && value) {
            if (!parse_int(value, 1, 16, &config->n_session)) {
                *error = "invalid --n-session";
                return false;
            }
            ++i;
        } else if ((arg == "--queue-size" || arg == "--max-queue") && value) {
            if (!parse_int(value, 1, 1024, &config->queue_size)) {
                *error = "invalid --queue-size";
                return false;
            }
            ++i;
        } else if ((arg == "-to" || arg == "--timeout") && value) {
            if (!parse_int(value, 1, 86400, &config->request_timeout)) {
                *error = "invalid --timeout";
                return false;
            }
            ++i;
        } else if (arg == "--log-level" && value) {
            if (!parse_int(value, 0, 3, &config->log_level)) {
                *error = "invalid --log-level (expected 0..3)";
                return false;
            }
            ++i;
        } else if (arg == "--temp" && value) {
            if (!parse_float(value, &config->temperature) ||
                config->temperature < 0.0f) {
                *error = "invalid --temp";
                return false;
            }
            ++i;
        } else if (arg == "--top-k" && value) {
            if (!parse_int(value, 0, INT_MAX, &config->top_k)) {
                *error = "invalid --top-k";
                return false;
            }
            ++i;
        } else if (arg == "--top-p" && value) {
            if (!parse_float(value, &config->top_p) ||
                config->top_p <= 0.0f || config->top_p > 1.0f) {
                *error = "invalid --top-p";
                return false;
            }
            ++i;
        } else if (arg == "--repeat-penalty" && value) {
            if (!parse_float(value, &config->repeat_penalty) ||
                config->repeat_penalty <= 0.0f) {
                *error = "invalid --repeat-penalty";
                return false;
            }
            ++i;
        } else if (arg == "--presence-penalty" && value) {
            if (!parse_float(value, &config->presence_penalty)) {
                *error = "invalid --presence-penalty";
                return false;
            }
            ++i;
        } else if (arg == "--frequency-penalty" && value) {
            if (!parse_float(value, &config->frequency_penalty)) {
                *error = "invalid --frequency-penalty";
                return false;
            }
            ++i;
        } else if (arg == "--threads" && value) {
            if (!parse_int(value, 1, 64, &config->threads)) {
                *error = "invalid --threads";
                return false;
            }
            ++i;
        } else if (arg == "--cpu-mask" && value) {
            if (!parse_u32(value, &config->cpu_mask) || config->cpu_mask == 0) {
                *error = "invalid --cpu-mask";
                return false;
            }
            ++i;
        } else if (arg == "--core-mask2" && value) {
            if (!parse_u32(value, &config->vision_cpu_mask)) {
                *error = "invalid --core-mask2";
                return false;
            }
            ++i;
        } else if (arg == "--core-mask3" && value) {
            if (!parse_u32(value, &config->audio_cpu_mask)) {
                *error = "invalid --core-mask3";
                return false;
            }
            ++i;
        } else if (arg == "--no-systemone") {
            config->systemone_enabled = false;
        } else if (arg == "--systemone-preload") {
            config->systemone_preload = true;
        } else if (arg == "--no-metrics") {
            config->metrics_enabled = false;
        } else if (arg == "--debug-api") {
            config->debug_api = true;
        } else if (arg == "--realtime") {
            config->realtime_enabled = true;
        } else if (arg == "--realtime-idle-timeout" && value) {
            if (!parse_int(value, 1, 86400,
                           &config->realtime_idle_timeout)) {
                *error = "invalid --realtime-idle-timeout";
                return false;
            }
            ++i;
        } else if (arg == "--realtime-max-chunk-bytes" && value) {
            if (!parse_int(value, 1, 16 * 1024 * 1024,
                           &config->realtime_max_chunk_bytes)) {
                *error = "invalid --realtime-max-chunk-bytes";
                return false;
            }
            ++i;
        } else if (arg == "--realtime-max-chunks" && value) {
            if (!parse_int(value, 1, 1000000,
                           &config->realtime_max_chunks)) {
                *error = "invalid --realtime-max-chunks";
                return false;
            }
            ++i;
        } else if (arg == "--checkpoint-start-pos" && value) {
            if (!parse_int(value, 0, INT_MAX,
                           &config->checkpoint_start_pos)) {
                *error = "invalid --checkpoint-start-pos";
                return false;
            }
            ++i;
        } else if (arg == "--checkpoint-interval" && value) {
            if (!parse_int(value, 1, INT_MAX,
                           &config->checkpoint_interval)) {
                *error = "invalid --checkpoint-interval";
                return false;
            }
            if (config->checkpoint_interval < 128 ||
                config->checkpoint_interval % 128 != 0) {
                *error = "--checkpoint-interval must be a positive multiple of 128";
                return false;
            }
            ++i;
        } else if (arg == "--checkpoint-max-count" && value) {
            if (!parse_int(value, 0, 1000000,
                           &config->checkpoint_max_count)) {
                *error = "invalid --checkpoint-max-count";
                return false;
            }
            ++i;
        } else if (arg == "--checkpoint-tail-overwrite" && value) {
            if (!parse_bool(value, &config->checkpoint_tail_overwrite)) {
                *error = "--checkpoint-tail-overwrite must be true or false";
                return false;
            }
            ++i;
        } else {
            *error = "unknown or incomplete argument: " + arg;
            return false;
        }
    }

    if (config->model_path.empty()) {
        *error = "-m/--model is required";
        return false;
    }
    if (config->host.empty()) {
        *error = "--host must not be empty";
        return false;
    }
    if (resolve_chat_template(config->chat_template, config->model_path) == "gemma4") {
        if (!supplied.count("--img-start")) config->image_start = "<|image>";
        if (!supplied.count("--img-end")) config->image_end = "<image|>";
        if (!supplied.count("--img-content")) config->image_content = "<|image|>";
    }
    const bool has_systemone_assets =
        !config->pointer_head_path.empty() ||
        !config->pointer_meta_path.empty() ||
        !config->temperature_path.empty();
    const bool has_systemone = has_systemone_assets &&
        !config->pointer_head_path.empty() &&
        !config->pointer_meta_path.empty() &&
        !config->temperature_path.empty() &&
        !config->tokenizer_dir.empty();
    if (config->systemone_enabled && has_systemone_assets) {
        if (!has_systemone) {
            *error = "System One requires --pointer-head, --pointer-meta, "
                     "--temperature and --tokenizer-dir together";
            return false;
        }
    }
    if ((config->systemone_preload || config->debug_api) &&
        (!config->systemone_enabled || !has_systemone)) {
        *error = "--systemone-preload and --debug-api require enabled "
                 "System One assets (--pointer-head, --pointer-meta, "
                 "--temperature and --tokenizer-dir)";
        return false;
    }
    const char* vision_options[] = {
        "--img-start", "--img-end", "--img-content", "--img-width",
        "--img-height", "--core-mask2"
    };
    for (const char* option : vision_options) {
        if (supplied.count(option) && config->vision_model_path.empty()) {
            *error = std::string(option) + " requires --vision-model";
            return false;
        }
    }
    const char* audio_options[] = {
        "--audio-backend", "--audio-start", "--audio-end", "--audio-content",
        "--asr-embed", "--asr-mel-filter", "--core-mask3"
    };
    for (const char* option : audio_options) {
        if (supplied.count(option) && config->audio_model_path.empty()) {
            *error = std::string(option) + " requires --audio-model";
            return false;
        }
    }
    if (config->audio_backend == "gemma4" &&
        (!config->asr_embed_path.empty() || !config->asr_mel_filter_path.empty())) {
        *error = "--asr-embed and --asr-mel-filter are only used by qwen3-asr";
        return false;
    }
    if (config->audio_backend == "qwen3-asr" &&
        (supplied.count("--audio-start") || supplied.count("--audio-end") ||
         supplied.count("--audio-content"))) {
        *error = "qwen3-asr uses fixed audio embeddings; --audio-start, "
                 "--audio-end and --audio-content are only used by gemma4";
        return false;
    }
    if (!valid_core_mask(config->vision_cpu_mask) ||
        !valid_core_mask(config->audio_cpu_mask)) {
        *error = "RKNN core mask must be 0, 1, 2, 3, 4, 7 or 65535; supported cores "
                 "depend on the target platform";
        return false;
    }
    if (config->threads > __builtin_popcount(config->cpu_mask)) {
        *error = "--threads exceeds the number of CPUs selected by --cpu-mask";
        return false;
    }

    const bool checkpoint_eligible =
        RKLLM_CHECKPOINT_API &&
        config->realtime_enabled &&
        is_qwen3_5_model(config->model_path);
    if (!supplied.count("--checkpoint-max-count")) {
        config->checkpoint_max_count = checkpoint_eligible ? 4 : 0;
    }
    if (config->checkpoint_max_count > 0 && !RKLLM_CHECKPOINT_API) {
        *error = "checkpoint parameters require a checkpoint-capable RKLLM Runtime";
        return false;
    }
    if (config->checkpoint_max_count > 0) {
        // A snapshot is saved *after* a complete interval, strictly before
        // the context limit. Mirror rkllm.h so /props shows the effective cap.
        const int start = config->checkpoint_start_pos / 128 * 128;
        const int slots = start < config->max_context_len
            ? (config->max_context_len - 1 - start) / config->checkpoint_interval
            : 0;
        config->checkpoint_start_pos = start;
        if (config->checkpoint_max_count > slots) {
            config->checkpoint_max_count = slots;
        }
    }
    if (config->checkpoint_max_count == 0) {
        config->checkpoint_tail_overwrite = false;
    } else if (!supplied.count("--checkpoint-tail-overwrite")) {
        config->checkpoint_tail_overwrite = true;
    }
    if (config->realtime_enabled) {
        if (!config->vision_model_path.empty() ||
            !config->audio_model_path.empty()) {
            *error = "--realtime currently supports text-only models; "
                     "do not configure --vision-model or --audio-model";
            return false;
        }
        if (has_systemone_assets) {
            *error = "--realtime currently does not support System One "
                     "model assets";
            return false;
        }
        if (resolve_chat_template(config->chat_template,
                                  config->model_path) != "chatml") {
            *error = "--realtime currently requires the chatml template";
            return false;
        }
    }
    return true;
}

bool validate_files(const Config& config, std::string* error) {
    std::string ignored_error;
    if (!error) error = &ignored_error;
    error->clear();
    struct ModelFile {
        const char* option;
        const std::string* path;
    };
    const ModelFile files[] = {
        {"--model", &config.model_path},
        {"--lora", &config.lora_path},
        {"--vision-model", &config.vision_model_path},
        {"--audio-model", &config.audio_model_path},
        {"--prompt-cache", &config.prompt_cache_path},
        {"--asr-embed", &config.asr_embed_path},
        {"--asr-mel-filter", &config.asr_mel_filter_path}
    };
    for (const ModelFile& file : files) {
        if (file.path->empty()) continue;
        if (!check_file(*file.path, file.option, error)) return false;
    }
    if (config.systemone_enabled && !config.pointer_head_path.empty()) {
        const ModelFile assets[] = {
            {"--pointer-head", &config.pointer_head_path},
            {"--pointer-meta", &config.pointer_meta_path},
            {"--temperature", &config.temperature_path}
        };
        for (const ModelFile& file : assets) {
            if (!check_file(*file.path, file.option, error)) return false;
        }
        if (!check_file(config.tokenizer_dir + "/tokenizer.json", "--tokenizer-dir", error))
            return false;
    }
    return true;
}

}  // namespace rkllm_server

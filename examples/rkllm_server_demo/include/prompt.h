// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#pragma once

#include <string>

namespace rkllm_server {

struct Config;

bool is_gemma4_model(const std::string& path);
bool is_qwen3_asr_model(const std::string& path);
bool is_qwen3_5_model(const std::string& path);
std::string resolve_chat_template(const std::string& requested, const std::string& path);

// Render system/tool instructions with the selected template. Runtime function
// tools receive their system prompt separately through the native API.
std::string prepare_generation_prompt(
    const std::string& prompt, const std::string& system_prompt,
    const Config& config, bool enable_thinking, const std::string& tools_json);

}  // namespace rkllm_server

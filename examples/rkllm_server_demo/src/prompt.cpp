// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#include "prompt.h"
#include "config.h"
#include "renderer.h"

#include <algorithm>
#include <cctype>

namespace rkllm_server {

namespace {

std::string lower_copy(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char ch) {
                       return static_cast<char>(std::tolower(ch));
                   });
    return value;
}

}  // namespace

bool is_gemma4_model(const std::string& path) {
    const std::string lower = lower_copy(path);
    return lower.find("gemma-4") != std::string::npos ||
           lower.find("gemma4") != std::string::npos ||
           lower.find("gemma_4") != std::string::npos;
}

bool is_qwen3_asr_model(const std::string& path) {
    const std::string lower = lower_copy(path);
    return lower.find("qwen3-asr") != std::string::npos ||
           lower.find("qwen3_asr") != std::string::npos ||
           lower.find("qwen3asr") != std::string::npos;
}

bool is_qwen3_5_model(const std::string& path) {
    const std::string lower = lower_copy(path);
    return lower.find("qwen3.5") != std::string::npos ||
           lower.find("qwen3_5") != std::string::npos ||
           lower.find("qwen3-5") != std::string::npos;
}

std::string resolve_chat_template(const std::string& requested, const std::string& path) {
    if (requested != "auto") return requested;
    if (is_gemma4_model(path)) return "gemma4";
    if (lower_copy(path).find("qwen") != std::string::npos && !is_qwen3_asr_model(path))
        return "chatml";
    return "runtime";
}

std::string prepare_generation_prompt(
    const std::string& prompt, const std::string& system_prompt,
    const Config& config, bool enable_thinking, const std::string& tools_json) {
    const std::string format = resolve_chat_template(config.chat_template, config.model_path);
    std::string system = system_prompt;
    if (format != "runtime" && !tools_json.empty()) {
        const OrderedJson tools = OrderedJson::parse(tools_json);
        system += "\n\n# Tools\nYou may call the following functions.\n<tools>\n";
        for (const OrderedJson& tool : tools) system += tool.at("function").dump() + "\n";
        system += "</tools>\nFor each function call, return a JSON object with name and "
                  "arguments inside <tool_call> and </tool_call> tags, using this format:\n"
                  "<tool_call>\n{\"name\": \"function_name\", \"arguments\": {}}\n</tool_call>\n"
                  "Do not use Markdown fences around tool calls.";
    }
    if (format == "gemma4" && (enable_thinking || !system.empty())) {
        return "<|turn>system\n" +
               (enable_thinking ? std::string("<|think|>\n") : "") +
               system + "<turn|>\n" + prompt;
    }
    if (format == "chatml") {
        std::string result;
        if (!system.empty()) result = "<|im_start|>system\n" + system + "<|im_end|>\n";
        result += prompt;
        if (lower_copy(config.model_path).find("qwen3") != std::string::npos) {
            result += enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
        }
        return result;
    }
    if (format == "runtime" && tools_json.empty() && !system.empty()) {
        return "System: " + system + "\n\n" + prompt;
    }
    return prompt;
}

}  // namespace rkllm_server

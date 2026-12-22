// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#include "chat_request.h"

#include <algorithm>

namespace rkllm_server {

bool validate_chat_request(const OrderedJson& body, std::string* error) {
    if (!body.is_object() || !body.contains("messages") ||
        !body["messages"].is_array() || body["messages"].empty()) {
        *error = "field 'messages' must be a non-empty array";
        return false;
    }
    for (const OrderedJson& message : body["messages"]) {
        if (!message.is_object() || !message.contains("role") ||
            !message["role"].is_string()) {
            *error = "each message must have a string role";
            return false;
        }
        const std::string role = message["role"].get<std::string>();
        if (role != "system" && role != "user" && role != "assistant" &&
            role != "tool") {
            *error = "message role must be system, user, assistant or tool";
            return false;
        }
        if (message.contains("content") && !message["content"].is_null()) {
            const OrderedJson& content = message["content"];
            if (!content.is_string() && !content.is_array()) {
                *error = "message content must be a string, an array or null";
                return false;
            }
            if (content.is_array()) {
                for (const OrderedJson& part : content) {
                    if (!part.is_object() || !part.contains("type") ||
                        !part["type"].is_string()) {
                        *error = "each content part must have a string type";
                        return false;
                    }
                    const std::string type = part["type"].get<std::string>();
                    if (type != "text" && type != "image_url" && type != "input_audio") {
                        *error = "unsupported content type: " + type;
                        return false;
                    }
                    if (type == "text" &&
                        (!part.contains("text") || !part["text"].is_string())) {
                        *error = "text content must have a string text field";
                        return false;
                    }
                    if (type != "text" && role != "user") {
                        *error = "image_url and input_audio are only supported in user messages";
                        return false;
                    }
                }
            }
        }
        if (message.contains("tool_calls") && !message["tool_calls"].is_array()) {
            *error = "message tool_calls must be an array";
            return false;
        }
    }
    if (body.contains("session_id") &&
        (!body["session_id"].is_string() || body["session_id"].get<std::string>().empty())) {
        *error = "session_id must be a non-empty string";
        return false;
    }
    if (body.contains("session_mode")) {
        if (!body["session_mode"].is_string()) {
            *error = "session_mode must be auto, append or replace";
            return false;
        }
        const std::string mode = body["session_mode"].get<std::string>();
        if (mode != "auto" && mode != "append" && mode != "replace") {
            *error = "session_mode must be auto, append or replace";
            return false;
        }
    }
    return true;
}

std::size_t latest_media_message(const OrderedJson& messages) {
    std::size_t latest = messages.size();
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const std::string role = messages.at(i).value("role", "");
        if (role == "user") latest = i;
        // A tool reply starts a text continuation. Re-encoding a preceding
        // user image would supply embeddings with no matching placeholder.
        else if (role == "tool") latest = messages.size();
    }
    return latest;
}

OrderedJson trim_chat_messages(
    OrderedJson messages, int max_context, int reserved_output) {
    // Generation is an upper bound. Reserving the full default (4096) in a
    // 4096-token context used to discard every previous turn. Keep at least
    // half the context available to the prompt; Runtime enforces the final
    // token budget using the model's tokenizer.
    const int reserved = std::min(std::max(0, reserved_output), max_context / 2);
    const std::size_t budget = static_cast<std::size_t>(std::max(1, max_context - reserved));
    while (messages.size() > 1 && (messages.dump().size() + 3) / 4 > budget) {
        const std::size_t remove_at = messages.at(0).value("role", "") == "system" ? 1 : 0;
        if (remove_at >= messages.size() - 1) break;
        messages.erase(messages.begin() +
                       static_cast<OrderedJson::difference_type>(remove_at));
    }
    return messages;
}

}  // namespace rkllm_server

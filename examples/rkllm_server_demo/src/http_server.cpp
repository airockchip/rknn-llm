// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#include "http_server.h"
#include "rkllm_capabilities.h"

#include "structured.h"
#include "prompt.h"
#include "chat_request.h"
#include "realtime_session.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <iostream>
#include <memory>
#include <sstream>
#include <thread>

namespace rkllm_server {

namespace {

void json_response(httplib::Response& response, const OrderedJson& body,
                   int status = 200) {
    response.status = status;
    response.set_content(body.dump(), "application/json; charset=utf-8");
}

void api_error(httplib::Response& response, int status,
               const std::string& message, const char* type = NULL) {
    OrderedJson body;
    body["error"]["code"] = status;
    body["error"]["message"] = message;
    body["error"]["type"] = type ? type :
        (status >= 500 ? "server_error" :
         status == 422 ? "invalid_model_output" :
         status == 429 ? "rate_limit_error" : "invalid_request_error");
    json_response(response, body, status);
}

bool parse_json(const httplib::Request& request, OrderedJson* body,
                httplib::Response& response) {
    try {
        *body = OrderedJson::parse(request.body);
        return true;
    } catch (const std::exception& exc) {
        api_error(response, 400, std::string("invalid JSON: ") + exc.what());
        return false;
    }
}

std::string model_name(const Config& config) {
    if (!config.model_alias.empty()) return config.model_alias;
    const std::size_t slash = config.model_path.find_last_of("/\\");
    std::string name = slash == std::string::npos
        ? config.model_path : config.model_path.substr(slash + 1);
    const std::size_t dot = name.find_last_of('.');
    if (dot != std::string::npos) name.erase(dot);
    return name;
}

bool supported_chat_role(const std::string& role) {
    return role == "system" || role == "user" || role == "assistant" ||
           role == "tool";
}

std::string chat_role_label(const std::string& role) {
    if (role == "system") return "System";
    if (role == "assistant") return "Assistant";
    if (role == "tool") return "Tool";
    return "User";
}

std::string media_marker(const std::string& type) {
    if (type == "image") {
        // RKLLM locates multimodal embeddings through these request
        // placeholders. image_start/image_end/image_content are separate
        // decoder metadata, not text markers in the prompt.
        return "<image>";
    }
    // RKLLM locates audio by the modality marker and expands it with the
    // backend-specific start/content/end labels supplied by the runtime.
    return "<audio>";
}

std::string message_text(const OrderedJson& message, bool include_media) {
    if (!message.is_object() || !message.contains("content") ||
        message["content"].is_null()) {
        return "";
    }
    const OrderedJson& content = message["content"];
    if (content.is_string()) return content.get<std::string>();
    if (!content.is_array()) return "";
    std::ostringstream out;
    bool first = true;
    for (std::size_t i = 0; i < content.size(); ++i) {
        const OrderedJson& part = content.at(i);
        if (!part.is_object()) continue;
        const std::string type = part.value("type", "");
        std::string text;
        if (type == "text" && part.contains("text") &&
            part["text"].is_string()) {
            text = part["text"].get<std::string>();
        } else if (include_media && type == "image_url") {
            text = media_marker("image");
        } else if (include_media && type == "input_audio") {
            text = media_marker("audio");
        }
        if (text.empty()) continue;
        if (!first) out << ' ';
        first = false;
        out << text;
    }
    return out.str();
}

std::string assistant_tool_call_text(const OrderedJson& message) {
    if (!message.is_object() || !message.contains("tool_calls") ||
        !message["tool_calls"].is_array()) {
        return "";
    }
    std::ostringstream out;
    for (std::size_t i = 0; i < message["tool_calls"].size(); ++i) {
        const OrderedJson& call = message["tool_calls"].at(i);
        if (!call.is_object() || !call.contains("function") ||
            !call["function"].is_object()) {
            continue;
        }
        OrderedJson payload;
        payload["name"] = call["function"].value("name", "");
        OrderedJson args = OrderedJson::object();
        const OrderedJson& raw = call["function"].contains("arguments")
            ? call["function"]["arguments"] : OrderedJson::object();
        if (raw.is_string()) {
            try {
                args = OrderedJson::parse(raw.get<std::string>());
            } catch (const std::exception&) {
                args = raw;
            }
        } else {
            args = raw;
        }
        payload["arguments"] = args;
        out << "<tool_call>" << payload.dump() << "</tool_call>\n";
    }
    return out.str();
}

std::string strip_tool_call_artifacts(const std::string& input) {
    std::string result = input;
    const std::string open = "<tool_call>";
    while (true) {
        const std::size_t begin = result.find(open);
        if (begin == std::string::npos) break;

        const std::size_t close_call =
            result.find("</tool_call>", begin + open.size());
        const std::size_t close_tool =
            result.find("</tool>", begin + open.size());
        std::size_t end = std::string::npos;
        std::size_t skip = 0;
        if (close_call != std::string::npos) {
            end = close_call;
            skip = std::string("</tool_call>").size();
        } else if (close_tool != std::string::npos) {
            end = close_tool;
            skip = std::string("</tool>").size();
        } else {
            const std::size_t newline = result.find('\n', begin + open.size());
            end = newline == std::string::npos ? result.size() : newline + 1;
        }
        result.erase(begin, end - begin + skip);
    }

    const char* tags[] = {"</tool_call>", "<tool_call>", "</tool>", "<tool>"};
    for (std::size_t i = 0; i < sizeof(tags) / sizeof(tags[0]); ++i) {
        const std::string tag(tags[i]);
        std::size_t position = 0;
        while ((position = result.find(tag, position)) != std::string::npos) {
            result.erase(position, tag.size());
        }
    }

    const std::size_t first = result.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    const std::size_t last = result.find_last_not_of(" \t\r\n");
    return result.substr(first, last - first + 1);
}

bool is_json_object_text(const std::string& text) {
    try {
        return OrderedJson::parse(text).is_object();
    } catch (const std::exception&) {
        return false;
    }
}

std::string build_chat_prompt(
    const OrderedJson& messages, std::string* input_role,
    std::string* system_prompt) {
    std::size_t latest_user = messages.size();
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const OrderedJson& message = messages.at(i);
        if (!message.is_object()) continue;
        const std::string role = message.value("role", "");
        if (role == "system") {
            const std::string content =
                message_text(message, false);
            if (!content.empty()) *system_prompt = content;
        } else if (role == "user" || role == "tool") {
            latest_user = i;
        }
    }
    if (latest_user == messages.size()) return "";
    const bool latest_is_tool =
        messages.at(latest_user).value("role", "") == "tool";

    std::ostringstream transcript;
    std::size_t included = 0;
    transcript << "Conversation history:\n";
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const OrderedJson& message = messages.at(i);
        if (!message.is_object()) continue;
        const std::string role = message.value("role", "");
        if (!supported_chat_role(role) || role == "system") continue;
        std::string content =
            message_text(message, i == latest_user);
        if (role == "assistant") {
            if (latest_is_tool) {
                if (content.empty() &&
                    !assistant_tool_call_text(message).empty()) {
                    content = "The requested tool was executed.";
                }
            } else {
                content += assistant_tool_call_text(message);
            }
        } else if (role == "tool" && latest_is_tool &&
                   !content.empty()) {
            content = "Tool result: " + content;
        }
        if (content.empty()) continue;
        transcript << chat_role_label(role) << ": " << content << "\n";
        ++included;
    }

    const OrderedJson& latest = messages.at(latest_user);
    const std::string latest_content =
        message_text(latest, true) +
        assistant_tool_call_text(latest);
    if (latest_content.empty()) return "";
    *input_role = latest.value("role", "user") == "tool"
        ? "user" : latest.value("role", "user");
    if (included <= 1) return latest_content;
    if (latest.value("role", "user") == "tool") {
        transcript << "Answer the latest user request using the tool result "
                      "above. Do not repeat the tool call, emit tool markup, "
                      "or return only the tool result JSON; write the final "
                      "natural-language answer.";
    } else {
        transcript << "Answer the latest User message using the conversation "
                      "history above.";
    }
    return transcript.str();
}

std::string build_gemma4_prompt(
    const OrderedJson& messages, bool include_media, std::string* input_role,
    std::string* system_prompt) {
    std::size_t latest_user = messages.size();
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const OrderedJson& message = messages.at(i);
        if (!message.is_object()) continue;
        const std::string role = message.value("role", "");
        if (role == "user" || role == "tool") latest_user = i;
        if (role == "system") {
            const std::string content =
                message_text(message, false);
            if (!content.empty()) *system_prompt = content;
        }
    }
    if (latest_user == messages.size()) return "";

    std::ostringstream out;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const OrderedJson& message = messages.at(i);
        if (!message.is_object()) continue;
        const std::string role = message.value("role", "");
        if (role == "system" || !supported_chat_role(role)) continue;
        std::string content =
            message_text(message, include_media && i == latest_user);
        if (role == "assistant") {
            content += assistant_tool_call_text(message);
        } else if (role == "tool") {
            content = "Tool result: " + content;
        }
        if (content.empty()) continue;
        out << "<|turn>" << (role == "assistant" ? "model" : "user")
            << "\n" << content << "<turn|>\n";
    }
    *input_role = messages.at(latest_user).value("role", "user") == "tool"
        ? "user" : messages.at(latest_user).value("role", "user");
    out << "<|turn>model\n";
    return out.str();
}

std::string build_chatml_prompt(const OrderedJson& messages, std::string* system_prompt) {
    const std::size_t media_message = latest_media_message(messages);
    std::ostringstream out;
    bool has_input = false;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const OrderedJson& message = messages.at(i);
        const std::string role = message.value("role", "");
        std::string content = message_text(message, i == media_message);
        if (role == "system") {
            if (!system_prompt->empty() && !content.empty()) *system_prompt += "\n\n";
            *system_prompt += content;
            continue;
        }
        if (role == "assistant") content += assistant_tool_call_text(message);
        if (content.empty()) continue;
        if (role == "user" || role == "tool") has_input = true;
        if (role == "tool") content = "<tool_response>\n" + content + "\n</tool_response>";
        out << "<|im_start|>" << (role == "tool" ? "user" : role) << '\n'
            << content << "<|im_end|>\n";
    }
    if (!has_input) return "";
    out << "<|im_start|>assistant\n";
    return out.str();
}

bool messages_have_media(const OrderedJson& messages) {
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const OrderedJson& message = messages.at(i);
        if (!message.is_object() || !message.contains("content") ||
            !message["content"].is_array()) {
            continue;
        }
        const OrderedJson& content = message["content"];
        for (std::size_t j = 0; j < content.size(); ++j) {
            const OrderedJson& part = content.at(j);
            if (!part.is_object()) continue;
            const std::string type = part.value("type", "");
            if (type == "image_url" || type == "input_audio") return true;
        }
    }
    return false;
}

class SessionProcessing {
public:
    SessionProcessing(SessionManager* sessions, int id_slot, std::mutex* mutex)
        : sessions_(sessions), id_slot_(id_slot), mutex_(mutex) {
        std::lock_guard<std::mutex> lock(*mutex_);
        if (sessions_) sessions_->set_processing(id_slot_, true);
    }
    ~SessionProcessing() {
        std::lock_guard<std::mutex> lock(*mutex_);
        if (sessions_) sessions_->set_processing(id_slot_, false);
    }
private:
    SessionManager* sessions_;
    int id_slot_;
    std::mutex* mutex_;
};

// The route already matches decimal digits. Reject values beyond int
// instead of allowing std::stoi to escape the handler as a 500 response.
int slot_index(const std::string& digits) {
    int value = 0;
    for (char c : digits) {
        const int digit = c - '0';
        if (value > (INT_MAX - digit) / 10) return -1;
        value = value * 10 + digit;
    }
    return value;
}

bool read_float_option(
    const OrderedJson& body, const char* name, float* value,
    std::string* error) {
    if (!body.contains(name)) return true;
    if (!body[name].is_number()) {
        *error = std::string("field '") + name + "' must be a number";
        return false;
    }
    *value = body[name].get<float>();
    if (!std::isfinite(*value)) {
        *error = std::string("field '") + name + "' must be finite";
        return false;
    }
    return true;
}

bool read_int_option(
    const OrderedJson& body, const char* name, int* value,
    std::string* error) {
    if (!body.contains(name)) return true;
    if (!body[name].is_number_integer()) {
        *error = std::string("field '") + name + "' must be an integer";
        return false;
    }
    if ((body[name].is_number_unsigned() &&
         body[name].get<std::uint64_t>() > static_cast<std::uint64_t>(INT_MAX)) ||
        (!body[name].is_number_unsigned() &&
         (body[name].get<std::int64_t>() < INT_MIN ||
          body[name].get<std::int64_t>() > INT_MAX))) {
        *error = std::string("field '") + name + "' is outside the integer range";
        return false;
    }
    *value = body[name].get<int>();
    return true;
}

bool read_bool_option(
    const OrderedJson& body, const char* name, bool* value,
    std::string* error) {
    if (!body.contains(name)) return true;
    if (!body[name].is_boolean()) {
        *error = std::string("field '") + name + "' must be a boolean";
        return false;
    }
    *value = body[name].get<bool>();
    return true;
}

std::string make_chunk(
    const std::string& id, const std::string& model,
    const std::string& content, bool role_chunk,
    const std::string& finish_reason) {
    OrderedJson chunk;
    chunk["id"] = id;
    chunk["object"] = "chat.completion.chunk";
    chunk["created"] = static_cast<std::int64_t>(std::time(NULL));
    chunk["model"] = model;
    OrderedJson choice;
    choice["index"] = 0;
    if (role_chunk) {
        choice["delta"]["role"] = "assistant";
    } else {
        choice["delta"]["content"] = content;
    }
    choice["logprobs"] = nullptr;
    choice["finish_reason"] =
        finish_reason.empty() ? OrderedJson(nullptr)
                              : OrderedJson(finish_reason);
    chunk["choices"].push_back(choice);
    return "data: " + chunk.dump() + "\n\n";
}

std::string make_tool_chunk(
    const std::string& id, const std::string& model,
    const OrderedJson& tool_calls, const std::string& finish_reason) {
    OrderedJson chunk;
    chunk["id"] = id;
    chunk["object"] = "chat.completion.chunk";
    chunk["created"] = static_cast<std::int64_t>(std::time(NULL));
    chunk["model"] = model;
    OrderedJson choice;
    choice["index"] = 0;
    choice["delta"]["tool_calls"] = tool_calls;
    for (std::size_t i = 0; i < tool_calls.size(); ++i) {
        choice["delta"]["tool_calls"][i]["index"] = i;
    }
    choice["logprobs"] = nullptr;
    choice["finish_reason"] =
        finish_reason.empty() ? OrderedJson(nullptr)
                              : OrderedJson(finish_reason);
    chunk["choices"].push_back(choice);
    return "data: " + chunk.dump() + "\n\n";
}

std::string make_finish_chunk(
    const std::string& id, const std::string& model,
    const std::string& finish_reason) {
    OrderedJson chunk;
    chunk["id"] = id;
    chunk["object"] = "chat.completion.chunk";
    chunk["created"] = static_cast<std::int64_t>(std::time(NULL));
    chunk["model"] = model;
    OrderedJson choice;
    choice["index"] = 0;
    choice["delta"] = OrderedJson::object();
    choice["logprobs"] = nullptr;
    choice["finish_reason"] = finish_reason;
    chunk["choices"].push_back(choice);
    return "data: " + chunk.dump() + "\n\n";
}

std::string completion_finish_reason(
    const GenerationResult& result, int max_new_tokens,
    bool has_tool_calls) {
    if (has_tool_calls) return "tool_calls";
    if (!result.stopped && max_new_tokens > 0 &&
        result.completion_tokens >= max_new_tokens) {
        return "length";
    }
    return "stop";
}

bool tool_choice_details(
    const OrderedJson& body, const OrderedJson& tools,
    bool* enabled, bool* required, std::string* required_name,
    std::string* error) {
    *enabled = !tools.empty();
    *required = false;
    required_name->clear();
    if (!body.contains("tool_choice") || body["tool_choice"].is_null()) {
        return true;
    }
    const OrderedJson& choice = body["tool_choice"];
    if (choice.is_string()) {
        const std::string value = choice.get<std::string>();
        if (value == "none") {
            *enabled = false;
        } else if (value == "required") {
            if (tools.empty()) {
                *error = "tool_choice=required needs at least one tool";
                return false;
            }
            *required = true;
        } else if (value != "auto") {
            *error = "tool_choice must be auto, none, required, or a "
                     "function choice object";
            return false;
        }
        return true;
    }
    if (choice.is_object()) {
        if (choice.value("type", "") != "function" ||
            !choice.contains("function") ||
            !choice["function"].is_object() ||
            !choice["function"].contains("name") ||
            !choice["function"]["name"].is_string()) {
            *error = "invalid tool_choice function object";
            return false;
        }
        *required = true;
        *required_name =
            choice["function"]["name"].get<std::string>();
        bool found = false;
        for (std::size_t i = 0; i < tools.size(); ++i) {
            if (tools.at(i).is_object() && tools.at(i).contains("function") &&
                tools.at(i)["function"].value("name", "") ==
                    *required_name) {
                found = true;
                break;
            }
        }
        if (!found) {
            *error = "tool_choice names an undefined function";
            return false;
        }
        return true;
    }
    *error = "tool_choice must be a string or object";
    return false;
}

bool extract_schema(
    const OrderedJson& body, bool* requested, OrderedJson* schema,
    std::string* error) {
    *requested = false;
    *schema = OrderedJson::object();
    if (body.contains("json_schema") && !body["json_schema"].is_null()) {
        if (!body["json_schema"].is_object()) {
            *error = "field 'json_schema' must be an object";
            return false;
        }
        *schema = body["json_schema"];
        *requested = true;
        return true;
    }
    if (!body.contains("response_format") ||
        body["response_format"].is_null()) {
        return true;
    }
    const OrderedJson& format = body["response_format"];
    if (!format.is_object() || !format.contains("type") ||
        !format["type"].is_string()) {
        *error = "response_format must be an object with a string type";
        return false;
    }
    const std::string type = format["type"].get<std::string>();
    if (type == "text") return true;
    if (type == "json_object") {
        (*schema)["type"] = "object";
        *requested = true;
        return true;
    }
    if (type == "json_schema") {
        if (!format.contains("json_schema") ||
            !format["json_schema"].is_object() ||
            !format["json_schema"].contains("schema") ||
            !format["json_schema"]["schema"].is_object()) {
            *error = "response_format.json_schema.schema must be an object";
            return false;
        }
        *schema = format["json_schema"]["schema"];
        *requested = true;
        return true;
    }
    *error = "unsupported response_format.type: " + type;
    return false;
}

bool validate_tools(const OrderedJson& tools, std::string* error) {
    if (!tools.is_array()) {
        *error = "field 'tools' must be an array";
        return false;
    }
    for (std::size_t i = 0; i < tools.size(); ++i) {
        const OrderedJson& tool = tools.at(i);
        if (!tool.is_object() || tool.value("type", "") != "function" ||
            !tool.contains("function") ||
            !tool["function"].is_object() ||
            !tool["function"].contains("name") ||
            !tool["function"]["name"].is_string()) {
            *error = "each tool must be an OpenAI function tool";
            return false;
        }
        const OrderedJson& function = tool["function"];
        if (function.contains("parameters") &&
            !function["parameters"].is_object() &&
            !function["parameters"].is_boolean()) {
            *error = "tool function parameters must be a JSON Schema object";
            return false;
        }
    }
    return true;
}

bool encode_request_media(
    const OrderedJson& messages, MultimodalEncoder* encoder,
    MultimodalFeatures* features, std::string* error) {
    const std::size_t latest_user = latest_media_message(messages);
    if (latest_user == messages.size()) return true;
    const OrderedJson& content = messages.at(latest_user).contains("content")
        ? messages.at(latest_user)["content"] : OrderedJson();
    if (!content.is_array()) return true;
    for (std::size_t i = 0; i < content.size(); ++i) {
        const OrderedJson& part = content.at(i);
        if (!part.is_object()) continue;
        const std::string type = part.value("type", "");
        std::string bytes;
        std::string mime;
        if (type == "image_url") {
            if (!part.contains("image_url") ||
                !part["image_url"].is_object() ||
                !part["image_url"].contains("url") ||
                !part["image_url"]["url"].is_string()) {
                *error = "image_url.url must be a string";
                return false;
            }
            if (!decode_data_uri(
                    part["image_url"]["url"].get<std::string>(),
                    &bytes, &mime, error)) {
                return false;
            }
            MultimodalFeatures one;
            if (!encoder->encode_image(bytes, &one, error)) return false;
            if (features->image_count > 0 &&
                features->image_tokens != one.image_tokens) {
                *error = "multiple images must produce the same token count";
                return false;
            }
            features->image_embedding.insert(
                features->image_embedding.end(),
                one.image_embedding.begin(), one.image_embedding.end());
            features->image_tokens = one.image_tokens;
            ++features->image_count;
            features->image_width = one.image_width;
            features->image_height = one.image_height;
        } else if (type == "input_audio") {
            if (encoder->qwen3_asr_backend() && features->has_embedding_input()) {
                *error = "Qwen3-ASR accepts exactly one audio input per request";
                return false;
            }
            if (!part.contains("input_audio") ||
                !part["input_audio"].is_object()) {
                *error = "input_audio must be an object";
                return false;
            }
            const OrderedJson& input = part["input_audio"];
            const bool has_data =
                input.contains("data") && input["data"].is_string();
            const bool has_path =
                input.contains("path") && input["path"].is_string();
            if (has_data == has_path) {
                *error = "input_audio requires exactly one of data or path";
                return false;
            }
            const std::string format = input.value("format", "wav");
            std::string audio_uri = has_path
                ? input["path"].get<std::string>()
                : input["data"].get<std::string>();
            if (has_data && audio_uri.compare(0, 5, "data:") != 0) {
                audio_uri = "data:audio/wav;base64," + audio_uri;
            }
            if (!decode_data_uri(audio_uri,
                                 &bytes, &mime, error)) {
                return false;
            }
            MultimodalFeatures one;
            if (!encoder->encode_audio(bytes, format, &one, error)) {
                return false;
            }
            if (features->audio_count > 0 &&
                features->audio_tokens != one.audio_tokens) {
                *error = "multiple audio inputs must produce the same token "
                         "count";
                return false;
            }
            features->audio_embedding.insert(
                features->audio_embedding.end(),
                one.audio_embedding.begin(), one.audio_embedding.end());
            features->audio_tokens = one.audio_tokens;
            ++features->audio_count;
            if (one.has_embedding_input()) {
                features->input_embedding.insert(
                    features->input_embedding.end(),
                    one.input_embedding.begin(),
                    one.input_embedding.end());
                features->input_tokens += one.input_tokens;
                features->uses_embedding_input = true;
            }
        }
    }
    if (features->has_embedding_input() && features->has_image()) {
        *error = "Qwen3-ASR audio cannot be combined with image input";
        return false;
    }
    return true;
}

OrderedJson merge_session_messages(
    const OrderedJson& incoming, const OrderedJson& existing,
    bool use_session, const OrderedJson& body) {
    if (!use_session || existing.empty()) return incoming;
    const std::string mode = body.value("session_mode", "auto");
    if (mode == "replace") return incoming;
    if (mode == "append") {
        OrderedJson merged = existing;
        for (std::size_t i = 0; i < incoming.size(); ++i) {
            merged.push_back(incoming.at(i));
        }
        return merged;
    }
    if (incoming.size() == 1 && incoming.at(0).is_object() &&
        incoming.at(0).value("role", "") == "user") {
        OrderedJson merged = existing;
        merged.push_back(incoming.at(0));
        return merged;
    }
    return incoming;
}

OrderedJson openai_tool_calls(
    const std::vector<ToolCall>& calls, const std::string& request_id) {
    OrderedJson result = OrderedJson::array();
    for (std::size_t i = 0; i < calls.size(); ++i) {
        OrderedJson call;
        call["id"] = "call_" + request_id + "_" + std::to_string(i);
        call["type"] = "function";
        call["function"]["name"] = calls[i].name;
        call["function"]["arguments"] = calls[i].arguments;
        result.push_back(call);
    }
    return result;
}

OrderedJson assistant_message(
    const OrderedJson& tool_calls, const std::string& content) {
    OrderedJson message;
    message["role"] = "assistant";
    if (!tool_calls.empty()) {
        message["content"] = nullptr;
        message["tool_calls"] = tool_calls;
    } else {
        message["content"] = content;
    }
    return message;
}

std::size_t estimate_text_tokens(const std::string& text) {
    std::size_t ascii_chars = 0;
    std::size_t non_ascii_chars = 0;
    for (std::size_t i = 0; i < text.size();) {
        const unsigned char ch = static_cast<unsigned char>(text[i]);
        if (ch < 0x80) {
            ++ascii_chars;
            ++i;
        } else {
            ++non_ascii_chars;
            if ((ch & 0xE0u) == 0xC0u) i += 2;
            else if ((ch & 0xF0u) == 0xE0u) i += 3;
            else if ((ch & 0xF8u) == 0xF0u) i += 4;
            else ++i;
            if (i > text.size()) i = text.size();
        }
    }
    const std::size_t ascii_tokens = (ascii_chars + 3) / 4;
    return std::max<std::size_t>(1, ascii_tokens + non_ascii_chars);
}

std::size_t effective_prompt_tokens(
    const GenerationResult& result, const std::string& prompt,
    const GenerationOptions& options) {
    if (result.prompt_tokens > 0) {
        return static_cast<std::size_t>(result.prompt_tokens);
    }
    std::size_t media_tokens = 0;
    if (options.multimodal) {
        if (options.multimodal->has_embedding_input()) {
            media_tokens = options.multimodal->input_tokens;
        } else {
            media_tokens =
                options.multimodal->image_count *
                    options.multimodal->image_tokens +
                options.multimodal->audio_count *
                    options.multimodal->audio_tokens;
        }
    }
    return estimate_text_tokens(prompt) + media_tokens;
}

std::uint64_t realtime_now_ms() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

bool send_realtime_event(
    httplib::ws::WebSocket& websocket,
    const OrderedJson& event,
    std::string* error = NULL) {
    if (websocket.send(event.dump())) return true;
    if (error) *error = "WebSocket send failed";
    return false;
}

bool send_realtime_error(
    httplib::ws::WebSocket& websocket,
    const std::string& code,
    const std::string& message,
    std::string* error = NULL) {
    OrderedJson event;
    event["type"] = "error";
    event["error"]["type"] = "invalid_request_error";
    event["error"]["code"] = code;
    event["error"]["message"] = message;
    return send_realtime_event(websocket, event, error);
}

bool realtime_json_u64(
    const OrderedJson& object, const char* name, std::uint64_t* value,
    std::string* error) {
    if (!object.contains(name)) return true;
    if (!object[name].is_number_unsigned() &&
        !object[name].is_number_integer()) {
        *error = std::string("field '") + name +
                 "' must be a non-negative integer";
        return false;
    }
    if (object[name].is_number_integer() &&
        !object[name].is_number_unsigned() &&
        object[name].get<std::int64_t>() < 0) {
        *error = std::string("field '") + name +
                 "' must be a non-negative integer";
        return false;
    }
    *value = object[name].get<std::uint64_t>();
    return true;
}

bool apply_realtime_sampling(
    const OrderedJson& source,
    GenerationOptions* options,
    std::string* error) {
    if (!read_int_option(source, "max_output_tokens",
                           &options->max_new_tokens, error) ||
        !read_int_option(source, "max_tokens",
                           &options->max_new_tokens, error) ||
        !read_int_option(source, "top_k", &options->top_k, error) ||
        !read_float_option(source, "top_p", &options->top_p, error) ||
        !read_float_option(source, "temperature",
                             &options->temperature, error) ||
        !read_float_option(source, "repeat_penalty",
                             &options->repeat_penalty, error) ||
        !read_float_option(source, "frequency_penalty",
                             &options->frequency_penalty, error) ||
        !read_float_option(source, "presence_penalty",
                             &options->presence_penalty, error) ||
        !read_bool_option(source, "enable_thinking",
                            &options->enable_thinking, error)) {
        return false;
    }
    if (source.contains("sampling")) {
        if (!source["sampling"].is_object()) {
            *error = "session.sampling must be an object";
            return false;
        }
        if (!apply_realtime_sampling(source["sampling"], options, error)) {
            return false;
        }
    }
    if (options->max_new_tokens <= 0 || options->top_k < 0 ||
        options->top_p <= 0.0f || options->top_p > 1.0f ||
        options->temperature < 0.0f ||
        options->repeat_penalty <= 0.0f) {
        *error = "invalid realtime sampling parameters";
        return false;
    }
    return true;
}

bool realtime_item_text(
    const OrderedJson& event, std::string* text, std::string* error) {
    if (!event.contains("item") || !event["item"].is_object()) {
        *error = "conversation.item.create requires an item object";
        return false;
    }
    const OrderedJson& item = event["item"];
    if (item.contains("type") && item["type"] != "message") {
        *error = "only message items are supported";
        return false;
    }
    if (item.contains("role") && item["role"] != "user") {
        *error = "only user input items are supported";
        return false;
    }
    if (!item.contains("content") || !item["content"].is_array()) {
        *error = "item.content must be an array";
        return false;
    }
    text->clear();
    for (std::size_t i = 0; i < item["content"].size(); ++i) {
        const OrderedJson& part = item["content"].at(i);
        if (!part.is_object() ||
            !part.contains("type") || part["type"] != "input_text" ||
            !part.contains("text") || !part["text"].is_string()) {
            *error = "only input_text content parts are supported";
            return false;
        }
        *text += part["text"].get<std::string>();
    }
    return true;
}

}  // namespace

HttpServer::HttpServer(
    const Config& config, RkllmRuntime* runtime, SystemOneService* systemone)
    : config_(config),
      runtime_(runtime),
      systemone_(systemone),
      multimodal_(config),
      inference_queue_(1, config.queue_size),
      sessions_(config.n_session),
      realtime_owner_active_(false),
      shutdown_flag_(NULL),
      requests_total_(0),
      requests_failed_(0),
      systemone_requests_(0),
      chat_requests_(0),
      prompt_tokens_total_(0),
      generated_tokens_total_(0),
      tool_call_requests_(0),
      structured_requests_(0),
      realtime_connections_(0),
      realtime_chunks_(0) {
    setup_routes();
}

void HttpServer::set_shutdown_flag(std::atomic<bool>* flag) {
    shutdown_flag_ = flag;
}

bool HttpServer::listen() {
    std::string media_error;
    if (!multimodal_.initialize(&media_error)) {
        std::cerr << "[multimodal] " << media_error << std::endl;
        return false;
    }
    if (shutdown_flag_ && shutdown_flag_->load()) return true;
    server_.set_payload_max_length(64u * 1024u * 1024u);
    server_.set_read_timeout(config_.request_timeout, 0);
    if (config_.log_level >= 1) {
        server_.set_logger([](const httplib::Request& request,
                              const httplib::Response& response) {
            std::cerr << "[http] " << request.method << ' ' << request.path
                      << " -> " << response.status << std::endl;
        });
    }
    server_.new_task_queue = [this]() {
        const int workers = std::max(16, config_.queue_size + 8);
        return new httplib::ThreadPool(static_cast<std::size_t>(workers));
    };
    if (!server_.bind_to_port(config_.host.c_str(), config_.port)) {
        std::cerr << "[http] cannot bind to " << config_.host << ':' << config_.port
                  << "; check the address and whether the port is in use" << std::endl;
        return false;
    }
    if (shutdown_flag_ && shutdown_flag_->load()) {
        server_.stop();
        return true;
    }
    std::cout << "[http] listening on " << config_.host << ':' << config_.port
              << std::endl;
    return server_.listen_after_bind();
}

void HttpServer::stop() {
    inference_queue_.close();
    if (runtime_) runtime_->abort();
    server_.stop();
}

void HttpServer::setup_routes() {
    auto health_handler = [this](const httplib::Request&,
                                 httplib::Response& response) {
        OrderedJson body;
        const bool ready = runtime_ && runtime_->is_ready();
        body["status"] = ready ? "ok" : "loading";
        body["model_loaded"] = ready;
        body["runtime_tokenizer"] = "internal";
        body["vision_model"] = !config_.vision_model_path.empty();
        body["audio_model"] = !config_.audio_model_path.empty();
        body["audio_backend"] = multimodal_.audio_backend_name();
        body["realtime_streaming"] = config_.realtime_enabled;
        if (systemone_) body["systemone"] = systemone_->status();
        json_response(response, body, ready ? 200 : 503);
    };
    server_.Get("/health", health_handler);
    server_.Get("/v1/health", health_handler);

    server_.Get("/props", [this](const httplib::Request&,
                                 httplib::Response& response) {
        OrderedJson body;
        body["model"] = model_name(config_);
        body["alias"] = model_name(config_);
        body["model_path"] = config_.model_path;
        body["target_platform"] = config_.target_platform;
        body["build_type"] = config_.build_type;
        body["n_ctx"] = config_.max_context_len;
        body["n_predict"] = config_.max_new_tokens;
        body["threads"] = config_.threads;
        body["cpu_mask"] = runtime_->effective_cpu_mask();
        body["prompt_cache"] = !config_.prompt_cache_path.empty();
        body["runtime_tokenizer"] = "internal";
        body["realtime_tokenizer"] =
            config_.realtime_enabled ? "runtime" : "";
        body["n_session"] = config_.n_session;
        body["queue_size"] = config_.queue_size;
        body["n_batch"] = config_.n_batch;
        body["temp"] = config_.temperature;
        body["top_k"] = config_.top_k;
        body["top_p"] = config_.top_p;
        body["repeat_penalty"] = config_.repeat_penalty;
        body["presence_penalty"] = config_.presence_penalty;
        body["frequency_penalty"] = config_.frequency_penalty;
        body["id_slot"] = 0;
        body["kv_cache_size"] = runtime_->kv_cache_size();
        body["model2"] = config_.vision_model_path;
        body["model3"] = config_.audio_model_path;
        body["audio_backend"] = multimodal_.audio_backend_name();
        body["chat_template"] = resolve_chat_template(config_.chat_template, config_.model_path);
        body["img_start"] = config_.image_start;
        body["img_end"] = config_.image_end;
        body["img_content"] = config_.image_content;
        if (multimodal_.qwen3_asr_backend()) {
            body["audio_start"] = "<|audio_start|>";
            body["audio_end"] = "<|audio_end|>";
            body["audio_content"] = "<|audio_pad|>";
        } else {
            body["audio_start"] = config_.audio_start;
            body["audio_end"] = config_.audio_end;
            body["audio_content"] = config_.audio_content;
        }
        body["capabilities"]["function_calling"] = true;
        body["capabilities"]["json_schema"] = true;
        body["capabilities"]["json_schema_native_grammar"] = false;
        body["capabilities"]["image"] = multimodal_.vision_available();
        body["capabilities"]["audio"] = multimodal_.audio_available();
        body["capabilities"]["audio_full_embedding"] =
            multimodal_.qwen3_asr_backend();
        body["capabilities"]["native_kv_save_load"] = false;
        body["capabilities"]["input_streaming"] =
            config_.realtime_enabled;
        body["capabilities"]["linear_attention_checkpoint"] =
            RKLLM_CHECKPOINT_API &&
            config_.checkpoint_max_count > 0;
        body["capabilities"]["checkpoint_compiled"] =
            RKLLM_CHECKPOINT_API != 0;
        body["checkpoint"]["enabled"] =
            config_.checkpoint_max_count > 0;
        body["checkpoint"]["start_pos"] =
            config_.checkpoint_start_pos;
        body["checkpoint"]["interval"] =
            config_.checkpoint_interval;
        body["checkpoint"]["max_count"] =
            config_.checkpoint_max_count;
        body["checkpoint"]["tail_overwrite"] =
            config_.checkpoint_tail_overwrite;
        if (config_.realtime_enabled) {
            body["realtime"] = OrderedJson::parse(
                R"({"enabled":true,"path":"/v1/realtime","protocol":"realtime","max_active":1,"chat_template":"chatml"})");
            body["realtime"]["tokenizer"] = "runtime";
        } else {
            OrderedJson disabled;
            disabled["enabled"] = false;
            body["realtime"] = disabled;
        }
        body["systemone"] = systemone_ ? systemone_->status() : OrderedJson();
        json_response(response, body);
    });

    server_.Get("/slots", [this](const httplib::Request&,
                                 httplib::Response& response) {
        OrderedJson body = sessions_.status_json();
        for (std::size_t i = 0; i < body.size(); ++i) {
            body[i]["n_ctx"] = config_.max_context_len;
            body[i]["n_predict"] = config_.max_new_tokens;
            body[i]["kv_cache_size"] = i == 0
                ? runtime_->kv_cache_size() : 0;
            body[i]["runtime"] = "rkllm";
        }
        json_response(response, body);
    });

    server_.Post(R"(/slots/(\d+)/kvcache/clear)",
        [this](const httplib::Request& request,
               httplib::Response& response) {
        handle_slot_action(request, response, slot_index(request.matches[1].str()),
                           "kvcache_clear");
    });
    server_.Post(R"(/slots/(\d+)/reset)",
        [this](const httplib::Request& request,
               httplib::Response& response) {
        handle_slot_action(request, response, slot_index(request.matches[1].str()),
                           "reset");
    });
    server_.Post(R"(/slots/(\d+)/interrupt)",
        [this](const httplib::Request& request,
               httplib::Response& response) {
        handle_slot_action(request, response, slot_index(request.matches[1].str()),
                           "interrupt");
    });
    server_.Post(R"(/slots/(\d+)/kvcache/(save|load))",
        [this](const httplib::Request& request,
               httplib::Response& response) {
        handle_slot_action(request, response, slot_index(request.matches[1].str()),
                           "kvcache_" + request.matches[2].str());
    });
    server_.Post(R"(/slots/(\d+)/(pause|resume))",
        [this](const httplib::Request& request,
               httplib::Response& response) {
        handle_slot_action(request, response, slot_index(request.matches[1].str()),
                           request.matches[2].str());
    });

    server_.Get("/metrics", [this](const httplib::Request&,
                                   httplib::Response& response) {
        if (!config_.metrics_enabled) {
            api_error(response, 404, "metrics endpoint is disabled");
            return;
        }
        response.status = 200;
        response.set_content(metrics_text(),
                             "text/plain; version=0.0.4");
    });

    server_.Get("/v1/models", [this](const httplib::Request&,
                                     httplib::Response& response) {
        OrderedJson item;
        item["id"] = model_name(config_);
        item["object"] = "model";
        item["created"] = static_cast<std::int64_t>(std::time(NULL));
        item["owned_by"] = "rkllm";
        OrderedJson body;
        body["object"] = "list";
        body["data"].push_back(item);
        json_response(response, body);
    });

    server_.Post("/v1/systemone", [this](const httplib::Request& request,
                                         httplib::Response& response) {
        handle_systemone(request, response);
    });
    server_.Post("/v1/systemone/auto", [this](const httplib::Request& request,
                                               httplib::Response& response) {
        handle_systemone(request, response);
    });
    server_.Get("/v1/systemone/auto/ping", [this](const httplib::Request&,
                                                  httplib::Response& response) {
        if (!systemone_ || !systemone_->enabled()) {
            api_error(response, 404, "System One is disabled");
            return;
        }
        json_response(response, systemone_->status());
    });
    server_.Post("/v1/systemone/encode", [this](const httplib::Request& request,
                                                 httplib::Response& response) {
        if (!systemone_ || !systemone_->enabled()) {
            api_error(response, 404, "System One is disabled");
            return;
        }
        OrderedJson body;
        if (!parse_json(request, &body, response)) return;
        if (!body.is_object() || !body.contains("text") ||
            !body["text"].is_string()) {
            api_error(response, 400, "required field 'text' must be a string");
            return;
        }
        bool decode = false;
        std::string error;
        if (!read_bool_option(body, "decode", &decode, &error)) {
            api_error(response, 400, error);
            return;
        }
        const ApiResult result = systemone_->encode(
            body["text"].get<std::string>(), decode);
        json_response(response, result.body, result.status);
    });

    server_.Post("/v1/chat/completions",
        [this](const httplib::Request& request,
               httplib::Response& response) {
            handle_chat(request, response);
        });
    if (config_.realtime_enabled) {
        server_.WebSocket(
            "/v1/realtime",
            [this](const httplib::Request& request,
                   httplib::ws::WebSocket& websocket) {
                handle_realtime(request, websocket);
            },
            [](const std::vector<std::string>& protocols) {
                for (std::size_t i = 0; i < protocols.size(); ++i) {
                    if (protocols[i] == "realtime") return protocols[i];
                }
                return std::string();
            });
    }

    server_.set_error_handler([](const httplib::Request&,
                                 httplib::Response& response) {
        if (response.status == 404 && response.body.empty()) {
            api_error(response, 404, "route not found");
        }
    });
}

bool HttpServer::acquire_realtime_owner(std::string* error) {
    std::lock_guard<std::mutex> lock(realtime_owner_mutex_);
    if (realtime_owner_active_) {
        if (error) {
            *error =
                "another WebSocket realtime session owns the runtime";
        }
        return false;
    }
    realtime_owner_active_ = true;
    return true;
}

void HttpServer::release_realtime_owner() {
    std::lock_guard<std::mutex> lock(realtime_owner_mutex_);
    realtime_owner_active_ = false;
}

bool HttpServer::realtime_owner_is_active() const {
    std::lock_guard<std::mutex> lock(realtime_owner_mutex_);
    return realtime_owner_active_;
}

void HttpServer::handle_realtime(
    const httplib::Request& request, httplib::ws::WebSocket& websocket) {
    if (config_.log_level >= 1) {
        std::cerr << "[http] WS /v1/realtime connect from "
                  << request.remote_addr << std::endl;
    }
    const std::uint64_t request_sequence = requests_total_.fetch_add(1) + 1;
    realtime_connections_.fetch_add(1);
    if (!config_.realtime_enabled || !runtime_) {
        const char* message = !config_.realtime_enabled
            ? "realtime input streaming is disabled"
            : "RKLLM runtime is unavailable";
        send_realtime_error(websocket, "realtime_unavailable", message);
        websocket.close(httplib::ws::CloseStatus::UnsupportedData, message);
        return;
    }

    std::string owner_error;
    if (!acquire_realtime_owner(&owner_error)) {
        requests_failed_.fetch_add(1);
        send_realtime_error(
            websocket, "realtime_session_conflict", owner_error);
        websocket.close(httplib::ws::CloseStatus::PolicyViolation,
                        owner_error);
        return;
    }
    struct RealtimeOwnerRelease {
        HttpServer* server;
        explicit RealtimeOwnerRelease(HttpServer* owner) : server(owner) {}
        ~RealtimeOwnerRelease() { server->release_realtime_owner(); }
    } owner_release(this);

    BoundedInferenceQueue::Lease inference_lease;
    std::string queue_error;
    if (!inference_queue_.acquire(
            config_.request_timeout, &inference_lease, &queue_error)) {
        requests_failed_.fetch_add(1);
        send_realtime_error(
            websocket, "inference_unavailable", queue_error);
        websocket.close(httplib::ws::CloseStatus::InternalError,
                        queue_error);
        return;
    }
    std::unique_lock<std::mutex> npu_lock(npu_mutex_);
    if (shutdown_flag_ && shutdown_flag_->load()) {
        requests_failed_.fetch_add(1);
        send_realtime_error(
            websocket, "server_stopping", "server is shutting down");
        websocket.close(httplib::ws::CloseStatus::GoingAway,
                        "server is shutting down");
        return;
    }

    const std::string session_id =
        "rpc-" + std::to_string(static_cast<long long>(std::time(NULL))) +
        "-" + std::to_string(request_sequence);
    if (config_.log_level >= 1) {
        std::cerr << "[ws] session=" << session_id << " OPEN" << std::endl;
    }
    std::string stream_error;
    if (!runtime_->prompt_cache_begin(session_id, &stream_error)) {
        requests_failed_.fetch_add(1);
        send_realtime_error(
            websocket, "realtime_runtime_unavailable", stream_error);
        websocket.close(httplib::ws::CloseStatus::InternalError,
                        stream_error);
        return;
    }
    bool runtime_owned = true;
    auto release_runtime = [&]() {
        if (!runtime_owned) return;
        std::string finish_error;
        runtime_->prompt_cache_finish(session_id, &finish_error);
        runtime_owned = false;
        if (!finish_error.empty() && config_.log_level >= 1) {
            std::cerr << "[realtime] " << finish_error << std::endl;
        }
    };

    std::uint64_t idle_deadline =
        realtime_now_ms() +
        static_cast<std::uint64_t>(config_.realtime_idle_timeout) * 1000;
    OrderedJson created;
    created["type"] = "session.created";
    created["session"]["id"] = session_id;
    created["session"]["object"] = "realtime.session";
    created["session"]["model"] = model_name(config_);
    created["session"]["state"] = "ready";
    created["session"]["tokenizer"] = "runtime";
    created["session"]["input_modalities"].push_back("text");
    created["session"]["max_context_tokens"] = config_.max_context_len;
    created["session"]["prefill_timeout_ms"] = nullptr;
    created["session"]["max_chunk_bytes"] =
        config_.realtime_max_chunk_bytes;
    created["session"]["max_chunks"] = config_.realtime_max_chunks;
    if (!send_realtime_event(websocket, created)) {
        release_runtime();
        return;
    }

    GenerationOptions options;
    options.max_new_tokens = config_.max_new_tokens;
    options.top_k = config_.top_k;
    options.top_p = config_.top_p;
    options.temperature = config_.temperature;
    options.repeat_penalty = config_.repeat_penalty;
    options.frequency_penalty = config_.frequency_penalty;
    options.presence_penalty = config_.presence_penalty;
    options.enable_thinking = false;
    options.multimodal = NULL;

    RealtimePromptParts parts;
    std::string system_prompt;
    RealtimeInputSession input;
    std::string setup_error;
    if (!build_realtime_chatml_parts(
            "", config_.model_path, options.enable_thinking,
            &parts, &setup_error)) {
        requests_failed_.fetch_add(1);
        send_realtime_error(
            websocket, "prompt_cache_setup_failed", setup_error);
        release_runtime();
        websocket.close(httplib::ws::CloseStatus::InternalError,
                        setup_error);
        return;
    }
    input.begin(parts, config_.realtime_max_chunk_bytes,
                config_.realtime_max_chunks, realtime_now_ms());
    if (!input.mark_ready(&setup_error)) {
        requests_failed_.fetch_add(1);
        send_realtime_error(
            websocket, "prompt_cache_setup_failed", setup_error);
        release_runtime();
        websocket.close(httplib::ws::CloseStatus::InternalError,
                        setup_error);
        return;
    }
    auto reset_cache = [&](std::string* error) -> bool {
        release_runtime();
        if (!runtime_->prompt_cache_begin(session_id, error)) return false;
        runtime_owned = true;
        return true;
    };
    auto reset_input = [&](const std::string& system,
                           std::string* error) -> bool {
        RealtimePromptParts next;
        if (!build_realtime_chatml_parts(
                system, config_.model_path, options.enable_thinking,
                &next, error) ||
            !reset_cache(error)) {
            return false;
        }
        parts = next;
        system_prompt = system;
        input.begin(parts, config_.realtime_max_chunk_bytes,
                    config_.realtime_max_chunks, realtime_now_ms());
        return input.mark_ready(error);
    };
    auto fail_realtime = [&](const std::string& code,
                             const std::string& message) {
        requests_failed_.fetch_add(1);
        send_realtime_error(websocket, code, message);
        release_runtime();
        websocket.close(httplib::ws::CloseStatus::InternalError, message);
    };
    auto update_prefill_state = [](const PromptCachePrefillResult& prefill,
                                   int previous_kv_size,
                                   OrderedJson* event) {
        const int total_tokens = prefill.kv_cache_size;
        const int new_tokens = prefill.prefilled_tokens;
        (*event)["prefilled_tokens"] = new_tokens;
        (*event)["kv_cache_size"] = total_tokens;
        (*event)["reused_tokens"] =
            std::max(0, total_tokens - new_tokens);
        if (new_tokens == 0 && total_tokens < previous_kv_size) {
            (*event)["cache_behavior"] = "tail_truncated";
        } else if (new_tokens < total_tokens) {
            (*event)["cache_behavior"] = "prefix_reused";
        } else {
            (*event)["cache_behavior"] = "full_recompute";
        }
    };

    OrderedJson pending_event;
    bool has_pending_event = false;
    bool pending_final_append_generate = false;
    while (!shutdown_flag_ || !shutdown_flag_->load()) {
        std::string message;
        if (has_pending_event) {
            message = pending_event.dump();
            has_pending_event = false;
        } else {
            const std::uint64_t now = realtime_now_ms();
            if (now >= idle_deadline) {
                send_realtime_error(
                    websocket, "realtime_idle_timeout",
                    "realtime idle timeout while waiting for input");
                release_runtime();
                websocket.close(httplib::ws::CloseStatus::GoingAway,
                                "idle timeout");
                return;
            }
            // Poll in one-second windows. WebSocket control frames
            // (heartbeat ping/pong) are consumed inside read() and must not
            // restart a large socket timeout, otherwise the wall-clock idle
            // deadline is missed.
            websocket.set_read_timeout(1, 0);
            const httplib::ws::ReadResult read_result =
                websocket.read(message);
            if (read_result == httplib::ws::Timeout) continue;
            if (read_result == httplib::ws::Binary) {
                send_realtime_error(
                    websocket, "unsupported_binary",
                    "realtime accepts JSON text only");
                release_runtime();
                websocket.close(
                    httplib::ws::CloseStatus::UnsupportedData,
                    "binary messages are unsupported");
                return;
            }
            if (read_result != httplib::ws::Text) {
                if (config_.log_level >= 1) {
                    std::cerr << "[ws] session=" << session_id
                              << " DISCONNECT" << std::endl;
                }
                release_runtime();
                return;
            }
            idle_deadline =
                realtime_now_ms() +
                static_cast<std::uint64_t>(
                    config_.realtime_idle_timeout) * 1000;
        }

        OrderedJson event;
        try {
            event = OrderedJson::parse(message);
        } catch (const std::exception& exc) {
            send_realtime_error(
                websocket, "invalid_json",
                std::string("invalid JSON: ") + exc.what());
            continue;
        }
        if (!event.is_object() || !event.contains("type") ||
            !event["type"].is_string()) {
            send_realtime_error(
                websocket, "invalid_event",
                "event.type must be a string");
            continue;
        }
        const std::string type = event["type"].get<std::string>();
        if (config_.log_level >= 2 ||
            (config_.log_level >= 1 &&
             (type == "session.update" ||
              type == "response.create" ||
              type == "response.cancel" ||
              type == "session.close"))) {
            std::cerr << "[ws] session=" << session_id
                      << " event=" << type << std::endl;
        }

        if (type == "session.close") {
            if (config_.log_level >= 1) {
                std::cerr << "[ws] session=" << session_id
                          << " CLOSE reason=session.close" << std::endl;
            }
            release_runtime();
            websocket.close(httplib::ws::CloseStatus::Normal);
            return;
        }
        if (type == "session.update") {
            if (input.chunk_count() != 0) {
                send_realtime_error(
                    websocket, "session_already_started",
                    "session settings cannot change after input");
                continue;
            }
            if (!event.contains("session") ||
                !event["session"].is_object()) {
                send_realtime_error(
                    websocket, "invalid_session",
                    "session.update requires session");
                continue;
            }
            const OrderedJson& session = event["session"];
            if (session.contains("chat_template") &&
                (!session["chat_template"].is_string() ||
                 session["chat_template"].get<std::string>() != "chatml")) {
                send_realtime_error(
                    websocket, "unsupported_chat_template",
                    "realtime requires chatml");
                continue;
            }
            std::string next_system = system_prompt;
            if (session.contains("system_prompt")) {
                if (!session["system_prompt"].is_string()) {
                    send_realtime_error(
                        websocket, "invalid_system_prompt",
                        "system_prompt must be a string");
                    continue;
                }
                next_system = session["system_prompt"].get<std::string>();
            } else if (session.contains("instructions")) {
                if (!session["instructions"].is_string()) {
                    send_realtime_error(
                        websocket, "invalid_instructions",
                        "instructions must be a string");
                    continue;
                }
                next_system = session["instructions"].get<std::string>();
            }
            if (next_system.find('\0') != std::string::npos) {
                send_realtime_error(websocket, "invalid_system_prompt",
                                    "system_prompt must not contain NUL");
                continue;
            }
            GenerationOptions next = options;
            std::string settings_error;
            if (!apply_realtime_sampling(
                    session, &next, &settings_error)) {
                send_realtime_error(
                    websocket, "invalid_sampling", settings_error);
                continue;
            }
            options = next;
            if (!reset_input(next_system, &settings_error)) {
                fail_realtime(
                    "prompt_cache_setup_failed", settings_error);
                return;
            }
            OrderedJson updated;
            updated["type"] = "session.updated";
            updated["session"]["id"] = session_id;
            updated["session"]["state"] = "ready";
            updated["session"]["tokenizer"] = "runtime";
            updated["session"]["max_context_tokens"] =
                config_.max_context_len;
            updated["session"]["kv_cache_size"] =
                runtime_->kv_cache_size();
            if (!send_realtime_event(websocket, updated)) {
                release_runtime();
                return;
            }
            idle_deadline =
                realtime_now_ms() +
                static_cast<std::uint64_t>(
                    config_.realtime_idle_timeout) * 1000;
            continue;
        }

        const bool append_event =
            type == "input_text.append" ||
            type == "conversation.item.create";
        const bool replace_event = type == "input_text.replace";
        const bool delete_event = type == "input_text.delete";
        const bool clear_event = type == "conversation.item.delete";
        if (append_event || replace_event || delete_event || clear_event) {
            std::uint64_t seq = 0;
            const bool has_seq = event.contains("seq");
            std::string field_error;
            if (has_seq &&
                !realtime_json_u64(event, "seq", &seq, &field_error)) {
                send_realtime_error(
                    websocket, "invalid_seq", field_error);
                continue;
            }
            bool chain_response_create = false;
            OrderedJson chained_response = OrderedJson::object();
            if (event.contains("response_create")) {
                const OrderedJson& chained = event["response_create"];
                if (chained.is_boolean()) {
                    chain_response_create = chained.get<bool>();
                } else if (chained.is_object()) {
                    chain_response_create = true;
                    if (chained.contains("response")) {
                        if (!chained["response"].is_object()) {
                            send_realtime_error(
                                websocket, "invalid_response",
                                "response_create.response must be an object");
                            continue;
                        }
                        chained_response = chained["response"];
                    } else {
                        chained_response = chained;
                    }
                } else {
                    send_realtime_error(
                        websocket, "invalid_response",
                        "response_create must be a boolean or object");
                    continue;
                }
            }
            // Reject invalid chained sampling before accepting the edit. The
            // client can retry with the same seq without appending twice.
            if (chain_response_create) {
                GenerationOptions checked = options;
                bool stream = true;
                if (!apply_realtime_sampling(chained_response, &checked, &field_error) ||
                    !read_bool_option(chained_response, "stream", &stream, &field_error)) {
                    send_realtime_error(websocket, "invalid_response", field_error);
                    continue;
                }
            }
            std::string mutation_error;
            bool mutated = false;
            std::string output_type = "input_text.appended";
            std::size_t deleted_chars = 0;
            if (append_event) {
                std::string text;
                if (type == "input_text.append") {
                    if (!event.contains("text") ||
                        !event["text"].is_string()) {
                        mutation_error =
                            "input_text.append requires string text";
                    } else {
                        text = event["text"].get<std::string>();
                    }
                } else if (!realtime_item_text(
                               event, &text, &mutation_error)) {
                    text.clear();
                }
                mutated = mutation_error.empty() && input.append(
                    has_seq, seq, text, realtime_now_ms(),
                    &mutation_error);
            } else if (replace_event) {
                output_type = "input_text.replaced";
                if (!event.contains("text") ||
                    !event["text"].is_string()) {
                    mutation_error =
                        "input_text.replace requires string text";
                } else {
                    mutated = input.replace_text(
                        has_seq, seq, event["text"].get<std::string>(),
                        realtime_now_ms(), &mutation_error);
                }
            } else if (delete_event) {
                output_type = "input_text.deleted";
                int chars = 1;
                if (!read_int_option(
                        event,
                        event.contains("chars") ? "chars" : "count",
                        &chars, &mutation_error) ||
                    chars <= 0) {
                    if (mutation_error.empty()) {
                        mutation_error = "delete chars must be positive";
                    }
                } else {
                    deleted_chars = static_cast<std::size_t>(chars);
                    mutated = input.delete_suffix(
                        has_seq, seq, deleted_chars,
                        realtime_now_ms(), &mutation_error);
                }
            } else {
                output_type = "conversation.item.deleted";
                // Report Unicode code points, consistent with input_text.delete.
                for (unsigned char byte : input.received_text()) {
                    if ((byte & 0xc0) != 0x80) ++deleted_chars;
                }
                mutated = input.replace_text(
                    has_seq, seq, "", realtime_now_ms(),
                    &mutation_error);
            }
            if (!mutated) {
                send_realtime_error(
                    websocket, "invalid_input", mutation_error);
                continue;
            }

            const bool direct_final_append =
                append_event && chain_response_create;
            if (direct_final_append) {
                // The final append is known before prefill starts. Let the
                // generation run perform this chunk's prefill and decode in
                // one rkllm_run call instead of prefilling it separately.
                OrderedJson output;
                output["type"] = output_type;
                output["session_id"] = session_id;
                output["seq"] = input.last_seq();
                output["received_bytes"] = input.received_text().size();
                output["deleted_chars"] = deleted_chars;
                output["max_context_tokens"] = config_.max_context_len;
                output["prefill_deferred"] = true;
                if (!send_realtime_event(websocket, output)) {
                    release_runtime();
                    return;
                }
                idle_deadline =
                    realtime_now_ms() +
                    static_cast<std::uint64_t>(
                        config_.realtime_idle_timeout) * 1000;
                realtime_chunks_.fetch_add(1);

                pending_event = OrderedJson::object();
                pending_event["type"] = "response.create";
                if (!chained_response.empty()) {
                    pending_event["response"] = chained_response;
                }
                has_pending_event = true;
                pending_final_append_generate = true;
                if (config_.log_level >= 1) {
                    std::cerr << "[ws] session=" << session_id
                              << " event=response.create chained_after="
                              << type << " final_prefill=generate" << std::endl;
                }
                continue;
            }

            const std::string prompt =
                parts.prefix + input.received_text();
            const int previous_kv_size = runtime_->kv_cache_size();
            const PromptCachePrefillResult prefill =
                runtime_->prompt_cache_prefill(
                    session_id, prompt, options.enable_thinking);
            if (!prefill.ok) {
                fail_realtime(
                    "prompt_cache_prefill_failed", prefill.error);
                return;
            }
            if (prefill.kv_cache_size > config_.max_context_len) {
                std::ostringstream message;
                message << "prefill uses " << prefill.kv_cache_size
                        << " tokens, exceeding max_context_len "
                        << config_.max_context_len;
                fail_realtime(
                    "context_length_exceeded", message.str());
                return;
            }
            OrderedJson output;
            output["type"] = output_type;
            output["session_id"] = session_id;
            output["seq"] = input.last_seq();
            output["received_bytes"] = input.received_text().size();
            output["deleted_chars"] = deleted_chars;
            output["max_context_tokens"] = config_.max_context_len;
            output["prefill_time_ms"] =
                prefill.perf.prefill_time_ms;
            output["prefill_tokens"] =
                prefill.perf.prefill_tokens;
            output["memory_usage_mb"] =
                prefill.perf.memory_usage_mb;
            update_prefill_state(prefill, previous_kv_size, &output);
            if (!send_realtime_event(websocket, output)) {
                release_runtime();
                return;
            }
            idle_deadline =
                realtime_now_ms() +
                static_cast<std::uint64_t>(
                    config_.realtime_idle_timeout) * 1000;
            if (type != "conversation.item.delete") {
                realtime_chunks_.fetch_add(1);
            }
            if (chain_response_create) {
                pending_event = OrderedJson::object();
                pending_event["type"] = "response.create";
                if (!chained_response.empty()) {
                    pending_event["response"] = chained_response;
                }
                has_pending_event = true;
                if (config_.log_level >= 1) {
                    std::cerr << "[ws] session=" << session_id
                              << " event=response.create chained_after="
                              << type << std::endl;
                }
            }
            continue;
        }

        if (type == "response.create") {
            const bool final_append_generate =
                pending_final_append_generate;
            pending_final_append_generate = false;
            GenerationOptions next = options;
            bool stream_output = true;
            if (event.contains("response")) {
                if (!event["response"].is_object()) {
                    send_realtime_error(
                        websocket, "invalid_response",
                        "response must be an object");
                    continue;
                }
                std::string option_error;
                if (!apply_realtime_sampling(
                        event["response"], &next, &option_error)) {
                    send_realtime_error(
                        websocket, "invalid_response", option_error);
                    continue;
                }
                std::string stream_error;
                if (!read_bool_option(
                        event["response"], "stream",
                        &stream_output, &stream_error)) {
                    send_realtime_error(
                        websocket, "invalid_response", stream_error);
                    continue;
                }
            }
            std::string response_error;
            if (!input.start_response(&response_error)) {
                send_realtime_error(
                    websocket, "invalid_response", response_error);
                continue;
            }
            // Session prefill contains only the system/user prefix. The
            // response may override thinking, which changes the assistant
            // suffix even when the SDK chat template is disabled.
            if (next.enable_thinking != options.enable_thinking &&
                !build_realtime_chatml_parts(system_prompt, config_.model_path,
                                             next.enable_thinking, &parts,
                                             &response_error)) {
                fail_realtime("prompt_cache_setup_failed", response_error);
                return;
            }
            options = next;
            const std::string final_prompt =
                parts.prefix + input.received_text() + parts.suffix;
            std::string generation_cache = runtime_->kv_cache_size() > 0
                ? "prefix_reuse" : "full_recompute";
#if !RKLLM_CHECKPOINT_API
            // Without checkpoints, reset KV for non-streaming generation
            // and short prompts split across multiple input events.
            if (!stream_output ||
                (input.chunk_count() > 1 && runtime_->kv_cache_size() < 32)) {
                std::string reset_error;
                if (!reset_cache(&reset_error)) {
                    fail_realtime("prompt_cache_setup_failed", reset_error);
                    return;
                }
                generation_cache = stream_output
                    ? "full_recompute_short_prompt" : "full_recompute_non_stream";
            }
#endif
            if (final_append_generate) generation_cache += "_final_append";
            // Each connection produces one response. A connection-local
            // counter would repeat for requests completed in the same second.
            const std::string response_id =
                "resp-" +
                std::to_string(static_cast<long long>(std::time(NULL))) +
                "-" + std::to_string(request_sequence);
            OrderedJson created_response;
            created_response["type"] = "response.created";
            created_response["response"]["id"] = response_id;
            created_response["response"]["status"] = "in_progress";
            created_response["response"]["tokenizer"] = "runtime";
            created_response["response"]["stream"] = stream_output;
            // This is the attempted path. Only RUN_FINISH knows how
            // many positions matched a saved checkpoint.
            created_response["response"]["generation_cache"] =
                generation_cache;
            if (!send_realtime_event(websocket, created_response)) {
                release_runtime();
                return;
            }
            if (config_.log_level >= 1) {
                std::cerr << "[ws] session=" << session_id
                          << " response=" << response_id
                          << " START cache=" << generation_cache
                          << (final_append_generate
                                  ? " final_prefill=generate"
                                  : "")
                          << std::endl;
            }

            std::atomic<bool> generation_finished(false);
            std::atomic<bool> generation_failed_to_send(false);
            std::atomic<bool> cancel_requested(false);
            GenerationResult generated;
            std::thread generation_worker([&]() {
                try {
                    generated = runtime_->prompt_cache_generate(
                        session_id, final_prompt, options,
                        [&](const std::string& delta) {
                            if (cancel_requested.load()) return;
                            if (!stream_output) return;
                            OrderedJson output;
                            output["type"] =
                                "response.output_text.delta";
                            output["response_id"] = response_id;
                            output["item_id"] =
                                response_id + ".output_0";
                            output["output_index"] = 0;
                            output["content_index"] = 0;
                            output["delta"] = delta;
                            if (!send_realtime_event(
                                    websocket, output)) {
                                generation_failed_to_send.store(true);
                                runtime_->abort();
                            }
                        });
                } catch (const std::exception& exc) {
                    generated.error =
                        std::string("generation worker failed: ") +
                        exc.what();
                } catch (...) {
                    generated.error =
                        "generation worker failed with an unknown error";
                }
                generation_finished.store(true);
            });

            bool client_disconnected = false;
            bool server_stopping = false;
            while (!generation_finished.load()) {
                if (shutdown_flag_ && shutdown_flag_->load()) {
                    server_stopping = true;
                    cancel_requested.store(true);
                    runtime_->abort();
                    break;
                }
                // Poll at 100 ms so cancellation is consumed promptly while
                // generation itself has no wall-clock deadline.
                websocket.set_read_timeout(0, 100000);
                std::string control_message;
                const httplib::ws::ReadResult control_result =
                    websocket.read(control_message);
                if (control_result == httplib::ws::Timeout) continue;
                if (control_result != httplib::ws::Text) {
                    client_disconnected = true;
                    cancel_requested.store(true);
                    runtime_->abort();
                    break;
                }
                OrderedJson control;
                try {
                    control = OrderedJson::parse(control_message);
                } catch (const std::exception& exc) {
                    send_realtime_error(
                        websocket, "invalid_json",
                        std::string("invalid JSON: ") + exc.what());
                    continue;
                }
                if (!control.is_object() ||
                    !control.contains("type") ||
                    !control["type"].is_string()) {
                    send_realtime_error(
                        websocket, "invalid_event",
                        "event.type must be a string");
                    continue;
                }
                const std::string control_type =
                    control["type"].get<std::string>();
                if (control_type == "response.cancel" ||
                    control_type == "session.close") {
                    cancel_requested.store(true);
                    runtime_->abort();
                    continue;
                }
                send_realtime_error(
                    websocket, "generation_in_progress",
                    "only response.cancel and session.close are accepted "
                    "while generation is running");
            }
            generation_worker.join();

            const int cache_size = runtime_->kv_cache_size();
            const int output_tokens = generated.completion_tokens;
            const int input_tokens = generated.prompt_tokens;
            prompt_tokens_total_.fetch_add(static_cast<std::uint64_t>(
                input_tokens));
            generated_tokens_total_.fetch_add(static_cast<std::uint64_t>(
                output_tokens));
            release_runtime();
            if (server_stopping) return;
            if (client_disconnected || generation_failed_to_send.load()) {
                return;
            }
            if (cancel_requested.load()) {
                OrderedJson cancelled_output;
                cancelled_output["type"] =
                    "response.output_text.done";
                cancelled_output["response_id"] = response_id;
                cancelled_output["item_id"] =
                    response_id + ".output_0";
                cancelled_output["output_index"] = 0;
                cancelled_output["content_index"] = 0;
                cancelled_output["text"] = generated.text;
                cancelled_output["cancelled"] = true;
                if (!send_realtime_event(
                        websocket, cancelled_output)) {
                    return;
                }
                OrderedJson cancelled;
                cancelled["type"] = "response.done";
                cancelled["response"]["id"] = response_id;
                cancelled["response"]["status"] = "cancelled";
                cancelled["response"]["reason"] = "client_cancelled";
                cancelled["response"]["partial_text"] = generated.text;
                cancelled["response"]["usage"]["input_tokens"] =
                    input_tokens;
                cancelled["response"]["usage"]["output_tokens"] =
                    output_tokens;
                cancelled["response"]["usage"]["total_tokens"] =
                    input_tokens + output_tokens;
                cancelled["response"]["usage"]["cache_positions"] =
                    cache_size;
                cancelled["response"]["usage"]["semantics"] =
                    "input_excludes_output";
                cancelled["response"]["timings"]["prefill_ms"] =
                    generated.perf.prefill_time_ms;
                cancelled["response"]["timings"]["generate_ms"] =
                    generated.perf.generate_time_ms;
                cancelled["response"]["timings"]["memory_mb"] =
                    generated.perf.memory_usage_mb;
                send_realtime_event(websocket, cancelled);
                if (config_.log_level >= 1) {
                    std::cerr << "[ws] session=" << session_id
                              << " response=" << response_id
                              << " CANCELLED" << std::endl;
                }
                websocket.close(httplib::ws::CloseStatus::Normal,
                                "response cancelled");
                return;
            }
            if (!generated.ok) {
                fail_realtime("generation_failed", generated.error);
                return;
            }
            OrderedJson done;
            done["type"] = "response.output_text.done";
            done["response_id"] = response_id;
            done["item_id"] = response_id + ".output_0";
            done["output_index"] = 0;
            done["content_index"] = 0;
            done["text"] = generated.text;
            if (!send_realtime_event(websocket, done)) return;
            OrderedJson response_done;
            response_done["type"] = "response.done";
            response_done["response"]["id"] = response_id;
            response_done["response"]["status"] = "completed";
            response_done["response"]["usage"]["input_tokens"] =
                input_tokens;
            response_done["response"]["usage"]["output_tokens"] =
                output_tokens;
            response_done["response"]["usage"]["total_tokens"] =
                input_tokens + output_tokens;
            response_done["response"]["usage"]["cache_positions"] =
                cache_size;
            response_done["response"]["usage"]["semantics"] =
                "input_excludes_output";
            response_done["response"]["timings"]["prefill_ms"] =
                generated.perf.prefill_time_ms;
            response_done["response"]["timings"]["prefill_tokens"] =
                generated.perf.prefill_tokens;
            response_done["response"]["timings"]["reused_tokens"] =
                std::max(0, input_tokens - generated.perf.prefill_tokens);
            response_done["response"]["timings"]["generate_ms"] =
                generated.perf.generate_time_ms;
            response_done["response"]["timings"]["memory_mb"] =
                generated.perf.memory_usage_mb;
            send_realtime_event(websocket, response_done);
            if (config_.log_level >= 1) {
                std::cerr << "[ws] session=" << session_id
                          << " response=" << response_id
                          << " COMPLETED input_tokens=" << input_tokens
                          << " output_tokens=" << output_tokens
                          << " cache_positions=" << cache_size
                          << std::endl;
            }
            websocket.close(httplib::ws::CloseStatus::Normal,
                            "response completed");
            return;
        }
        if (type == "response.cancel") {
            send_realtime_error(
                websocket, "no_active_response",
                "response.cancel requires an active response");
            continue;
        }
        send_realtime_error(
            websocket, "unsupported_event",
            "unsupported realtime event type: " + type);
    }
    release_runtime();
}

void HttpServer::handle_systemone(
    const httplib::Request& request, httplib::Response& response) try {
    requests_total_.fetch_add(1);
    systemone_requests_.fetch_add(1);
    if (!systemone_ || !systemone_->enabled()) {
        requests_failed_.fetch_add(1);
        api_error(response, 404, "System One is disabled");
        return;
    }
    if (realtime_owner_is_active()) {
        requests_failed_.fetch_add(1);
        api_error(response, 409,
                  "a WebSocket realtime session owns the runtime",
                  "session_conflict");
        return;
    }
    OrderedJson body;
    if (!parse_json(request, &body, response)) {
        requests_failed_.fetch_add(1);
        return;
    }
    if (!body.is_object()) {
        requests_failed_.fetch_add(1);
        api_error(response, 400, "request body must be an object");
        return;
    }
    BoundedInferenceQueue::Lease lease;
    std::string queue_error;
    if (!inference_queue_.acquire(config_.request_timeout, &lease,
                                  &queue_error)) {
        requests_failed_.fetch_add(1);
        const bool stopping = shutdown_flag_ && shutdown_flag_->load();
        api_error(response, stopping ? 503 : 429, queue_error,
                  stopping ? "server_error" : "rate_limit_error");
        return;
    }
    // System One performs RKLLM inference. Serialize it with Chat requests,
    // which may run RKNN encoders followed by RKLLM.
    std::unique_lock<std::mutex> npu_lock(npu_mutex_);
    if (shutdown_flag_ && shutdown_flag_->load()) {
        api_error(response, 503, "server is shutting down");
        return;
    }
    SessionProcessing processing(&sessions_, 0, &activity_mutex_);
    const ApiResult result = systemone_->process(body);
    if (result.status >= 400) requests_failed_.fetch_add(1);
    json_response(response, result.body, result.status);
} catch (const std::exception& exc) {
    requests_failed_.fetch_add(1);
    std::cerr << "System One inference failed: " << exc.what() << std::endl;
    api_error(response, 500, "System One inference failed. Check model and tokenizer compatibility.",
              "server_error");
}

void HttpServer::handle_chat(
    const httplib::Request& request, httplib::Response& response) try {
    if (realtime_owner_is_active()) {
        requests_total_.fetch_add(1);
        requests_failed_.fetch_add(1);
        api_error(response, 409,
                  "a WebSocket realtime session owns the runtime",
                  "session_conflict");
        return;
    }
    const std::uint64_t request_sequence = requests_total_.fetch_add(1) + 1;
    chat_requests_.fetch_add(1);
    OrderedJson body;
    if (!parse_json(request, &body, response)) {
        requests_failed_.fetch_add(1);
        return;
    }
    std::string option_error;
    if (!validate_chat_request(body, &option_error)) {
        requests_failed_.fetch_add(1);
        api_error(response, 400, option_error);
        return;
    }

    OrderedJson tools = OrderedJson::array();
    if (body.contains("tools") && !body["tools"].is_null()) {
        tools = body["tools"];
        if (!validate_tools(tools, &option_error)) {
            requests_failed_.fetch_add(1);
            api_error(response, 400, option_error);
            return;
        }
    }
    bool tools_enabled = !tools.empty();
    bool tool_required = false;
    std::string required_tool;
    if (!tool_choice_details(body, tools, &tools_enabled, &tool_required,
                             &required_tool, &option_error)) {
        requests_failed_.fetch_add(1);
        api_error(response, 400, option_error);
        return;
    }
    bool parallel_tool_calls = true;
    if (!read_bool_option(body, "parallel_tool_calls",
                          &parallel_tool_calls, &option_error)) {
        requests_failed_.fetch_add(1);
        api_error(response, 400, option_error);
        return;
    }
    bool schema_requested = false;
    OrderedJson output_schema;
    if (!extract_schema(body, &schema_requested, &output_schema,
                        &option_error)) {
        requests_failed_.fetch_add(1);
        api_error(response, 400, option_error);
        return;
    }

    BoundedInferenceQueue::Lease lease;
    std::string queue_error;
    if (!inference_queue_.acquire(config_.request_timeout, &lease,
                                  &queue_error)) {
        requests_failed_.fetch_add(1);
        const bool stopping = shutdown_flag_ && shutdown_flag_->load();
        api_error(response, stopping ? 503 : 429, queue_error,
                  stopping ? "server_error" : "rate_limit_error");
        return;
    }

    // RKLLM and RKNN share the NPU. Keep the complete RKNN encode plus RKLLM
    // inference sequence under one lock, including the streaming response.
    std::unique_lock<std::mutex> npu_lock(npu_mutex_);
    if (shutdown_flag_ && shutdown_flag_->load()) {
        api_error(response, 503, "server is shutting down");
        return;
    }

    // Serialize selection through history commit with reset/clear, including
    // the lifetime of the SSE content provider.
    std::string session_id;
    int id_slot = 0;
    bool use_session = false;
    if (body.contains("id_slot")) {
        if (!read_int_option(body, "id_slot", &id_slot, &option_error)) {
            requests_failed_.fetch_add(1);
            api_error(response, 400, option_error);
            return;
        }
        use_session = true;
    } else {
        if (body.contains("session_id") && body["session_id"].is_string()) {
            session_id = body["session_id"].get<std::string>();
        } else if (request.has_header("X-Session-Id")) {
            session_id = request.get_header_value("X-Session-Id");
        }
        if (!session_id.empty()) {
            std::string session_error;
            id_slot = sessions_.resolve_slot(session_id, &session_error);
            if (id_slot < 0) {
                requests_failed_.fetch_add(1);
                api_error(response, 409, session_error, "session_conflict");
                return;
            }
            use_session = true;
        }
    }
    if (!sessions_.valid(id_slot)) {
        requests_failed_.fetch_add(1);
        api_error(response, 400, "id_slot is outside [0, n_session)");
        return;
    }

    OrderedJson messages = merge_session_messages(
        body["messages"], sessions_.messages(id_slot), use_session, body);
    int requested_output = config_.max_new_tokens;
    if (!read_int_option(body, "max_tokens", &requested_output, &option_error) ||
        !read_int_option(body, "n_predict", &requested_output, &option_error)) {
        requests_failed_.fetch_add(1);
        api_error(response, 400, option_error);
        return;
    }
    if (requested_output <= 0) requested_output = config_.max_new_tokens;
    messages = trim_chat_messages(messages, config_.max_context_len, requested_output);
    std::string role = "user";
    std::string system_prompt;
    const bool has_tool_result =
        messages.at(messages.size() - 1).is_object() &&
        messages.at(messages.size() - 1).value("role", "") == "tool";
    // Render the tool result as plain chat for this turn so the template
    // does not prompt the model to request the same tool again.
    const bool resume_tool_loop = has_tool_result;
    if (resume_tool_loop) {
        tools_enabled = false;
        tool_required = false;
    }
    bool enable_thinking = false;
    if (!read_bool_option(body, "enable_thinking", &enable_thinking,
                          &option_error)) {
        requests_failed_.fetch_add(1);
        api_error(response, 400, option_error);
        return;
    }
    const std::string template_format = resolve_chat_template(config_.chat_template, config_.model_path);
    const bool gemma4 = template_format == "gemma4";
    const bool gemma4_multimodal =
        gemma4 && messages_have_media(messages);
    std::string prompt = gemma4
        ? build_gemma4_prompt(messages, gemma4_multimodal,
                              &role, &system_prompt)
        : template_format == "chatml"
            ? build_chatml_prompt(messages, &system_prompt)
            : build_chat_prompt(messages, &role, &system_prompt);
    if (prompt.find('\0') != std::string::npos ||
        system_prompt.find('\0') != std::string::npos) {
        requests_failed_.fetch_add(1);
        api_error(response, 400, "prompt must not contain NUL");
        return;
    }
    if (prompt.empty()) {
        requests_failed_.fetch_add(1);
        api_error(response, 400, "no user or tool message content found");
        return;
    }
    if (resume_tool_loop && template_format == "runtime") {
        prompt += "\nReturn only the final natural-language answer for the "
                  "user. Do not emit <tool_call>, tool arguments, or the raw "
                  "tool result.";
    }
    if (config_.log_level >= 2) {
        std::cerr << "[chat] role=" << role << " prompt=" << prompt
                  << std::endl;
    }
    if (tools_enabled && tool_required) {
        system_prompt += "\nYou must call ";
        if (required_tool.empty()) {
            system_prompt += "one of the supplied tools";
        } else {
            system_prompt += "the supplied tool '" + required_tool + "'";
        }
        system_prompt += " now.";
    }
    if (tools_enabled && !parallel_tool_calls) {
        system_prompt += "\nCall at most one tool.";
    }
    if (schema_requested) {
        system_prompt += "\n" + json_schema_prompt(output_schema);
    }

    std::string model = model_name(config_);
    if (body.contains("model")) {
        if (!body["model"].is_string()) {
            requests_failed_.fetch_add(1);
            api_error(response, 400, "field 'model' must be a string");
            return;
        }
        const std::string requested = body["model"].get<std::string>();
        if (!requested.empty()) model = requested;
    }

    const std::string request_id = "chatcmpl-" +
        std::to_string(static_cast<long long>(std::time(NULL))) + "-" +
        std::to_string(request_sequence);

    GenerationOptions options;
    options.max_new_tokens = requested_output;
    options.top_k = config_.top_k;
    options.top_p = config_.top_p;
    options.temperature = config_.temperature;
    options.repeat_penalty = config_.repeat_penalty;
    options.frequency_penalty = config_.frequency_penalty;
    options.presence_penalty = config_.presence_penalty;
    options.enable_thinking = enable_thinking;
    options.system_prompt = system_prompt;
    if (tools_enabled) {
        options.tools_json = tools.dump();
    }
    if (!read_int_option(body, "top_k", &options.top_k, &option_error) ||
        !read_float_option(body, "top_p", &options.top_p, &option_error) ||
        !read_float_option(body, "temperature", &options.temperature,
                           &option_error)) {
        requests_failed_.fetch_add(1);
        api_error(response, 400, option_error);
        return;
    }
    if (body.contains("temp") &&
        !read_float_option(body, "temp", &options.temperature,
                           &option_error)) {
        requests_failed_.fetch_add(1);
        api_error(response, 400, option_error);
        return;
    }
    if (!read_float_option(body, "repeat_penalty",
                           &options.repeat_penalty, &option_error) ||
        !read_float_option(body, "frequency_penalty",
                           &options.frequency_penalty, &option_error) ||
        !read_float_option(body, "presence_penalty",
                           &options.presence_penalty, &option_error)) {
        requests_failed_.fetch_add(1);
        api_error(response, 400, option_error);
        return;
    }
    if (options.top_k < 0 || options.top_p <= 0.0f ||
        options.top_p > 1.0f || options.temperature < 0.0f ||
        options.repeat_penalty <= 0.0f) {
        requests_failed_.fetch_add(1);
        api_error(response, 400,
                  "invalid sampling parameters: require top_k>=0, "
                  "0<top_p<=1, temperature>=0 and repeat_penalty>0");
        return;
    }

    bool stream = false;
    if (!read_bool_option(body, "stream", &stream, &option_error)) {
        requests_failed_.fetch_add(1);
        api_error(response, 400, option_error);
        return;
    }

    std::shared_ptr<MultimodalFeatures> media(new MultimodalFeatures());
    if (!encode_request_media(messages, &multimodal_, media.get(),
                              &option_error)) {
        requests_failed_.fetch_add(1);
        api_error(response, 400, option_error);
        return;
    }
    if (media->has_embedding_input() ||
        media->has_image() || media->has_audio()) {
        options.multimodal = media.get();
    }
    if (media->has_embedding_input() &&
        (tools_enabled || schema_requested || use_session || enable_thinking ||
         !system_prompt.empty())) {
        requests_failed_.fetch_add(1);
        api_error(response, 400, "Qwen3-ASR audio uses a fixed transcription prompt; "
                  "tools, response_format, sessions, thinking and system prompts are not supported");
        return;
    }
    if (config_.log_level >= 2) {
        std::cerr << "[multimodal] embedding_tokens=" << media->input_tokens
                  << " image_tokens=" << media->image_tokens
                  << " audio_tokens=" << media->audio_tokens
                  << " backend=" << multimodal_.audio_backend_name()
                  << std::endl;
    }

    if (tools_enabled) tool_call_requests_.fetch_add(1);
    if (schema_requested) structured_requests_.fetch_add(1);
    SessionProcessing processing(&sessions_, id_slot, &activity_mutex_);

    auto run_generation = [&](const std::function<void(const std::string&)>& cb)
        -> GenerationResult {
        return runtime_->generate(prompt, role, options, cb);
    };

    if (!stream || tools_enabled || schema_requested) {
        GenerationResult result = run_generation(
            std::function<void(const std::string&)>());
        std::vector<ToolCall> calls;
        std::string output_text = result.text;
        std::string model_output_error;
        bool model_output_valid = result.ok;
        if (model_output_valid && tools_enabled) {
            model_output_valid =
                parse_tool_calls(result.text, tools, parallel_tool_calls,
                                 &calls, &output_text, &model_output_error);
        }
        if (model_output_valid && calls.empty()) {
            const bool had_tool_artifact =
                output_text.find("<tool_call>") != std::string::npos;
            output_text = strip_tool_call_artifacts(output_text);
            result.text = output_text;
            if (resume_tool_loop && had_tool_artifact &&
                is_json_object_text(output_text)) {
                output_text.clear();
                result.text.clear();
            }
            if (resume_tool_loop && output_text.empty()) {
                model_output_valid = false;
                model_output_error =
                    "model returned no natural-language answer after the tool "
                    "result";
            }
        }

        OrderedJson parsed;
        if (model_output_valid && schema_requested && calls.empty()) {
            std::string parse_error;
            std::string cleaned;
            bool valid = parse_json_output(
                result.text, &parsed, &cleaned, &parse_error) &&
                json_schema_validate(output_schema, parsed, &parse_error);
            if (!valid) {
                GenerationOptions retry = options;
                retry.system_prompt += "\nThe previous output was invalid: " +
                    parse_error + "\nRegenerate and return only valid JSON.";
                result = runtime_->generate(
                    prompt, role, retry,
                    std::function<void(const std::string&)>());
                if (!result.ok) {
                    prompt_tokens_total_.fetch_add(static_cast<std::uint64_t>(
                        std::max(0, result.perf.prefill_tokens)));
                    generated_tokens_total_.fetch_add(
                        static_cast<std::uint64_t>(
                            std::max(0, result.completion_tokens)));
                    requests_failed_.fetch_add(1);
                    api_error(response, 500, result.error, "server_error");
                    return;
                }
                parse_error.clear();
                model_output_valid = parse_json_output(
                    result.text, &parsed, &cleaned, &parse_error) &&
                    json_schema_validate(
                        output_schema, parsed, &parse_error);
                model_output_error = parse_error;
            }
            if (model_output_valid) {
                output_text = cleaned;
                result.text = cleaned;
            }
        }

        if (model_output_valid && tool_required && calls.empty()) {
            model_output_valid = false;
            model_output_error =
                "tool_choice requires a tool call, but the model returned none";
        }
        if (model_output_valid && !required_tool.empty()) {
            for (const ToolCall& call : calls) {
                if (call.name != required_tool) {
                    model_output_valid = false;
                    model_output_error = "tool_choice requires function '" +
                        required_tool + "', but the model returned '" + call.name + "'";
                    break;
                }
            }
        }
        const std::size_t prompt_tokens =
            effective_prompt_tokens(result, prompt, options);
        prompt_tokens_total_.fetch_add(
            static_cast<std::uint64_t>(prompt_tokens));
        generated_tokens_total_.fetch_add(static_cast<std::uint64_t>(
            std::max(0, result.completion_tokens)));
        if (!result.ok) {
            requests_failed_.fetch_add(1);
            api_error(response, 500, result.error, "server_error");
            return;
        }
        if (!model_output_valid) {
            requests_failed_.fetch_add(1);
            api_error(response, 422, model_output_error,
                      "invalid_model_output");
            return;
        }

        const std::string finish_reason = completion_finish_reason(
            result, options.max_new_tokens, !calls.empty());
        const OrderedJson tool_calls_json =
            openai_tool_calls(calls, request_id);
        const OrderedJson assistant = assistant_message(
            tool_calls_json, calls.empty() ? result.text : "");
        if (use_session) {
            OrderedJson updated = messages;
            updated.push_back(assistant);
            sessions_.set_messages(
                id_slot, updated, prompt_tokens, session_id);
        }

        if (!stream) {
            OrderedJson reply;
            reply["id"] = request_id;
            reply["object"] = "chat.completion";
            reply["created"] = static_cast<std::int64_t>(std::time(NULL));
            reply["model"] = model;
            reply["choices"][0]["index"] = 0;
            reply["choices"][0]["message"] = assistant;
            reply["choices"][0]["logprobs"] = nullptr;
            reply["choices"][0]["finish_reason"] = finish_reason;
            reply["usage"]["prompt_tokens"] =
                static_cast<std::int64_t>(prompt_tokens);
            reply["usage"]["completion_tokens"] =
                result.completion_tokens;
            reply["usage"]["total_tokens"] =
                static_cast<std::int64_t>(prompt_tokens) +
                result.completion_tokens;
            json_response(response, reply);
            return;
        }

        response.set_header("Cache-Control", "no-cache");
        response.set_header("X-Accel-Buffering", "no");
        const std::string initial =
            make_chunk(request_id, model, "", true, "");
        std::string payload;
        if (!calls.empty()) {
            payload = make_tool_chunk(
                request_id, model, tool_calls_json, "");
            payload += make_finish_chunk(
                request_id, model, "tool_calls");
        } else {
            payload = make_chunk(request_id, model, result.text, false, "");
            payload += make_finish_chunk(
                request_id, model, finish_reason);
        }
        payload += "data: [DONE]\n\n";
        response.set_chunked_content_provider(
            "text/event-stream",
            [initial, payload](std::size_t, httplib::DataSink& sink) {
                if (!sink.write(initial.data(), initial.size())) return false;
                if (!sink.write(payload.data(), payload.size())) return false;
                sink.done();
                return true;
            });
        return;
    }

    response.set_header("Cache-Control", "no-cache");
    response.set_header("X-Accel-Buffering", "no");
    const std::shared_ptr<BoundedInferenceQueue::Lease> stream_lease(
        new BoundedInferenceQueue::Lease(std::move(lease)));
    const std::shared_ptr<std::unique_lock<std::mutex> > stream_npu_lock(
        new std::unique_lock<std::mutex>(std::move(npu_lock)));
    response.set_chunked_content_provider(
        "text/event-stream",
        [this, prompt, role, model, request_id, options, id_slot, use_session,
         messages, session_id, stream_lease, media, stream_npu_lock](
            std::size_t, httplib::DataSink& sink) {
            (void)media;
            (void)stream_npu_lock;
            if (!sink.is_writable() || (shutdown_flag_ && shutdown_flag_->load())) {
                runtime_->abort();
                return false;
            }
            SessionProcessing processing(&sessions_, id_slot, &activity_mutex_);
            const std::string initial =
                make_chunk(request_id, model, "", true, "");
            if (!sink.write(initial.data(), initial.size())) return false;

            bool disconnected = false;
            const GenerationResult result = runtime_->generate(
                prompt, role, options,
                [this, &sink, &disconnected, request_id, model](
                    const std::string& token) {
                    const std::string chunk =
                        make_chunk(request_id, model, token, false, "");
                    if (!sink.write(chunk.data(), chunk.size())) {
                        disconnected = true;
                        runtime_->abort();
                    }
                });
            const std::size_t prompt_tokens =
                effective_prompt_tokens(result, prompt, options);
            prompt_tokens_total_.fetch_add(
                static_cast<std::uint64_t>(prompt_tokens));
            generated_tokens_total_.fetch_add(static_cast<std::uint64_t>(
                std::max(0, result.completion_tokens)));
            if (disconnected) return false;

            if (result.ok && use_session) {
                OrderedJson updated = messages;
                OrderedJson assistant;
                assistant["role"] = "assistant";
                assistant["content"] = result.text;
                updated.push_back(assistant);
                sessions_.set_messages(id_slot, updated, prompt_tokens, session_id);
            }
            std::string final_chunk;
            if (result.ok) {
                const std::string finish_reason =
                    completion_finish_reason(
                        result, options.max_new_tokens, false);
                final_chunk =
                    make_finish_chunk(request_id, model, finish_reason) +
                    "data: [DONE]\n\n";
            } else {
                requests_failed_.fetch_add(1);
                OrderedJson error;
                error["error"]["code"] = 500;
                error["error"]["message"] = result.error;
                error["error"]["type"] = "server_error";
                final_chunk = "data: " + error.dump() + "\n\n";
            }
            sink.write(final_chunk.data(), final_chunk.size());
            sink.done();
            return true;
        });
} catch (const OrderedJson::exception& exc) {
    requests_failed_.fetch_add(1);
    api_error(response, 400, std::string("invalid request field: ") + exc.what());
}

void HttpServer::handle_slot_action(
    const httplib::Request&, httplib::Response& response,
    int id_slot, const std::string& action) {
    if (!sessions_.valid(id_slot)) {
        api_error(response, 404, "invalid slot id");
        return;
    }
    if (realtime_owner_is_active()) {
        api_error(response, 409,
                  "a WebSocket realtime session owns the runtime",
                  "session_conflict");
        return;
    }
    OrderedJson body;
    body["id_slot"] = id_slot;
    body["action"] = action;
    if (action == "kvcache_clear") {
        std::lock_guard<std::mutex> npu_lock(npu_mutex_);
        std::string error;
        if (!runtime_->clear_kv_cache(false, &error)) {
            api_error(response, 500, error);
            return;
        }
        body["success"] = true;
        body["state"] = sessions_.snapshot(id_slot).state;
        json_response(response, body);
        return;
    }
    if (action == "reset") {
        std::lock_guard<std::mutex> npu_lock(npu_mutex_);
        std::string error;
        if (!runtime_->clear_kv_cache(false, &error)) {
            api_error(response, 500, error);
            return;
        }
        sessions_.reset(id_slot);
        body["success"] = true;
        body["state"] = "idle";
        json_response(response, body);
        return;
    }
    if (action == "interrupt") {
        {
            std::lock_guard<std::mutex> activity_lock(activity_mutex_);
            if (!sessions_.snapshot(id_slot).is_processing) {
                api_error(response, 409, "the requested slot has no active inference");
                return;
            }
            runtime_->abort();
        }
        // Wait for generation and its history update to finish before reset.
        std::lock_guard<std::mutex> npu_lock(npu_mutex_);
        std::string error;
        if (!runtime_->clear_kv_cache(false, &error)) {
            api_error(response, 500, error);
            return;
        }
        sessions_.reset(id_slot);
        body["success"] = true;
        body["state"] = "idle";
        json_response(response, body, 202);
        return;
    }
    if (action == "kvcache_save" || action == "kvcache_load") {
        api_error(response, 501,
                  "slot serialization is not supported; a prompt cache is "
                  "not a snapshot of a conversation", "unsupported_capability");
        return;
    }
    if (action == "pause" || action == "resume") {
        api_error(response, 501,
                  "the current synchronous RKLLM handle API cannot suspend "
                  "and resume native KV generation", "unsupported_capability");
        return;
    }
    api_error(response, 404, "unknown slot action");
}

std::string HttpServer::metrics_text() const {
    std::ostringstream out;
    out << "# TYPE rkllm_requests_total counter\n"
        << "rkllm_requests_total " << requests_total_.load() << "\n"
        << "# TYPE rkllm_requests_failed_total counter\n"
        << "rkllm_requests_failed_total " << requests_failed_.load() << "\n"
        << "# TYPE rkllm_systemone_requests_total counter\n"
        << "rkllm_systemone_requests_total " << systemone_requests_.load()
        << "\n"
        << "# TYPE rkllm_chat_requests_total counter\n"
        << "rkllm_chat_requests_total " << chat_requests_.load() << "\n"
        << "# TYPE rkllm_tool_call_requests_total counter\n"
        << "rkllm_tool_call_requests_total " << tool_call_requests_.load()
        << "\n"
        << "# TYPE rkllm_structured_requests_total counter\n"
        << "rkllm_structured_requests_total " << structured_requests_.load()
        << "\n"
        << "# TYPE rkllm_realtime_connections_total counter\n"
        << "rkllm_realtime_connections_total "
        << realtime_connections_.load() << "\n"
        << "# TYPE rkllm_realtime_chunks_total counter\n"
        << "rkllm_realtime_chunks_total " << realtime_chunks_.load() << "\n"
        << "# TYPE rkllm_realtime_active gauge\n"
        << "rkllm_realtime_active "
        << (realtime_owner_is_active() ? 1 : 0) << "\n"
        << "# TYPE rkllm_prompt_tokens_total counter\n"
        << "rkllm_prompt_tokens_total " << prompt_tokens_total_.load() << "\n"
        << "# TYPE rkllm_generated_tokens_total counter\n"
        << "rkllm_generated_tokens_total " << generated_tokens_total_.load()
        << "\n"
        << "# TYPE rkllm_inference_active gauge\n"
        << "rkllm_inference_active " << inference_queue_.active() << "\n"
        << "# TYPE rkllm_inference_queue_depth gauge\n"
        << "rkllm_inference_queue_depth " << inference_queue_.waiting()
        << "\n"
        << "# TYPE rkllm_inference_rejected_total counter\n"
        << "rkllm_inference_rejected_total "
        << inference_queue_.rejected() << "\n"
        << "# TYPE rkllm_inference_queue_wait_seconds_total counter\n"
        << "rkllm_inference_queue_wait_seconds_total "
        << inference_queue_.wait_time_ns() / 1000000000.0 << "\n"
        << "# TYPE rkllm_kv_cache_positions gauge\n"
        << "rkllm_kv_cache_positions " << runtime_->kv_cache_size() << "\n";
    return out.str();
}

}  // namespace rkllm_server

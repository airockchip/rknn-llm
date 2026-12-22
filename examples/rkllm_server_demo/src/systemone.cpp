// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#include "systemone.h"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace rkllm_server {

namespace {

std::size_t utf8_char_count(const std::string& text) {
    std::size_t count = 0;
    for (const unsigned char byte : text) {
        if ((byte & 0xc0U) != 0x80U) ++count;
    }
    return count;
}

std::string base_name(const std::string& path) {
    const std::size_t slash = path.find_last_of("/\\");
    std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
    const std::size_t dot = name.find_last_of('.');
    if (dot != std::string::npos) name.erase(dot);
    return name;
}

std::string score_level_text(const OrderedJson& value) {
    if (value.is_null()) return "None";
    if (value.is_boolean()) return value.get<bool>() ? "True" : "False";
    if (value.is_string()) return value.get<std::string>();
    return value.dump();
}

OrderedJson error_body(int status, const std::string& message) {
    OrderedJson body;
    body["error"]["code"] = status;
    body["error"]["message"] = message;
    body["error"]["type"] =
        status == 400 ? "invalid_request_error" : "server_error";
    return body;
}

}  // namespace

ApiResult::ApiResult()
    : status(200) {}

SystemOneService::SystemOneService(const Config& config, RkllmRuntime* runtime)
    : config_(config),
      runtime_(runtime),
      attempted_(false),
      loaded_(false) {}

SystemOneService::~SystemOneService() {}

bool SystemOneService::enabled() const {
    return config_.systemone_enabled &&
           !config_.pointer_head_path.empty() &&
           !config_.pointer_meta_path.empty() &&
           !config_.temperature_path.empty() &&
           !config_.tokenizer_dir.empty();
}

bool SystemOneService::ensure_loaded(std::string* error) {
    if (loaded_) return true;
    if (attempted_) {
        *error = load_error_;
        return false;
    }
    attempted_ = true;
    if (!enabled()) {
        load_error_ = "System One assets are not configured";
        *error = load_error_;
        return false;
    }
    if (!pointer_head_.load(config_.pointer_head_path,
                            config_.pointer_meta_path,
                            config_.temperature_path,
                            &load_error_)) {
        *error = load_error_;
        return false;
    }
    if (!tokenizer_.load(config_.tokenizer_dir, &load_error_)) {
        *error = load_error_;
        return false;
    }
    loaded_ = true;
    return true;
}

bool SystemOneService::preload(std::string* error) {
    std::lock_guard<std::mutex> lock(mutex_);
    return ensure_loaded(error);
}

OrderedJson SystemOneService::shape_answer(
    const OrderedJson& question,
    const std::vector<double>& probabilities) {
    const std::string type = question_type(question);
    OrderedJson answer;
    answer["type"] = type;

    if (type == "noul") {
        answer["noul"] = round4(probabilities.at(1));
        return answer;
    }

    if (type == "choice") {
        const OrderedJson& criteria = question["criteria"];
        std::size_t best = 0;
        for (std::size_t i = 1; i < probabilities.size(); ++i) {
            if (probabilities[i] > probabilities[best]) best = i;
        }
        std::size_t index = 0;
        OrderedJson probability_object = OrderedJson::object();
        std::string best_key;
        for (OrderedJson::const_iterator it = criteria.begin();
             it != criteria.end(); ++it, ++index) {
            probability_object[it.key()] = round4(probabilities.at(index));
            if (index == best) best_key = it.key();
        }
        answer["choice"] = best_key;
        answer["confidence"] = round4(choice_confidence(probabilities));
        answer["probabilities"] = probability_object;
        return answer;
    }

    const OrderedJson& criteria = question["criteria"];
    double expected = 0.0;
    OrderedJson legend = OrderedJson::object();
    OrderedJson probability_object = OrderedJson::object();
    for (std::size_t i = 0; i < probabilities.size(); ++i) {
        expected += static_cast<double>(i) * probabilities[i];
        const std::string key = std::to_string(i);
        legend[key] = score_level_text(criteria.at(i));
        probability_object[key] = round4(probabilities[i]);
    }
    answer["score"] = round4(expected);
    answer["legend"] = legend;
    answer["probabilities"] = probability_object;
    answer["confidence"] = round4(score_confidence(probabilities));
    return answer;
}

ApiResult SystemOneService::process(const OrderedJson& request) {
    ApiResult api;
    std::lock_guard<std::mutex> lock(mutex_);

    std::string load_error;
    if (!ensure_loaded(&load_error)) {
        api.status = 503;
        api.body = error_body(api.status, load_error);
        return api;
    }
    if (!request.is_object() || !request.contains("questions") ||
        !request["questions"].is_object() || request["questions"].empty()) {
        api.status = 400;
        api.body = error_body(
            api.status, "required field 'questions' must be a non-empty object");
        return api;
    }
    if (!request.contains("state")) {
        api.status = 400;
        api.body = error_body(api.status, "required field 'state' is missing");
        return api;
    }

    const bool want_debug = config_.debug_api ||
        (request.contains("debug") && request["debug"].is_boolean() &&
         request["debug"].get<bool>());
    const OrderedJson& questions = request["questions"];
    OrderedJson answers = OrderedJson::object();
    OrderedJson trace = OrderedJson::array();
    std::size_t input_tokens = 0;

    for (OrderedJson::const_iterator it = questions.begin();
         it != questions.end(); ++it) {
        const std::string& qid = it.key();
        std::string render_error;
        RenderedQuestion rendered =
            render_question(request["state"], it.value(), &render_error);
        if (!render_error.empty()) {
            api.status = 400;
            api.body = error_body(api.status, qid + ": " + render_error);
            return api;
        }

        const std::vector<std::int32_t> ids = tokenizer_.encode(rendered.text);
        if (ids.empty()) {
            api.status = 500;
            api.body = error_body(api.status, qid + ": tokenization failed");
            return api;
        }
        if (static_cast<int>(ids.size()) >= config_.max_context_len) {
            api.status = 400;
            api.body = error_body(api.status,
                qid + ": input exceeds configured context length");
            return api;
        }
        input_tokens += ids.size();

        const MarkerIds& markers = tokenizer_.markers();
        std::vector<std::size_t> option_rows;
        std::size_t decide_row = ids.size();
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == markers.option_end) option_rows.push_back(i);
            if (ids[i] == markers.decide && decide_row == ids.size()) {
                decide_row = i;
            }
        }
        if (decide_row == ids.size() ||
            option_rows.size() != rendered.option_count) {
            std::ostringstream message;
            message << qid << ": marker position mismatch (options="
                    << option_rows.size() << ", expected="
                    << rendered.option_count << ")";
            api.status = 500;
            api.body = error_body(api.status, message.str());
            return api;
        }

        std::vector<std::size_t> positions = option_rows;
        positions.push_back(decide_row);
        HiddenRowsResult hidden = runtime_->get_hidden_rows(ids, positions);
        if (!hidden.ok) {
            api.status = 500;
            api.body = error_body(api.status, qid + ": " + hidden.error);
            return api;
        }

        std::vector<std::vector<float> > option_hidden(
            hidden.rows.begin(), hidden.rows.end() - 1);
        std::string head_error;
        PointerHeadOutput head = pointer_head_.evaluate(
            hidden.rows.back(), option_hidden, &head_error);
        if (!head_error.empty()) {
            api.status = 500;
            api.body = error_body(api.status, qid + ": " + head_error);
            return api;
        }
        answers[qid] = shape_answer(it.value(), head.probabilities);

        if (want_debug) {
            OrderedJson entry;
            entry["qid"] = qid;
            entry["chars"] = utf8_char_count(rendered.text);
            entry["sent_tokens"] = ids.size();
            entry["matrix_rows"] = hidden.num_tokens;
            entry["offset"] =
                hidden.num_tokens - static_cast<int>(ids.size());
            entry["decide_pos"] = decide_row;
            entry["opt_pos"] = option_rows;
            // Calibration cannot reconstruct the original scores from rounded
            // probabilities or the four-decimal logits exposed to clients.
            entry["raw_logits"] = head.raw_logits;
            entry["logits"] = OrderedJson::array();
            for (std::size_t i = 0; i < head.logits.size(); ++i) {
                entry["logits"].push_back(round4(head.logits[i]));
            }
            trace.push_back(entry);
        }
    }

    api.body["model"] = config_.model_alias.empty()
        ? base_name(config_.model_path) : config_.model_alias;
    api.body["answers"] = answers;
    api.body["usage"]["input_tokens"] = input_tokens;
    api.body["usage"]["output_tokens"] = 0;
    if (want_debug) {
        api.body["trace"] = trace;
        api.body["temperature"] = round4(pointer_head_.temperature());
        api.body["temperature_source"] = pointer_head_.temperature_source();
        api.body["tokenizer"]["backend"] = tokenizer_.backend();
    }
    return api;
}

ApiResult SystemOneService::encode(const std::string& text, bool want_decode) {
    ApiResult api;
    std::lock_guard<std::mutex> lock(mutex_);
    std::string load_error;
    if (!ensure_loaded(&load_error)) {
        api.status = 503;
        api.body = error_body(api.status, load_error);
        return api;
    }
    const std::vector<std::int32_t> ids = tokenizer_.encode(text);
    api.body["text"] = text;
    api.body["n"] = ids.size();
    api.body["input_ids"] = ids;
    if (want_decode) api.body["decode"] = tokenizer_.decode(ids);
    return api;
}

OrderedJson SystemOneService::status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    OrderedJson result;
    result["enabled"] = enabled();
    result["loaded"] = loaded_;
    if (!load_error_.empty()) result["error"] = load_error_;
    if (loaded_) {
        result["tokenizer_backend"] = tokenizer_.backend();
        result["temperature"] = pointer_head_.temperature();
    }
    return result;
}

}  // namespace rkllm_server

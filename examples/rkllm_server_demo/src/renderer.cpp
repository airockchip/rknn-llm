// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#include "renderer.h"

#include <algorithm>
#include <sstream>

namespace rkllm_server {

namespace {

std::string spaces(int indent) {
    return std::string(static_cast<std::size_t>(indent * 2), ' ');
}

std::string lstrip_copy(const std::string& value) {
    std::size_t pos = value.find_first_not_of(" \t\r\n");
    return pos == std::string::npos ? std::string() : value.substr(pos);
}

bool is_compound(const OrderedJson& value) {
    return value.is_array() || value.is_object();
}

std::string primitive_text(const OrderedJson& value) {
    if (value.is_null()) return "";
    if (value.is_boolean()) return value.get<bool>() ? "True" : "False";
    if (value.is_string()) return value.get<std::string>();
    return value.dump();
}

}  // namespace

std::string render_value(const OrderedJson& value, int indent) {
    const std::string pad = spaces(indent);
    if (value.is_null()) return "";
    if (!is_compound(value)) return primitive_text(value);

    if (value.is_array()) {
        std::ostringstream out;
        for (std::size_t i = 0; i < value.size(); ++i) {
            if (i) out << '\n';
            out << pad << "- "
                << lstrip_copy(render_value(value.at(i), indent + 1));
        }
        return out.str();
    }

    std::ostringstream out;
    bool first = true;
    for (OrderedJson::const_iterator it = value.begin(); it != value.end(); ++it) {
        if (!first) out << '\n';
        first = false;
        const OrderedJson& child = it.value();
        if (is_compound(child)) {
            out << pad << it.key() << ":\n"
                << render_value(child, indent + 1);
        } else {
            out << pad << it.key() << ": " << render_value(child, 0);
        }
    }
    return out.str();
}

std::string question_type(const OrderedJson& question) {
    if (!question.is_object() || !question.contains("type") ||
        !question["type"].is_string()) {
        return "";
    }
    return question["type"].get<std::string>();
}

std::vector<std::string> option_texts(
    const OrderedJson& question, std::string* error) {
    std::vector<std::string> options;
    const std::string type = question_type(question);

    if (type == "choice") {
        if (!question.contains("criteria") || !question["criteria"].is_object() ||
            question["criteria"].empty()) {
            *error = "choice criteria must be a non-empty object";
            return options;
        }
        const OrderedJson& criteria = question["criteria"];
        for (OrderedJson::const_iterator it = criteria.begin();
             it != criteria.end(); ++it) {
            const OrderedJson& description = it.value();
            if (description.is_null() || description == "") {
                options.push_back(it.key());
            } else {
                options.push_back(it.key() + ": " + render_value(description));
            }
        }
    } else if (type == "score") {
        if (!question.contains("criteria") || !question["criteria"].is_array()) {
            *error = "score criteria must be an array";
            return options;
        }
        const OrderedJson& criteria = question["criteria"];
        if (criteria.size() < 1 || criteria.size() > 10) {
            *error = "score criteria must contain between 1 and 10 levels";
            return options;
        }
        for (std::size_t i = 0; i < criteria.size(); ++i) {
            options.push_back(render_value(criteria.at(i)));
        }
    } else if (type == "noul") {
        OrderedJson criteria = OrderedJson::object();
        if (question.contains("criteria")) {
            if (!question["criteria"].is_object()) {
                *error = "noul criteria must be an object when provided";
                return options;
            }
            criteria = question["criteria"];
        }
        const OrderedJson false_value =
            criteria.contains("false") ? criteria["false"] : OrderedJson();
        const OrderedJson true_value =
            criteria.contains("true") ? criteria["true"] : OrderedJson();
        options.push_back(false_value.is_null() || false_value == ""
                               ? "no"
                               : "no: " + render_value(false_value));
        options.push_back(true_value.is_null() || true_value == ""
                              ? "yes"
                              : "yes: " + render_value(true_value));
    } else {
        *error = "unknown question type: " + type;
    }
    return options;
}

RenderedQuestion render_question(
    const OrderedJson& state, const OrderedJson& question, std::string* error) {
    RenderedQuestion rendered;
    if (!question.is_object()) {
        *error = "question must be an object";
        return rendered;
    }
    const std::string type = question_type(question);
    if (type.empty()) {
        *error = "question.type must be a string";
        return rendered;
    }

    const std::vector<std::string> options = option_texts(question, error);
    if (!error->empty()) return rendered;

    std::ostringstream out;
    out << "<|fim_prefix|>" << "\n" << render_value(state);
    out << "<|fim_middle|>" << "\n";
    if (question.contains("instructions")) {
        out << render_value(question["instructions"]);
    }
    for (std::size_t i = 0; i < options.size(); ++i) {
        out << "<|box_start|>" << "\n" << options[i] << "\n";
        rendered.reserved.push_back(std::make_pair(i, i));
        out << "<|box_end|>";
    }
    out << "\n" << "<|fim_suffix|>";

    rendered.text = out.str();
    rendered.option_count = options.size();
    return rendered;
}

}  // namespace rkllm_server

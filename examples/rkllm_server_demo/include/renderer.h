// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#pragma once

#include <string>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"

namespace rkllm_server {

using OrderedJson = nlohmann::ordered_json;

struct RenderedQuestion {
    std::string text;
    std::vector<std::pair<std::size_t, std::size_t> > reserved;
    std::size_t option_count;
};

std::string render_value(const OrderedJson& value, int indent = 0);
std::vector<std::string> option_texts(const OrderedJson& question, std::string* error);
RenderedQuestion render_question(const OrderedJson& state, const OrderedJson& question,
                                 std::string* error);
std::string question_type(const OrderedJson& question);

}  // namespace rkllm_server

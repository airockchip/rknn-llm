// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#pragma once

#include "renderer.h"

#include <string>
#include <vector>

namespace rkllm_server {

struct ToolCall {
    std::string name;
    std::string arguments;
};

bool json_schema_validate(
    const OrderedJson& schema,
    const OrderedJson& value,
    std::string* error);

bool json_schema_validate_tool_parameters(
    const OrderedJson& tools,
    const std::string& name,
    const OrderedJson& arguments,
    std::string* error);

std::string json_schema_prompt(const OrderedJson& schema);

bool parse_json_output(
    const std::string& text,
    OrderedJson* value,
    std::string* cleaned,
    std::string* error);

bool parse_tool_calls(
    const std::string& text,
    const OrderedJson& tools,
    bool parallel_tool_calls,
    std::vector<ToolCall>* calls,
    std::string* cleaned_text,
    std::string* error);

std::string compact_json_string(const OrderedJson& value);

}  // namespace rkllm_server

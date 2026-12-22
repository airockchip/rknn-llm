// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#pragma once

#include "renderer.h"

namespace rkllm_server {

bool validate_chat_request(const OrderedJson& body, std::string* error);
std::size_t latest_media_message(const OrderedJson& messages);
OrderedJson trim_chat_messages(
    OrderedJson messages, int max_context, int reserved_output);

}  // namespace rkllm_server

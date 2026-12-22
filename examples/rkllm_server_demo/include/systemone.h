// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#pragma once

#include "config.h"
#include "pointer_head.h"
#include "renderer.h"
#include "runtime.h"
#include "tokenizer.h"

#include <mutex>
#include <string>
#include <vector>

namespace rkllm_server {

struct ApiResult {
    int status;
    OrderedJson body;

    ApiResult();
};

class SystemOneService {
public:
    SystemOneService(const Config& config, RkllmRuntime* runtime);
    ~SystemOneService();

    bool preload(std::string* error);
    ApiResult process(const OrderedJson& request);
    ApiResult encode(const std::string& text, bool want_decode);
    OrderedJson status() const;
    bool enabled() const;

private:
    bool ensure_loaded(std::string* error);
    OrderedJson shape_answer(
        const OrderedJson& question,
        const std::vector<double>& probabilities);

    Config config_;
    RkllmRuntime* runtime_;
    PointerHead pointer_head_;
    ExternalTokenizer tokenizer_;
    bool attempted_;
    bool loaded_;
    std::string load_error_;
    mutable std::mutex mutex_;
};

}  // namespace rkllm_server

// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

class Tokenizer;

namespace rkllm_server {

struct MarkerIds {
    std::int32_t state;
    std::int32_t question;
    std::int32_t option;
    std::int32_t option_end;
    std::int32_t decide;
};

class ExternalTokenizer {
public:
    ExternalTokenizer();
    ~ExternalTokenizer();

    bool load(const std::string& model_dir, std::string* error);
    bool load_text_only(const std::string& model_dir, std::string* error);
    bool is_loaded() const;
    const std::string& backend() const;

    std::vector<std::int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<std::int32_t>& ids) const;
    const MarkerIds& markers() const;

private:
    bool load_internal(const std::string& model_dir, bool verify_markers,
                       std::string* error);

    std::unique_ptr<Tokenizer> tokenizer_;
    std::string backend_;
    MarkerIds markers_;
    bool loaded_;
};

}  // namespace rkllm_server

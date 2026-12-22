// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#include "tokenizer.h"

#include <algorithm>
#include <sstream>

#include "Tokenizer.h"

namespace rkllm_server {

namespace {

const char* kMarkers[5] = {
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|fim_suffix|>"
};

}  // namespace

ExternalTokenizer::ExternalTokenizer()
    : markers_(),
      loaded_(false) {
    markers_.state = -1;
    markers_.question = -1;
    markers_.option = -1;
    markers_.option_end = -1;
    markers_.decide = -1;
}

ExternalTokenizer::~ExternalTokenizer() {}

bool ExternalTokenizer::load(const std::string& model_dir, std::string* error) {
    return load_internal(model_dir, true, error);
}

bool ExternalTokenizer::load_text_only(
    const std::string& model_dir, std::string* error) {
    return load_internal(model_dir, false, error);
}

bool ExternalTokenizer::load_internal(
    const std::string& model_dir, bool verify_markers, std::string* error) {
    tokenizer_.reset(new ::Tokenizer(model_dir.c_str()));
    if (!tokenizer_->IsLoaded()) {
        *error = "failed to load external tokenizer from " + model_dir;
        tokenizer_.reset();
        loaded_ = false;
        return false;
    }

    if (verify_markers) {
        std::int32_t* marker_targets[5] = {
            &markers_.state,
            &markers_.question,
            &markers_.option,
            &markers_.option_end,
            &markers_.decide
        };
        for (int i = 0; i < 5; ++i) {
            const std::vector<std::int32_t> ids = encode(kMarkers[i]);
            if (ids.size() != 1) {
                std::ostringstream msg;
                msg << "marker " << kMarkers[i] << " encoded to "
                    << ids.size() << " tokens";
                *error = msg.str();
                tokenizer_.reset();
                loaded_ = false;
                return false;
            }
            *marker_targets[i] = ids[0];
        }
    }

    backend_ = tokenizer_->GetBackendType();
    loaded_ = true;
    return true;
}

bool ExternalTokenizer::is_loaded() const {
    return loaded_ && tokenizer_ && tokenizer_->IsLoaded();
}

const std::string& ExternalTokenizer::backend() const {
    return backend_;
}

std::vector<std::int32_t> ExternalTokenizer::encode(
    const std::string& text) const {
    if (!tokenizer_) return std::vector<std::int32_t>();
    std::vector<std::int32_t> ids(text.size() + 32, 0);
    int count = tokenizer_->Tokenize(
        text.data(), static_cast<std::int32_t>(text.size()),
        ids.data(), static_cast<std::int32_t>(ids.size()));
    if (count < 0) return std::vector<std::int32_t>();
    ids.resize(static_cast<std::size_t>(count));
    return ids;
}

std::string ExternalTokenizer::decode(
    const std::vector<std::int32_t>& ids) const {
    if (!tokenizer_ || ids.empty()) return "";
    std::vector<std::int32_t> mutable_ids = ids;
    return tokenizer_->Decode(mutable_ids.data(),
                              static_cast<std::int32_t>(mutable_ids.size()));
}

const MarkerIds& ExternalTokenizer::markers() const {
    return markers_;
}

}  // namespace rkllm_server

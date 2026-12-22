// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#include "realtime_session.h"

#include <algorithm>
#include <cctype>
#include <sstream>

namespace rkllm_server {

namespace {

std::string lower_copy(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char ch) {
                       return static_cast<char>(std::tolower(ch));
                   });
    return value;
}

}  // namespace

RealtimePromptParts::RealtimePromptParts() {}

bool build_realtime_chatml_parts(
    const std::string& system_prompt,
    const std::string& model_path,
    bool enable_thinking,
    RealtimePromptParts* parts,
    std::string* error) {
    if (!parts) {
        if (error) *error = "prompt parts output is null";
        return false;
    }
    if (error) error->clear();

    parts->prefix.clear();
    parts->suffix.clear();
    if (!system_prompt.empty()) {
        parts->prefix = "<|im_start|>system\n" + system_prompt +
                        "<|im_end|>\n";
    }
    parts->prefix += "<|im_start|>user\n";
    parts->suffix = "<|im_end|>\n<|im_start|>assistant\n";
    if (lower_copy(model_path).find("qwen3") != std::string::npos) {
        parts->suffix += enable_thinking
            ? "<think>\n"
            : "<think>\n\n</think>\n\n";
    }
    return true;
}

bool is_valid_utf8(const std::string& text) {
    std::size_t i = 0;
    while (i < text.size()) {
        const unsigned char first =
            static_cast<unsigned char>(text[i]);
        if (first <= 0x7f) {
            ++i;
            continue;
        }

        std::size_t length = 0;
        std::uint32_t code = 0;
        if (first >= 0xc2 && first <= 0xdf) {
            length = 2;
            code = first & 0x1f;
        } else if (first >= 0xe0 && first <= 0xef) {
            length = 3;
            code = first & 0x0f;
        } else if (first >= 0xf0 && first <= 0xf4) {
            length = 4;
            code = first & 0x07;
        } else {
            return false;
        }
        if (i + length > text.size()) return false;
        for (std::size_t j = 1; j < length; ++j) {
            const unsigned char next =
                static_cast<unsigned char>(text[i + j]);
            if ((next & 0xc0) != 0x80) return false;
            code = (code << 6) | (next & 0x3f);
        }
        if ((length == 3 && code < 0x800) ||
            (length == 4 && code < 0x10000) ||
            code > 0x10ffff ||
            (code >= 0xd800 && code <= 0xdfff)) {
            return false;
        }
        i += length;
    }
    return true;
}

RealtimeInputSession::RealtimeInputSession()
    : state_(REALTIME_SESSION_CLOSED),
      last_seq_(0),
      next_seq_(1),
      chunk_count_(0),
      max_chunk_bytes_(0),
      max_chunks_(0),
      created_at_ms_(0),
      last_activity_ms_(0) {}

void RealtimeInputSession::begin(
    const RealtimePromptParts& parts,
    std::size_t max_chunk_bytes,
    std::size_t max_chunks,
    std::uint64_t created_at_ms) {
    parts_ = parts;
    state_ = REALTIME_SESSION_PREFILLING;
    received_text_.clear();
    last_seq_ = 0;
    next_seq_ = 1;
    chunk_count_ = 0;
    max_chunk_bytes_ = max_chunk_bytes;
    max_chunks_ = max_chunks;
    created_at_ms_ = created_at_ms;
    last_activity_ms_ = created_at_ms;
}

bool RealtimeInputSession::append(
    bool has_seq,
    std::uint64_t seq,
    const std::string& text,
    std::uint64_t now_ms,
    std::string* error) {
    if (error) error->clear();
    if (state_ != REALTIME_SESSION_READY) {
        if (error) {
            *error = state_ == REALTIME_SESSION_GENERATING
                ? "response generation has already started"
                : "session is not accepting input";
        }
        return false;
    }
    if (text.empty()) {
        if (error) *error = "appended text must not be empty";
        return false;
    }
    if (text.size() > max_chunk_bytes_) {
        if (error) {
            std::ostringstream message;
            message << "appended chunk exceeds " << max_chunk_bytes_
                    << " bytes";
            *error = message.str();
        }
        return false;
    }
    if (chunk_count_ >= max_chunks_) {
        if (error) {
            std::ostringstream message;
            message << "session exceeds the limit of " << max_chunks_
                    << " chunks";
            *error = message.str();
        }
        return false;
    }
    const std::uint64_t assigned_seq =
        has_seq ? seq : next_seq_;
    if (assigned_seq <= last_seq_) {
        if (error) {
            std::ostringstream message;
            message << "seq must be strictly greater than " << last_seq_;
            *error = message.str();
        }
        return false;
    }
    // RKLLM_INPUT_PROMPT accepts a NUL-terminated string, not a byte span.
    if (text.find('\0') != std::string::npos) {
        if (error) *error = "input must not contain NUL";
        return false;
    }
    if (!is_valid_utf8(text)) {
        if (error) *error = "appended text is not valid UTF-8";
        return false;
    }

    last_seq_ = assigned_seq;
    next_seq_ = assigned_seq + 1;
    ++chunk_count_;
    received_text_ += text;
    last_activity_ms_ = now_ms;
    return true;
}

bool RealtimeInputSession::replace_text(
    bool has_seq,
    std::uint64_t seq,
    const std::string& text,
    std::uint64_t now_ms,
    std::string* error) {
    if (error) error->clear();
    if (state_ != REALTIME_SESSION_READY) {
        if (error) *error = "session is not accepting input";
        return false;
    }
    if (text.size() > max_chunk_bytes_) {
        if (error) *error = "replacement exceeds the chunk byte limit";
        return false;
    }
    if (chunk_count_ >= max_chunks_) {
        if (error) *error = "session exceeds the mutation limit";
        return false;
    }
    const std::uint64_t assigned_seq = has_seq ? seq : next_seq_;
    if (assigned_seq <= last_seq_) {
        if (error) {
            std::ostringstream message;
            message << "seq must be strictly greater than " << last_seq_;
            *error = message.str();
        }
        return false;
    }
    // RKLLM_INPUT_PROMPT accepts a NUL-terminated string, not a byte span.
    if (text.find('\0') != std::string::npos) {
        if (error) *error = "input must not contain NUL";
        return false;
    }
    if (!is_valid_utf8(text)) {
        if (error) *error = "replacement text is not valid UTF-8";
        return false;
    }
    last_seq_ = assigned_seq;
    next_seq_ = assigned_seq + 1;
    ++chunk_count_;
    received_text_ = text;
    last_activity_ms_ = now_ms;
    return true;
}

bool RealtimeInputSession::delete_suffix(
    bool has_seq,
    std::uint64_t seq,
    std::size_t chars,
    std::uint64_t now_ms,
    std::string* error) {
    if (error) error->clear();
    if (state_ != REALTIME_SESSION_READY) {
        if (error) *error = "session is not accepting input";
        return false;
    }
    if (chars == 0) {
        if (error) *error = "delete chars must be positive";
        return false;
    }
    if (chunk_count_ >= max_chunks_) {
        if (error) *error = "session exceeds the mutation limit";
        return false;
    }
    const std::uint64_t assigned_seq = has_seq ? seq : next_seq_;
    if (assigned_seq <= last_seq_) {
        if (error) {
            std::ostringstream message;
            message << "seq must be strictly greater than " << last_seq_;
            *error = message.str();
        }
        return false;
    }

    std::size_t position = received_text_.size();
    std::size_t remaining = chars;
    while (position > 0 && remaining > 0) {
        --position;
        while (position > 0 &&
               (static_cast<unsigned char>(received_text_[position]) &
                0xc0) == 0x80) {
            --position;
        }
        --remaining;
    }
    if (remaining != 0) {
        if (error) *error = "delete count exceeds current input length";
        return false;
    }
    last_seq_ = assigned_seq;
    next_seq_ = assigned_seq + 1;
    ++chunk_count_;
    received_text_.erase(position);
    last_activity_ms_ = now_ms;
    return true;
}

bool RealtimeInputSession::mark_ready(std::string* error) {
    if (error) error->clear();
    if (state_ != REALTIME_SESSION_PREFILLING) {
        if (error) *error = "session prefix is already initialized";
        return false;
    }
    state_ = REALTIME_SESSION_READY;
    return true;
}

bool RealtimeInputSession::start_response(std::string* error) {
    if (error) error->clear();
    if (state_ != REALTIME_SESSION_READY) {
        if (error) *error = "response.create requires a ready input session";
        return false;
    }
    if (chunk_count_ == 0 || received_text_.empty()) {
        if (error) *error = "response.create requires at least one text chunk";
        return false;
    }
    state_ = REALTIME_SESSION_GENERATING;
    return true;
}

void RealtimeInputSession::finish() {
    state_ = REALTIME_SESSION_CLOSED;
}

void RealtimeInputSession::fail() {
    state_ = REALTIME_SESSION_FAILED;
}

RealtimeSessionState RealtimeInputSession::state() const {
    return state_;
}

const RealtimePromptParts& RealtimeInputSession::prompt_parts() const {
    return parts_;
}

const std::string& RealtimeInputSession::received_text() const {
    return received_text_;
}

std::uint64_t RealtimeInputSession::last_seq() const {
    return last_seq_;
}

std::uint64_t RealtimeInputSession::next_seq() const {
    return next_seq_;
}

std::size_t RealtimeInputSession::chunk_count() const {
    return chunk_count_;
}

std::size_t RealtimeInputSession::max_chunk_bytes() const {
    return max_chunk_bytes_;
}

std::size_t RealtimeInputSession::max_chunks() const {
    return max_chunks_;
}

std::uint64_t RealtimeInputSession::created_at_ms() const {
    return created_at_ms_;
}

std::uint64_t RealtimeInputSession::last_activity_ms() const {
    return last_activity_ms_;
}

}  // namespace rkllm_server

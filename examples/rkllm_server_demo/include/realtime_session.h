// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace rkllm_server {

struct RealtimePromptParts {
    std::string prefix;
    std::string suffix;

    RealtimePromptParts();
};

enum RealtimeSessionState {
    REALTIME_SESSION_PREFILLING,
    REALTIME_SESSION_READY,
    REALTIME_SESSION_GENERATING,
    REALTIME_SESSION_CLOSED,
    REALTIME_SESSION_FAILED
};

bool build_realtime_chatml_parts(
    const std::string& system_prompt,
    const std::string& model_path,
    bool enable_thinking,
    RealtimePromptParts* parts,
    std::string* error);

bool is_valid_utf8(const std::string& text);

class RealtimeInputSession {
public:
    RealtimeInputSession();

    void begin(
        const RealtimePromptParts& parts,
        std::size_t max_chunk_bytes,
        std::size_t max_chunks,
        std::uint64_t created_at_ms);

    // An omitted seq is assigned from the server-side monotonic counter.
    // A supplied seq must be strictly greater than the previous value.
    bool append(
        bool has_seq,
        std::uint64_t seq,
        const std::string& text,
        std::uint64_t now_ms,
        std::string* error);
    bool replace_text(
        bool has_seq,
        std::uint64_t seq,
        const std::string& text,
        std::uint64_t now_ms,
        std::string* error);
    bool delete_suffix(
        bool has_seq,
        std::uint64_t seq,
        std::size_t chars,
        std::uint64_t now_ms,
        std::string* error);

    bool mark_ready(std::string* error);
    bool start_response(std::string* error);
    void finish();
    void fail();

    RealtimeSessionState state() const;
    const RealtimePromptParts& prompt_parts() const;
    const std::string& received_text() const;
    std::uint64_t last_seq() const;
    std::uint64_t next_seq() const;
    std::size_t chunk_count() const;
    std::size_t max_chunk_bytes() const;
    std::size_t max_chunks() const;
    std::uint64_t created_at_ms() const;
    std::uint64_t last_activity_ms() const;

private:
    RealtimePromptParts parts_;
    RealtimeSessionState state_;
    std::string received_text_;
    std::uint64_t last_seq_;
    std::uint64_t next_seq_;
    std::size_t chunk_count_;
    std::size_t max_chunk_bytes_;
    std::size_t max_chunks_;
    std::uint64_t created_at_ms_;
    std::uint64_t last_activity_ms_;
};

}  // namespace rkllm_server

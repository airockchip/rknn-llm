// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#pragma once

#include "renderer.h"

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace rkllm_server {

struct SessionSnapshot {
    int id_slot;
    std::string state;
    bool is_processing;
    bool session_bound;
    std::size_t prompt_tokens;
    std::uint64_t updated_at;
};

class SessionManager {
public:
    explicit SessionManager(int count);

    int count() const;
    bool valid(int id_slot) const;
    // A serialized request selects a candidate. Only a successful history
    // update binds it, so failed requests cannot consume free session slots.
    int resolve_slot(const std::string& session_id, std::string* error) const;

    OrderedJson messages(int id_slot) const;
    void set_messages(int id_slot, const OrderedJson& messages,
                      std::size_t prompt_tokens, const std::string& session_id);
    void set_processing(int id_slot, bool processing);
    void reset(int id_slot);

    SessionSnapshot snapshot(int id_slot) const;
    std::vector<SessionSnapshot> snapshots() const;
    OrderedJson status_json() const;

private:
    struct Slot {
        std::string session_id;
        bool occupied;
        OrderedJson messages;
        std::string state;
        bool processing;
        std::size_t prompt_tokens;
        std::uint64_t updated_at;
        Slot();
    };
    mutable std::mutex mutex_;
    std::vector<Slot> slots_;
};

}  // namespace rkllm_server

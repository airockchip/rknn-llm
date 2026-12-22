// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#include "session.h"

#include <ctime>

namespace rkllm_server {

SessionManager::Slot::Slot()
    : session_id(),
      occupied(false),
      messages(OrderedJson::array()),
      state("idle"),
      processing(false),
      prompt_tokens(0),
      updated_at(static_cast<std::uint64_t>(std::time(NULL))) {}

SessionManager::SessionManager(int count)
    : slots_(static_cast<std::size_t>(count > 0 ? count : 1)) {}

int SessionManager::count() const {
    return static_cast<int>(slots_.size());
}

bool SessionManager::valid(int id_slot) const {
    return id_slot >= 0 && id_slot < count();
}

int SessionManager::resolve_slot(
    const std::string& session_id, std::string* error) const {
    if (session_id.empty()) {
        if (error) *error = "session_id must not be empty";
        return -1;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].session_id == session_id) {
            return static_cast<int>(i);
        }
    }

    std::uint64_t hash = 1469598103934665603ULL;
    for (std::size_t i = 0; i < session_id.size(); ++i) {
        hash ^= static_cast<unsigned char>(session_id[i]);
        hash *= 1099511628211ULL;
    }
    const std::size_t first =
        static_cast<std::size_t>(hash % static_cast<std::uint64_t>(slots_.size()));
    for (std::size_t offset = 0; offset < slots_.size(); ++offset) {
        const std::size_t index = (first + offset) % slots_.size();
        if (!slots_[index].occupied) {
            return static_cast<int>(index);
        }
    }

    if (error) {
        *error = "no free session slot for a new session_id; reset an "
                 "unused slot or increase --n-session";
    }
    return -1;
}

OrderedJson SessionManager::messages(int id_slot) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!valid(id_slot)) return OrderedJson::array();
    return slots_[static_cast<std::size_t>(id_slot)].messages;
}

void SessionManager::set_messages(int id_slot, const OrderedJson& messages,
                                  std::size_t prompt_tokens,
                                  const std::string& session_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!valid(id_slot)) return;
    Slot& slot = slots_[static_cast<std::size_t>(id_slot)];
    slot.messages = messages.is_array() ? messages : OrderedJson::array();
    if (!session_id.empty()) slot.session_id = session_id;
    slot.occupied = true;
    slot.prompt_tokens = prompt_tokens;
    slot.updated_at = static_cast<std::uint64_t>(std::time(NULL));
}

void SessionManager::set_processing(int id_slot, bool processing) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!valid(id_slot)) return;
    Slot& slot = slots_[static_cast<std::size_t>(id_slot)];
    slot.processing = processing;
    slot.state = processing ? "generating" : "idle";
    slot.updated_at = static_cast<std::uint64_t>(std::time(NULL));
}

void SessionManager::reset(int id_slot) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!valid(id_slot)) return;
    Slot& slot = slots_[static_cast<std::size_t>(id_slot)];
    slot.session_id.clear();
    slot.occupied = false;
    slot.messages = OrderedJson::array();
    slot.prompt_tokens = 0;
    slot.state = "idle";
    slot.processing = false;
    slot.updated_at = static_cast<std::uint64_t>(std::time(NULL));
}

SessionSnapshot SessionManager::snapshot(int id_slot) const {
    SessionSnapshot result;
    result.id_slot = id_slot;
    result.state = "invalid";
    result.is_processing = false;
    result.session_bound = false;
    result.prompt_tokens = 0;
    result.updated_at = 0;
    std::lock_guard<std::mutex> lock(mutex_);
    if (!valid(id_slot)) return result;
    const Slot& slot = slots_[static_cast<std::size_t>(id_slot)];
    result.state = slot.state;
    result.is_processing = slot.processing;
    result.session_bound = slot.occupied;
    result.prompt_tokens = slot.prompt_tokens;
    result.updated_at = slot.updated_at;
    return result;
}

std::vector<SessionSnapshot> SessionManager::snapshots() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<SessionSnapshot> result;
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        SessionSnapshot item;
        item.id_slot = static_cast<int>(i);
        item.state = slots_[i].state;
        item.is_processing = slots_[i].processing;
        item.session_bound = slots_[i].occupied;
        item.prompt_tokens = slots_[i].prompt_tokens;
        item.updated_at = slots_[i].updated_at;
        result.push_back(item);
    }
    return result;
}

OrderedJson SessionManager::status_json() const {
    OrderedJson result = OrderedJson::array();
    const std::vector<SessionSnapshot> items = snapshots();
    for (std::size_t i = 0; i < items.size(); ++i) {
        OrderedJson item;
        item["id_slot"] = items[i].id_slot;
        item["state"] = items[i].state;
        item["is_processing"] = items[i].is_processing;
        item["session_bound"] = items[i].session_bound;
        item["prompt_tokens"] = items[i].prompt_tokens;
        item["updated_at"] = items[i].updated_at;
        result.push_back(item);
    }
    return result;
}

}  // namespace rkllm_server

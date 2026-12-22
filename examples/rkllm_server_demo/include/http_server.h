// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#pragma once

#include "config.h"
#include "multimodal.h"
#include "systemone.h"
#include "scheduler.h"
#include "session.h"

#include <atomic>
#include <mutex>
#include <string>

#include "httplib/httplib.h"

namespace rkllm_server {

class HttpServer {
public:
    HttpServer(const Config& config, RkllmRuntime* runtime,
               SystemOneService* systemone);

    bool listen();
    void stop();
    void set_shutdown_flag(std::atomic<bool>* flag);

private:
    void setup_routes();
    void handle_systemone(
        const httplib::Request& request, httplib::Response& response);
    void handle_chat(
        const httplib::Request& request, httplib::Response& response);
    void handle_realtime(
        const httplib::Request& request, httplib::ws::WebSocket& websocket);
    bool acquire_realtime_owner(std::string* error);
    void release_realtime_owner();
    bool realtime_owner_is_active() const;
    void handle_slot_action(
        const httplib::Request& request, httplib::Response& response,
        int id_slot, const std::string& action);
    std::string metrics_text() const;

    Config config_;
    RkllmRuntime* runtime_;
    SystemOneService* systemone_;
    MultimodalEncoder multimodal_;
    BoundedInferenceQueue inference_queue_;
    SessionManager sessions_;
    // RKLLM and RKNN share the same NPU. Keep encoder and LLM invocations
    // strictly serial across all HTTP worker threads.
    std::mutex npu_mutex_;
    // Protect processing-state transitions while an interrupt chooses its slot.
    std::mutex activity_mutex_;
    mutable std::mutex realtime_owner_mutex_;
    bool realtime_owner_active_;
    httplib::Server server_;
    std::atomic<bool>* shutdown_flag_;
    std::atomic<std::uint64_t> requests_total_;
    std::atomic<std::uint64_t> requests_failed_;
    std::atomic<std::uint64_t> systemone_requests_;
    std::atomic<std::uint64_t> chat_requests_;
    std::atomic<std::uint64_t> prompt_tokens_total_;
    std::atomic<std::uint64_t> generated_tokens_total_;
    std::atomic<std::uint64_t> tool_call_requests_;
    std::atomic<std::uint64_t> structured_requests_;
    std::atomic<std::uint64_t> realtime_connections_;
    std::atomic<std::uint64_t> realtime_chunks_;
};

}  // namespace rkllm_server

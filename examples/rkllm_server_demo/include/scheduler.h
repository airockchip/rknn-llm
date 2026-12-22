// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#pragma once

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

namespace rkllm_server {

class BoundedInferenceQueue {
public:
    class Lease {
    public:
        Lease();
        ~Lease();
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&& other);
        Lease& operator=(Lease&& other);
        bool valid() const { return state_.get() != NULL; }

    private:
        friend class BoundedInferenceQueue;
        struct State {
            std::mutex mutex;
            std::condition_variable changed;
            int active;
            int waiting;
            int max_active;
            int max_queue;
            bool closed;
            std::uint64_t rejected;
            std::uint64_t wait_ns;
            State(int active_limit, int queue_limit);
        };
        explicit Lease(const std::shared_ptr<State>& state);
        void release();
        std::shared_ptr<State> state_;
    };

    explicit BoundedInferenceQueue(int max_active, int max_queue);

    bool acquire(int timeout_seconds, Lease* lease, std::string* error);
    void close();
    int active() const;
    int waiting() const;
    std::uint64_t rejected() const;
    std::uint64_t wait_time_ns() const;

private:
    std::shared_ptr<Lease::State> state_;
};

}  // namespace rkllm_server

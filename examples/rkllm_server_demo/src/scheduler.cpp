// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#include "scheduler.h"

#include <chrono>

namespace rkllm_server {

BoundedInferenceQueue::Lease::State::State(int active_limit, int queue_limit)
    : active(0),
      waiting(0),
      max_active(active_limit),
      max_queue(queue_limit),
      closed(false),
      rejected(0),
      wait_ns(0) {}

BoundedInferenceQueue::Lease::Lease() {}

BoundedInferenceQueue::Lease::Lease(const std::shared_ptr<State>& state)
    : state_(state) {}

BoundedInferenceQueue::Lease::Lease(Lease&& other)
    : state_(std::move(other.state_)) {
    other.state_.reset();
}

BoundedInferenceQueue::Lease& BoundedInferenceQueue::Lease::operator=(
    Lease&& other) {
    if (this != &other) {
        release();
        state_ = std::move(other.state_);
        other.state_.reset();
    }
    return *this;
}

BoundedInferenceQueue::Lease::~Lease() {
    release();
}

void BoundedInferenceQueue::Lease::release() {
    if (!state_) return;
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->active > 0) --state_->active;
    }
    state_->changed.notify_one();
    state_.reset();
}

BoundedInferenceQueue::BoundedInferenceQueue(int max_active, int max_queue)
    : state_(std::make_shared<Lease::State>(
          max_active > 0 ? max_active : 1,
          max_queue > 0 ? max_queue : 1)) {}

bool BoundedInferenceQueue::acquire(
    int timeout_seconds, Lease* lease, std::string* error) {
    if (!lease) return false;
    *lease = Lease();
    const std::chrono::steady_clock::time_point deadline =
        std::chrono::steady_clock::now() +
        std::chrono::seconds(timeout_seconds);
    const std::chrono::steady_clock::time_point queued =
        std::chrono::steady_clock::now();

    std::unique_lock<std::mutex> lock(state_->mutex);
    if (state_->closed) {
        *error = "inference queue is closed";
        return false;
    }
    if (state_->active < state_->max_active) {
        ++state_->active;
        lock.unlock();
        *lease = Lease(state_);
        return true;
    }
    if (state_->waiting >= state_->max_queue) {
        ++state_->rejected;
        *error = "inference queue is full";
        return false;
    }

    ++state_->waiting;
    while (!state_->closed && state_->active >= state_->max_active) {
        if (state_->changed.wait_until(lock, deadline) ==
            std::cv_status::timeout) {
            --state_->waiting;
            ++state_->rejected;
            *error = "timed out waiting for an inference slot";
            return false;
        }
    }
    --state_->waiting;
    if (state_->closed) {
        *error = "inference queue is closed";
        return false;
    }
    ++state_->active;
    const std::uint64_t elapsed = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - queued).count());
    state_->wait_ns += elapsed;
    lock.unlock();
    *lease = Lease(state_);
    return true;
}

void BoundedInferenceQueue::close() {
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->closed = true;
    }
    state_->changed.notify_all();
}

int BoundedInferenceQueue::active() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->active;
}

int BoundedInferenceQueue::waiting() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->waiting;
}

std::uint64_t BoundedInferenceQueue::rejected() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->rejected;
}

std::uint64_t BoundedInferenceQueue::wait_time_ns() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->wait_ns;
}

}  // namespace rkllm_server

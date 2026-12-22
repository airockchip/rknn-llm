// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#include "config.h"
#include "http_server.h"
#include "runtime.h"
#include "systemone.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>

namespace {

std::atomic<bool> g_stop(false);

void handle_signal(int) {
    g_stop.store(true);
}

}  // namespace

int main(int argc, char** argv) {
    using namespace rkllm_server;

    Config config;
    std::string error;
    if (!parse_args(argc, argv, &config, &error)) {
        std::cerr << "error: " << error << "\n\n";
        print_usage(argv[0]);
        return 2;
    }
    if (!validate_files(config, &error)) {
        std::cerr << "error: " << error << '\n';
        return 2;
    }

    std::signal(SIGINT, &handle_signal);
    std::signal(SIGTERM, &handle_signal);
    std::signal(SIGPIPE, SIG_IGN);

    const std::string runtime_log_level =
        std::to_string(config.log_level);
    if (setenv("RKLLM_LOG_LEVEL", runtime_log_level.c_str(), 1) != 0) {
        std::cerr << "[log] cannot set RKLLM_LOG_LEVEL="
                  << runtime_log_level << std::endl;
    }

    RkllmRuntime runtime(config);
    if (!runtime.initialize(&error)) {
        std::cerr << "[rkllm] " << error << std::endl;
        return 1;
    }
    std::cout << "[rkllm] model loaded: " << config.model_path << std::endl;
    if (config.checkpoint_max_count > 0) {
        std::cout << "[rkllm] checkpoint enabled: start="
                  << config.checkpoint_start_pos
                  << " interval=" << config.checkpoint_interval
                  << " max_count=" << config.checkpoint_max_count
                  << " tail_overwrite="
                  << (config.checkpoint_tail_overwrite ? "true" : "false")
                  << std::endl;
    }

    SystemOneService systemone(config, &runtime);
    if (systemone.enabled() && config.systemone_preload) {
        if (!systemone.preload(&error)) {
            std::cerr << "[systemone] preload failed: " << error << std::endl;
            runtime.shutdown();
            return 1;
        }
        std::cout << "[systemone] assets preloaded" << std::endl;
    }

    HttpServer server(config, &runtime, &systemone);
    server.set_shutdown_flag(&g_stop);

    std::atomic<bool> listen_failed(false);
    std::thread listener([&server, &listen_failed]() {
        if (!server.listen()) listen_failed.store(true);
    });

    while (!g_stop.load() && !listen_failed.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }

    if (!listen_failed.load()) server.stop();
    if (listener.joinable()) listener.join();
    runtime.shutdown();

    if (listen_failed.load()) {
        std::cerr << "[server] startup failed; see the error above" << std::endl;
        return 1;
    }
    return 0;
}

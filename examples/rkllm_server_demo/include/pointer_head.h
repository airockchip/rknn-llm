// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace rkllm_server {

struct PointerHeadOutput {
    std::vector<double> raw_logits;  // Before temperature scaling, for calibration.
    std::vector<double> logits;
    std::vector<double> probabilities;
};

class PointerHead {
public:
    PointerHead();

    bool load(const std::string& bin_path, const std::string& meta_path,
              const std::string& temperature_path, std::string* error);
    bool is_loaded() const;

    PointerHeadOutput evaluate(
        const std::vector<float>& decide_hidden,
        const std::vector<std::vector<float> >& option_hidden,
        std::string* error) const;

    double temperature() const;
    const std::string& temperature_source() const;

private:
    std::size_t dimension_;
    std::size_t projection_dim_;
    double temperature_;
    std::string temperature_source_;
    std::vector<float> wq_;
    std::vector<float> bq_;
    std::vector<float> wk_;
    std::vector<float> bk_;
    bool loaded_;
};

double choice_confidence(const std::vector<double>& probabilities);
double score_confidence(const std::vector<double>& probabilities);
double round4(double value);

}  // namespace rkllm_server

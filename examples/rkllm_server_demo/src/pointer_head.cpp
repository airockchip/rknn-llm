// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#include "pointer_head.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

#include "nlohmann/json.hpp"

namespace rkllm_server {

namespace {

bool read_file(const std::string& path, std::vector<char>* data, std::string* error) {
    std::ifstream in(path.c_str(), std::ios::binary);
    if (!in) {
        *error = "cannot open " + path;
        return false;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size < 0) {
        *error = "cannot stat " + path;
        return false;
    }
    in.seekg(0, std::ios::beg);
    data->resize(static_cast<std::size_t>(size));
    if (size > 0 &&
        !in.read(data->data(), static_cast<std::streamsize>(size))) {
        *error = "cannot read " + path;
        return false;
    }
    return true;
}

std::vector<double> softmax(const std::vector<double>& values) {
    std::vector<double> result;
    if (values.empty()) return result;
    const double maximum = *std::max_element(values.begin(), values.end());
    double total = 0.0;
    for (std::size_t i = 0; i < values.size(); ++i) {
        result.push_back(std::exp(values[i] - maximum));
        total += result.back();
    }
    if (total <= 0.0) return std::vector<double>(values.size(), 0.0);
    for (std::size_t i = 0; i < result.size(); ++i) result[i] /= total;
    return result;
}

std::vector<double> project(
    const std::vector<float>& hidden,
    const std::vector<float>& weights,
    const std::vector<float>& bias,
    std::size_t projection_dim,
    std::size_t dimension) {
    std::vector<double> result(projection_dim, 0.0);
    for (std::size_t row = 0; row < projection_dim; ++row) {
        double sum = static_cast<double>(bias[row]);
        const std::size_t base = row * dimension;
        for (std::size_t col = 0; col < dimension; ++col) {
            sum += static_cast<double>(weights[base + col]) *
                   static_cast<double>(hidden[col]);
        }
        result[row] = sum;
    }
    return result;
}

}  // namespace

PointerHead::PointerHead()
    : dimension_(0),
      projection_dim_(0),
      temperature_(1.0),
      loaded_(false) {}

bool PointerHead::load(
    const std::string& bin_path,
    const std::string& meta_path,
    const std::string& temperature_path,
    std::string* error) try {
    loaded_ = false;
    nlohmann::json meta;
    try {
        std::ifstream in(meta_path.c_str());
        if (!in) {
            *error = "cannot open " + meta_path;
            return false;
        }
        in >> meta;
    } catch (const std::exception& exc) {
        *error = std::string("invalid pointer head metadata: ") + exc.what();
        return false;
    }

    std::vector<char> bytes;
    if (!read_file(bin_path, &bytes, error)) return false;
    if (bytes.size() % sizeof(float) != 0) {
        *error = "pointer head binary length is not float32 aligned";
        return false;
    }
    std::vector<float> values(bytes.size() / sizeof(float));
    if (!bytes.empty()) std::memcpy(values.data(), bytes.data(), bytes.size());
    for (float value : values) {
        if (!std::isfinite(value)) {
            *error = "pointer head contains non-finite parameters";
            return false;
        }
    }

    if (!meta.contains("tensors") || !meta["tensors"].is_array()) {
        *error = "pointer head metadata has no tensors array";
        return false;
    }
    bool got_qw = false, got_qb = false, got_kw = false, got_kb = false;
    for (std::size_t i = 0; i < meta["tensors"].size(); ++i) {
        const nlohmann::json& tensor = meta["tensors"].at(i);
        if (!tensor.contains("name") || !tensor.contains("offset") ||
            !tensor.contains("n")) {
            *error = "invalid pointer head tensor descriptor";
            return false;
        }
        const std::string name = tensor["name"].get<std::string>();
        const std::size_t offset = tensor["offset"].get<std::size_t>();
        const std::size_t count = tensor["n"].get<std::size_t>();
        if (offset > values.size() || count > values.size() - offset) {
            *error = "pointer head tensor is outside binary file";
            return false;
        }
        if (name == "q.weight") { wq_.assign(values.begin() + offset, values.begin() + offset + count); got_qw = true; }
        if (name == "q.bias")   { bq_.assign(values.begin() + offset, values.begin() + offset + count); got_qb = true; }
        if (name == "k.weight") { wk_.assign(values.begin() + offset, values.begin() + offset + count); got_kw = true; }
        if (name == "k.bias")   { bk_.assign(values.begin() + offset, values.begin() + offset + count); got_kb = true; }
    }
    if (!got_qw || !got_qb || !got_kw || !got_kb) {
        *error = "pointer head is missing q/k weight or bias";
        return false;
    }

    projection_dim_ = bq_.size();
    if (projection_dim_ == 0 || wq_.size() % projection_dim_ != 0 ||
        wk_.size() != wq_.size() || bk_.size() != projection_dim_) {
        *error = "pointer head tensor shapes are inconsistent";
        return false;
    }
    dimension_ = wq_.size() / projection_dim_;
    if (dimension_ == 0) {
        *error = "pointer head hidden dimension is zero";
        return false;
    }

    try {
        temperature_ = meta.at("temperature").get<double>();
    } catch (...) {
        *error = "pointer head metadata has no valid temperature";
        return false;
    }
    temperature_source_ = "head.pt (fp32)";
    if (!temperature_path.empty()) {
        try {
            nlohmann::json temperature_json;
            std::ifstream in(temperature_path.c_str());
            if (!in) {
                *error = "cannot open temperature file: " + temperature_path;
                return false;
            }
            in >> temperature_json;
            if (!temperature_json.contains("fitted_temperature") ||
                !temperature_json["fitted_temperature"].is_number()) {
                *error = "temperature file must contain a numeric fitted_temperature";
                return false;
            }
            temperature_ = temperature_json["fitted_temperature"].get<double>();
            temperature_source_ = temperature_json.value("fitted_on", "fitted temperature");
        } catch (const std::exception& exc) {
            *error = std::string("invalid temperature file: ") + exc.what();
            return false;
        }
    }
    if (!(temperature_ > 0.0) || !std::isfinite(temperature_)) {
        *error = "temperature must be finite and positive";
        return false;
    }
    loaded_ = true;
    return true;
} catch (const std::exception& exc) {
    *error = std::string("invalid pointer head asset: ") + exc.what();
    return false;
}

bool PointerHead::is_loaded() const {
    return loaded_;
}

PointerHeadOutput PointerHead::evaluate(
    const std::vector<float>& decide_hidden,
    const std::vector<std::vector<float> >& option_hidden,
    std::string* error) const {
    PointerHeadOutput output;
    if (!loaded_) {
        *error = "pointer head is not loaded";
        return output;
    }
    if (decide_hidden.size() != dimension_) {
        *error = "decide hidden dimension mismatch";
        return output;
    }
    if (option_hidden.empty()) {
        *error = "no option hidden rows";
        return output;
    }
    for (std::size_t i = 0; i < option_hidden.size(); ++i) {
        if (option_hidden[i].size() != dimension_) {
            *error = "option hidden dimension mismatch";
            return output;
        }
    }

    const std::vector<double> q = project(
        decide_hidden, wq_, bq_, projection_dim_, dimension_);
    const double scale = 1.0 / std::sqrt(static_cast<double>(projection_dim_));
    for (std::size_t option = 0; option < option_hidden.size(); ++option) {
        const std::vector<double> k = project(
            option_hidden[option], wk_, bk_, projection_dim_, dimension_);
        double dot = 0.0;
        for (std::size_t i = 0; i < projection_dim_; ++i) {
            dot += k[i] * q[i];
        }
        const double raw = dot * scale;
        const double logit = raw / temperature_;
        if (!std::isfinite(logit)) {
            *error = "non-finite pointer head logit";
            return PointerHeadOutput();
        }
        output.raw_logits.push_back(raw);
        output.logits.push_back(logit);
    }
    output.probabilities = softmax(output.logits);
    return output;
}

double PointerHead::temperature() const {
    return temperature_;
}

const std::string& PointerHead::temperature_source() const {
    return temperature_source_;
}

double round4(double value) {
    return std::floor(value * 10000.0 + 0.5) / 10000.0;
}

double choice_confidence(const std::vector<double>& probabilities) {
    if (probabilities.size() <= 1) return 1.0;
    const double k = static_cast<double>(probabilities.size());
    return (*std::max_element(probabilities.begin(), probabilities.end()) -
            1.0 / k) / (1.0 - 1.0 / k);
}

double score_confidence(const std::vector<double>& probabilities) {
    const std::size_t size = probabilities.size();
    if (size <= 1) return 1.0;
    std::size_t mode = 0;
    for (std::size_t i = 1; i < size; ++i) {
        if (probabilities[i] > probabilities[mode]) mode = i;
    }
    const double center = (static_cast<double>(size) - 1.0) / 2.0;
    double normalization = 0.0;
    double expected_distance = 0.0;
    for (std::size_t i = 0; i < size; ++i) {
        normalization += std::fabs(static_cast<double>(i) - center);
        expected_distance += probabilities[i] *
            std::fabs(static_cast<double>(i) - static_cast<double>(mode));
    }
    normalization /= static_cast<double>(size);
    if (normalization <= 0.0) return 1.0;
    return std::max(0.0, 1.0 - expected_distance / normalization);
}

}  // namespace rkllm_server

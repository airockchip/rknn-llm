// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Rockchip Electronics Co., Ltd.

#pragma once

#include <climits>
#include <cstdio>
#include <cstring>
#include <vector>
#include "rknn_api.h"

// RKLLM consumes one vector per token. Some encoders add singleton axes
// around [tokens, channels] or return several vectors for each token.
static inline bool encoder_output_shape(const rknn_tensor_attr* attrs, uint32_t count,
                                       int& tokens, int& channels)
{
    if (count == 0 || attrs[0].n_elems == 0 ||
        attrs[0].n_elems > SIZE_MAX / sizeof(float) / count) {
        return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const auto& attr = attrs[i];
        uint32_t dims = attr.n_dims;
        if (dims < 2 || dims > RKNN_MAX_DIMS || attr.n_elems != attrs[0].n_elems) {
            return false;
        }
        while (dims > 2 && attr.dims[dims - 1] == 1) {
            --dims;
        }
        const uint32_t width = attr.dims[dims - 1];
        if (!width || width > INT_MAX || attr.n_elems % width ||
            attr.n_elems / width > INT_MAX || (i && width != static_cast<uint32_t>(channels))) {
            return false;
        }
        channels = width;
        tokens = attr.n_elems / width;
    }
    return true;
}

static inline int read_encoder_outputs(rknn_context ctx, uint32_t count,
                                       size_t tokens, size_t channels, float* dst)
{
    std::vector<rknn_output> outputs(count);
    for (uint32_t i = 0; i < count; ++i) {
        outputs[i].index = i;
        outputs[i].want_float = 1;
    }
    int ret = rknn_outputs_get(ctx, count, outputs.data(), nullptr);
    if (ret != RKNN_SUCC) {
        fprintf(stderr, "rknn_outputs_get failed (%d)\n", ret);
        return ret;
    }

    // Interleave DeepStack features in token order. Always release the full
    // set of buffers, including when one of the returned sizes is unexpected.
    const size_t bytes = tokens * channels * sizeof(float);
    for (uint32_t i = 0; i < count; ++i) {
        if (!outputs[i].buf || outputs[i].size < bytes) {
            fprintf(stderr, "Incomplete encoder output %u.\n", i);
            ret = -1;
            break;
        }
        const float* src = static_cast<const float*>(outputs[i].buf);
        if (count == 1) {
            memcpy(dst, src, bytes);
        } else {
            for (size_t t = 0; t < tokens; ++t) {
                memcpy(dst + (t * count + i) * channels, src + t * channels,
                       channels * sizeof(float));
            }
        }
    }
    const int release_ret = rknn_outputs_release(ctx, count, outputs.data());
    return ret != RKNN_SUCC ? ret : release_ret;
}

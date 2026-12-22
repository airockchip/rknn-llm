#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "encoder_output.h"
#include "audio_enc.h"

static void dump_tensor_attr(rknn_tensor_attr* attr)
{
    printf("  index=%d, name=%s, n_dims=%d, dims=[%d, %d, %d, %d], n_elems=%d, size=%d, fmt=%s, type=%s, qnt_type=%s, "
            "zp=%d, scale=%f\n",
            attr->index, attr->name, attr->n_dims, attr->dims[0], attr->dims[1], attr->dims[2], attr->dims[3],
            attr->n_elems, attr->size, get_format_string(attr->fmt), get_type_string(attr->type),
            get_qnt_type_string(attr->qnt_type), attr->zp, attr->scale);
}

int init_audioenc(const char* model_path, rknn_audio_context_t* app_ctx, const int core_num)
{
    int ret;
    rknn_context ctx = 0;

    ret = rknn_init(&ctx, (void*)model_path, 0, 0, NULL);
    if (ret < 0) {
        printf("rknn_init fail! ret=%d\n", ret);
        return -1;
    }

    app_ctx->rknn_ctx = ctx;
    printf("===the core num is %d===\n", core_num);
    if (core_num == 2) {
        ret = rknn_set_core_mask(ctx, RKNN_NPU_CORE_0_1);
    } else if (core_num == 3) {
        ret = rknn_set_core_mask(ctx, RKNN_NPU_CORE_0_1_2);
    }
    if (ret < 0) {
        printf("rknn_set_core_mask fail! ret=%d\n", ret);
        release_audioenc(app_ctx);
        return -1;
    }

    // Get Model Input Output Number
    rknn_input_output_num io_num;
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC) {
        printf("rknn_query fail! ret=%d\n", ret);
        release_audioenc(app_ctx);
        return -1;
    }
    printf("model input num: %d, output num: %d\n", io_num.n_input, io_num.n_output);

    if (io_num.n_input != 2 || io_num.n_output == 0) {
        fprintf(stderr, "Unexpected audio encoder input/output count.\n");
        release_audioenc(app_ctx);
        return -1;
    }
    app_ctx->io_num = io_num;
    app_ctx->input_attrs = (rknn_tensor_attr*)calloc(io_num.n_input, sizeof(rknn_tensor_attr));
    app_ctx->output_attrs = (rknn_tensor_attr*)calloc(io_num.n_output, sizeof(rknn_tensor_attr));
    if (!app_ctx->input_attrs || !app_ctx->output_attrs) {
        fprintf(stderr, "Cannot allocate audio encoder tensor attributes.\n");
        release_audioenc(app_ctx);
        return -1;
    }

    // Get Model Input Info
    printf("input tensors:\n");
    rknn_tensor_attr* input_attrs = app_ctx->input_attrs;
    for (uint32_t i = 0; i < io_num.n_input; i++) {
        input_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &(input_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            printf("rknn_query fail! ret=%d\n", ret);
            release_audioenc(app_ctx);
            return -1;
        }
        dump_tensor_attr(&(input_attrs[i]));
    }

    // Get Model Output Info
    printf("output tensors:\n");
    rknn_tensor_attr* output_attrs = app_ctx->output_attrs;
    for (uint32_t i = 0; i < io_num.n_output; i++) {
        output_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            printf("rknn_query fail! ret=%d\n", ret);
            release_audioenc(app_ctx);
            return -1;
        }
        dump_tensor_attr(&(output_attrs[i]));
    }

    if (!encoder_output_shape(output_attrs, io_num.n_output,
                              app_ctx->model_audio_token, app_ctx->model_embed_size)) {
        fprintf(stderr, "Invalid audio encoder output shape.\n");
        release_audioenc(app_ctx);
        return -1;
    }

    app_ctx->model_max_frames = input_attrs[0].dims[1];
    app_ctx->model_mel_bins   = input_attrs[0].dims[2];
    printf("model input max_frames=%d, mel_bins=%d\n",
        app_ctx->model_max_frames, app_ctx->model_mel_bins);

    return 0;
}

int release_audioenc(rknn_audio_context_t* app_ctx)
{
    if (app_ctx->input_attrs != NULL) {
        free(app_ctx->input_attrs);
        app_ctx->input_attrs = NULL;
    }
    if (app_ctx->output_attrs != NULL) {
        free(app_ctx->output_attrs);
        app_ctx->output_attrs = NULL;
    }
    if (app_ctx->rknn_ctx != 0) {
        int ret = rknn_destroy(app_ctx->rknn_ctx);
        app_ctx->rknn_ctx = 0;
        return ret;
    }
    return 0;
}

int run_audioenc(rknn_audio_context_t* app_ctx, void* feature_data, void* mask_data, float* out_result)
{
    int ret;
    rknn_input inputs[2];

    memset(inputs, 0, sizeof(inputs));

    // Set Input 0: features [1, max_frames, mel_bins]
    inputs[0].index = 0;
    inputs[0].type  = RKNN_TENSOR_FLOAT16;
    inputs[0].fmt   = RKNN_TENSOR_UNDEFINED;
    inputs[0].size  = app_ctx->model_max_frames * app_ctx->model_mel_bins * sizeof(int16_t);
    inputs[0].buf   = feature_data;

    // Set Input 1: mask [1, max_frames]
    inputs[1].index = 1;
    inputs[1].type  = RKNN_TENSOR_FLOAT16;
    inputs[1].fmt   = RKNN_TENSOR_UNDEFINED;
    inputs[1].size  = app_ctx->model_max_frames * sizeof(int16_t);
    inputs[1].buf   = mask_data;

    ret = rknn_inputs_set(app_ctx->rknn_ctx, app_ctx->io_num.n_input, inputs);
    if (ret < 0) {
        printf("rknn_input_set fail! ret=%d\n", ret);
        return -1;
    }

    // Run
    ret = rknn_run(app_ctx->rknn_ctx, nullptr);
    if (ret < 0) {
        printf("rknn_run fail! ret=%d\n", ret);
        return -1;
    }

    return read_encoder_outputs(app_ctx->rknn_ctx, app_ctx->io_num.n_output,
                                app_ctx->model_audio_token, app_ctx->model_embed_size, out_result);
}

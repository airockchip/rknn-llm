# Description

  RKLLM software stack can help users to quickly deploy AI models to Rockchip chips. The overall framework is as follows:
    <center class="half">
        <div style="background-color:#ffffff;">
        <img src="./res/framework.jpg" title="RKLLM"/>
    </center>

  In order to use RKNPU, users need to first run the RKLLM-Toolkit tool on the computer, convert the trained model into an RKLLM format model, and then inference on the development board using the RKLLM C API.

- RKLLM-Toolkit is a software development kit for users to perform model conversionand quantization on PC.

- RKLLM Runtime provides C/C++ programming interfaces for Rockchip NPU platform to help users deploy RKLLM models and accelerate the implementation of LLM applications.

- RKNPU kernel driver is responsible for interacting with NPU hardware. It has been open source and can be found in the Rockchip kernel code.

# Support Platform

- RK3588 Series
- RK3576 Series
- RK3562 Series
- RV1126B Series

# Support Models

- [x] [Spark-X2.5](https://huggingface.co/XHToken) 
- [x] [LFM2.5-VL-450M](https://huggingface.co/LiquidAI/LFM2.5-VL-450M) 
- [x] [LLAMA models](https://huggingface.co/meta-llama) 
- [x] [TinyLLAMA models](https://huggingface.co/TinyLlama) 
- [x] [Qwen2/Qwen2.5/Qwen3/Qwen3.5](https://huggingface.co/Qwen)
- [x] [Phi2/Phi3](https://huggingface.co/microsoft)
- [x] [ChatGLM3-6B](https://huggingface.co/THUDM/chatglm3-6b/tree/103caa40027ebfd8450289ca2f278eac4ff26405)
- [x] [Gemma2/Gemma3/Gemma3n/Gemma4](https://huggingface.co/google)
- [x] [InternLM2 models](https://huggingface.co/collections/internlm/internlm2-65b0ce04970888799707893c)
- [x] [MiniCPM3/MiniCPM4](https://huggingface.co/openbmb)
- [x] [TeleChat2](https://huggingface.co/Tele-AI)
- [x] [Qwen2-VL/Qwen3-VL](https://huggingface.co/Qwen)
- [x] [MiniCPM-V-2_6](https://huggingface.co/openbmb/MiniCPM-V-2_6)
- [x] [DeepSeek-R1-Distill](https://huggingface.co/collections/deepseek-ai/deepseek-r1-678e1e131c0169c0bc89728d)
- [x] [Janus-Pro-1B](https://huggingface.co/deepseek-ai/Janus-Pro-1B)
- [x] [InternVL2-1B/InternVL3-1B](https://huggingface.co/OpenGVLab)
- [x] [SmolVLM/SmolLM3](https://huggingface.co/HuggingFaceTB)
- [x] [RWKV7](https://huggingface.co/fla-hub)
- [x] [DeepSeekOCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR)

# Quickstart

> **Upgrading from v1.x**
>
> RKLLM Runtime v2.0.0 cannot load `.rkllm` files created with RKLLM-Toolkit v1.x. Reconvert the original models with RKLLM-Toolkit v2.0.0 and rebuild your C/C++ applications with the updated `rkllm.h` and `librkllmrt.so`.

The easiest way to try it yourself is to download our multimodal vision model example, this demo runs entirely on your local device using **RKNN** (for vision) and **RKLLM** (for language). you can use your own images and ask questions about them. with **RKLLM**, all processing happens locally on your device-your data never leaves it.

1. Download the pre-converted models and the demo executable (located in the `quickstart` directory) from the following [rkllm_model_zoo](https://console.box.lenovo.com/l/l0tXb8), use the fetch code: `rkllm`.

2.  Open a terminal and push the demo and model files to your local device:

```bash
adb push ./demo_Linux_aarch64 /data
adb push model.rkllm /data/demo_Linux_aarch64
adb push model.rknn /data/demo_Linux_aarch64
```

3. Enter the demo directory and set up environment variables:

```bash
adb shell
cd /data/demo_Linux_aarch64
export LD_LIBRARY_PATH=./lib
```

4. Run the demo

```bash
Usage: ./demo image_path img_encoder_model_path audio_path aud_encoder_model_path llm_model_path max_new_tokens max_context_len rknn_core_num platform [img_start] [img_end] [img_content] [audio_start] [audio_end] [audio_content]

# for Qwen2.5-VL (pass "" for audio_path/aud_encoder_model_path to disable audio)
./demo demo.jpg ./qwen2_5_vl_3b_vision_rk3588.rknn "" "" ./qwen2.5-vl-3b-w8a8_level1_rk3588.rkllm 2048 4096 3 rk3588 "<|vision_start|>" "<|vision_end|>" "<|image_pad|>"

# for Qwen3-VL (pass "" for audio_path/aud_encoder_model_path to disable audio)
./demo demo.jpg ./qwen3-vl-2b_vision_rk3588.rknn "" "" ./qwen3-vl-2b-instruct_w8a8_rk3588.rkllm 2048 4096 3 rk3588 "<|vision_start|>" "<|vision_end|>" "<|image_pad|>"

# for Qwen3.5 (pass "" for audio_path/aud_encoder_model_path to disable audio)
./demo demo.jpg ./Qwen3.5-0.8B_vision_rk3588.rknn "" "" ./Qwen3.5-0.8B_w8a8_rk3588.rkllm 2048 4096 3 rk3588 "<|vision_start|>" "<|vision_end|>" "<|image_pad|>"

# for InternVL3 (pass "" for audio_path/aud_encoder_model_path to disable audio)
./demo demo.jpg ./internvl3-1b_vision_fp16_rk3588.rknn "" "" ./internvl3-1b_w8a8_rk3588.rkllm 2048 4096 3 rk3588 "<img>" "</img>" "<IMG_CONTEXT>"

# for DeepSeekOCR (pass "" for audio_path/aud_encoder_model_path to disable audio)
./demo demo.jpg ./deepseekocr_vision_rk3588.rknn "" "" ./deepseekocr_w8a8_rk3588.rkllm 2048 4096 3 rk3588 "" "" "reserved"

# for Gemma4 (image + audio) (pass "" for image_path/img_encoder_model_path to disable image)
./demo demo.jpg ./gemma-4-E2B-it-vision_rk3588.rknn ./demo.wav ./gemma-4-E2B-it-audio_rk3588.rknn ./gemma-4-E2B-it_fp16_rk3588.rkllm 2048 4096 3 rk3588 "<|image>" "<image|>" "<|image|>" "<|audio>" "<audio|>" "<|audio|>"
```

   `[img_start]`, `[img_end]`, `[img_content]`, `[audio_start]`, `[audio_end]`, and `[audio_content]` need to be checked in the model’s configuration file. Pass `""` for a modality (image or audio) and its encoder model path to disable that modality.

   For example, in **InternVL3**, you can find them in `modeling_internvl_chat.py` as shown below:

   ```
   def chat(self, tokenizer, pixel_values, question, generation_config, history=None, return_history=False,
            num_patches_list=None, IMG_START_TOKEN='<img>', IMG_END_TOKEN='</img>', IMG_CONTEXT_TOKEN='<IMG_CONTEXT>',
            verbose=False):
   ```

# Model Performance

1.  [Benchmark](./benchmark.md) results of common LLMs.

# **Performance Testing Methods**

1. Run the frequency-setting script for your platform ([RK3588](./scripts/fix_freq_rk3588.sh), [RK3576](./scripts/fix_freq_rk3576.sh), [RK3562](./scripts/fix_freq_rk3562.sh), or [RV1126B](./scripts/fix_freq_rv1126b.sh)).
2. Execute `export RKLLM_LOG_LEVEL=1` on the device to log model inference performance and memory usage.
3. Use [`eval_perf_watch_cpu.sh`](./scripts/eval_perf_watch_cpu.sh) to measure CPU utilization.
4. Use [`eval_perf_watch_npu.sh`](./scripts/eval_perf_watch_npu.sh) to measure NPU utilization.

# Download

1. You can download the **latest package** from [RKLLM_SDK](https://console.zbox.filez.com/l/RJJDmB), fetch code: rkllm
2. You can download the **converted rkllm model**  from [rkllm_model_zoo](https://console.box.lenovo.com/l/l0tXb8), fetch code: rkllm

# Examples

1. [Multimodal deployment demo](./examples/multimodal_model_demo/README.md)
2. [API usage demo](./examples/rkllm_api_demo/README.md)
3. [API server demo](./examples/rkllm_server_demo/README.md)

# Note

- The supported Python versions are:

  - Python 3.10
  - Python 3.11
  - Python 3.12

**Note: Before installing package in a Python 3.12 environment, please run the command:**

```
export BUILD_CUDA_EXT=0
```
- On some platforms, you may encounter an error indicating that **libomp.so** cannot be found. To resolve this, locate the library in the corresponding cross-compilation toolchain and place it in the board's lib directory, at the same level as librkllmrt.so.
- RWKV model conversion only supports Python 3.12. Please use [`requirements_rwkv7.txt`](./rkllm-toolkit/packages/requirements_rwkv7.txt) to set up the pip environment.
- This repository contains RKLLM SDK [v2.0.0](#v200). See the [release notes](./CHANGELOG.md) for details on each version.

# RKNN Toolkit2

If you want to deploy additional AI model, we have introduced a SDK called RKNN-Toolkit2. For details, please refer to:

https://github.com/airockchip/rknn-toolkit2

# CHANGELOG

## v2.0.0

1. Added support for W4A8 and W4A16 quantization on RK3588.
2. Improved W8A8 quantization accuracy.
3. Optimized matrix multiplication and attention on the NPU to improve model inference performance.
4. Removed the context length limit imposed during model conversion. You can now set the context length with `max_context_len` when initializing RKLLM Runtime.
5. Added a C++ RKLLM Server demo with an OpenAI-compatible API, streaming prefill, and System One inference.
6. Added the option to export models without the `lm_head` layer.
7. Added support for externally supplied position IDs.
8. Improved caching for linear attention models by enabling checkpoint-based prefix reuse.
9. Reduced peak GPU memory usage in the built-in quantization algorithms. Use `calib_batch_size` to process calibration samples in batches.
10. Added support for mixed-precision quantization on RK3588, combining W8A8 with either W4A8 or W4A16.
11. Added `enabled_cpus_order` to customize the order in which CPU cores are assigned to worker threads.

For earlier versions, see the [changelog](./CHANGELOG.md).

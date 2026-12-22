# RKLLM multimodal demo

Ask questions about an image, an audio clip or both. The [demo](deploy/src/main.cpp)
runs the encoders with RKNN, then sends the embeddings and prompt to RKLLM.
It encodes each media file once at startup and reuses the embeddings when
a prompt contains `<image>` or `<audio>`.

Run the host commands from `examples/multimodal_model_demo` in the repository.
The walkthrough uses [Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct)
on RK3588. [Qwen2-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct)
uses the same commands with its own weights. If you already have matching
`.rknn` and `.rkllm` files, go to [Build and deploy](#build-and-deploy).

## Prepare the host

- For language model conversion, install RKLLM-Toolkit 2.0.0 on x86-64 Linux
  with Python 3.10, 3.11 or 3.12. Use the matching
  [wheel and requirements](../../rkllm-toolkit/packages).
- For the vision and audio encoders, use PyTorch, Transformers and ONNX
  to export the model, then RKNN-Toolkit2 2.3.2 or later to build the RKNN file.
  The Qwen2-VL example uses PyTorch 2.6.0, Transformers 5.8.0 and ONNX 1.17.0.
  You can run the RKNN conversion in a separate Python environment.
- The [RKLLM Runtime 2.0.0](../../rkllm-runtime) and [RKNN Runtime](../3rdparty/rknn)
  libraries for the target are packaged by the build scripts.

Use the same source model for the encoders and the language model. Set the
target platform in both conversions and select a supported NPU core count.

| Platform | NPU core counts |
| --- | --- |
| `rk3588` | 1, 2, 3 |
| `rk3576` | 1, 2 |
| `rk3562`, `rv1126b` | 1 |

## Convert Qwen2-VL

Set `MODEL` to the downloaded model directory. Optionally run the
[Transformers example](infer.py) to see a description of `data/demo.jpg`.

```bash
MODEL=/path/to/Qwen2-VL-2B-Instruct
python infer.py --path "$MODEL"
```

### Vision encoder

Use the same dimensions in both commands. The Qwen2-VL exporter calculates
the position data for a fixed grid and exports one RGB input named `pixel`.
For a different resolution, use multiples of 28 and repeat both commands.

```bash
python export/export_vision_qwen2.py --path "$MODEL" --batch 1 \
    --height 392 --width 392 --savepath onnx/qwen2-vl-vision.onnx
python export/export_vision_rknn.py --model_name qwen2-vl \
    --path onnx/qwen2-vl-vision.onnx --target-platform rk3588 \
    --height 392 --width 392
```

The output is `rknn/qwen2-vl-vision_rk3588.rknn`.

### Language model

The calibration script uses 20 image and text pairs from MMBench_DEV_EN
in [data/datasets.json](data/datasets.json). It writes the input embeddings
to `data/llm_inputs/` and a manifest to `data/llm_inputs.json`. Generate them
again when you change models. Use `--dataset` to supply a different manifest.

```bash
python data/make_input_embeds_for_quantize.py --path "$MODEL" --model_type qwen2vl
python export/export_rkllm.py --path "$MODEL" --target-platform rk3588 \
    --num_npu_core 3 --quantized_dtype w8a8 --device cpu \
    --savepath rkllm/qwen2-vl-llm_rk3588.rkllm
```

## Build and deploy

Use CMake 3.15.1 or later. Choose the commands for your target. The Linux
compiler prefix includes the trailing dash.

```bash
# Linux ARM64
CROSS_COMPILE=/path/to/bin/aarch64-none-linux-gnu- ./deploy/build-linux.sh
PACKAGE=deploy/install/demo_Linux_aarch64

# Android ARM64
ANDROID_NDK_HOME=/path/to/android-ndk-r21e ./deploy/build-android.sh
PACKAGE=deploy/install/demo_Android_arm64-v8a
```

For Linux ARM32, use `TARGET_ARCH=armhf` and an ARM hard-float compiler.
For Android ARM32, use `TARGET_ARCH=armeabi-v7a`. The package names are
`demo_Linux_armhf` and `demo_Android_armeabi-v7a` respectively.

If you copy this demo outside the repository, keep both `deploy/` and
`data/demo.jpg` under the demo directory. Both build scripts accept explicit
paths to the runtime and encoder dependencies. For example, on Linux use

```bash
CROSS_COMPILE=/path/to/bin/aarch64-none-linux-gnu- ./deploy/build-linux.sh \
    -DRKLLM_RUNTIME_ROOT=/path/to/rkllm-runtime \
    -DRKLLM_THIRD_PARTY_ROOT=/path/to/examples/3rdparty
```

Copy the entire package, including `lib/` and `demo.jpg`, to the board.
The Android package includes `libomp.so` for the selected ABI.

```bash
DEST=/data/local/tmp/rkllm_multimodal
adb shell mkdir -p "$DEST/models"
adb push "$PACKAGE/." "$DEST/"
adb push rknn/qwen2-vl-vision_rk3588.rknn "$DEST/models/"
adb push rkllm/qwen2-vl-llm_rk3588.rkllm "$DEST/models/"
adb shell
```

## Run on the board

```sh
cd /data/local/tmp/rkllm_multimodal
chmod +x demo imgenc audioenc
export LD_LIBRARY_PATH="$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RKLLM_LOG_LEVEL=1
./demo demo.jpg models/qwen2-vl-vision_rk3588.rknn "" "" \
    models/qwen2-vl-llm_rk3588.rkllm 128 4096 3 rk3588
```

Enter `1` or type `<image>What is in the image?` to ask about the sample
image. A prompt without a media placeholder runs as text. Each prompt is
independent. Use `clear` to clear the cache and `exit` or EOF to quit.
After a failed request you can keep typing. The program returns a nonzero
status on exit if any request failed.

```text
./demo image image_encoder audio audio_encoder language_model \
       max_new_tokens max_context_len rknn_core_num platform \
       [img_start img_end img_content [audio_start audio_end audio_content]]
```

- Pass `"" ""` for each unused file and encoder pair. Pass four empty strings
  before the language model for a text-only session.
- Use one placeholder per supplied file. Choose `max_context_len` large enough
  for the chat template, text, expanded media tokens and generated answer.
- The default image tags are `<|vision_start|>`, `<|vision_end|>` and `<|image_pad|>`.
  The default audio tags are `<|audio>`, `<audio|>` and `<|audio|>`.
  Quote custom tags so the shell passes them unchanged.
- To save encoder outputs separately, run `./imgenc models/qwen2-vl-vision_rk3588.rknn demo.jpg 3`
  or `./audioenc models/gemma-4-E2B-it-audio_rk3588.rknn demo.wav 3`.
  These tools write `img_vec.bin` and `audio_vec.bin` respectively.
  The interactive demo computes its embeddings in memory.

## Other Qwen models

Use [export_vision.py](export/export_vision.py) and pass the same
`--model_name` to [export_vision_rknn.py](export/export_vision_rknn.py).
Use the corresponding `--model_type` for calibration.

| Model | Vision `--model_name` | Calibration `--model_type` | Example size |
| --- | --- | --- | --- |
| Qwen2.5-VL-3B | `qwen2_5-vl-3b` | `qwen2.5vl` | 448 × 448 |
| Qwen3-VL | `qwen3-vl` | `qwen3vl` | 448 × 448 |
| Qwen3.5 | `qwen3.5` | `qwen3.5` | 448 × 448 |

For Qwen3.5-0.8B, run these commands on the host and copy both outputs to
the board's `models/` directory.

```bash
MODEL=/path/to/Qwen3.5-0.8B
python export/export_vision.py --path "$MODEL" --model_name qwen3.5 --height 448 --width 448
python export/export_vision_rknn.py --path onnx/qwen3.5_vision.onnx \
    --model_name qwen3.5 --height 448 --width 448 --target-platform rk3588
python data/make_input_embeds_for_quantize.py --path "$MODEL" --model_type qwen3.5
python export/export_rkllm.py --path "$MODEL" --target-platform rk3588 \
    --num_npu_core 3 --savepath rkllm/qwen35.rkllm
```

### Supply external position IDs

The runtime generates position IDs by default. To try the explicit MRoPE
example, use Qwen3.5-0.8B with its default chat template, thinking disabled
and the default media tags. Append `--qwen35-mrope` after the platform
and select question `1`.

```sh
./demo demo.jpg models/qwen3.5_vision_rk3588.rknn "" "" \
    models/qwen35.rkllm 128 4096 3 rk3588 --qwen35-mrope
```

Only the exact prompt `<image>What is in the image?` uses external positions.
Other prompts use automatic positions. For this template, four tokens precede
the image placeholder and sixteen follow it. A 448 × 448 image expands to
196 tokens. The input therefore has 216 positions per axis and
`RKLLMInput.n_position_ids` is 648, counting all three axes in T, H, W order.
If you change the model, template or prompt, use automatic positions or
derive the offsets from the new tokenized input. Supplying external positions
disables automatic prefix reuse and prevents saving a prompt cache for that request.

## Gemma 4 image and audio

Use [Gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) with
Transformers 5.8.0 and ONNX 1.22.0. Export the two encoders on the host.

```bash
MODEL=/path/to/gemma-4-E2B-it
python export/export_vision_gemma4.py --model_path "$MODEL" \
    --export_vision_path onnx/gemma-4-E2B-it-vision.onnx
python export/export_vision_rknn.py --model_name gemma-4 --target-platform rk3588 \
    --path onnx/gemma-4-E2B-it-vision.onnx --height 448 --width 448
python export/export_audio_gemma4.py --model_path "$MODEL" \
    --export_audio_path onnx/gemma-4-E2B-it-audio.onnx
python export/export_audio_rknn.py --path onnx/gemma-4-E2B-it-audio.onnx --target-platform rk3588
```

Copy both `.rknn` files and a matching Gemma language model to `models/`.
Supply your own audio clip as `demo.wav` in the demo directory. Run the
following command on the board and enter `<audio>What did the audio say?`
or `<image><audio>Describe the image and summarize the audio.`

```sh
./demo demo.jpg models/gemma-4-E2B-it-vision_rk3588.rknn \
    demo.wav models/gemma-4-E2B-it-audio_rk3588.rknn \
    models/gemma-4-E2B-it_fp16_rk3588.rkllm 128 4096 3 rk3588 \
    "<|image>" "<image|>" "<|image|>" "<|audio>" "<audio|>" "<|audio|>"
```

## Additional vision encoders

The generic vision exporter also accepts `minicpm-v-2_6`, `smolvlm`,
`internvl3-1b` and `deepseekocr`. Use the matching model's media tags.
For DeepSeek-OCR, use ONNX 1.18.0 and set `antialias=False` in the
`F.interpolate` calls in the model's `deepencoder.py`. For language model
conversion, use [modeling_deepseekv2.py](export/modeling_deepseekv2.py)
in a working copy of the model directory. The image tags are `"" "" "<｜▁pad▁｜>"`.

```bash
python export/export_vision.py --path /path/to/DeepSeek-OCR \
    --model_name deepseekocr --height 448 --width 448
python export/export_vision_rknn.py --path onnx/deepseekocr_vision.onnx \
    --model_name deepseekocr --height 448 --width 448 --target-platform rk3588
```

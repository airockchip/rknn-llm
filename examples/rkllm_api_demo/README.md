# RKLLM text generation demo

Run a text model on a Rockchip board and stream its answer to the terminal.
The [C++ example](deploy/src/llm_demo.cpp) shows how to initialize the runtime,
submit prompts, read the callback and clear the cache. It also includes an
optional [prefix reuse example](#reuse-a-prompt-prefix-with-qwen35).

Run the host commands from `examples/rkllm_api_demo` in the repository.
The examples use RK3588 and Linux ARM64. If you already have a compatible
`.rkllm` model for your board, skip to [Build and deploy](#build-and-deploy).

## Convert a model

Use RKLLM-Toolkit 2.0.0 on an x86-64 Linux host with Python 3.10, 3.11 or 3.12.
Install the [requirements and wheel](../../rkllm-toolkit/packages) for your
Python version. The build scripts use the headers and libraries from
[RKLLM Runtime 2.0.0](../../rkllm-runtime).

Download [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
and set `MODEL` to its local directory. The first script generates calibration
samples. The second quantizes the model to W8A8 and writes `model.rkllm`.

```bash
MODEL=/path/to/DeepSeek-R1-Distill-Qwen-1.5B
python export/generate_data_quant.py -m "$MODEL"
python export/export_rkllm.py --path "$MODEL" --target-platform rk3588 \
    --num_npu_core 3 --device cpu --savepath model.rkllm
```

- To use your own calibration data, pass `--dataset samples.json` to the
  exporter. Each entry in the JSON array needs an `input` string with the
  formatted prompt and a `target` string with the response.
- For GPU conversion, use `--device cuda`. The calibration script selects CUDA
  when available.
- Match the target and NPU core count to the board. Use up to 3 cores on
  `rk3588`, up to 2 on `rk3576`, and 1 on `rk3562` or `rv1126b`.

You can also use a matching model from the
[RKLLM model zoo](https://console.box.lenovo.com/l/l0tXb8) (access code `rkllm`).

## Build and deploy

Use CMake 3.13 or later and select one target. Set `CROSS_COMPILE` to the
Linux toolchain prefix including the trailing dash, or set `ANDROID_NDK_HOME`
to the Android NDK directory.

```bash
# Linux ARM64
CROSS_COMPILE=/path/to/bin/aarch64-none-linux-gnu- ./deploy/build-linux.sh
PACKAGE=deploy/install/demo_Linux_aarch64

# Android ARM64
ANDROID_NDK_HOME=/path/to/android-ndk-r21e ./deploy/build-android.sh
PACKAGE=deploy/install/demo_Android_arm64-v8a
```

For a 32-bit build, set `TARGET_ARCH=armhf` with an ARM hard-float compiler
or `TARGET_ARCH=armeabi-v7a` with the NDK. The corresponding packages are
`deploy/install/demo_Linux_armhf` and `deploy/install/demo_Android_armeabi-v7a`.

If you copy this demo outside the repository, append
`-DRKLLM_RUNTIME_ROOT=/path/to/rkllm-runtime` to either build command.
Point it to the parent directory of the `Linux` or `Android` runtime package.

Copy the entire package, including `lib/`, and the model to the board.
The Android package includes the OpenMP library for the selected ABI.

```bash
DEST=/data/local/tmp/rkllm_text
adb shell mkdir -p "$DEST"
adb push "$PACKAGE/." "$DEST/"
adb push model.rkllm "$DEST/"
adb shell
```

## Run on the board

```sh
cd /data/local/tmp/rkllm_text
chmod +x llm_demo
export LD_LIBRARY_PATH="$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RKLLM_LOG_LEVEL=1
./llm_demo model.rkllm 2048 4096
```

The arguments are `model_path max_new_tokens max_context_len [--checkpoint]`.
Allow room in the context window for the formatted prompt and the answer.
Enter `0` or `1` for a sample question, or type your own prompt. Each line
starts an independent request (`keep_history = 0`). Use `clear` to clear the
cache and `exit` or EOF to quit. A failed request prints an error and leaves
the session open. The program returns a nonzero status on exit if a request failed.

## Reuse a prompt prefix with Qwen3.5

Use a linear-attention model that supports checkpoints, such as Qwen3.5-0.8B.
Copy the converted model to the same directory as `qwen35.rkllm`. Both
requests below share one runtime handle and a long prefix, with different
last words.

```sh
export RKLLM_LOG_LEVEL=2
prefix=$(awk 'BEGIN { for (i = 0; i < 180; ++i) printf "Hello " }')
printf '%sa\n%sb\n' "$prefix" "$prefix" | ./llm_demo qwen35.rkllm 3 1024 --checkpoint
```

The demo sets `RKLLMInferParam.save_checkpoint` to a policy with a 128-token
interval and two slots. The first slot stays fixed and the second tracks newer
checkpoints. Check the runtime log for `matched`, `reused` and `replayed` on
the second request. On Android, use `adb logcat -s rkllm` from the host.
A shared prefix shorter than 128 tokens cannot reach the first checkpoint.
Use the default command for the DeepSeek model above.

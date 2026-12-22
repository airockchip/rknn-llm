# RKLLM Server

RKLLM Server 是运行在 RK3588、RK3576、RK3562 和 RV1126B 上的推理服务示例。
RKLLM Runtime 负责语言模型推理，RKNN Runtime 负责图片和音频编码。
每个进程加载一个语言模型，按队列串行处理推理请求。

首次部署请参阅[快速开始](#快速开始)。HTTP 接口支持 OpenAI Chat Completions 的常用字段。
需要分段提交文本时，可使用 WebSocket。

| 使用场景 | 相关章节 |
| --- | --- |
| 编译和部署 | [Linux](#linux) · [Android](#android) · [按功能启动](#按功能启动) · [启动参数](#启动参数) |
| 文本对话 | [HTTP API](#http-api) · [SSE 流式输出](#对话与流式输出) · [多轮会话](#会话) |
| 调用工具或返回结构化数据 | [Function Calling](#function-calling) · [JSON 输出](#json-输出) |
| 边输入边预填充 | [WebSocket 输入流式处理](#websocket-输入流式处理) · [前缀复用与 checkpoint](#前缀复用与-checkpoint) |
| 图片理解、音频理解与语音转写 | [图片与音频请求](#图片与音频请求) |
| 分类、评分与是非判断 | [System One](#system-one) |
| 运维和分发 | [运行管理与排障](#运行管理与排障) · [项目结构](#项目结构) · [第三方开源库与许可证](#第三方开源库与许可证) |

## 快速开始

下面在 Linux 主机上交叉编译，通过 ADB 将服务部署到运行 64 位 Linux 的 RK3588 开发板。
请准备 CMake 3.18 或更高版本、AArch64 GCC 工具链、ADB、curl 和一个为 RK3588 导出的
`.rkllm` 对话模型。其他平台或 Android 设备请先查看[构建说明](#构建说明)。

### 1. 在主机上编译

从仓库根目录进入示例目录，将 `GCC_COMPILER` 改为实际的交叉编译器路径。

```bash
cd examples/rkllm_server_demo
export GCC_COMPILER=/path/to/toolchain/bin/aarch64-none-linux-gnu-g++
bash build-linux.sh -t rk3588 -a aarch64 -b Release
```

构建完成后，`install/linux-aarch64/` 中应包含 `rkllm-server`、`run.sh`、`lib/` 和许可文件。
请将整个目录的内容一起部署。

### 2. 在主机上部署

以下以 `Qwen3-0.6B.rkllm` 为例。将 `SERIAL` 替换为 `adb devices` 列出的设备编号，
并将示例路径和文件名替换为实际值。建议保留原模型文件名，服务会根据模型路径选择对话模板。

```bash
adb devices
adb -s SERIAL shell mkdir -p /userdata/rkllm_server/models
adb -s SERIAL push install/linux-aarch64/. /userdata/rkllm_server/
adb -s SERIAL push /path/to/Qwen3-0.6B.rkllm /userdata/rkllm_server/models/
adb -s SERIAL forward tcp:8080 tcp:8080
adb -s SERIAL shell
```

### 3. 在板端启动

```bash
cd /userdata/rkllm_server
chmod +x rkllm-server run.sh
./run.sh start -m models/Qwen3-0.6B.rkllm --alias chat --host 127.0.0.1
./run.sh log
```

`start` 启动后台进程后就会返回。首次加载模型需要一些时间，可重复执行 `./run.sh log`。
看到 `[http] listening on 127.0.0.1:8080` 后即可发送请求。

### 4. 在主机上发起对话

另开一个主机终端。先确认 `/health` 返回 `"model_loaded": true`，再从 `/v1/models`
查看模型名。本例通过 `--alias chat` 将 API 中的模型名设为 `chat`。

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "chat",
    "messages": [{"role": "user", "content": "请简单介绍一下端侧推理。"}],
    "max_tokens": 128
  }'
```

从响应的 `choices[0].message.content` 读取回复。要逐段接收文本，请参阅[对话与流式输出](#对话与流式输出)。

本例通过 ADB 转发访问仅监听板端回环地址的服务。使用完毕后，在板端执行 `./run.sh stop`，
在主机执行 `adb -s SERIAL forward --remove tcp:8080`。

## 构建说明

在主机的 `examples/rkllm_server_demo/` 目录执行构建命令。构建需要 CMake 3.18 或更高版本
和支持 C++11 的编译器。Linux 使用 GCC 交叉工具链，Android 使用 Android NDK。

脚本默认从 `../../rkllm-runtime/` 下的 `Linux/librkllm_api/` 或 `Android/librkllm_api/`
读取头文件和运行库。若使用其他位置的 Runtime，可在编译前指定包含 `Linux/` 或 `Android/` 的根目录。

```bash
export RKLLM_RUNTIME_ROOT=/path/to/rkllm-runtime
```

### 平台和架构

`-t` 指定目标芯片，可选 `rk3588`、`rk3576`、`rk3562`、`rv1126b`。
`-a` 指定板端用户空间的架构，应与交叉工具链匹配。

| 系统 | `-a` | 安装目录 |
| --- | --- | --- |
| Linux | `aarch64` | `install/linux-aarch64/` |
| Linux | `armhf` | `install/linux-armhf/` |
| Android | `arm64-v8a` | `install/android-arm64-v8a/` |
| Android | `armeabi-v7a` | `install/android-armeabi-v7a/` |

输出目录按系统和架构区分。对同一架构切换 `-t` 后重新编译，会更新该目录中的程序。

### Linux

64 位构建见[快速开始](#快速开始)。构建 32 位硬浮点版本时，使用 armhf 工具链。

```bash
export GCC_COMPILER=/path/to/toolchain/bin/arm-linux-gnueabihf-g++
bash build-linux.sh -t rk3588 -a armhf -b Release
```

用 `-a all` 同时构建两种架构时，请分别指定工具链。

```bash
export GCC_COMPILER_AARCH64=/path/to/aarch64-toolchain/bin
export GCC_COMPILER_ARMHF=/path/to/armhf-toolchain/bin
bash build-linux.sh -t rk3588 -a all -b Release
```

`GCC_COMPILER` 可指向 `*-g++` 或其所在的 `bin` 目录。目录方式可识别 `aarch64-none-linux-gnu-*`、
`aarch64-linux-gnu-*`、`arm-linux-gnueabihf-*` 和 `arm-none-linux-gnueabihf-*`，
相应的 `gcc`、`g++` 必须配套。
脚本会检查工具链与 `-a` 是否匹配。

### Android

```bash
export ANDROID_NDK_ROOT=/path/to/android-ndk
bash build-android.sh -t rk3576 -a arm64-v8a -b Release
```

使用 `-a armeabi-v7a` 构建 32 位版本，`-a all` 同时构建两种 ABI。
构建配置使用 Android API 26。

在主机上将安装目录和模型复制到板端。以下示例使用 RK3576 的 64 位 Android 系统。

```bash
adb -s SERIAL shell mkdir -p /data/local/tmp/rkllm_server/models
adb -s SERIAL push install/android-arm64-v8a/. /data/local/tmp/rkllm_server/
adb -s SERIAL push /path/to/Qwen3-0.6B.rkllm /data/local/tmp/rkllm_server/models/
adb -s SERIAL forward tcp:8080 tcp:8080
adb -s SERIAL shell
```

在 Android 设备上使用 `sh run.sh` 调用启动脚本。安装目录的 `lib/` 中还包含 `libomp.so`。

```bash
cd /data/local/tmp/rkllm_server
chmod +x rkllm-server
sh run.sh start -m models/Qwen3-0.6B.rkllm --alias chat --host 127.0.0.1
sh run.sh log
```

服务就绪后即可在主机上执行[快速开始](#快速开始)中的 curl 命令。

### 构建选项

| 参数 | 含义 |
| --- | --- |
| `-t` | 芯片平台，默认 `rk3588` |
| `-a` | Linux 默认 `aarch64`，Android 默认 `arm64-v8a`。填 `all` 构建对应系统的两种架构 |
| `-b` | `Release`（默认）、`Debug`、`RelWithDebInfo` |
| `-j N` | 并行编译任务数 |
| `-c` | 清理所选架构的构建和安装目录后重建 |
| `-h` | 查看脚本帮助 |

## 按功能启动

在板端部署目录中选择一个示例启动。以下命令使用 Linux 的 `./run.sh`，在 Android 上将它换成 `sh run.sh`。
示例均使用回环地址和 ADB 端口转发。模型、LoRA 和编码器需要与目标芯片和导出配置匹配。

**切换配置时，请把 `start` 换成 `restart` 并提供完整参数。** 服务已运行时，再次执行
`start` 只会提示进程已存在。`restart` 不带参数时会沿用上次的配置。

### 文本对话

普通对话只需指定模型。以下示例额外设置了模型别名，并分配了 4 个会话槽。

```bash
./run.sh start -m models/Qwen3-0.6B.rkllm --alias chat --n-session 4 --host 127.0.0.1
```

| 需求 | 配置 | 复用的内容 |
| --- | --- | --- |
| 多轮对话 | [会话](#会话)中的 `session_id` 或 `id_slot` | 服务进程内保存的消息历史 |
| 多次请求使用相同的长前缀 | `--prompt-cache FILE` | 预先生成的固定前缀缓存 |
| 边输入边预填充，允许修改输入 | [WebSocket](#websocket-输入流式处理) 和可选的 [checkpoint](#前缀复用与-checkpoint) | 当前输入中仍然匹配的前缀状态 |

### Runtime LoRA

用 `--lora` 加载与基座模型配套的 LoRA 文件。若导出时已将 LoRA 合并到模型中，只需用 `-m` 加载合并后的模型。

```bash
./run.sh start -m models/base.rkllm --lora models/base_lora.rkllm --host 127.0.0.1
```

### Prompt Cache

```bash
./run.sh start -m models/Qwen3-0.6B.rkllm --prompt-cache models/prompt_cache.bin --host 127.0.0.1
```

缓存文件要与模型、对话模板和实际输入前缀匹配。服务启动时会加载文件，后续独立的文本请求会再次读取，
请保留原文件。实时会话在开始时加载前缀，后续片段共享内存中的 KV 缓存。
图片或音频请求会清空上一轮状态，避免在媒体内容不同而占位符相同时误用缓存。

### 图片编码器

以下以 Qwen3-VL 为例。服务从 RKNN 模型读取图片尺寸，通常无需手动设置。

```bash
./run.sh start -m models/Qwen3-VL.rkllm --host 127.0.0.1 \
  --vision-model models/vision.rknn
```

Gemma4 的对话模板和图片标签不同。可使用 `--chat-template gemma4` 显式指定模板。
发送请求时请参阅[图片输入](#图片输入)。

### 音频编码器

Gemma4 可通过配套的音频编码器理解音频。模型同时支持图片和音频时，可在同一启动命令中添加 `--vision-model`。

```bash
./run.sh start -m models/gemma4.rkllm --host 127.0.0.1 \
  --audio-model models/audio.rknn \
  --audio-backend gemma4
```

Qwen3-ASR 用于语音转写，需要语言模型、音频编码器、Mel 滤波器和配套的 FP16 词嵌入表。

```bash
./run.sh start -m models/Qwen3-ASR-0.6B.rkllm --host 127.0.0.1 \
  --audio-model models/Qwen3-ASR-0.6B_audio.rknn \
  --audio-backend qwen3-asr \
  --asr-mel-filter models/Qwen3-ASR-0.6B-mel_128_filters.txt \
  --asr-embed models/Qwen3-ASR-0.6B.embed.bin
```

若滤波器和词嵌入表与音频编码器存放在同一目录，并使用示例中的文件名，可省略对应参数。
服务也能识别 `mel_128_filters.txt`、`model.embed.bin` 和 `embed.bin`。词嵌入表需包含
`RKASREMB` 文件头。发送请求时请参阅[音频输入](#音频输入)。

`--audio-backend auto` 根据音频模型路径和输入形状选择后端。若实际选择与预期不符，
请用 `--audio-backend` 明确指定，并通过 `/props` 的 `audio_backend` 字段确认。

### 启动 System One

准备语言模型和下列四项配套资源。导出权重、校准温度和发送请求的方法见 [System One](#system-one)。

```bash
./run.sh start \
  -m models/decision.rkllm --host 127.0.0.1 \
  --pointer-head models/kev_head.bin \
  --pointer-meta models/kev_head.json \
  --temperature models/temperature.json \
  --tokenizer-dir models/tokenizer \
  --systemone-preload
```

`--systemone-preload` 会在启动时加载并检查资源。省略该选项时，首次 System One 推理或编码请求才会触发加载。
若同一进程还需提供文本对话，请选用保留了 `lm_head` 的模型。仅输出隐藏状态的模型可用于 System One。

## 启动参数

可在板端执行 `./run.sh --help` 查看完整帮助。启动参数和构建参数的含义可能不同。
例如，`-a` 在构建时指定架构，在启动时指定模型别名。

### 常用参数

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `-m, --model FILE` | 必填 | LLM 模型文件 |
| `-a, --alias NAME` | 模型文件名去掉后缀 | API 中显示的模型名称 |
| `--chat-template TYPE` | `auto` | 可选 `auto`、`chatml`、`gemma4` 或 `runtime` |
| `--host ADDR` | `0.0.0.0` | HTTP 监听地址 |
| `--port N` | `8080` | HTTP 端口，范围 1–65535 |
| `-c, --ctx-size N` | `4096` | Runtime 上下文长度，单位 token |
| `-n, --predict N` | `4096` | 每次请求的默认最大生成 token 数 |
| `--n-session N` | `1` | 内存会话槽数，范围 1–16 |
| `--queue-size N` | `8` | 等待推理的请求数上限，范围 1–1024，正在推理的请求单独计算 |
| `-to, --timeout N` | `600` | 排队和 HTTP 读取超时，单位秒 |
| `--log-level N` | `0` | `0` 启动/错误，`1` 增加 HTTP 请求日志，`2` 增加提示词和输入信息，`3` 开启 Runtime 详细诊断 |
| `--no-metrics` | 未设置 | 关闭默认启用的 `/metrics` |
| `--realtime` | 未设置 | 启用 `/v1/realtime` WebSocket 输入流式处理 |
| `--realtime-idle-timeout N` | `60` | 等待下一段输入的超时秒数 |
| `--realtime-max-chunk-bytes N` | `16384` | 单次追加或全文替换允许的最大 UTF-8 字节数 |
| `--realtime-max-chunks N` | `512` | 单连接允许的输入修改次数，包括追加、删除、替换和清空 |
| `--checkpoint-start-pos N` | `0` | checkpoint 起始 token 位置 |
| `--checkpoint-interval N` | `128` | checkpoint 间隔，必须是 128 的正整数倍 |
| `--checkpoint-max-count N` | [按模型和模式选择](#前缀复用与-checkpoint) | 常驻 checkpoint 数量上限，`0` 关闭 |
| `--checkpoint-tail-overwrite BOOL` | 启用 checkpoint 时为 `true` | 达到数量上限后，允许更新最后一个 checkpoint |
| `-h, --help` | — | 显示帮助 |
| `--version` | — | 显示平台和构建信息 |

`--ctx-size` 限制整段上下文的长度，包括对话模板、历史、当前输入和生成内容。
`--predict` 是默认生成上限，实际可生成的长度还受剩余上下文限制。
`--timeout` 控制排队和 HTTP 读取等待时间，生成过程没有这一时限。
`--log-level 2` 及以上会记录提示词，建议仅在受控环境下排障时使用。

### 选择对话模板

默认的 `--chat-template auto` 根据 `-m` 指定的模型路径选择模板，匹配时忽略大小写。
`--alias` 仅设置对外显示的名称。可通过 `GET /props` 的 `chat_template` 字段查看实际选择。

| 模型路径特征 | 模板 |
| --- | --- |
| 包含 `gemma4`、`gemma-4` 或 `gemma_4` | `gemma4` |
| 包含 `qwen`，且未匹配 Qwen3-ASR | `chatml` |
| 其他路径 | `runtime` |

模型改名后若模板选择不正确，可显式指定 `--chat-template`，可选 `chatml`、`gemma4` 或 `runtime`。
Qwen3 的思考模式还会检查模型路径中是否包含 `qwen3`，请保留型号信息。

### 采样与 CPU 设置

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `--temp N` | `0.8` | 采样温度，非负数 |
| `--top-k N` | `1` | Top-K，非负整数 |
| `--top-p N` | `0.9` | Top-P，范围 `(0,1]` |
| `--repeat-penalty N` | `1.1` | 重复惩罚，必须大于 0 |
| `--presence-penalty N` | `0` | 存在惩罚 |
| `--frequency-penalty N` | `0` | 频率惩罚 |
| `--threads N` | `4` | RKLLM 启用的 CPU 数量 |
| `--cpu-mask N` | 见下文 | RKLLM CPU 选择掩码，支持十六进制 |

默认 `top_k=1` 时只保留一个候选 token。需要随机采样时，可增大 `top_k`，
再调整 `top_p` 和温度。请求中指定的采样参数只对本次请求生效。

RK3588、RK3576 默认使用 `0xF0`，RK3562、RV1126B 默认使用 `0x0F`。
服务按 CPU 编号从小到大选取掩码中启用的核，数量由 `--threads` 指定。
例如，`--cpu-mask 0xF0 --threads 2` 选中 CPU 4 和 CPU 5。线程数不能超过掩码选中的核数。
`/props` 中的 `cpu_mask` 显示实际使用的掩码。

### 模型和多模态参数

| 参数 | 适用场景与用途 |
| --- | --- |
| `--lora FILE` | 加载与基座匹配的 Runtime LoRA 容器 |
| `--prompt-cache FILE` | 启动时加载与模型兼容的 Prompt Cache |
| `--vision-model FILE` | 加载图片编码器 `.rknn` |
| `--core-mask2 N` | 选择图片编码器使用的 NPU 核心，默认 `0`（自动） |
| `--img-start STR` | 覆盖图片嵌入的起始标签 |
| `--img-end STR` | 覆盖图片嵌入的结束标签 |
| `--img-content STR` | 覆盖图片嵌入的占位标签 |
| `--img-width N`、`--img-height N` | 默认 `0` 表示自动读取。手动填写时用于校验 RKNN 输入尺寸 |
| `--audio-model FILE` | 加载音频编码器 `.rknn` |
| `--audio-backend TYPE` | `auto`（默认）、`gemma4` 或 `qwen3-asr` |
| `--core-mask3 N` | 选择音频编码器使用的 NPU 核心，默认 `0`（自动） |
| `--audio-start STR`、`--audio-end STR`、`--audio-content STR` | 覆盖 Gemma4 的音频起始、结束和占位标签 |
| `--asr-mel-filter FILE` | Qwen3-ASR 的 Mel 滤波器文件 |
| `--asr-embed FILE` | Qwen3-ASR 的 FP16 词嵌入表 |

默认标签按起始、结束、占位的顺序列出。

- Qwen3-VL 图片使用 `<|vision_start|>`、`<|vision_end|>`、`<|image_pad|>`。
- Gemma4 图片使用 `<|image>`、`<image|>`、`<|image|>`。
- Gemma4 音频使用 `<|audio>`、`<audio|>`、`<|audio|>`。

图片参数依赖 `--vision-model`，音频参数依赖 `--audio-model`。
Qwen3-ASR 使用固定的音频嵌入格式，请省略 Gemma4 的音频标签参数。

`--core-mask2` 和 `--core-mask3` 控制 RKNN 编码器使用的 NPU 核心。
可选 `0`（自动）、`1`（核 0）、`2`（核 1）、`4`（核 2）、`3`（核 0 和 1）、
`7`（核 0、1 和 2）或 `65535`（全部）。可用值取决于芯片和编码器模型。

### System One 参数

| 参数 | 用途 |
| --- | --- |
| `--pointer-head FILE` | PointerHead 二进制权重 |
| `--pointer-meta FILE` | PointerHead 元数据 JSON |
| `--temperature FILE` | System One 温度校准文件。Chat 采样温度由 `--temp` 设置 |
| `--tokenizer-dir DIR` | 外置 Tokenizer 目录 |
| `--systemone-preload` | 启动时加载并校验上述资源 |
| `--debug-api` | 在每次 System One 推理响应中返回 `trace`。单次调试可在请求中设置 `"debug": true` |
| `--no-systemone` | 禁用已配置的 System One 接口 |

## HTTP API

请求示例使用主机上的 `http://127.0.0.1:8080`，假设已按[快速开始](#快速开始)设置端口转发。
POST 请求使用 `Content-Type: application/json`。下文的对话请求均发送到 `POST /v1/chat/completions`。

### 常用接口

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/health`、`/v1/health` | 服务状态及模型是否已加载 |
| GET | `/props` | 当前模型、平台、采样默认值和已启用能力 |
| GET | `/v1/models` | 当前模型名称 |
| POST | `/v1/chat/completions` | 对话、流式输出、工具调用、JSON 输出 |
| WS | `/v1/realtime` | 纯文本 ChatML 输入流式处理与生成 |
| GET | `/slots` | 会话和推理状态 |
| POST | `/slots/{id}/reset` | 等待当前推理结束，清空共享 KV 缓存并释放该会话槽 |
| POST | `/slots/{id}/interrupt` | 中断该槽正在进行的推理并重置会话 |
| POST | `/slots/{id}/kvcache/clear` | 清空共享 KV 缓存，保留各槽的消息历史 |
| GET | `/metrics` | Prometheus 指标 |
| POST | `/v1/systemone` | 分类、评分、判断 |
| POST | `/v1/systemone/auto` | 与 `/v1/systemone` 相同，采集工具使用此路径 |
| GET | `/v1/systemone/auto/ping` | System One 资源状态 |
| POST | `/v1/systemone/encode` | Tokenizer 编码/解码调试 |

### 对话与流式输出

`messages` 支持 `system`、`user`、`assistant` 和 `tool` 角色。
无状态请求应携带完整对话历史。`model` 可省略，指定时建议填写 `/v1/models` 返回的名称。
该字段不会切换进程已加载的模型。

将 `stream` 设为 `true` 可逐段接收回复。curl 的 `-N` 选项会关闭输出缓冲。

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [
      {"role": "system", "content": "请用中文简洁回答。"},
      {"role": "user", "content": "什么是端侧推理？"}
    ],
    "max_tokens": 256,
    "stream": true
  }'
```

| 字段 | 用途 |
| --- | --- |
| `max_tokens` | 本次请求的最大生成 token 数 |
| `temperature`、`top_p`、`top_k` | 覆盖采样默认值 |
| `repeat_penalty`、`presence_penalty`、`frequency_penalty` | 覆盖惩罚项 |
| `enable_thinking` | 为支持的模型开启思考模式，默认 `false` |
| `stream` | `true` 使用 SSE，默认 `false` |
| `session_id`、`id_slot`、`session_mode` | 使用服务端会话，见下文 |
| `tools`、`tool_choice`、`parallel_tool_calls` | 工具调用 |
| `response_format`、`json_schema` | JSON 输出校验 |

非流式响应从 `choices[0].message.content` 读取文本。SSE 客户端依次拼接
`choices[0].delta.content`，成功时收到 `data: [DONE]`。若推理中途出错，服务会发送包含
`error` 的事件并结束数据流。工具调用和 JSON 请求要等服务完成解析与校验后才会发送 SSE 数据。

- `finish_reason` 为 `stop` 表示正常结束，`length` 表示达到生成上限，`tool_calls` 表示需要调用工具。
- 非流式响应的 `usage.prompt_tokens` 包含已复用的输入前缀。`usage.completion_tokens`
  按实际采样的 token 计数，排除被隐藏的末尾停止符。一个 UTF-8 字符可能由多个 token 拼成，
  因此 SSE 事件数不能用作生成 token 数。

### 会话

若要让服务端保存对话历史，请为每个会话分配一个非空的 `session_id`。以下示例在第一轮告诉模型用户的姓名。

```json
{
  "session_id": "user-001",
  "messages": [{"role": "user", "content": "我叫小林。"}]
}
```

第二轮沿用同一个 ID，只发送新消息。

```json
{
  "session_id": "user-001",
  "messages": [{"role": "user", "content": "我叫什么名字？"}]
}
```

也可以在请求头中设置 `X-Session-Id`，或直接使用从 0 开始的 `id_slot`。
若同时指定，服务按 `id_slot`、`session_id`、`X-Session-Id` 的优先顺序选择会话。
同一个客户端建议固定使用一种方式。

| `session_mode` | 已有历史时如何处理 `messages` |
| --- | --- |
| `auto`（默认） | 仅有一条 `user` 消息时追加到历史，其他情况使用传入的完整消息列表 |
| `append` | 将本次消息追加到历史，适合继续提交工具结果 |
| `replace` | 用本次消息替换历史 |

`--n-session` 决定可保存的会话数，默认为 1。每个槽独立保存消息，所有槽共享同一个 Runtime。
超出估算的上下文预算时，服务会裁剪较早的消息。重启服务会清空全部会话。

槽位已满时，新会话请求返回 HTTP 409。可用 `GET /slots` 查看占用情况，确认指定会话
已不再需要后，调用 `POST /slots/{id}/reset` 释放该槽。单独清空 KV 缓存会保留会话历史。

### Function Calling

客户端先向 Chat 接口提交工具定义。以下示例允许模型自行决定是否调用 `get_weather`。

```json
{
  "messages": [{"role": "user", "content": "查询福州天气"}],
  "tools": [{
    "type": "function",
    "function": {
      "name": "get_weather",
      "description": "查询指定城市的天气",
      "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": false
      }
    }
  }],
  "tool_choice": "auto",
  "parallel_tool_calls": false,
  "max_tokens": 256
}
```

`tool_choice` 支持 `auto`、`none`、`required`，也可用
`{"type":"function","function":{"name":"get_weather"}}` 指定函数。
`parallel_tool_calls` 默认为 `true`，设为 `false` 可限制模型一次最多返回一个调用。

当 `choices[0].finish_reason` 为 `tool_calls` 时，按以下步骤继续对话。

1. 从 `choices[0].message.tool_calls` 读取调用列表。`function.arguments` 是 JSON 字符串。
2. 客户端核对函数名和参数，执行工具。服务端只生成和校验工具调用。
3. 把原始 `assistant` 消息和每次调用对应的 `tool` 消息追加到历史，再向 Chat 接口发起请求。
   如果第一轮使用了服务端会话，沿用同一 ID，设置 `"session_mode": "append"`，只提交新的 `tool` 消息。

以下为一条工具结果消息。请将 `tool_call_id` 替换为对应调用的 `id`。

```json
{
  "role": "tool",
  "tool_call_id": "call_示例ID",
  "content": "{\"city\":\"福州\",\"temperature\":26}"
}
```

工具定义只对当前请求生效。最后一条消息是 `tool` 时，服务会提示模型根据工具结果给出最终答复。
若模型生成的工具调用未通过校验，服务返回 HTTP 422。

### JSON 输出

以下请求要求模型返回一个只包含 `city` 字段的 JSON 对象。

```json
{
  "messages": [{"role": "user", "content": "我明天去福州。请提取目的地城市。"}],
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "city",
      "schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": false
      }
    }
  }
}
```

也可直接传 `json_schema`，或使用 `{"response_format":{"type":"json_object"}}`。
服务在生成后解析并校验输出，校验失败时最多重试一次。再次失败会返回 HTTP 422。
成功后，`choices[0].message.content` 中的值仍是字符串，客户端需要将其解析为 JSON 对象。

支持的规则包括类型、`properties`、`required`、`additionalProperties: false`、
`enum`、`const`、数值范围、`multipleOf`、数组 `items` 和长度、
字符串长度与 `pattern`、`allOf`/`anyOf`/`oneOf`/`not`、本地 `$ref`。
校验发生在整段生成结束后，生成过程中不会按 Schema 限制可选的 token。

## WebSocket 输入流式处理

当用户还在输入时，服务可以先计算已收到的文本，减少提交最后一段后等待首个 token 的时间。
如果完整问题已经准备好，只想逐段接收回复，可直接使用 [HTTP 流式输出](#对话与流式输出)。

### 启动和连接

在板端使用 `--realtime` 启用接口。下面的示例使用纯文本 ChatML 模型。若已有服务在运行，请用 `restart` 替换 `start`。

```bash
./run.sh start -m models/Qwen3.5-0.8B.rkllm --host 127.0.0.1 --chat-template chatml --realtime
```

通过 ADB 转发后，客户端连接 `ws://127.0.0.1:8080/v1/realtime`，选择子协议 `realtime`。
服务使用模型内置的分词器。启动实时服务时，请省略图片编码器、音频编码器和 System One 资源参数。

**一条连接只生成一次回复。** 实时会话独占模型，期间新的 Chat 请求和会话槽操作返回 HTTP 409，
第二条实时连接会收到错误事件。回复完成或取消后，服务关闭连接。下一轮需要重新连接，并重新提供所需上下文。

### 分段发送文本

收到 `session.created` 后，按顺序发送下面的事件。**每行是一条独立的 WebSocket 文本消息。**
建议收到上一条消息的确认事件后再发送下一条，便于定位输入错误。

```jsonl
{"type":"session.update","session":{"system_prompt":"只回答城市名。","sampling":{"top_k":1,"max_output_tokens":32}}}
{"type":"input_text.append","seq":1,"text":"我明天乘高铁"}
{"type":"input_text.append","seq":2,"text":"去福州。目的地是哪里？"}
{"type":"response.create","response":{"stream":true}}
```

1. `session.update` 可省略。若需修改系统提示词或默认采样参数，请在第一次提交输入前发送。
2. 每次 `input_text.append` 将文本追加到当前输入。服务完成预填充后返回 `input_text.appended`。
3. `response.create` 结束输入并开始生成。客户端从 `response.output_text.delta` 的 `delta` 字段逐段读取文本。
4. `response.output_text.done` 的 `text` 包含完整回复。随后检查 `response.done` 中的 `response.status`，
   其值为 `completed` 或 `cancelled`。若已经拼接了增量文本，直接用完整回复校对即可，避免重复显示。

生成期间，可发送 `{"type":"response.cancel"}` 取消生成。设置 `"stream": false` 时，
服务省略增量事件，仍会返回完整回复和结束事件。

### 合并最后一段输入与生成

如果客户端知道哪一段是最后一段，可以用下面一条消息替换上例的最后两条消息。
注意，独立事件名是 `response.create`，内嵌字段名是 `response_create`。

```json
{
  "type": "input_text.append",
  "seq": 2,
  "text": "去福州。目的地是哪里？",
  "response_create": {"max_output_tokens": 32, "stream": false}
}
```

服务先返回带有 `"prefill_deferred": true` 的 `input_text.appended`，随后将最后一段文本
和助手回复前缀一起交给模型，直接开始生成。前面已处理的片段仍可复用。此时无需再发送 `response.create`。

### 编辑输入

开始生成前，可以删除尾部文本、替换全文或清空输入。每次修改后，服务会重新匹配可复用的前缀。
以下示例依次修改同一段文本，最终提交给模型的问题是“请介绍福州。”

```jsonl
{"type":"input_text.append","seq":1,"text":"请介绍厦门。"}
{"type":"input_text.delete","seq":2,"chars":3}
{"type":"input_text.append","seq":3,"text":"福州。"}
{"type":"response.create","response":{"max_output_tokens":64}}
```

也可通过 `conversation.item.create` 追加一段用户文本。以下消息与单次追加“请介绍福州。”的作用相同。

```json
{
  "type": "conversation.item.create",
  "item": {
    "type": "message",
    "role": "user",
    "content": [{"type": "input_text", "text": "请介绍福州。"}]
  }
}
```

### 事件和字段

| 客户端事件 | 服务端确认 | 用途 |
| --- | --- | --- |
| `session.update` | `session.updated` | 在输入前设置系统提示词和采样参数 |
| `input_text.append`、`conversation.item.create` | `input_text.appended` | 追加非空文本，可把最后一段与生成合并 |
| `input_text.delete` | `input_text.deleted` | 从末尾删除 `chars` 或 `count` 个 Unicode 码点，默认 1 个 |
| `input_text.replace` | `input_text.replaced` | 用 `text` 替换全部用户输入 |
| `conversation.item.delete` | `conversation.item.deleted` | 清空本次连接的用户输入，保留系统提示词 |
| `response.create` | `response.created` | 根据当前非空输入生成一次回复 |
| `response.cancel` | `response.done` | 取消正在生成的回复 |
| `session.close` | 关闭连接 | 输入阶段结束会话，生成阶段请求取消 |

| 字段 | 位置 | 说明 |
| --- | --- | --- |
| `system_prompt` 或 `instructions` | `session` | 设置系统提示词 |
| `chat_template` | `session` | 可省略，指定时只接受 `chatml` |
| `temperature`、`top_k`、`top_p` | `session.sampling` 或 `response` | 会话默认采样参数或本次生成参数 |
| `repeat_penalty`、`frequency_penalty`、`presence_penalty` | `session.sampling` 或 `response` | 惩罚参数 |
| `max_output_tokens` 或 `max_tokens` | `session.sampling` 或 `response` | 最大生成 token 数，需为正整数 |
| `enable_thinking` | `session` 或 `response` | 本次生成的设置优先于会话默认值 |
| `seq` | 输入修改事件 | 可省略，由服务分配。手动指定时从正整数开始，严格递增 |
| `text` | `input_text.append` 或 `input_text.replace` | UTF-8 文本，长度上限由 `--realtime-max-chunk-bytes` 指定 |
| `response_create` | 输入修改事件 | `true` 或生成参数对象。仅追加事件会推迟最后一段的预填充 |
| `stream` | `response` 或 `response_create` | 默认 `true`，设为 `false` 可关闭增量输出 |

收到 `error` 事件时，请先检查事件中的错误信息。若输入参数有误且连接仍然有效，可更正后重发。
超过 `--realtime-idle-timeout` 仍未收到输入时，服务会关闭连接。

### 前缀复用与 checkpoint

对于 Qwen3.5 等线性注意力模型，checkpoint 保存特定位置的模型状态。编辑输入后，
Runtime 可以从匹配的已保存位置继续计算。增加保存位置会占用更多内存。

在构建时检测到 checkpoint 接口、启用了 `--realtime`，并且模型路径包含
`Qwen3.5`、`Qwen3_5` 或 `Qwen3-5` 时，默认从位置 0 开始，每隔 128 个 token 保存一次，
最多保留 4 个 checkpoint。其他情况默认关闭。支持 checkpoint 的模型也可在普通文本服务中
显式指定 `--checkpoint-max-count` 启用。

下面的配置将间隔调整为 256 个 token。已有服务时，用完整的启动参数重新启动。

```bash
./run.sh restart -m models/Qwen3.5-0.8B.rkllm --host 127.0.0.1 --realtime \
  --checkpoint-start-pos 0 \
  --checkpoint-interval 256 \
  --checkpoint-max-count 4 \
  --checkpoint-tail-overwrite true
```

- 起点向下对齐到 128 的整数倍。间隔必须是 128 的正整数倍。
- 首次保存位置为起点加一个间隔。每个位置都必须小于 `--ctx-size`。例如上下文长度为 512、
  起点为 0、间隔为 128 时，只能保留 128、256 和 384 三个位置。服务会自动下调数量上限。
- `--checkpoint-tail-overwrite true` 允许在槽位用满后滚动更新最后一个位置。
  `--checkpoint-max-count 0` 关闭 checkpoint。

通过 `GET /props` 查看 `capabilities.checkpoint_compiled` 和 `checkpoint.enabled`，
分别确认构建时是否支持 checkpoint、当前服务是否已启用。正常生成结束后，
可从 `response.done` 事件的 `response` 对象中查看用量和耗时。

**启用 checkpoint 后，短输入仍可能返回 `reused_tokens: 0`。** 例如，按默认间隔保存时，
前面提交的内容如果还没达到 128 个 token，就没有可恢复的第一个 checkpoint。
若最终输入有 176 个 token，其中 128 个来自已保存的前缀，最后一次生成只需预填充 48 个 token。

| 字段 | 统计范围 |
| --- | --- |
| `usage.input_tokens` | 最终输入的全部 token，包含对话模板 |
| `timings.prefill_tokens` | 最后一次生成调用实际预填充的 token |
| `timings.reused_tokens` | 已复用的 token 数，等于 `usage.input_tokens` 减去 `timings.prefill_tokens` |
| `timings.prefill_ms`、`timings.generate_ms` | 最后一次生成调用的预填充和生成时间，单位为毫秒 |
| `timings.memory_mb` | Runtime 报告的内存占用，单位为 MB |
| `usage.cache_positions` | 运行后的 KV 缓存位置数，最后采样的 token 可能尚未写入缓存 |

## 图片与音频请求

将媒体放入最新一条 `user` 消息的 `content` 数组，发送到 `POST /v1/chat/completions`。
服务可读取板端文件或解码请求内的 Base64 数据，不会下载远程 HTTP 或 HTTPS 地址。
使用本地路径时，请先把文件复制到板端，确保服务进程有权读取。

### 图片输入

先配置[图片编码器](#图片编码器)。以下请求使用板端的 `demo.jpg`。

```json
{
  "messages": [{
    "role": "user",
    "content": [
      {"type": "image_url", "image_url": {"url": "/userdata/rkllm_server/demo.jpg"}},
      {"type": "text", "text": "请描述这张图片。"}
    ]
  }],
  "max_tokens": 256
}
```

从客户端直接上传图片时，将 `image_url.url` 设为 `data:image/jpeg;base64,` 后接图片的 Base64 内容。
同一条消息可以包含多张图片，各图片的编码结果需要具有相同的 token 数。历史消息中的图片
不会重新编码。若后续问题仍依赖该图片，请在新的 `user` 消息中再次提供。

### 音频输入

先配置[音频编码器](#音频编码器)。以下请求使用板端的 `demo.wav`。

```json
{
  "messages": [{
    "role": "user",
    "content": [
      {"type": "input_audio", "input_audio": {"path": "/userdata/rkllm_server/demo.wav", "format": "wav"}}
    ]
  }],
  "max_tokens": 256
}
```

`input_audio.path` 和 `input_audio.data` 只能提供一个。直接上传时，请删除 `path`，
用 `data` 传入完整 WAV 文件的 Base64 内容。服务支持 RIFF/WAVE 格式的 PCM 8、16、24、32 位
以及 32 位浮点音频，并将其转换为 16 kHz 单声道。

Qwen3-ASR 每次请求只接收一段音频，使用固定的转写提示词。请勿同时传入图片、系统提示词、
会话标识、工具定义或 JSON 输出约束，并保持 `enable_thinking` 关闭。

## System One

System One 对同一份输入材料（`state`）回答一组问题（`questions`）。
服务逐题提取隐藏状态，由 PointerHead 计算每个选项的得分和概率。每道题会单独计算完整输入，
包含选项和特殊标记的 token 数必须小于 `--ctx-size`。

已有配套资源时，可直接[启动 System One](#启动-system-one) 并[发送请求](#发送请求)。
需要自行准备资源时，请在主机的 `examples/rkllm_server_demo/` 目录执行以下 Python 命令。

### PointerHead 权重和元数据

使用支持 `torch.load(weights_only=True)` 的 PyTorch 环境，将训练得到的 `head.pt`
导出为 FP32 权重 `kev_head.bin` 和张量描述文件 `kev_head.json`。

```bash
python3 utils/export_head.py \
  --head /path/to/head.pt \
  --out-dir models \
  --hidden-size 1024
```

`--hidden-size` 用于校验输入维度，示例中的 `1024` 请替换为基座模型的隐藏层维度。
部署时将同一次导出的两个文件分别传给 `--pointer-head` 和 `--pointer-meta`。
`--no-meta` 仅省略可选的来源信息，仍会生成 JSON 文件。

### 温度校准

`--temperature` 指向包含 `fitted_temperature` 的 JSON 文件。该字段的值必须是有限正数，
用于调整选项的概率分布。对话生成的采样温度由独立的 `--temp` 参数控制。

已有校准结果时，可直接使用配套文件。首次采集得分时，可先将以下内容保存为板端的 `models/temperature.json`。

```json
{"fitted_temperature": 1.0}
```

如需重新校准，请准备带标签的 JSONL 开发集。每行包含一份 `state` 和一组 `questions`，
格式见[发送请求](#发送请求)。每道题还需包含 `label` 字段。`choice` 填选项键，
`noul` 填布尔值，`score` 填从 0 开始的整数。例如，下面是一条带标签的记录。

```jsonl
{"state":"包裹比预计时间晚到了两周。","questions":{"late":{"type":"noul","instructions":"包裹是否延误？","label":true}}}
```

在板端启动 System One 服务，然后在安装了 NumPy 的主机上采集原始得分并拟合温度。

```bash
adb -s SERIAL forward tcp:8080 tcp:8080
python3 utils/collect_board_logits.py \
  /path/to/labeled_questions.jsonl \
  /path/to/board_logits.jsonl \
  8080

python3 utils/refit_temperature.py \
  --dev /path/to/labeled_questions.jsonl \
  --logits custom=/path/to/board_logits.jsonl \
  --out /path/to/temperature_refit.log \
  --emit-temps /path/to/temperatures
```

将生成的 `/path/to/temperatures/custom.json` 复制到板端，更新 `--temperature` 指向的文件并重启服务。
采集中断后可用原命令续采，脚本按记录序号和题号跳过已保存的结果。
更换模型或调整数据集内容、顺序后，请使用新的输出文件。

### 外置 Tokenizer 目录

`--tokenizer-dir` 指向与语言模型和 PointerHead 配套的 Hugging Face 分词器目录。
请复制 `tokenizer.json`，并保留原模型中已有的 `tokenizer_config.json`、
`special_tokens_map.json`、`added_tokens.json` 等文件。

资源加载时，服务会检查 `<|fim_prefix|>`、`<|fim_middle|>`、`<|box_start|>`、
`<|box_end|>` 和 `<|fim_suffix|>`。每个标记都必须能编码为单个 token。

### 发送请求

`questions` 是以题号为键的非空对象。每道题通过 `type` 指定题型，`instructions` 描述任务，
`criteria` 定义选项。三种题型可以在同一请求中使用。

| `type` | `criteria` | 返回结果 |
| --- | --- | --- |
| `choice` | 以类别名为键、类别说明为值的非空对象 | `choice` 为得分最高的类别，另含 `confidence` 和 `probabilities` |
| `score` | 按分值排列的说明数组，共 1–10 项 | `score` 为各档位分值按概率加权的平均值（从 0 分起），另含 `legend`、`probabilities` 和 `confidence` |
| `noul` | 可省略，或提供键为 `"false"`、`"true"` 的说明对象 | `noul` 表示判断为真的概率，取值为 0 到 1 |

以下示例对同一条用户反馈进行分类并判断是否需要紧急处理。

```bash
curl http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "state": "商品晚到两周，而且尺码不对。",
    "questions": {
      "department": {
        "type": "choice",
        "instructions": "应该交给哪个部门处理？",
        "criteria": {
          "returns": "退换货",
          "shipping": "物流问题",
          "billing": "付款问题"
        }
      },
      "urgent": {
        "type": "noul",
        "instructions": "是否需要紧急人工处理？"
      }
    }
  }'
```

结果按题号保存在 `answers` 中。上例可从 `answers.department.choice` 读取部门，
从 `answers.urgent.noul` 读取需要紧急处理的概率。`confidence` 是根据选项分布计算的置信度，
各选项的概率请读取 `probabilities`。

`/v1/systemone/auto` 接受相同格式的请求。需要调试时，在请求顶层加入 `"debug": true`。
返回的 `trace` 包含每题的 token 数、标记位置、温度缩放前的 `raw_logits` 和缩放后的 `logits`。

可用 `GET /v1/systemone/auto/ping` 查看资源是否已加载，或用下面的请求检查分词和解码结果。

```bash
curl http://127.0.0.1:8080/v1/systemone/encode \
  -H 'Content-Type: application/json' \
  -d '{"text":"你好","decode":true}'
```

## 运行管理与排障

### 进程和日志

在板端部署目录中执行管理命令。`run.sh` 自动设置运行库路径，模型等资源的相对路径按脚本所在目录解析。
前台运行时，日志输出到终端，按 Ctrl+C 退出。

```bash
./run.sh -m models/Qwen3-0.6B.rkllm --host 127.0.0.1
```

需要后台运行时，先退出前台进程。后台日志保存在 `server.log`，`log 200` 打印最近 200 行。

```bash
./run.sh start -m models/Qwen3-0.6B.rkllm --host 127.0.0.1
./run.sh status
./run.sh log 200
./run.sh restart
./run.sh stop
```

`start` 和 `restart` 不带参数时读取上次保存的启动参数。带参数时会替换整组配置。
`stop` 先请求进程退出，等待 30 秒后强制结束仍未退出的进程。

服务运行时，可在主机上查询配置、会话和指标。

```bash
curl http://127.0.0.1:8080/props
curl http://127.0.0.1:8080/slots
curl http://127.0.0.1:8080/metrics
```

### 常见问题

| 现象 | 检查方式 |
| --- | --- |
| 编译器找不到 | 确认 `GCC_COMPILER` 指向可执行的 `*-g++` 或其 `bin` 目录 |
| 编译器与架构不匹配 | 用交叉编译器的 `-dumpmachine` 选项检查目标架构是否与 `-a` 匹配 |
| CMake 版本过低 | 检查 `cmake --version`，使用 3.18 或更新版本 |
| 启动提示文件不可读 | 根据报错中的参数名检查板端路径、权限和所需资源 |
| 模型或编码器加载失败 | 检查模型和编码器的目标芯片是否与开发板一致，并核对配套的运行库 |
| 图片尺寸报错 | 一般移除 `--img-width`/`--img-height`，让服务自动读取 RKNN 尺寸 |
| Linux 缺少动态库 | 在板端执行 `ldd ./rkllm-server`，检查 Runtime 所需的 libc、OpenMP 等依赖 |
| 后台启动后暂时无法连接 | 用 `./run.sh log` 确认已开始监听，再用 `adb forward --list` 核对端口转发 |
| 端口被占用 | 检查已有服务，或通过 `--port` 更换端口 |

### 请求失败时如何排查

HTTP API 返回 JSON 错误时，先查看 `error.message`。SSE 连接建立后的错误通过 `data:` 事件返回。
WebSocket 客户端请检查 `error` 事件。

| 状态码 | 含义与处理 |
| --- | --- |
| 400 | 请求字段或参数组合有误，按错误信息调整 |
| 404 | 路径不存在或对应功能未启用 |
| 409 | 会话槽已满、指定槽没有可中断的推理，或实时连接正在独占模型 |
| 422 | 工具调用或 JSON 未通过校验。检查模型能力、Schema 和生成上限 |
| 429 | 等待队列已满或排队超时。降低并发、缩短生成，或调整队列配置 |
| 500 | 推理失败，检查服务日志 |
| 501 | 会话槽不支持保存或加载 KV 快照，也不支持暂停或恢复生成 |
| 503 | 检查服务是否就绪，以及 System One 资源是否成功加载 |

HTTP 请求体上限为 64 MiB。通过 Base64 提交媒体时，按编码后的整个请求体计算大小。

### 网络访问

默认监听地址为 `0.0.0.0:8080`。示例使用 `--host 127.0.0.1` 和 ADB 转发，仅在本机访问。
需要通过局域网访问时，用 `--host` 指定板端的局域网地址，并将客户端 URL 改为该地址。

示例服务本身未提供鉴权和 TLS。媒体请求可指定服务进程有权读取的板端文件，
`/props` 也会返回模型路径。请将服务限制在可信环境中。若通过网关提供访问，请配置鉴权、
TLS 和媒体路径访问限制。

## 项目结构

```text
rkllm_server_demo/
├── CMakeLists.txt
├── README.md
├── build-linux.sh
├── build-android.sh
├── run.sh
├── include/            # 服务头文件
├── src/                # 服务实现
└── utils/              # System One 权重导出与温度校准工具
```

共享依赖位于 `../3rdparty/`，RKLLM Runtime 位于 `../../rkllm-runtime/`。
编译后，`install/` 下的对应平台目录包含可执行程序、启动脚本、运行库和许可文件。
模型和编码器需单独部署。

## 第三方开源库与许可证

本示例遵循仓库根目录的 [LICENSE](../../LICENSE)。安装目录中的 `LICENSE` 和
`licenses/` 包含项目许可、第三方许可证及声明，分发时请一并保留。

| 组件 | 版本 | 用途 | 许可证 | 许可证位置 |
| --- | --- | --- | --- | --- |
| cpp-httplib | 0.64.0 | HTTP/WebSocket 服务 | MIT | [`../3rdparty/httplib/LICENSE`](../3rdparty/httplib/LICENSE) |
| nlohmann/json | 3.11.3 | JSON 解析与序列化 | MIT | [`../3rdparty/nlohmann/LICENSE.MIT`](../3rdparty/nlohmann/LICENSE.MIT) |
| stb_image | 2.26 | 图片解码 | MIT 或 Public Domain | [`../3rdparty/stb_image/LICENSE.txt`](../3rdparty/stb_image/LICENSE.txt) |
| pocketfft | 2024 快照 | 音频/ASR FFT 计算 | BSD-3-Clause | [`../3rdparty/pocketfft/LICENSE`](../3rdparty/pocketfft/LICENSE) |
| Tokenizer 预编译静态库 | 组合 | BPE/SentencePiece 分词 | 多许可证组合 | [`../3rdparty/tokenizer/THIRD_PARTY_NOTICES.md`](../3rdparty/tokenizer/THIRD_PARTY_NOTICES.md) |

Tokenizer 静态库 `libtokenizer.a` 和 `regex_lookahead.cpp.o` 内嵌了 Meta tokenizers、
nlohmann/json、llama.cpp Unicode、SentencePiece、Protobuf-Lite、Darts-clone、Abseil、
PCRE2 和 SLJIT 等组件。完整清单与许可证正文见
[`../3rdparty/tokenizer/licenses/`](../3rdparty/tokenizer/licenses/)。

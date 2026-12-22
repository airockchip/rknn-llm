# Tokenizer 第三方许可证说明

`tokenizer/` 目录中的预编译静态库 `libtokenizer.a` 及各架构目录中的
`regex_lookahead.cpp.o` 合并了多个第三方开源组件。该目录不是单一开源项目，因此各组件
许可证原文统一保存在 [`licenses/`](licenses/) 目录中。

| 组件 | 来源/版本 | 许可证 | 许可证文件 |
| --- | --- | --- | --- |
| Meta tokenizers | `meta-pytorch/tokenizers`（含 HFTokenizer、BPE、PCRE2/正则适配及 Unicode 适配代码） | BSD-3-Clause | [`BSD-3-Clause-Meta-tokenizers.txt`](licenses/BSD-3-Clause-Meta-tokenizers.txt) |
| nlohmann/json | 3.11.3 | MIT | [`MIT-nlohmann-json.txt`](licenses/MIT-nlohmann-json.txt) |
| llama.cpp Unicode | commit `54ef9cfc` | MIT | [`MIT-llama.cpp-unicode.txt`](licenses/MIT-llama.cpp-unicode.txt) |
| SentencePiece | 0.2.1 | Apache-2.0 | [`Apache-2.0.txt`](licenses/Apache-2.0.txt) |
| Protobuf-Lite | 随 SentencePiece 打包 | BSD-3-Clause | [`BSD-3-Clause-Protobuf.txt`](licenses/BSD-3-Clause-Protobuf.txt) |
| Darts-clone | 随 SentencePiece 打包 | BSD-3-Clause | [`BSD-3-Clause-darts-clone.txt`](licenses/BSD-3-Clause-darts-clone.txt) |
| Abseil | SentencePiece 内置缩减版 | Apache-2.0 | [`Apache-2.0.txt`](licenses/Apache-2.0.txt) |
| esaxx | 随 SentencePiece 打包 | MIT | [`MIT-esaxx.txt`](licenses/MIT-esaxx.txt) |
| PCRE2 | 10.46-DEV | BSD-3-Clause WITH PCRE2-exception | [`PCRE2-LICENCE.md`](licenses/PCRE2-LICENCE.md) |
| SLJIT | 随 PCRE2 的 JIT 支持打包 | BSD-2-Clause | [`SLJIT-LICENSE.txt`](licenses/SLJIT-LICENSE.txt) |

`Tokenizer.h` 中的 `Tokenizer` 封装接口为 Rockchip 提供的适配层，不属于上述第三方组件；
上述声明仅覆盖静态库中嵌入的开源组件及其随附代码。

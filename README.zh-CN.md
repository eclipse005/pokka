# Pokka 1.0 — 纯 Rust 本地语音合成

**Pokka** 是一套紧凑、高速、流式的多语言文本转语音（TTS）模型家族，支持 **25 种语言**、**零样本声音克隆** 以及 **40 个内置录音棚音色**。分词器、文本规范化、英语 POS 异音词标注、发音词典、纯 Rust 日语 OpenJTalk 前端、Transformer 推理、Flow 头、Mimi 音色编码器以及 **Pokka Vocos** 波形解码器全部运行在同一个纯 Rust 工作区中。

- 构建与运行时 **零 Python**、**零 Web/WASM**、**零 C++**、**零 ONNX**、**零 PyTorch**。
- **Pokka**（`421M`，全部 25 种语言，40 个音色，本地 Q8 权重约 474 MiB）。
- **Pokka Mini**（`91M` 主干 / 含声码器 `120M`，15 种语言，30 个音色，本地 Q8 权重约 155 MiB）。
- **原生加速：** 可移植 CPU（ARM64 NEON / x86_64 AVX2 + 内置线程池）、原生 CUDA（Linux/Windows）、原生 Metal（Apple Silicon）以及可移植的 `wgpu` GPU 后端。
- **开箱即用的日语：** 默认前端是纯 Rust 实现的 OpenJTalk（`sys.dic`、`unk.dic`、`matrix.bin`、`char.bin`），包含 MeCab Viterbi 分词、NJD 音高重音处理与上下文读音，无需任何外部词典运行时。

## 构建

```bash
cargo build --release --manifest-path rust/Cargo.toml -p pokka-cli
```

可执行文件输出到 `rust/target/release/pokka-cli`（Windows 上为 `pokka-cli.exe`）。

## 快速上手

将本地 Q8 权重放入 `weights/`（见[权重目录结构](#权重目录结构)），然后开始合成：

```bash
# 文本模式（默认输出 out.wav）
rust/target/release/pokka-cli weights/pokka-q8 \
  --text "In 2026, lightweight speech models can finally run locally at real-time speed." \
  --lang en -o out.wav

# 指定音色预设、口音/方言或语言别名
rust/target/release/pokka-cli weights/pokka-q8 \
  --text "Good evening." --lang en --variety en-GB --voice en-gb-m -o evening.wav

# Pokka Mini 并指定后端
rust/target/release/pokka-cli weights/pokka-mini-q8 \
  --text "Hello from Pokka Mini." --lang en --voice en-us-f --backend cpu -o mini.wav

# 用 3–5 秒 WAV 片段克隆音色
rust/target/release/pokka-cli weights/pokka-q8 \
  --text "Now it sounds like me." --lang en --voice my_voice.wav -o cloned.wav

# 从文件或标准输入读取文本
rust/target/release/pokka-cli weights/pokka-q8 --file chapter.txt --lang en -o chapter.wav
echo "Piped text works too." | rust/target/release/pokka-cli weights/pokka-q8 --lang en -o piped.wav

# 列出内置音色预设（不加载模型权重）
rust/target/release/pokka-cli weights/pokka-q8 --list-voices

# 日语（默认使用纯 Rust OpenJTalk 前端）
rust/target/release/pokka-cli weights/pokka-q8 \
  --text "明日の朝八時に東京駅へ行きます。" --lang ja -o ja.wav

# 显式指定日语词典目录
rust/target/release/pokka-cli weights/pokka-q8 \
  --text "今日はとてもいい天気ですね。" --lang ja --ja-dict weights/japanese -o ja.wav
```

常用参数：`--text` / `--file` / stdin、`--lang`、`--variety`、`--voice`（预设 ID、语言/口音别名、`.safetensors` 音色文件或用于克隆的 `.wav` 参考片段）、`--ja-dict <DIR>`、`--backend auto|wgpu|cuda|metal|cpu`、`--list-voices`、`-o/--output/--out`，以及采样与分块参数（`--temp`、`--seed`、`--chunk`、`--max-tokens`、`--pause`、`--paragraph-pause`、`--fade-ms`、`--no-trim`、`--runs`、`--q8-flow`）。完整参数见 `pokka-cli --help`。

文本模式会通过 `split_text_for_tts` 自动在句子/从句边界分块，因此可以一次合成整章内容。`--backend auto` 在 Apple Silicon 上优先尝试原生 Metal，在 Linux/Windows 上优先尝试原生 CUDA，然后尝试硬件 `wgpu`，最后回退到 CPU。

## 权重目录结构

本地权重已被 git 忽略，不包含在仓库中。两个权重包都是自包含的（配置、Q8 safetensors 权重、分词器、固定的前端元数据、词典资源与录音棚音色）。日语 OpenJTalk 词典因体积较大且采用 BSD-3-Clause 许可，单独分发：

```text
weights/
  pokka-q8/         # config.json, model.safetensors, tokenizer-v5.json, frontend-pin.json, assets/, voices/
  pokka-mini-q8/    # config.json, model.safetensors, tokenizer-v5.json, frontend-pin.json, assets/, voices/
  japanese/         # sys.dic, unk.dic, matrix.bin, char.bin, left-id.def, right-id.def, pos-id.def, rewrite.def, COPYING
```

### 日语词典打包上传方式

`PokkaFrontend::from_bundle_dir` 会按以下顺序自动探测 OpenJTalk 词典：

1. `<bundle>/japanese/` — 每个权重包各自携带词典上传（在 `pokka-q8/` 和/或 `pokka-mini-q8/` 内放一份 `japanese/`）。
2. 同级 `<weights>/japanese/` — 两个权重包共享同一份词典（即 `weights/pokka-q8/`、`weights/pokka-mini-q8/` 旁边的 `weights/japanese/`）。

两种方式都无需额外参数即可自动识别。运行时只需要四个二进制文件（`sys.dic`、`unk.dic`、`matrix.bin`、`char.bin`）；`.def` 文件与 `COPYING` 为完整性和许可证合规一并保留。词典采用懒加载（约 103 MB 的 `sys.dic` 仅在首次日语请求时读取）；若未找到词典，日语会回退到字面 BPE 分词。也可以通过 `--ja-dict <DIR>`（或 Rust API `PokkaFrontend::set_ja_dict_dir`）显式指定词典目录。

## 仓库结构

```text
rust/pokka-core/   # 推理引擎、多语言前端、纯 Rust OpenJTalk、CPU/CUDA/Metal/wgpu 后端
rust/pokka-cli/    # 纯 Rust 命令行合成器（文本/文件/stdin、WAV 克隆、音色预设）
assets/            # 许可证与署名记录（词典资源、读音表、日语 COPYING）
docs/              # 架构、基准测试、CLI、上手指南、语言、音色、署名
LICENSE            # Apache-2.0
```

工作区细节、feature 开关与 GPU 一致性测试见 [`rust/README.md`](rust/README.md)。

## 文档

- [快速上手](docs/getting-started.md) — 构建与生成第一段音频。
- [命令行](docs/cli.md) — `pokka-cli` 完整用法与参数。
- [语言](docs/languages.md) — 25 种语言代码、口音、方言与日语 OpenJTalk。
- [音色与克隆](docs/voices.md) — 40 个录音棚音色与录音建议。
- [架构](docs/architecture.md) — Pokka（421M）、Pokka Mini（91M 主干）、Prefix-LM + LSD Flow 头、Pokka Vocos 与统一前端。
- [基准测试](docs/benchmarks.md) — 上游 Apple M4 Pro 参考数据；本机硬件实测结果将在后续测量中更新。

## 许可证与署名

Pokka 是一个独立研究项目。源代码与模型权重在作者所持权利范围内以 [Apache License 2.0](LICENSE) 发布。

- **Kyutai Mimi**（编解码器与参考编码器权重，包含 Q8 权重包中的 FP16 Mimi 编码器）：[CC-BY-4.0](https://huggingface.co/kyutai/mimi)，必须保留署名。
- **录音棚音色：** 每个音色分别为 CC0-1.0 / CC-BY-4.0 / Apache-2.0；详见 [`docs/voice-attribution.md`](docs/voice-attribution.md)。
- **前端词典资源**（Misaki 英语、ipa-dict 法语、ruaccent 俄语、phrase-pinyin-data 中文、英语 POS 标注器）：详见 [`assets/LICENSES.md`](assets/LICENSES.md)。
- **内置中文/粤语读音表**（`rust/pokka-core/data/{zh,yue}.json.gz`）：由 `pypinyin`（MIT）与 `ToJyutping`（BSD-2-Clause）生成；详见 [`assets/READINGS-LICENSES.txt`](assets/READINGS-LICENSES.txt)。
- **日语 OpenJTalk / NAIST-jdic / UniDic 词典**（`BSD-3-Clause`）：单独分发在 `weights/japanese/` 或 `<bundle>/japanese/` 中，不会编译进 Rust 二进制；详见 [`assets/japanese-COPYING`](assets/japanese-COPYING)。

Pokka 按“原样”提供，不作任何明示或暗示的担保。使用者需自行判断模型是否适合其用途，并遵守相关法律与第三方权利。

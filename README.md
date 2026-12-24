# Pokka 1.0 — Pure-Rust Local TTS

**Pokka** is a compact, fast, streaming multilingual text-to-speech family covering **25 languages** with **zero-shot voice cloning** and **40 built-in studio voices**. Everything — tokenizer, text normalizer, English POS heteronym tagger, pronunciation dictionaries, pure-Rust Japanese OpenJTalk frontend, transformer inference, flow head, Mimi voice encoder, and **Pokka Vocos** waveform decoder — runs in a single pure-Rust workspace.

- **Zero Python**, **zero Web/WASM**, **zero C++**, **zero ONNX**, **zero PyTorch** at build time or runtime.
- **Pokka** (`421M`, all 25 languages, 40 voices, ~474 MiB local Q8 bundle).
- **Pokka Mini** (`91M` backbone / `120M` with vocoder, 15 languages, 30 voices, ~155 MiB local Q8 bundle).
- **Native acceleration:** portable CPU (ARM64 NEON / x86_64 AVX2 + internal thread pool), native CUDA (Linux/Windows), native Metal (Apple Silicon), and portable `wgpu` GPU.
- **Japanese out of the box:** the default frontend is a pure-Rust OpenJTalk implementation (`sys.dic`, `unk.dic`, `matrix.bin`, `char.bin`) with MeCab Viterbi analysis, NJD pitch-accent processing, and contextual readings — no external dictionary runtime needed.

## Build

```bash
cargo build --release --manifest-path rust/Cargo.toml -p pokka-cli
```

The binary is written to `rust/target/release/pokka-cli` (`pokka-cli.exe` on Windows).

## Quickstart

Download or place the local Q8 bundles under `weights/` (see [Weight directory layout](#weight-directory-layout)). Then synthesize speech:

```bash
# Text mode (default output: out.wav)
rust/target/release/pokka-cli weights/pokka-q8 \
  --text "In 2026, lightweight speech models can finally run locally at real-time speed." \
  --lang en -o out.wav

# Pick a voice preset, accent/dialect, or a language alias
rust/target/release/pokka-cli weights/pokka-q8 \
  --text "Good evening." --lang en --variety en-GB --voice en-gb-m -o evening.wav

# Pokka Mini with an explicit backend
rust/target/release/pokka-cli weights/pokka-mini-q8 \
  --text "Hello from Pokka Mini." --lang en --voice en-us-f --backend cpu -o mini.wav

# Clone a voice from a 3–5 second WAV clip
rust/target/release/pokka-cli weights/pokka-q8 \
  --text "Now it sounds like me." --lang en --voice my_voice.wav -o cloned.wav

# Read from a file or stdin
rust/target/release/pokka-cli weights/pokka-q8 --file chapter.txt --lang en -o chapter.wav
echo "Piped text works too." | rust/target/release/pokka-cli weights/pokka-q8 --lang en -o piped.wav

# List built-in voice presets (does not load model weights)
rust/target/release/pokka-cli weights/pokka-q8 --list-voices

# Japanese with the default pure-Rust OpenJTalk frontend
rust/target/release/pokka-cli weights/pokka-q8 \
  --text "明日の朝八時に東京駅へ行きます。" --lang ja -o ja.wav

# Explicit Japanese dictionary directory
rust/target/release/pokka-cli weights/pokka-q8 \
  --text "今日はとてもいい天気ですね。" --lang ja --ja-dict weights/japanese -o ja.wav
```

Useful flags: `--text` / `--file` / stdin, `--lang`, `--variety`, `--voice` (preset ID, language/variety alias, `.safetensors` voice file, or `.wav` reference clip), `--ja-dict <DIR>`, `--backend auto|wgpu|cuda|metal|cpu`, `--list-voices`, `-o/--output/--out`, plus sampling and chunking controls (`--temp`, `--seed`, `--chunk`, `--max-tokens`, `--pause`, `--paragraph-pause`, `--fade-ms`, `--no-trim`, `--runs`, `--q8-flow`). Run `pokka-cli --help` for the full option list.

Text mode chunks long input at sentence/clause boundaries automatically (`split_text_for_tts`), so whole chapters can be synthesized in one invocation. `--backend auto` tries native Metal on Apple Silicon, native CUDA on Linux/Windows, then hardware `wgpu`, and finally falls back to CPU.

## Weight directory layout

Local weights are gitignored and are not part of the repository. Both bundles are self-contained (config, Q8 safetensors weights, tokenizer, pinned frontend metadata, dictionary assets, studio voices). The Japanese OpenJTalk dictionary is distributed separately because it is large and BSD-3-Clause licensed:

```text
weights/
  pokka-q8/         # config.json, model.safetensors, tokenizer-v5.json, frontend-pin.json, assets/, voices/
  pokka-mini-q8/    # config.json, model.safetensors, tokenizer-v5.json, frontend-pin.json, assets/, voices/
  japanese/         # sys.dic, unk.dic, matrix.bin, char.bin, left-id.def, right-id.def, pos-id.def, rewrite.def, COPYING
```

### Japanese dictionary packaging

`PokkaFrontend::from_bundle_dir` auto-detects the OpenJTalk dictionary in this order:

1. `<bundle>/japanese/` — per-bundle self-contained upload (put a copy inside `pokka-q8/` and/or `pokka-mini-q8/`).
2. Sibling `<weights>/japanese/` — shared across both bundles (`weights/japanese/` next to `weights/pokka-q8/` and `weights/pokka-mini-q8/`).

Either layout works without flags. Only the four binary files (`sys.dic`, `unk.dic`, `matrix.bin`, `char.bin`) are required at runtime; the `.def` files and `COPYING` are kept for completeness and license compliance. Loading is lazy (the ~103 MB `sys.dic` is only read on the first Japanese request), and if no dictionary is present Japanese falls back to literal BPE tokenization. Pass `--ja-dict <DIR>` (or call `PokkaFrontend::set_ja_dict_dir`) to point at an explicit dictionary directory.

## Repository layout

```text
rust/pokka-core/   # Inference engine, multilingual frontend, pure-Rust OpenJTalk, CPU/CUDA/Metal/wgpu backends
rust/pokka-cli/    # Pure-Rust command-line synthesizer (text/file/stdin, WAV cloning, voice presets)
assets/            # License and attribution records (dictionaries, readings, Japanese COPYING)
docs/              # Architecture, benchmarks, CLI, getting started, languages, voices, attribution
LICENSE            # Apache-2.0
```

See [`rust/README.md`](rust/README.md) for workspace details, feature flags, and GPU parity tests.

## Documentation

- [Get started](docs/getting-started.md) — build and first clip.
- [Command line](docs/cli.md) — full `pokka-cli` usage and options.
- [Languages](docs/languages.md) — 25 language codes, accents, dialects, and Japanese OpenJTalk.
- [Voices and cloning](docs/voices.md) — all 40 studio voices and recording tips.
- [Architecture](docs/architecture.md) — Pokka (421M), Pokka Mini (91M backbone), Prefix-LM + LSD flow head, Pokka Vocos, and the unified frontend.
- [Benchmarks](docs/benchmarks.md) — upstream Apple M4 Pro reference measurements. Local hardware benchmark results will be updated in a follow-up measurement pass.

## License & attribution

Pokka is an independent research project. The source code and model weights are released under the [Apache License 2.0](LICENSE), to the extent of the rights held by the authors.

- **Kyutai Mimi** (codec & reference encoder weights, including the FP16 Mimi encoder in Q8 bundles): [CC-BY-4.0](https://huggingface.co/kyutai/mimi), attribution required.
- **Studio voices:** CC0-1.0 / CC-BY-4.0 / Apache-2.0 per voice; see [`docs/voice-attribution.md`](docs/voice-attribution.md).
- **Frontend dictionary assets** (Misaki EN, ipa-dict FR, ruaccent RU, phrase-pinyin-data ZH, English POS tagger): see [`assets/LICENSES.md`](assets/LICENSES.md).
- **Embedded Chinese/Cantonese readings** (`rust/pokka-core/data/{zh,yue}.json.gz`): generated from `pypinyin` (MIT) and `ToJyutping` (BSD-2-Clause); see [`assets/READINGS-LICENSES.txt`](assets/READINGS-LICENSES.txt).
- **Japanese OpenJTalk / NAIST-jdic / UniDic dictionary** (`BSD-3-Clause`): distributed separately in `weights/japanese/` or `<bundle>/japanese/`, not compiled into the Rust binary; see [`assets/japanese-COPYING`](assets/japanese-COPYING).

Pokka is provided as-is, without warranties of any kind. Users are responsible for determining the suitability of the model for their intended use and respecting applicable laws and third-party rights.

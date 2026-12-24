# `pokka-rs` — Pure-Rust Pokka 1.0 Workspace

One pure-Rust workspace, zero Python / Web / WASM / C++ / ONNX / PyTorch. Members:

- **`pokka-core`** — inference engine and multilingual frontend:
  - **CPU (`ops.rs`):** fused `Q4_64` / `Q8_64` GEMV/GEMM kernels with ARM64 NEON and x86_64 AVX2+FMA dispatch, Accelerate BLAS on macOS, and an internal thread pool.
  - **CUDA (`cuda_backend/`):** native kernels for Linux/Windows (x86_64 / aarch64), built via `compile_ptx.sh`.
  - **Metal (`metal_backend/`):** native kernels for Apple Silicon, compiled from embedded shader sources at init.
  - **WebGPU (`wgpu_backend/`, feature `wgpu-gpu`, default via `pokka-cli`):** portable GPU inference with WGSL compute shaders.
  - **Frontend (`frontend.rs`, `normalizer/`, `pos_tagger.rs`, `readings.rs`):** HuggingFace ByteLevel BPE tokenizer, rule-based 25-language normalizer, `en_pos.bin.gz` English POS heteronym tagger, EN/FR IPA, RU stress, AR-MSA vocalization, and compiled-in Mandarin/Cantonese readings (`data/{zh,yue}.json.gz`).
  - **OpenJTalk (`openjtalk/`):** pure-Rust Japanese frontend — binary MeCab dictionary loading (`sys.dic`, `unk.dic`, `char.bin`, `matrix.bin`), Darts search + Viterbi DP, NJD pitch-accent pipeline, and `<ja:...>` mora/pitch emission.
- **`pokka-cli`** — pure-Rust CLI: text/file/stdin input, automatic sentence chunking, voice presets, WAV voice cloning, WAV output.

## Features

- `pokka-core` default: `parallel`. Optional `wgpu-gpu` enables the portable GPU backend.
- `pokka-cli` default: `wgpu-gpu`.

## Build & run

```bash
cd rust
cargo build --release -p pokka-cli

# Text synthesis (default output out.wav)
./target/release/pokka-cli ../weights/pokka-q8 --text "Hello from Pokka." --lang en -o out.wav

# Explicit backend / voice / Japanese dictionary
./target/release/pokka-cli ../weights/pokka-q8 --text "Good evening." --lang en --variety en-GB --voice en-gb-m --backend cpu -o evening.wav
./target/release/pokka-cli ../weights/pokka-q8 --text "明日の朝八時に東京駅へ行きます。" --lang ja --ja-dict ../weights/japanese -o ja.wav
```

`--backend auto` tries native Metal on Apple Silicon, native CUDA on Linux/Windows, then hardware `wgpu`, then CPU. `--metal`, `--cuda`, `--wgpu` require a specific backend; `--backend cpu` forces CPU.

## Japanese OpenJTalk dictionary

`PokkaFrontend::from_bundle_dir` probes `<bundle>/japanese/` first, then sibling `<bundle>/../japanese/` (e.g. `weights/japanese/`). Only the four binary files (`sys.dic`, `unk.dic`, `matrix.bin`, `char.bin`) are required. Loading is lazy and thread-safe (`OnceLock`); on load failure the frontend records the error (`ja_dict_load_error`) and falls back to literal BPE. Explicit override: `--ja-dict <DIR>` or `PokkaFrontend::set_ja_dict_dir`.

## Tests & lint

```bash
cd rust
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

- `pokka-core/tests/frontend_v5.rs` loads `tests/fixtures/frontend_v5.json` and `../weights/pokka-q8` (skips gracefully if the bundle is absent): all 24 non-Japanese languages must match golden token IDs exactly, and `ja` must auto-detect the NAIST-jdic dictionary and match the exact OpenJTalk token sequence.
- `pokka-core/tests/openjtalk.rs` covers OpenJTalk golden parity, polyphonic/accent cases, auto-detection, explicit setters, corrupt-dict fallback, and thread safety (skips gracefully when `weights/` is absent).
- Ignored GPU parity tests compare device PCM against CPU with `POKKA_GPU_BUNDLE=<bundle>`:

```bash
POKKA_GPU_BUNDLE="$PWD/../weights/pokka-q8" \
  cargo test --release -p pokka-core --features wgpu-gpu stream_parity -- --ignored --test-threads=1
```

- `pokka-cli` unit tests cover argument parsing, WAV/resampling, and voice resolution.

## Assets & licensing

- Frontend dictionary license/attribution records: `../assets/LICENSES.md`.
- Compiled-in Mandarin/Cantonese readings licenses: `../assets/READINGS-LICENSES.txt`.
- Japanese OpenJTalk / NAIST-jdic / UniDic BSD-3-Clause text: `../assets/japanese-COPYING`.
- Studio voice attribution: `../docs/voice-attribution.md`.

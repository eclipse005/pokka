# AGENTS.md — Pokka Contributor & Agent Guide

This repository is a **pure-Rust** workspace. There is no Python, Web/WASM, C++, ONNX, or PyTorch code in the build or runtime. Local weights live in `weights/` (gitignored — never modify, delete, or commit anything there).

## Repository Layout

- `rust/pokka-core/` — inference engine + frontend:
  - `src/{ops,transformer,flow,vocos,mimi,model,sampling,safetensors,config,pool}.rs` — CPU/GPU inference, Q4/Q8 kernels, safetensors loader.
  - `src/{cuda_backend,metal_backend,wgpu_backend}*` — native CUDA (Linux/Windows), native Metal (Apple Silicon), portable `wgpu` (feature `wgpu-gpu`).
  - `src/{frontend,chunking,language,readings,pos_tagger,normalizer/}` — tokenizer, 25-language normalizer, English POS heteronym tagger, compiled-in `data/{zh,yue}.json.gz` readings.
  - `src/openjtalk/` — pure-Rust Japanese OpenJTalk frontend (MeCab Viterbi, NJD, `<ja:...>` emission).
  - `data/{zh,yue}.json.gz` — compiled-in Chinese/Cantonese readings (do not delete).
  - `tests/openjtalk.rs`, `tests/frontend_v5.rs`, `tests/fixtures/frontend_v5.json` — OpenJTalk and 25-language golden tests.
- `rust/pokka-cli/` — pure-Rust CLI (`args.rs`, `audio.rs`, `voice.rs`, `main.rs`): text/file/stdin, chunking, presets, WAV cloning, WAV output.
- `assets/` — license/attribution records: `LICENSES.md`, `READINGS-LICENSES.txt`, `japanese-COPYING`.
- `docs/` — `getting-started.md`, `cli.md`, `languages.md`, `architecture.md`, `benchmarks.md`, `voices.md`, `voice-attribution.md` (must stay byte-identical to `weights/pokka-q8/voices/ATTRIBUTION.md`).
- `LICENSE` — Apache-2.0.
- `upstream.json` — provenance record.

## Architecture Overview (Pokka 1.0)

Pokka 1.0 is a 25-language multilingual TTS family on continuous 32-dim Mimi latents (12.5 Hz, 80 ms/frame, 24 kHz) with a **Pokka Vocos Q8** waveform decoder (`lookahead_frames=2`):

- **Pokka (`421M`):** 28L × `d=1024`, 16Q/4KV GQA, SwiGLU `ff=3072`, QK-Norm, Gated Attention, Value Residual, Full RoPE (`rotary_dim_fraction=1.0`), 4-norm Gemma-3 sandwich blocks, Prefix-LM, `12,160`-token unified vocabulary, 6-layer `d=768` LSD flow head, `B=1` distilled at `cfg=1.7`.
- **Pokka Mini (`91M` backbone / `120M` w/ vocoder):** 12L × `d=640`, 10Q/2KV, `ff=1920`, Full RoPE, trained from scratch over Shared-15 (`z_dim=null`), `B=1` distilled at `cfg=1.9`. Legacy `rotary_dim_fraction=0.5` and `z_dim=1024` bundles remain supported.
- **Frontend:** deterministic EN (`en-US`/`en-GB`/`en-AU`) & FR IPA (`<en:*>`, `<fr:*>`), pure-Rust `en_pos.bin.gz` English POS tagger, RU lexical stress, AR-MSA vocalization + dialects, CJK G2P (`<zh:*>`, `<ja:*>`, `<ko:*>`, `<yue:*>`), rule-based normalization (`NORMALIZER_VERSION = "5.0.2"`), and pure-Rust OpenJTalk for Japanese.

## Critical Invariants

1. **Prefix-LM invariant:** `x_bos` (step 0) is ALWAYS in the causal audio region, never inside the bidirectional `[BOS_v, voice, text]` prefix.
2. **Always use sentence-chunked synthesis for long text** (`pokka-cli` text mode / `PokkaFrontend::split_text_for_tts` / `stream_tokens`):
   - Passing more than ~400–600 text tokens in one unchunked call risks skipping words near the start of Sentence 1.
   - `split_text_for_tts` protects abbreviations (`Dr.`), decimals/currency (`$1,482.50`), and multilingual punctuation (`。！？؟।`) with clean chunk boundaries (`max_tokens` 280, or 110 for Cantonese `yue`).
3. **Japanese OpenJTalk dictionary auto-detection:** `PokkaFrontend::from_bundle_dir` probes `<bundle>/japanese/` then sibling `<bundle>/../japanese/` (e.g. `weights/japanese/`). Only `sys.dic`, `unk.dic`, `matrix.bin`, `char.bin` are required; the ~103 MB `sys.dic` loads lazily on first Japanese encode; load failure is recorded (`ja_dict_load_error`) and falls back to literal BPE. Explicit override: `--ja-dict <DIR>` / `set_ja_dict_dir`.
4. **Native CPU/GPU behavior must stay identical** across platforms: keep cfg-gated backends strictly native (no browser/WASM paths).

## Verification

Run from the repository root:

```bash
cargo test --manifest-path rust/Cargo.toml --workspace
cargo clippy --manifest-path rust/Cargo.toml --workspace --all-targets -- -D warnings
cargo build --manifest-path rust/Cargo.toml --release --workspace
```

- `frontend_v5` golden test (`rust/pokka-core/tests/frontend_v5.rs`) verifies 24/24 non-Japanese languages exact and `ja` exact NAIST-jdic OpenJTalk; it skips gracefully if `weights/pokka-q8` is absent.
- GPU parity tests are `#[ignore]` and require `POKKA_GPU_BUNDLE=<bundle>`.
- Golden fixture lives at `rust/pokka-core/tests/fixtures/frontend_v5.json`; load it via `env!("CARGO_MANIFEST_DIR")` so tests work from any working directory.

## License Files (do not remove or rename)

- `LICENSE` — Apache-2.0.
- `docs/voice-attribution.md` — studio voice credits (must match `weights/pokka-q8/voices/ATTRIBUTION.md`).
- `assets/LICENSES.md` — frontend dictionary assets, Kyutai Mimi (`CC-BY-4.0`), Japanese OpenJTalk notice, compiled-in readings pointer.
- `assets/READINGS-LICENSES.txt` — pypinyin (MIT) + ToJyutping (BSD-2-Clause) for `rust/pokka-core/data/{zh,yue}.json.gz`.
- `assets/japanese-COPYING` — OpenJTalk / NAIST-jdic / UniDic BSD-3-Clause text.

# Get started

Pokka turns text into speech on your own machine. It speaks 25 languages, streams audio as it's generated, and can copy a voice from a five-second recording. Everything runs in pure Rust — no Python, no Web/WASM, no C++, no ONNX, no PyTorch.

## Build

You need a Rust toolchain (stable) on an Apple Silicon Mac, Linux (x86_64 or arm64) or 64-bit Windows.

```bash
cargo build --release --manifest-path rust/Cargo.toml -p pokka-cli
```

The binary is `rust/target/release/pokka-cli` (`pokka-cli.exe` on Windows).

Place the local Q8 bundles under `weights/` (`weights/pokka-q8/` and/or `weights/pokka-mini-q8/`), plus the Japanese dictionary under `weights/japanese/` (or `<bundle>/japanese/`) if you want OpenJTalk Japanese. See the [README](../README.md#weight-directory-layout) for the exact directory layout.

## Make your first clip

```bash
rust/target/release/pokka-cli weights/pokka-q8 --lang en "Hello from my own computer." -o hello.wav
```

Pokka splits long text at sentence boundaries and writes 16-bit mono 24 kHz WAV. It works entirely offline with local weights.

Japanese works out of the box with the built-in pure-Rust OpenJTalk frontend:

```bash
rust/target/release/pokka-cli weights/pokka-q8 --lang ja "明日の朝八時に東京駅へ行きます。" -o ja.wav
```

## Choose a model

| | Pokka | Pokka Mini |
|---|---|---|
| Languages | 25 | 15 |
| Local bundle size | ~474 MiB | ~155 MiB |
| Backbone | 421M | 91M (120M with vocoder) |
| Built-in voices | 40 | 30 |
| Speed (upstream M4 Pro GPU) | 25× real time | 75× real time |
| Speed (upstream M4 Pro CPU) | 10× real time | 40× real time |

Start with **Pokka** for the most natural speech and the widest choice of languages. Choose **Pokka Mini** for a smaller download, or when you run on a CPU and need the speed. Both can clone voices.

## What Pokka isn't for

Pokka reads text aloud in a natural, conversational way. It doesn't sing, make sound effects or follow stage directions such as `[whispering]`. English and the larger European and East Asian languages sound the most natural.

## Next steps

- [Use the command line](cli.md) to turn text files into audio.
- [Pick or clone a voice](voices.md).
- [Check language codes and accents](languages.md).
- [Read about the architecture](architecture.md).
- [See the benchmarks](benchmarks.md).

# Command line

Build the pure-Rust CLI from the repository root:

```bash
cargo build --release --manifest-path rust/Cargo.toml -p pokka-cli
```

The binary is `rust/target/release/pokka-cli` (`pokka-cli.exe` on Windows). It takes a local bundle directory (for example `weights/pokka-q8` or `weights/pokka-mini-q8`):

```bash
pokka-cli weights/pokka-q8 --lang en "Your text here." -o speech.wav
```

Text mode writes 16-bit mono PCM WAV at 24 kHz. Without `-o`, the audio goes to `out.wav`. An existing file with that name is replaced. Long text is split automatically at sentence/clause boundaries, so whole chapters work in one invocation.

## Read a text file or stdin

```bash
pokka-cli weights/pokka-q8 --lang en --file chapter.txt -o chapter.wav
pokka-cli weights/pokka-q8 --lang en -o chapter.wav < chapter.txt
cat chapter.txt | pokka-cli weights/pokka-q8 --lang en -o chapter.wav
```

`--file -` also reads from stdin. If no text input is given and stdin is piped, stdin is used.

## Choose a language

```bash
pokka-cli weights/pokka-q8 --lang de "Guten Morgen, wie geht es dir?" -o morgen.wav
```

If you leave out `--lang`, Pokka guesses from the text. It often gets short phrases wrong, so set the language when you know it. See [Languages](languages.md) for the codes.

## Choose a voice

```bash
pokka-cli weights/pokka-q8 --list-voices
pokka-cli weights/pokka-q8 --lang en -v en-gb-m --variety en-GB "Good evening." -o evening.wav
```

`--voice` accepts a preset ID, a language or variety alias (for example `en` or `en-GB`), a `.safetensors` voice file, or a `.wav` recording to clone that voice instead:

```bash
pokka-cli weights/pokka-q8 --lang en -v my_voice.wav "Now it sounds like me." -o me.wav
```

[Voices and cloning](voices.md) has samples of every voice and tips for recording a clip.

## Japanese

Japanese uses the built-in pure-Rust OpenJTalk frontend. No extra package is needed; point `--ja-dict` at a dictionary directory (or rely on auto-detection):

```bash
pokka-cli weights/pokka-q8 --lang ja --ja-dict weights/japanese "明日の朝八時に東京駅へ行きます。" -o ja.wav
```

Pokka probes `<bundle>/japanese/` first, then the sibling `<bundle>/../japanese/` (for example `weights/japanese/`). Only `sys.dic`, `unk.dic`, `matrix.bin`, and `char.bin` are required. The dictionary loads lazily on the first Japanese request; if none is found, Japanese falls back to literal BPE tokenization with a warning. See [Languages](languages.md#japanese).

## Backends

`--backend` selects the inference engine:

| Value | What it uses |
|---|---|
| `auto` | Native Metal on Apple Silicon, native CUDA on Linux/Windows, then hardware `wgpu`, then CPU. |
| `metal` | Require native Metal (Apple Silicon). |
| `cuda` | Require native CUDA (Linux/Windows). |
| `wgpu` | Require portable WebGPU. |
| `cpu` | Portable CPU SIMD (NEON / AVX2 + thread pool). |

`--gpu` is an alias for `--backend auto`; `--metal`, `--cuda`, and `--wgpu` are shortcuts for the explicit backends.

## Options

| Option | Default | What it does |
|---|---|---|
| `-o`, `--output`, `--out` | `out.wav` (text mode) | Where to save the WAV audio. |
| `-t`, `--text` | | Text to synthesize. |
| `-f`, `--file` | | Read UTF-8 text from a file (`-` means stdin). |
| `-l`, `--lang` | `auto` | [Language code](languages.md) or `auto`. |
| `-v`, `--voice` | language default | Voice preset ID, language/variety alias, `.safetensors` voice, or `.wav` clip to clone. |
| `--variety` | | [Accent or dialect](languages.md#accents-and-dialects), such as `en-GB`. |
| `--ja-dict` | auto-detected | Explicit OpenJTalk dictionary directory for Japanese. |
| `--backend` | `auto` | `auto`, `metal`, `cuda`, `wgpu`, or `cpu`. |
| `--temp` | `0.25` | How much the delivery varies. Lower is steadier. |
| `--seed` | `470` | Change it for a different reading of the same text. |
| `--chunk` | `4` | Mimi decode chunk frames. |
| `--max-tokens` | language dependent | Per-chunk token budget. |
| `--pause` | `0.22` | Pause between chunks, in seconds. |
| `--paragraph-pause` | `0.45` | Pause at paragraph boundaries, in seconds. |
| `--fade-ms` | `5.0` | Edge fade in milliseconds. |
| `--no-trim` | | Disable streaming silence trimming. |
| `--runs` | `1` | Synthesis repetitions. |
| `--q8-flow` | | Quantize the flow net to Q8 on load. |
| `--max-ref-seconds` | `5.0` | How much of a recording to use when cloning. |
| `--dump-f32` | | Also write raw little-endian f32 PCM. |
| `--list-voices` | | List the voices and exit (does not load model weights). |
| `-h`, `--help` | | Show help and exit. |
| `-V`, `--version` | | Show the version and exit. |

### Legacy token debug mode

For token-level debugging, a comma-separated token list can be passed positionally:

```bash
pokka-cli weights/pokka-mini-q8 "11968,12089,12033" --voice en-us-f -o out.wav
```

This mode defaults to `--backend cpu`. Run `pokka-cli --help` for its additional flags (`--noise-f32-file`, etc.).

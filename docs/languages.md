# Languages

Pokka speaks 25 languages, and Pokka Mini speaks 15 of them. Set the language with `--lang` on the command line (or `encode(lang, ...)` / `encode_text` in Rust).

| Language | Code | Models | Default voice |
|---|---|---|---|
| Arabic | `ar` | Both | `ar` |
| Bengali | `bn` | Pokka only | `bn` |
| Cantonese | `yue` | Pokka only | `yue` |
| Czech | `cs` | Both | `cs` |
| Dutch | `nl` | Pokka only | `nl` |
| English | `en` | Both | `en-us-f` |
| French | `fr` | Both | `fr` |
| German | `de` | Both | `de` |
| Hindi | `hi` | Both | `hi` |
| Indonesian | `id` | Pokka only | `id` |
| Italian | `it` | Both | `it` |
| Japanese | `ja` | Both | `ja` |
| Korean | `ko` | Both | `ko` |
| Mandarin Chinese | `zh` | Both | `zh` |
| Persian | `fa` | Both | `fa` |
| Polish | `pl` | Pokka only | `pl` |
| Portuguese | `pt` | Both | `pt` |
| Russian | `ru` | Both | `ru` |
| Spanish | `es` | Both | `es` |
| Swedish | `sv` | Pokka only | `sv` |
| Thai | `th` | Pokka only | `th` |
| Turkish | `tr` | Pokka only | `tr` |
| Ukrainian | `uk` | Both | `uk` |
| Urdu | `ur` | Pokka only | `ur` |
| Vietnamese | `vi` | Pokka only | `vi` |

You can compare the languages by ear and by error rate on the [benchmarks page](https://pokka.bgub.dev/benchmarks).

## Accents and dialects

Set an accent with `--variety`, alongside the language:

```bash
pokka-cli weights/pokka-q8 --text "Shall we take the lift?" --lang en --variety en-GB -o lift.wav
```

| Language | Varieties |
|---|---|
| English | `en-US`, `en-GB`, `en-AU` |
| Portuguese | `pt-BR` (Brazil), `pt-PT` (Portugal) |
| Arabic | `ar-MSA` (Modern Standard), `ar-EG` (Egyptian), `ar-LEV` (Levantine), `ar-GLF` (Gulf), `ar-MAG` (Maghrebi) |

`variety` changes pronunciation. The voice you choose has an accent of its own, so match the two: `en-gb-m` with `en-GB`, for example. In English, if you set `variety` without a voice, Pokka picks a matching one.

## Automatic detection

`--lang auto` guesses the language from the text. It's reliable for languages with their own script, such as Thai or Korean. Text in the Latin alphabet is often mistaken for another language, especially short phrases: "Guten Morgen, wie geht es dir?" is taken for English. Set the language yourself when you know it.

Pokka reads each request in one language. For text that switches between languages, generate each part separately and use the same voice.

## Japanese

Japanese is built in: the default frontend is a pure-Rust OpenJTalk implementation (`sys.dic`, `unk.dic`, `matrix.bin`, `char.bin`) with MeCab Viterbi analysis, NJD pitch-accent processing, and contextual readings. No extra package is needed.

The dictionary directory is auto-detected by `PokkaFrontend::from_bundle_dir`:

1. `<bundle>/japanese/` — per-bundle self-contained upload.
2. Sibling `<bundle>/../japanese/` — shared across bundles (for example `weights/japanese/` next to `weights/pokka-q8/`).

You can also point at a dictionary explicitly:

```bash
pokka-cli weights/pokka-q8 --lang ja --ja-dict weights/japanese "明日の朝八時に東京駅へ行きます。" -o ja.wav
```

Only the four binary files are required at runtime; the `.def` files and `COPYING` are kept for completeness and license compliance. The dictionary loads lazily on the first Japanese request; if no dictionary is found, Japanese falls back to literal BPE tokenization.

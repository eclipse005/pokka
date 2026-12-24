# Pokka v5 Stage 1 Dictionary Assets — Licenses & Attribution

This directory holds the license and attribution records for the Pokka frontend's
dictionary/readings assets. The runtime copies of `en_us.json.gz`, `en_gb.json.gz`,
`fr_ipa.json.gz`, `ru_stress.json.gz`, `zh_phrases.json.gz`, and `en_pos.bin.gz`
ship inside each bundle's `assets/` directory (for example `weights/pokka-q8/assets/`
or `weights/pokka-mini-q8/assets/`), alongside these same license files.

All bundled dictionary assets are derived exclusively from permissively licensed
open-source projects (zero GPL):

1. `en_us.json.gz` & `en_gb.json.gz`
   - Source: `hexgrad/misaki` (`us_gold.json`, `us_silver.json`, `gb_gold.json`, `gb_silver.json`)
   - License: Apache License 2.0 (https://github.com/hexgrad/misaki/blob/main/LICENSE)

2. `fr_ipa.json.gz`
   - Source: `open-dict-data/ipa-dict` (`data/fr_FR.txt`)
   - License: MIT License (https://github.com/open-dict-data/ipa-dict/blob/master/LICENSE)

3. `ru_stress.json.gz`
   - Source: `Den4ikAI/ruaccent` (`ruaccent/accentuator` dictionary tables)
   - License: MIT License (https://huggingface.co/ruaccent/accentuator)

4. `zh_phrases.json.gz`
   - Source: `mozillazg/phrase-pinyin-data` (`large_pinyin.txt`) + curated overrides
   - License: MIT License (https://github.com/mozillazg/phrase-pinyin-data/blob/master/LICENSE)

5. `en_pos.bin.gz`
   - Description: Compact int8 Averaged Perceptron English POS tagger (`PPOS` v1) for Misaki heteronym disambiguation (built from the teacher model below)
   - Teacher model: `spaCy en_core_web_sm` 3.8.0 (Explosion AI, trained on commercially licensed OntoNotes 5)
     - License: MIT License (https://github.com/explosion/spacy-models/releases/tag/en_core_web_sm-3.8.0)
   - Unlabeled English distillation text: Public Domain works (pre-1928 Project Gutenberg English prose & science, plus U.S. Presidential State of the Union & Inaugural Addresses under 17 U.S.C. § 105)
   - Asset License: Apache License 2.0 / MIT compatible (zero GPL, zero CC-BY-SA)

6. Kyutai Mimi (codec & reference encoder weights)
   - Source: https://huggingface.co/kyutai/mimi
   - License: Creative Commons Attribution 4.0 International (`CC-BY-4.0`)
   - Attribution is required for redistributions of the Mimi codec or weights
     (including the FP16 Mimi encoder embedded in Pokka Q8 bundles).

7. Japanese OpenJTalk / NAIST-jdic / UniDic dictionary (`BSD-3-Clause`)
   - Full license text: [`assets/japanese-COPYING`](japanese-COPYING) (copied verbatim from
     the dictionary distribution).
   - The Japanese dictionary files (`sys.dic`, `unk.dic`, `matrix.bin`, `char.bin`,
     `left-id.def`, `right-id.def`, `pos-id.def`, `rewrite.def`, `COPYING`) are
     distributed separately (for example in `weights/japanese/` or `<bundle>/japanese/`)
     and are **not** compiled into the Rust binary. Redistributions of those files must
     retain the `COPYING` notice.

8. Compiled-in Chinese & Cantonese readings tables
   - `rust/pokka-core/data/zh.json.gz` and `rust/pokka-core/data/yue.json.gz` are
     generated from `pypinyin` (MIT) and `ToJyutping` (BSD-2-Clause).
   - Full license texts: [`assets/READINGS-LICENSES.txt`](READINGS-LICENSES.txt).

//! Pure-Rust Japanese OpenJTalk frontend (zero C++, zero Python, zero ONNX/PyTorch).
//!
//! Implements:
//! - Binary MeCab dictionary loading (`sys.dic`, `unk.dic`), character category lookup
//!   (`char.bin`), and connection matrix loading (`matrix.bin`) with strict bounds validation
//!   on all headers, sizes, offsets, and trie indices.
//! - Darts double-array common-prefix search over UTF-8 bytes, unknown-word generation with
//!   `invoke`/`group`/`length`/`SPACE` semantics from `char.bin`, and MeCab Viterbi DP over
//!   connection costs + `wcost` using BOS/EOS attribute 0.
//! - OpenJTalk NJD pipeline (`njd_set_pronunciation` -> `njd_set_digit` -> `njd_set_accent_phrase`
//!   -> `njd_set_accent_type` -> `njd_set_unvoiced_vowel`; `njd_set_long_vowel` is an upstream no-op
//!   compiled out via `#if 1` in OpenJTalk 1.11).
//! - Moras and pitch markers emitted as `<ja:...>` tokens (`<ja:X>` katakana moras including
//!   digraphs split into kana characters, `<ja:↓>` at accent nucleus when not phrase-final,
//!   `<ja:/>` at accent phrase end), matching `pokka/frontend/cjk.py` `fullcontext_tokens`.
//!
//! Note on `left-id.def` / `right-id.def` / `pos-id.def` / `rewrite.def`:
//! These text files are inputs to MeCab's dictionary compiler. At runtime, left/right context IDs
//! (`lcAttr`/`rcAttr`) are stored directly in each 16-byte `sys.dic`/`unk.dic` token record,
//! POS strings are embedded in the feature arena, and `matrix.bin` is the compiled connection-cost
//! table indexed by those IDs. Consequently they are not needed at inference time and are not read.
//! `sys.dic` and `unk.dic` are also validated to have UTF-8 charset and version 102.

mod accent_phrase;
mod accent_type;
mod digit;
mod emit;
mod mecab;
mod node;
mod pronunciation;
mod tables;
mod unvoiced_vowel;

use std::path::{Path, PathBuf};

pub use node::NjdNode;

use mecab::{BinaryDictionary, CharProperty, ConnectionMatrix, MeCabEngine};

/// Required binary dictionary files that must exist in a Japanese dictionary directory.
pub const REQUIRED_DICT_FILES: [&str; 4] = ["sys.dic", "unk.dic", "matrix.bin", "char.bin"];

/// Returns true if all four required binary dictionary files exist in `dir`.
pub fn has_required_dict_files(dir: &Path) -> bool {
    REQUIRED_DICT_FILES.iter().all(|f| dir.join(f).is_file())
}

/// Pure-Rust OpenJTalk dictionary and frontend.
pub struct OpenJTalkDict {
    mecab: MeCabEngine,
    /// Directory this dictionary was loaded from (diagnostics only).
    pub source_dir: Option<PathBuf>,
}

impl OpenJTalkDict {
    /// Load from a `japanese/` dictionary directory containing the 4 binary files.
    pub fn load(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let mut bufs = Vec::with_capacity(4);
        for name in REQUIRED_DICT_FILES {
            let p = dir.join(name);
            let b = std::fs::read(&p)
                .map_err(|e| format!("Failed to read OpenJTalk file {}: {e}", p.display()))?;
            bufs.push(b);
        }
        let mut it = bufs.into_iter();
        let mut dict = Self::from_file_bytes(
            it.next().unwrap_or_default(),
            it.next().unwrap_or_default(),
            it.next().unwrap_or_default(),
            it.next().unwrap_or_default(),
        )?;
        dict.source_dir = Some(dir.to_path_buf());
        Ok(dict)
    }

    /// Construct from in-memory binary file contents (`sys.dic`, `unk.dic`, `matrix.bin`, `char.bin`).
    pub fn from_file_bytes(sys: Vec<u8>, unk: Vec<u8>, matrix: Vec<u8>, chars: Vec<u8>) -> Result<Self, String> {
        let sys = BinaryDictionary::from_bytes(sys, 0, "sys.dic")?;
        let unk = BinaryDictionary::from_bytes(unk, 2, "unk.dic")?;
        let matrix = ConnectionMatrix::from_bytes(&matrix)?;
        let chars = CharProperty::from_bytes(&chars)?;
        let mecab = MeCabEngine::new(sys, unk, matrix, chars)?;
        Ok(Self { mecab, source_dir: None })
    }

    /// Run MeCab morphological analysis (including `text2mecab` normalization).
    /// Returns `surface,POS0,...` CSV strings for all non-BOS/EOS tokens.
    pub fn run_mecab(&self, text: &str) -> Result<Vec<String>, String> {
        self.mecab.analyze(text)
    }

    /// Run full OpenJTalk NJD processing after MeCab analysis and return final NJD nodes.
    pub fn run_njd(&self, text: &str) -> Result<Vec<NjdNode>, String> {
        let features = self.mecab.analyze(text)?;
        self.njd_from_mecab_features(&features)
    }

    /// Run NJD stages on MeCab `surface,feature...` strings.
    pub fn njd_from_mecab_features(&self, features: &[String]) -> Result<Vec<NjdNode>, String> {
        let mut nodes: Vec<NjdNode> = Vec::new();
        for f in features {
            if f.len() > 65536 {
                return Err("MeCab feature string exceeds safe length limit".into());
            }
            nodes.extend(NjdNode::parse_features(f));
        }
        pronunciation::njd_set_pronunciation(&mut nodes);
        digit::njd_set_digit(&mut nodes);
        accent_phrase::njd_set_accent_phrase(&mut nodes);
        accent_type::njd_set_accent_type(&mut nodes);
        unvoiced_vowel::njd_set_unvoiced_vowel(&mut nodes);
        // `njd_set_long_vowel` is intentionally a no-op in OpenJTalk (`#if 1 return;`).
        Ok(nodes)
    }


    /// Produce contextual `<ja:...>` tokens (katakana moras, `<ja:↓>`, `<ja:/>`) for `text`.
    /// Returns `Err` if any mora cannot be represented in Pokka's `<ja:...>` inventory, so callers
    /// can cleanly fall back (literal BPE or kana tokens).
    pub fn fullcontext_tokens(&self, text: &str) -> Result<Vec<String>, String> {
        if text.trim().is_empty() {
            return Ok(Vec::new());
        }
        let nodes = self.run_njd(text)?;
        emit::fullcontext_tokens(&nodes)
    }
}

#[cfg(test)]
mod unit_tests {
    use super::node::NjdNode;
    use super::{accent_phrase, accent_type, digit, emit, pronunciation, unvoiced_vowel};

    #[allow(clippy::too_many_arguments)]
    fn mk(pos: &str, g1: &str, g2: &str, surf: &str, pron: &str, acc: i32, mora: i32, crule: &str) -> NjdNode {
        NjdNode {
            string: surf.into(),
            pos: pos.into(),
            pos_group1: g1.into(),
            pos_group2: g2.into(),
            pos_group3: "*".into(),
            ctype: "*".into(),
            cform: "*".into(),
            orig: surf.into(),
            read: pron.into(),
            pron: pron.into(),
            acc,
            mora_size: mora,
            chain_rule: crule.into(),
            chain_flag: -1,
        }
    }

    #[test]
    fn accent_phrase_rules_and_type_nucleus() {
        let mut nodes = vec![
            mk("名詞", "代名詞", "一般", "私", "ワタシ", 0, 3, "C3"),
            mk("助詞", "係助詞", "*", "は", "ワ", 0, 1, "*"),
            mk("名詞", "一般", "*", "学生", "ガクセー", 0, 4, "C2"),
            mk("助動詞", "*", "*", "です", "デス", 0, 2, "*"),
            mk("記号", "句点", "*", "。", "、", 0, 0, "*"),
        ];
        accent_phrase::njd_set_accent_phrase(&mut nodes);
        assert_eq!(nodes[1].chain_flag, 1); // particle chains to noun
        assert_eq!(nodes[2].chain_flag, 0); // after particle starts new phrase
        assert_eq!(nodes[3].chain_flag, 1); // auxiliary chains
        assert_eq!(nodes[4].chain_flag, 0); // symbol boundary

        // Explicit chain_rule nucleus combinations
        let mut chain = vec![
            mk("名詞", "一般", "*", "東京", "トーキョー", 0, 4, "C3"),
            mk("名詞", "接尾", "一般", "駅", "エキ", 1, 2, "C1"),
        ];
        chain[1].chain_flag = 1;
        accent_type::njd_set_accent_type(&mut chain);
        // C1: mora_size(4) + acc(node)(1) = 5
        assert_eq!(chain[0].acc, 5);

        let mut flat = vec![
            mk("名詞", "数", "*", "一", "イチ", 2, 2, "C3"),
            mk("名詞", "数", "*", "十", "ジュー", 1, 2, "C3"),
        ];
        flat[1].chain_flag = 1;
        accent_type::njd_set_accent_type(&mut flat);
        // 十 with preceding 数 chain -> sets prev acc = 1
        assert_eq!(flat[0].acc, 1);
    }

    #[test]
    fn pronunciation_kana_filler_chain() {
        let mut filler = vec![
            mk("助詞", "一般", "*", "あ", "*", 0, 0, "*"),
            mk("助詞", "一般", "*", "い", "*", 0, 0, "*"),
        ];
        filler[0].orig = "*".into();
        filler[1].orig = "*".into();
        pronunciation::njd_set_pronunciation(&mut filler);
        assert_eq!(filler.len(), 1);
        assert_eq!(filler[0].pos, "フィラー");
        assert_eq!(filler[0].pron, "アイ");
        assert_eq!(filler[0].mora_size, 2);
    }

    #[test]
    fn digit_day_counter_and_rendaku_rules() {
        // 十四日 -> ジューヨッカ via special date compound rule
        let mut n = vec![
            mk("名詞", "数", "*", "十", "ジュー", 1, 2, "C3"),
            mk("名詞", "数", "*", "四", "ヨン", 1, 2, "C1"),
            mk("名詞", "接尾", "助数詞", "日", "ニチ", 1, 2, "C3"),
        ];
        digit::njd_set_digit(&mut n);
        assert_eq!(n.len(), 1);
        assert_eq!(n[0].pron, "ジューヨッカ");

        // 三本 -> サンボン via counter2b voicing
        let mut n = vec![
            mk("名詞", "数", "*", "三", "サン", 0, 2, "C3"),
            mk("名詞", "接尾", "助数詞", "本", "ホン", 1, 2, "C1"),
        ];
        digit::njd_set_digit(&mut n);
        assert_eq!(n[1].pron, "ボン");

        // 八時 -> ハチジ with accent phrase link
        let mut n = vec![
            mk("名詞", "数", "*", "八", "ハチ", 2, 2, "C3"),
            mk("名詞", "接尾", "助数詞", "時", "ジ", 1, 1, "C3"),
        ];
        digit::njd_set_digit(&mut n);
        accent_phrase::njd_set_accent_phrase(&mut n);
        accent_type::njd_set_accent_type(&mut n);
        assert_eq!(n[1].pron, "ジ");
        assert_eq!(n[1].chain_flag, 1);
        let toks = emit::fullcontext_tokens(&n).unwrap();
        assert!(toks.contains(&"<ja:↓>".to_string()));
        assert_eq!(toks.last().map(String::as_str), Some("<ja:/>"));
    }

    #[test]
    fn emission_moras_pitch_and_phrase_marks() {
        let mut nodes = vec![
            mk("名詞", "一般", "*", "橋", "ハシ", 2, 2, "C3"),
            mk("助詞", "格助詞", "一般", "を", "オ", 0, 1, "動詞%F5"),
        ];
        accent_phrase::njd_set_accent_phrase(&mut nodes);
        accent_type::njd_set_accent_type(&mut nodes);
        unvoiced_vowel::njd_set_unvoiced_vowel(&mut nodes);
        let toks = emit::fullcontext_tokens(&nodes).unwrap();
        assert_eq!(
            toks,
            vec!["<ja:ハ>", "<ja:シ>", "<ja:↓>", "<ja:オ>", "<ja:/>"]
        );
    }
}

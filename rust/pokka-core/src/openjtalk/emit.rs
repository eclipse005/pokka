//! Pure-Rust mora-to-`<ja:...>` emission matching `jpcommon` label phoneme generation and
//! `pokka/frontend/cjk.py` `fullcontext_tokens` (long vowels -> repeated vowel moras, `ッ`/`ン`,
//! `<ja:↓>` at accent nucleus when not phrase-final, `<ja:/>` at accent phrase end).

use std::collections::HashMap;
use std::sync::OnceLock;

use super::node::NjdNode;
use super::tables::{JPCOMMON_MORA_LIST, JPCOMMON_UNVOICE_LIST};

fn mora_map() -> &'static HashMap<String, String> {
    static MAP: OnceLock<HashMap<String, String>> = OnceLock::new();
    MAP.get_or_init(|| {
        // Exact port of pokka/frontend/cjk.py _MORA construction.
        let rows: [(&str, [&str; 5]); 23] = [
            ("", ["ア", "イ", "ウ", "エ", "オ"]),
            ("k", ["カ", "キ", "ク", "ケ", "コ"]),
            ("g", ["ガ", "ギ", "グ", "ゲ", "ゴ"]),
            ("s", ["サ", "スィ", "ス", "セ", "ソ"]),
            ("z", ["ザ", "ズィ", "ズ", "ゼ", "ゾ"]),
            ("t", ["タ", "ティ", "トゥ", "テ", "ト"]),
            ("d", ["ダ", "ディ", "ドゥ", "デ", "ド"]),
            ("n", ["ナ", "ニ", "ヌ", "ネ", "ノ"]),
            ("h", ["ハ", "ヒ", "フ", "ヘ", "ホ"]),
            ("b", ["バ", "ビ", "ブ", "ベ", "ボ"]),
            ("p", ["パ", "ピ", "プ", "ペ", "ポ"]),
            ("m", ["マ", "ミ", "ム", "メ", "モ"]),
            ("r", ["ラ", "リ", "ル", "レ", "ロ"]),
            ("y", ["ヤ", "イ", "ユ", "イェ", "ヨ"]),
            ("w", ["ワ", "ウィ", "ウ", "ウェ", "ウォ"]),
            ("f", ["ファ", "フィ", "フ", "フェ", "フォ"]),
            ("v", ["ヴァ", "ヴィ", "ヴ", "ヴェ", "ヴォ"]),
            ("ts", ["ツァ", "ツィ", "ツ", "ツェ", "ツォ"]),
            ("sh", ["シャ", "シ", "シュ", "シェ", "ショ"]),
            ("ch", ["チャ", "チ", "チュ", "チェ", "チョ"]),
            ("j", ["ジャ", "ジ", "ジュ", "ジェ", "ジョ"]),
            ("kw", ["クヮ", "クィ", "ク", "クェ", "クォ"]),
            ("gw", ["グヮ", "グィ", "グ", "グェ", "グォ"]),
        ];
        let mut map = HashMap::new();
        for (c, kana) in rows {
            for (v, k) in "aiueo".chars().zip(kana) {
                map.insert(format!("{c}{v}"), k.to_string());
            }
        }
        let bases: Vec<char> = "キギテデニヒビピミリフヴ".chars().collect();
        for (c, base) in "kgtdnhbpmrfv".chars().zip(bases) {
            map.insert(format!("{c}yi"), base.to_string());
            for (v, small) in "aueo".chars().zip("ャュェョ".chars()) {
                map.insert(format!("{c}y{v}"), format!("{base}{small}"));
            }
        }
        map.insert("N".into(), "ン".into());
        map.insert("cl".into(), "ッ".into());
        map
    })
}

struct Phoneme {
    phone: String,
    mora_idx: usize, // index into moras (usize::MAX for pau)
}

struct MoraRec {
    word_id: usize,
}

struct AccentPhrase {
    accent: i32,
    mora_indices: Vec<usize>,
}

fn unvoice_phone(p: &str) -> String {
    for &(k, v) in &JPCOMMON_UNVOICE_LIST {
        if k == p {
            return v.to_string();
        }
    }
    p.to_string()
}

pub fn fullcontext_tokens(nodes: &[NjdNode]) -> Result<Vec<String>, String> {
    let mut phonemes: Vec<Phoneme> = Vec::new();
    let mut moras: Vec<MoraRec> = Vec::new();
    let mut aps: Vec<AccentPhrase> = Vec::new();
    let mut short_pause_flag = false;
    let mut words_count = 0usize;
    let mut word_to_ap: Vec<usize> = Vec::new();
    let mut active_word_id: Option<usize> = None;

    let insert_pause = |phonemes: &mut Vec<Phoneme>, flag: &mut bool| {
        if *flag {
            if let Some(last) = phonemes.last() {
                if last.phone != "pau" {
                    phonemes.push(Phoneme { phone: "pau".into(), mora_idx: usize::MAX });
                }
            }
            *flag = false;
        }
    };

    for node in nodes {
        let mut pron = node.pron.as_str();
        if pron.is_empty() || node.pos_group3 == "数の区切り" {
            pron = "";
        }
        if pron == "、" || pron == "？" {
            short_pause_flag = true;
            continue;
        }
        if pron.is_empty() {
            continue;
        }

        let pb = pron.as_bytes();
        let mut pos = 0usize;
        let mut route_c_moras = 0usize;
        let mut last_phoneme_of_word: Option<usize> = phonemes.len().checked_sub(1);

        while pos < pb.len() {
            let rem = &pb[pos..];
            if rem.starts_with("ー".as_bytes()) {
                if !phonemes.is_empty() && !short_pause_flag {
                    let prev_phone = phonemes.last().map(|p| p.phone.clone()).unwrap_or_default();
                    insert_pause(&mut phonemes, &mut short_pause_flag);
                    let m_idx = moras.len();
                    moras.push(MoraRec { word_id: active_word_id.unwrap_or(0) });
                    phonemes.push(Phoneme { phone: prev_phone, mora_idx: m_idx });
                    last_phoneme_of_word = phonemes.len().checked_sub(1);
                }
                pos += "ー".len();
                continue;
            }
            if rem.starts_with("’".as_bytes()) {
                if let Some(li) = last_phoneme_of_word {
                    if li < phonemes.len() {
                        let unv = unvoice_phone(&phonemes[li].phone);
                        phonemes[li].phone = unv;
                    }
                }
                pos += "’".len();
                continue;
            }
            // Normal kana mora lookup (table is longest-first).
            let mut found: Option<(usize, &str, &str, Option<&str>)> = None;
            for &(kana, c, v) in &JPCOMMON_MORA_LIST {
                if rem.starts_with(kana.as_bytes()) {
                    found = Some((kana.len(), c, kana, v));
                    break;
                }
            }
            let Some((n, c, _kana, v)) = found else {
                // route_D: unknown pronunciation fragment -> stop parsing this node's pron.
                break;
            };
            if route_c_moras == 0 {
                active_word_id = Some(words_count);
                words_count += 1;
                word_to_ap.push(0);
            }
            insert_pause(&mut phonemes, &mut short_pause_flag);
            let m_idx = moras.len();
            moras.push(MoraRec { word_id: active_word_id.unwrap_or(0) });
            phonemes.push(Phoneme { phone: c.to_string(), mora_idx: m_idx });
            if let Some(vs) = v {
                phonemes.push(Phoneme { phone: vs.to_string(), mora_idx: m_idx });
            }
            route_c_moras += 1;
            last_phoneme_of_word = phonemes.len().checked_sub(1);
            pos += n;
        }

        if route_c_moras == 0 {
            continue;
        }
        let Some(wid) = active_word_id else { continue };
        let ap_idx = if wid == 0 || node.chain_flag != 1 || aps.is_empty() {
            let idx = aps.len();
            aps.push(AccentPhrase { accent: node.acc, mora_indices: Vec::new() });
            idx
        } else {
            aps.len() - 1
        };
        word_to_ap[wid] = ap_idx;
    }

    // Collect moras into their accent phrases in global mora-chain order.
    for (mi, m) in moras.iter().enumerate() {
        if let Some(&ap_idx) = word_to_ap.get(m.word_id) {
            if let Some(ap) = aps.get_mut(ap_idx) {
                ap.mora_indices.push(mi);
            }
        }
    }

    // Precompute per-mora (position_in_ap_1based, phrase_mora_count, accent_nucleus).
    let mut mora_info: Vec<(i32, i32, i32)> = vec![(1, 1, 1); moras.len()];
    for ap in &aps {
        let count = ap.mora_indices.len() as i32;
        let nucleus = if ap.accent == 0 { count } else { ap.accent };
        for (idx0, &mi) in ap.mora_indices.iter().enumerate() {
            let a1 = (idx0 + 1) as i32;
            let a2 = count - a1 + 1;
            mora_info[mi] = (a1, a2, nucleus);
        }
    }

    let vocab = mora_map();
    let mut out: Vec<String> = Vec::new();
    let mut consonant = String::new();

    for p in &phonemes {
        let phone = p.phone.as_str();
        if phone == "sil" || phone == "pau" {
            consonant.clear();
            continue;
        }
        let lower = phone.to_ascii_lowercase();
        let is_vowel = matches!(lower.as_str(), "a" | "i" | "u" | "e" | "o");
        if !is_vowel && phone != "N" && phone != "cl" {
            consonant = phone.to_string();
            continue;
        }
        let vpart = if phone == "N" { "N".to_string() } else { lower };
        let key = format!("{consonant}{vpart}");
        consonant.clear();
        let Some(kana_str) = vocab.get(&key) else {
            return Err(format!("unmapped OpenJTalk mora key '{key}'"));
        };
        for ch in kana_str.chars() {
            out.push(format!("<ja:{ch}>"));
        }
        if let Some(&(a1, a2, nucleus)) = mora_info.get(p.mora_idx) {
            if a2 == 1 {
                out.push("<ja:/>".into());
            } else if a1 == nucleus {
                out.push("<ja:↓>".into());
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mora_table_covers_cjk_mora() {
        let m = mora_map();
        assert_eq!(m.get("kyo").map(String::as_str), Some("キョ"));
        assert_eq!(m.get("N").map(String::as_str), Some("ン"));
        assert_eq!(m.get("cl").map(String::as_str), Some("ッ"));
        assert_eq!(m.get("vu").map(String::as_str), Some("ヴ"));
    }

    #[test]
    fn long_vowel_becomes_repeated_vowel() {
        // コーヒー with acc=3 -> コ オ ヒ ↓ イ
        let n = NjdNode { pron: "コーヒー".into(), acc: 3, ..Default::default() };
        let t = fullcontext_tokens(&[n]).unwrap();
        assert_eq!(t, vec!["<ja:コ>", "<ja:オ>", "<ja:ヒ>", "<ja:↓>", "<ja:イ>", "<ja:/>"]);
    }
}

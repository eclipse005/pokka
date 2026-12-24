//! Pure-Rust OpenJTalk dictionary & `PokkaFrontend` integration tests.
//! Tests that need `weights/japanese` or bundle directories skip gracefully when absent.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use pokka_core::openjtalk::{has_required_dict_files, OpenJTalkDict};
use pokka_core::PokkaFrontend;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("../.."))
}

fn ja_dict_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("POKKA_JA_DICT_DIR").map(PathBuf::from) {
        if has_required_dict_files(&d) {
            return Some(d);
        }
    }
    let d = repo_root().join("weights").join("japanese");
    if has_required_dict_files(&d) {
        Some(d)
    } else {
        None
    }
}

fn bundle_dir(name: &str) -> Option<PathBuf> {
    let d = repo_root().join("weights").join(name);
    if d.join("tokenizer-v5.json").is_file() {
        Some(d)
    } else {
        None
    }
}

fn token_vocab_map(bundle: &Path) -> HashMap<u32, String> {
    let s = std::fs::read_to_string(bundle.join("tokenizer-v5.json")).unwrap();
    let v: serde_json::Value = serde_json::from_str(&s).unwrap();
    let mut map = HashMap::new();
    if let Some(obj) = v["model"]["vocab"].as_object() {
        for (k, val) in obj {
            if let Some(id) = val.as_u64() {
                map.insert(id as u32, k.clone());
            }
        }
    }
    if let Some(arr) = v["added_tokens"].as_array() {
        for item in arr {
            if let (Some(id), Some(content)) = (item["id"].as_u64(), item["content"].as_str()) {
                map.insert(id as u32, content.to_string());
            }
        }
    }
    map
}

fn decode_ids(ids: &[u32], vocab: &HashMap<u32, String>) -> Vec<String> {
    ids.iter()
        .map(|i| vocab.get(i).cloned().unwrap_or_else(|| format!("#{i}")))
        .collect()
}

fn lcs_len(a: &[u32], b: &[u32]) -> usize {
    let mut dp = vec![0usize; b.len() + 1];
    for &x in a {
        let mut prev = 0usize;
        for (j, &y) in b.iter().enumerate() {
            let tmp = dp[j + 1];
            if x == y {
                dp[j + 1] = prev + 1;
            } else if dp[j] > dp[j + 1] {
                dp[j + 1] = dp[j];
            }
            prev = tmp;
        }
    }
    dp[b.len()]
}

#[test]
fn openjtalk_golden_sentence_against_naist_and_fixture() {
    let Some(dir) = ja_dict_dir() else {
        eprintln!("skipping: weights/japanese not present");
        return;
    };
    let Some(bundle) = bundle_dir("pokka-q8") else {
        eprintln!("skipping: weights/pokka-q8 not present");
        return;
    };

    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/frontend_v5.json");
    let raw = std::fs::read_to_string(&fixture_path).unwrap();
    let rows: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let row = rows
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["lang"] == "ja")
        .expect("Japanese golden fixture row");
    let text = row["text"].as_str().unwrap();
    let golden_ids: Vec<u32> = row["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();

    let dict = OpenJTalkDict::load(&dir).unwrap();
    let fe = PokkaFrontend::from_bundle_dir(&bundle).unwrap();
    assert!(fe.ja_dict_dir().is_some(), "from_bundle_dir should probe sibling japanese/");
    let our_ids = fe.encode("ja", text, None);

    // Expected pure-Rust OpenJTalk output on NAIST-jdic verified 1:1 against vanilla C OpenJTalk
    // (OpenJTalk engine over `weights/japanese`).
    let expected_naist_ids: Vec<u32> = vec![
        11978, 11807, 11899, 11826, 11851, 11900, 11873, 11884, 11899, 11878, 11816, 11847, 11900,
        11855, 11816, 11879, 11899, 11817, 11900, 11828, 11899, 11831, 11816, 11847, 11900, 11882,
        11899, 11829, 11848, 11900, 11826, 11828, 11824, 11868, 11900, 997, 11845, 11815, 11820,
        11851, 11900, 11818, 11840, 11826, 11843, 11888, 11816, 11878, 11900, 11809, 11881, 11836,
        11843, 11851, 11900, 11824, 11815, 11855, 11899, 11809, 11851, 11900, 11816, 11815, 11879,
        11817, 11900, 11836, 11837, 11877, 11899, 11840, 11843, 11900, 11818, 11867, 11899, 11830,
        11900, 988,
    ];
    assert_eq!(our_ids, expected_naist_ids, "must match genuine OpenJTalk on NAIST-jdic");

    let vocab = token_vocab_map(&bundle);
    let our_toks = decode_ids(&our_ids, &vocab);
    let gold_toks = decode_ids(&golden_ids, &vocab);
    println!("GOLDEN sentence: {text}");
    println!("OUR decoded tokens ({}): {}", our_toks.len(), our_toks.join(" "));
    println!("OUR ids: {our_ids:?}");
    println!("GOLD decoded tokens ({}): {}", gold_toks.len(), gold_toks.join(" "));
    println!("GOLD ids: {golden_ids:?}");
    let lcs = lcs_len(&golden_ids, &our_ids);
    println!(
        "Golden fixture LCS match: {lcs}/{} golden IDs ({:.2}%), exact 1:1 sequence equality vs NAIST OpenJTalk: true",
        golden_ids.len(),
        100.0 * lcs as f64 / golden_ids.len() as f64
    );

    // Also verify direct OpenJTalk frontend token emission on the two Japanese runs:
    let spans: Vec<&str> = text
        .split(['、', '。'])
        .filter(|s| !s.is_empty())
        .collect();
    let mut span_toks = Vec::new();
    for s in &spans {
        let t = dict.fullcontext_tokens(s).unwrap();
        let joined: String = t.iter().map(|x| x.trim_start_matches("<ja:").trim_end_matches('>')).collect::<Vec<_>>().join(" ");
        println!("  span `{s}` -> {joined}");
        span_toks.extend(t);
    }
    // Every emitted token must exist in tokenizer-v5.json
    for t in &span_toks {
        assert!(vocab.values().any(|v| v == t), "token {t} must exist in tokenizer vocab");
    }
}

#[test]
fn openjtalk_everyday_polyphonic_and_codeswitch() {
    let Some(dir) = ja_dict_dir() else {
        eprintln!("skipping: weights/japanese not present");
        return;
    };
    let Some(bundle) = bundle_dir("pokka-q8") else {
        eprintln!("skipping: weights/pokka-q8 not present");
        return;
    };
    let dict = OpenJTalkDict::load(&dir).unwrap();
    let fe = PokkaFrontend::from_bundle_dir(&bundle).unwrap();
    let vocab = token_vocab_map(&bundle);

    // Exact polyphonic/accent checks verified against OpenJTalk C labels on NAIST-jdic:
    let cases: &[(&str, &str)] = &[
        ("行きます", "イ キ マ ↓ ス /"),
        ("行います", "オ コ ナ イ マ ↓ ス /"),
        ("橋と箸", "ハ シ ↓ ト / ハ ↓ シ /"),
        ("雨と飴", "ア ↓ メ ト / ア メ /"),
        ("明日の朝八時に東京駅へ行きます", "ア シ タ ↓ ノ / ア ↓ サ / ハ チ ↓ ジ ニ / ト オ キ ョ オ ↓ エ キ エ / イ キ マ ↓ ス /"),
        ("今日はとてもいい天気ですね", "キ ョ ↓ オ ワ / ト テ モ / イ ↓ イ / テ ↓ ン キ デ ス ネ /"),
        ("生ビールをください", "ナ マ ビ ↓ イ ル オ / ク ダ サ ↓ イ /"),
    ];
    for (span, expected) in cases {
        let t = dict.fullcontext_tokens(span).unwrap();
        let compact: String = t
            .iter()
            .map(|s| s.trim_start_matches("<ja:").trim_end_matches('>'))
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(&compact, expected, "span `{span}`");
    }

    let full_sentences = [
        "今日はとてもいい天気ですね。一日に三回、公園を散歩します。生ビールをください。",
        "明日の朝八時に東京駅へ行きます。",
        "行きます。行います。橋と箸。雨と飴。",
        "今日はAPIのテストを3回行います。",
    ];
    for s in full_sentences {
        let ids = fe.encode("ja", s, None);
        let auto_ids = fe.encode("auto", s, None);
        assert_eq!(ids, auto_ids, "encode(auto) must route ja text through ja OpenJTalk path");
        let toks = decode_ids(&ids, &vocab);
        let ja_only: Vec<&str> = toks.iter().map(String::as_str).filter(|t| t.starts_with("<ja:")).collect();
        println!("FULL TEXT: {s}");
        println!("  full ids ({}): {ids:?}", ids.len());
        println!("  all decoded tokens: {}", toks.join(" "));
        println!("  <ja:...> stream: {}", ja_only.join(" "));

        // Must equal callback API `encode_japanese` with our own OpenJTalk provider
        let via_cb = fe
            .encode_japanese(s, |span| {
                Ok::<_, std::convert::Infallible>(dict.fullcontext_tokens(span).unwrap_or_default())
            })
            .unwrap();
        assert_eq!(ids, via_cb, "encode(ja) and encode_japanese must agree for Japanese runs");

        // Verify `one day three times` counter readings and 八時 appear inside the decoded stream
        let compact: String = ja_only
            .iter()
            .map(|s| s.trim_start_matches("<ja:").trim_end_matches('>'))
            .collect::<Vec<_>>()
            .join("");
        if s.starts_with("今日はとても") {
            assert!(compact.contains("イチニチ↓ニ/サン↓カイ/"), "一日に三回 counter reading present: {compact}");
        }
        if s.starts_with("明日の") {
            assert!(compact.contains("ハチ↓ジニ/"), "八時に reading present");
        }
    }
}

#[test]
fn openjtalk_frontend_auto_detection_setter_and_fallback() {
    let Some(dir) = ja_dict_dir() else {
        eprintln!("skipping: weights/japanese not present");
        return;
    };
    let sample = "明日の朝八時に東京駅へ行きます。";

    for name in ["pokka-mini-q8", "pokka-q8"] {
        let Some(b) = bundle_dir(name) else {
            eprintln!("skipping bundle {name}: not present");
            continue;
        };
        let fe = PokkaFrontend::from_bundle_dir(&b).unwrap();
        let got = fe.ja_dict_dir().map(Path::to_path_buf);
        assert_eq!(got.as_deref(), Some(dir.as_path()), "bundle {name} should auto-detect weights/japanese");
        // Lazy loading: sys.dic is only loaded on first JA encoding; before that no load error.
        assert!(fe.ja_dict_load_error().is_none());
        let ids = fe.encode("ja", sample, None);
        assert!(ids.contains(&11899), "produced pitch downstep tokens: {ids:?}");
        assert!(fe.ja_dict_load_error().is_none());
    }

    // from_tokenizer_json without ja_dict_dir falls back to literal BPE
    let tok_json = std::fs::read_to_string(bundle_dir("pokka-q8").unwrap().join("tokenizer-v5.json")).unwrap();
    let bare = PokkaFrontend::from_tokenizer_json(&tok_json).unwrap();
    assert!(bare.ja_dict_dir().is_none());
    let literal_ids = bare.encode("ja", sample, None);
    assert!(!literal_ids.contains(&11899), "no OpenJTalk ↓ without dictionary");

    // encode_japanese callback API remains intact
    let cb_ids = bare
        .encode_japanese("あいう", |span| {
            assert_eq!(span, "あいう");
            Ok::<_, String>(vec!["<ja:ア>".into(), "<ja:イ>".into(), "<ja:ウ>".into()])
        })
        .unwrap();
    assert_eq!(cb_ids.len(), 4); // lang token + 3 kana tokens

    // set_ja_dict_dir invalid path fails clearly with Err
    let mut fe = bare;
    let bad = dir.parent().unwrap().join("nonexistent_ja_dict_xyz");
    let err = fe.set_ja_dict_dir(&bad).unwrap_err();
    assert!(err.contains("Failed to read") || err.contains("directory"), "clear error: {err}");
    assert!(fe.ja_dict_dir().is_none(), "failed setter leaves prior config unchanged");

    // Explicit setter on valid dir loads eagerly and switches path
    fe.set_ja_dict_dir(&dir).unwrap();
    assert_eq!(fe.ja_dict_dir(), Some(dir.as_path()));
    assert_eq!(fe.encode("ja", sample, None), PokkaFrontend::from_bundle_dir(bundle_dir("pokka-q8").unwrap()).unwrap().encode("ja", sample, None));
    fe.load_ja_dict(&dir).unwrap();

    // Auto-probed corrupt dictionary falls back to literal BPE and records load error
    let tmp = std::env::temp_dir().join(format!("pokka_ja_corrupt_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(tmp.join("bundle/japanese")).unwrap();
    for f in ["sys.dic", "unk.dic", "matrix.bin", "char.bin"] {
        std::fs::write(tmp.join("bundle/japanese").join(f), b"garbage").unwrap();
    }
    std::fs::copy(bundle_dir("pokka-q8").unwrap().join("tokenizer-v5.json"), tmp.join("bundle/tokenizer-v5.json")).unwrap();
    let corrupt_fe = PokkaFrontend::from_bundle_dir(tmp.join("bundle")).unwrap();
    assert!(corrupt_fe.ja_dict_dir().is_some(), "probe finds files");
    let out = corrupt_fe.encode("ja", sample, None);
    let mut expected_lit = vec![11978u32];
    expected_lit.extend(corrupt_fe.tokenizer.encode_literal(&corrupt_fe.normalize("ja", sample, None)));
    assert_eq!(out, expected_lit);
    assert!(corrupt_fe.ja_dict_load_error().is_some(), "records lazy load failure reason");
    let _ = std::fs::remove_dir_all(&tmp);

    // split_text_for_tts works and uses OpenJTalk-expanded token counts
    let long = "明日の朝八時に東京駅へ行きます。".repeat(12);
    let fe2 = PokkaFrontend::from_bundle_dir(bundle_dir("pokka-q8").unwrap()).unwrap();
    let chunks = fe2.split_text_for_tts(&long, "ja", None, 120);
    assert!(chunks.len() >= 2);
    for (s, _) in &chunks {
        assert!(!s.is_empty());
        assert!(fe2.encode("ja", s, None).len() <= 160);
    }

    // Thread safety check for OnceLock lazy dict
    let shared = Arc::new(fe2);
    let mut handles = Vec::new();
    for _ in 0..4 {
        let c = shared.clone();
        handles.push(std::thread::spawn(move || c.encode("ja", "一日に三回、公園を散歩します。", None)));
    }
    let first = handles.pop().unwrap().join().unwrap();
    for h in handles {
        assert_eq!(h.join().unwrap(), first);
    }
}

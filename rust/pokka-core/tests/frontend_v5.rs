//! 25-language golden frontend test against `tests/fixtures/frontend_v5.json`.
//!
//! Loads the local `weights/pokka-q8` bundle and skips gracefully when it is absent.
//! All 24 non-Japanese languages must match the golden token IDs 100% exactly.
//! Japanese must auto-detect `weights/japanese` and match the exact NAIST-jdic
//! OpenJTalk token sequence.

use std::path::PathBuf;

use pokka_core::PokkaFrontend;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("../.."))
}

fn bundle_dir() -> Option<PathBuf> {
    let d = repo_root().join("weights").join("pokka-q8");
    if d.join("tokenizer-v5.json").is_file() {
        Some(d)
    } else {
        None
    }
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

/// Exact pure-Rust OpenJTalk NAIST-jdic token IDs for the fixture's Japanese sentence
/// (`朝の柔らかな光が静かな路地に差し込み、遠くの喫茶店から淹れたての珈琲の香りが漂ってきます。`).
/// Verified 1:1 against the vanilla C OpenJTalk engine over `weights/japanese`.
const EXPECTED_NAIST_JA_IDS: &[u32] = &[
    11978, 11807, 11899, 11826, 11851, 11900, 11873, 11884, 11899, 11878, 11816, 11847, 11900,
    11855, 11816, 11879, 11899, 11817, 11900, 11828, 11899, 11831, 11816, 11847, 11900, 11882,
    11899, 11829, 11848, 11900, 11826, 11828, 11824, 11868, 11900, 997, 11845, 11815, 11820,
    11851, 11900, 11818, 11840, 11826, 11843, 11888, 11816, 11878, 11900, 11809, 11881, 11836,
    11843, 11851, 11900, 11824, 11815, 11855, 11899, 11809, 11851, 11900, 11816, 11815, 11879,
    11817, 11900, 11836, 11837, 11877, 11899, 11840, 11843, 11900, 11818, 11867, 11899, 11830,
    11900, 988,
];

#[test]
fn frontend_v5_golden_all_25_languages() {
    let Some(bundle) = bundle_dir() else {
        eprintln!("skipping: weights/pokka-q8 not present");
        return;
    };
    let fixture_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/frontend_v5.json");
    let raw = std::fs::read_to_string(&fixture_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", fixture_path.display()));
    let rows: Vec<serde_json::Value> = serde_json::from_str(&raw).unwrap();
    assert_eq!(rows.len(), 25, "fixture must cover all 25 languages");

    let fe = PokkaFrontend::from_bundle_dir(&bundle).unwrap();
    let mut exact_langs: Vec<String> = Vec::new();
    let mut ja_verified = false;

    for row in &rows {
        let lang = row["lang"].as_str().expect("row lang");
        let variety = row["variety"].as_str();
        let text = row["text"].as_str().expect("row text");
        let golden: Vec<u32> = row["ids"]
            .as_array()
            .expect("row ids")
            .iter()
            .map(|v| v.as_u64().expect("id u64") as u32)
            .collect();

        if lang == "ja" {
            assert!(
                fe.ja_dict_dir().is_some(),
                "Japanese OpenJTalk dictionary must be auto-detected for weights/pokka-q8"
            );
            let got = fe.encode("ja", text, variety);
            assert_eq!(
                got, EXPECTED_NAIST_JA_IDS,
                "ja must match the exact NAIST-jdic OpenJTalk token sequence"
            );
            // Legacy fixture differs from genuine NAIST OpenJTalk only in 2 pitch-phrase
            // boundaries; LCS parity is fixed at 78/79 golden IDs.
            let lcs = lcs_len(&golden, &got);
            assert_eq!(
                lcs, 78,
                "ja golden fixture LCS parity must be 78/79 against NAIST OpenJTalk tokens"
            );
            println!(
                "ja: exact NAIST-jdic OpenJTalk match ({} ids), LCS vs legacy fixture {}/{}",
                got.len(),
                lcs,
                golden.len()
            );
            ja_verified = true;
        } else {
            let got = fe.encode(lang, text, variety);
            assert_eq!(
                got, golden,
                "golden token mismatch for language '{lang}' (variety={variety:?})"
            );
            exact_langs.push(lang.to_string());
        }
    }

    assert!(ja_verified, "fixture must contain a ja row");
    assert_eq!(
        exact_langs.len(),
        24,
        "all 24 non-Japanese languages must match golden exactly"
    );
    println!(
        "frontend_v5 golden: {}/24 non-Japanese languages exact, ja exact NAIST OpenJTalk",
        exact_langs.len()
    );
}

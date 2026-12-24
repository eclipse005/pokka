//! Pure-Rust port of OpenJTalk `njd_set_unvoiced_vowel.c`.
//! Adds `’` unvoice markers to node `pron` fields (unvoiced phones still map to the same kana mora).

use super::node::NjdNode;
use super::tables::{
    NJD_SET_UNVOICED_VOWEL_CANDIDATE_LIST1 as CAND1,
    NJD_SET_UNVOICED_VOWEL_CANDIDATE_LIST2 as CAND2,
    NJD_SET_UNVOICED_VOWEL_CANDIDATE_LIST3 as CAND3,
    NJD_SET_UNVOICED_VOWEL_NEXT_MORA_LIST1 as NEXT1,
    NJD_SET_UNVOICED_VOWEL_NEXT_MORA_LIST2 as NEXT2,
    NJD_SET_UNVOICED_VOWEL_NEXT_MORA_LIST3 as NEXT3,
    NJD_SET_UNVOICED_VOWEL_MORA_LIST as MORA_LIST,
};

struct MoraInfo {
    mora: Option<String>,
    nlink: usize,
    flag: i32,
    size: usize,
}

fn starts_with_at(s: &[u8], pos: usize, pat: &str) -> bool {
    pos <= s.len() && s[pos..].starts_with(pat.as_bytes())
}

fn get_mora_information(
    nodes: &[NjdNode],
    start_node: usize,
    index: usize,
    midx: &mut i32,
    atype: &mut i32,
) -> MoraInfo {
    let mut ni = start_node;
    let mut idx = index;
    loop {
        if ni >= nodes.len() {
            return MoraInfo { mora: None, nlink: 0, flag: -1, size: 0 };
        }
        let sb = nodes[ni].pron.as_bytes();
        let len = sb.len();
        if idx >= len {
            idx -= len;
            ni += 1;
            continue;
        }

        if idx == 0 && nodes[ni].chain_flag != 1 {
            *midx = 0;
            *atype = nodes[ni].acc;
        }

        if nodes[ni].pron == "、" {
            return MoraInfo { mora: Some("、".into()), nlink: ni, flag: 0, size: "、".len() };
        }
        if nodes[ni].pron == "？" {
            return MoraInfo { mora: Some("？".into()), nlink: ni, flag: 0, size: "？".len() };
        }

        for &m in &MORA_LIST {
            if starts_with_at(sb, idx, m) {
                let mut size = m.len();
                let mut flag = -1i32;
                if starts_with_at(sb, idx + size, "’") {
                    flag = 1;
                    size += "’".len();
                }
                return MoraInfo { mora: Some(m.to_string()), nlink: ni, flag, size };
            }
        }
        return MoraInfo { mora: None, nlink: ni, flag: -1, size: 0 };
    }
}

fn apply_unvoice_rule(current: &str, next: Option<&str>) -> i32 {
    let Some(next) = next else { return 0 };
    let tables: [(&[&str], &[&str]); 3] = [
        (&CAND1, &NEXT1),
        (&CAND2, &NEXT2),
        (&CAND3, &NEXT3),
    ];
    for (cands, nexts) in tables {
        if cands.contains(&current) {
            for n in nexts {
                if next.starts_with(n) {
                    return 1;
                }
            }
            return 0;
        }
    }
    -1
}

pub fn njd_set_unvoiced_vowel(nodes: &mut [NjdNode]) {
    let mut mora1: Option<String> = None;
    let mut mora2: Option<String> = None;
    let mut mora3: Option<String> = None;
    let (mut nlink1, mut nlink2, mut nlink3) = (0usize, 0usize, 0usize);
    let (mut size1, mut size2, mut size3) = (0usize, 0usize, 0usize);
    let (mut flag1, mut flag2, mut flag3) = (-1i32, -1i32, -1i32);
    let (mut midx1, mut midx2, mut midx3) = (0i32, 1i32, 2i32);
    let (mut atype1, mut atype2, mut atype3) = (0i32, 0i32, 0i32);

    for ni in 0..nodes.len() {
        let mut buff = String::new();
        let len = nodes[ni].pron.len();
        let mut index = 0usize;

        while index < len {
            if mora1.is_none() {
                let r = get_mora_information(nodes, ni, index, &mut midx1, &mut atype1);
                mora1 = r.mora;
                nlink1 = r.nlink;
                flag1 = r.flag;
                size1 = r.size;
            }
            if mora1.is_none() {
                return;
            }
            if mora2.is_none() {
                midx2 = midx1 + 1;
                atype2 = atype1;
                let r = get_mora_information(nodes, ni, index + size1, &mut midx2, &mut atype2);
                mora2 = r.mora;
                nlink2 = r.nlink;
                flag2 = r.flag;
                size2 = r.size;
            }
            if mora3.is_none() {
                midx3 = midx2 + 1;
                atype3 = atype2;
                let r = get_mora_information(nodes, ni, index + size1 + size2, &mut midx3, &mut atype3);
                mora3 = r.mora;
                nlink3 = r.nlink;
                flag3 = r.flag;
                size3 = r.size;
            }

            // Rule 1: look-ahead for 'masu' and 'desu'
            if mora2.is_some()
                && mora3.is_some()
                && nlink1 == nlink2
                && nlink2 != nlink3
                && matches!(mora1.as_deref(), Some("マ") | Some("デ"))
                && mora2.as_deref() == Some("ス")
                && matches!(nodes[nlink2].pos.as_str(), "動詞" | "助動詞" | "感動詞")
            {
                let np = nodes[nlink3].pron.as_str();
                flag2 = if np == "？" || np == "ー" { 0 } else { 1 };
            }

            // Rule 2: look-ahead for 'shi'
            if flag1 != 1
                && flag2 == -1
                && flag3 != 1
                && mora2.is_some()
                && nodes[nlink2].pron == "シ"
                && matches!(nodes[nlink2].pos.as_str(), "動詞" | "助動詞" | "助詞")
            {
                flag2 = if atype2 == midx2 + 1 {
                    0
                } else {
                    apply_unvoice_rule(mora2.as_deref().unwrap_or(""), mora3.as_deref())
                };
                if flag2 == 1 {
                    if flag1 == -1 {
                        flag1 = 0;
                    }
                    if flag3 == -1 {
                        flag3 = 0;
                    }
                }
            }

            // Estimate unvoice
            if flag1 == -1 {
                if nodes[nlink1].pos == "フィラー" || flag2 == 1 || atype1 == midx1 + 1 {
                    flag1 = 0;
                } else {
                    flag1 = apply_unvoice_rule(mora1.as_deref().unwrap_or(""), mora2.as_deref());
                }
            }
            if flag1 == 1 && flag2 == -1 {
                flag2 = 0;
            }

            if let Some(ref m) = mora1 {
                buff.push_str(m);
            }
            if flag1 == 1 {
                buff.push('’');
            }
            index += size1;

            mora1 = mora2;
            nlink1 = nlink2;
            size1 = size2;
            flag1 = flag2;
            midx1 = midx2;
            atype1 = atype2;

            mora2 = mora3;
            nlink2 = nlink3;
            size2 = size3;
            flag2 = flag3;
            midx2 = midx3;
            atype2 = atype3;

            mora3 = None;
            nlink3 = 0;
            size3 = 0;
            flag3 = -1;
            midx3 = 0;
            atype3 = 0;
        }

        nodes[ni].pron = buff;
    }
}

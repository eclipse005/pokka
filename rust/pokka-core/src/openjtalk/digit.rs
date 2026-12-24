//! Pure-Rust port of OpenJTalk `njd_set_digit.c` (OpenJTalk 1.11 digit and counter rules).

use super::node::NjdNode;
use super::pronunciation::remove_silent_nodes;
use super::tables::{
    NJD_SET_DIGIT_COMMA, NJD_SET_DIGIT_FIVE, NJD_SET_DIGIT_FIVE_AFTER_DP, NJD_SET_DIGIT_FIVE_BEFORE_DP,
    NJD_SET_DIGIT_FOUR, NJD_SET_DIGIT_HAIHUN1, NJD_SET_DIGIT_HAIHUN2, NJD_SET_DIGIT_HAIHUN3,
    NJD_SET_DIGIT_HAIHUN4, NJD_SET_DIGIT_HAIHUN5, NJD_SET_DIGIT_JUYOKKA, NJD_SET_DIGIT_JUYOKKAKAN,
    NJD_SET_DIGIT_NIJU, NJD_SET_DIGIT_NIN, NJD_SET_DIGIT_NICHI, NJD_SET_DIGIT_NICHIKAN,
    NJD_SET_DIGIT_ONE, NJD_SET_DIGIT_SIX, NJD_SET_DIGIT_TEN, NJD_SET_DIGIT_TEN1, NJD_SET_DIGIT_TEN2,
    NJD_SET_DIGIT_TEN_FEATURE, NJD_SET_DIGIT_TSUITACHI, NJD_SET_DIGIT_TWO, NJD_SET_DIGIT_TWO_AFTER_DP,
    NJD_SET_DIGIT_TWO_BEFORE_DP, NJD_SET_DIGIT_ZERO1, NJD_SET_DIGIT_ZERO2,
    NJD_SET_DIGIT_ZERO_AFTER_DP, NJD_SET_DIGIT_ZERO_BEFORE_DP, NJD_SET_DITIT_HATSUKA,
    NJD_SET_DITIT_YOKKA, NJD_SET_DIGIT_HATSUKAKAN, NJD_SET_DIGIT_YOKKAKAN,
    NJD_SET_DIGIT_RULE_CONV_TABLE1B as CT1B, NJD_SET_DIGIT_RULE_CONV_TABLE1C1 as CT1C1,
    NJD_SET_DIGIT_RULE_CONV_TABLE1C2 as CT1C2, NJD_SET_DIGIT_RULE_CONV_TABLE1D as CT1D,
    NJD_SET_DIGIT_RULE_CONV_TABLE1E as CT1E, NJD_SET_DIGIT_RULE_CONV_TABLE1F as CT1F,
    NJD_SET_DIGIT_RULE_CONV_TABLE1G as CT1G, NJD_SET_DIGIT_RULE_CONV_TABLE1H as CT1H,
    NJD_SET_DIGIT_RULE_CONV_TABLE1I as CT1I, NJD_SET_DIGIT_RULE_CONV_TABLE1J as CT1J,
    NJD_SET_DIGIT_RULE_CONV_TABLE1K as CT1K, NJD_SET_DIGIT_RULE_CONV_TABLE2B as CT2B,
    NJD_SET_DIGIT_RULE_CONV_TABLE2C as CT2C, NJD_SET_DIGIT_RULE_CONV_TABLE2D as CT2D,
    NJD_SET_DIGIT_RULE_CONV_TABLE2E as CT2E, NJD_SET_DIGIT_RULE_CONV_TABLE2F as CT2F,
    NJD_SET_DIGIT_RULE_NUMERAL_LIST1 as NL1, NJD_SET_DIGIT_RULE_NUMERAL_LIST10 as NL10,
    NJD_SET_DIGIT_RULE_NUMERAL_LIST11 as NL11, NJD_SET_DIGIT_RULE_NUMERAL_LIST2 as NL2,
    NJD_SET_DIGIT_RULE_NUMERAL_LIST3 as NL3, NJD_SET_DIGIT_RULE_NUMERAL_LIST4 as NL4,
    NJD_SET_DIGIT_RULE_NUMERAL_LIST5 as NL5, NJD_SET_DIGIT_RULE_NUMERAL_LIST6 as NL6,
    NJD_SET_DIGIT_RULE_NUMERAL_LIST7 as NL7, NJD_SET_DIGIT_RULE_NUMERAL_LIST8 as NL8,
    NJD_SET_DIGIT_RULE_NUMERAL_LIST9 as NL9, NJD_SET_DIGIT_RULE_NUMERATIVE_CLASS1B as NC1B,
    NJD_SET_DIGIT_RULE_NUMERATIVE_CLASS1C1 as NC1C1, NJD_SET_DIGIT_RULE_NUMERATIVE_CLASS1C2 as NC1C2,
    NJD_SET_DIGIT_RULE_NUMERATIVE_CLASS1D as NC1D, NJD_SET_DIGIT_RULE_NUMERATIVE_CLASS1E as NC1E,
    NJD_SET_DIGIT_RULE_NUMERATIVE_CLASS1F as NC1F, NJD_SET_DIGIT_RULE_NUMERATIVE_CLASS1G as NC1G,
    NJD_SET_DIGIT_RULE_NUMERATIVE_CLASS1H as NC1H, NJD_SET_DIGIT_RULE_NUMERATIVE_CLASS1I as NC1I,
    NJD_SET_DIGIT_RULE_NUMERATIVE_CLASS1J as NC1J, NJD_SET_DIGIT_RULE_NUMERATIVE_CLASS1K as NC1K,
    NJD_SET_DIGIT_RULE_NUMERATIVE_CLASS2B as NC2B, NJD_SET_DIGIT_RULE_NUMERATIVE_CLASS2C as NC2C,
    NJD_SET_DIGIT_RULE_NUMERATIVE_CLASS2D as NC2D, NJD_SET_DIGIT_RULE_NUMERATIVE_CLASS2E as NC2E,
    NJD_SET_DIGIT_RULE_NUMERATIVE_CLASS2F as NC2F, NJD_SET_DIGIT_RULE_NUMERATIVE_CLASS3 as NC3,
    NJD_SET_DIGIT_RULE_SEMIVOICED_SOUND_SYMBOL_LIST as SEMIVOICED,
    NJD_SET_DIGIT_RULE_VOICED_SOUND_SYMBOL_LIST as VOICED, NJD_SET_DIGIT_RULE_CONV_TABLE3 as CT3,
    NJD_SET_DIGIT_RULE_CONV_TABLE4 as CT4, NJD_SET_DIGIT_RULE_CONV_TABLE5 as CT5,
    NJD_SET_DIGIT_RULE_CONV_TABLE6 as CT6,
};

#[inline]
fn is_period(s: &str) -> bool {
    s == NJD_SET_DIGIT_TEN1 || s == NJD_SET_DIGIT_TEN2
}

#[inline]
fn is_comma(s: &str) -> bool {
    s == NJD_SET_DIGIT_COMMA
}

/// `get_digit(node, convert_flag)`: returns Some(0..=9) when `pos_group1 == "数"` and surface is a numeral key.
fn get_digit(node: &mut NjdNode, convert_flag: bool) -> Option<i32> {
    if node.string == "*" || node.pos_group1 != "数" {
        return None;
    }
    for row in NL1.as_chunks::<3>().0 {
        if row[0] == node.string {
            if convert_flag {
                node.string = row[2].to_string();
                node.orig = row[2].to_string();
            }
            return row[1].parse::<i32>().ok();
        }
    }
    None
}

fn get_digit_readonly(node: &NjdNode) -> i32 {
    if node.string == "*" || node.pos_group1 != "数" {
        return -1;
    }
    for row in NL1.as_chunks::<3>().0 {
        if row[0] == node.string {
            return row[1].parse::<i32>().unwrap_or(-1);
        }
    }
    -1
}

fn get_digit_sequence_score(nodes: &[NjdNode], s: usize, end: usize) -> i32 {
    let mut score = 0i32;
    if s > 0 {
        let prev = &nodes[s - 1];
        if prev.pos_group1 == "数接続" {
            score += 2;
        }
        if prev.pos_group2 == "助数詞" || prev.pos_group1 == "副詞可能" {
            score += 1;
        }
        let bs = prev.string.as_str();
        if is_period(bs) {
            if nodes.get(s.wrapping_sub(2)).is_none_or(|n| n.pos_group1 != "数") {
                // +0
            } else {
                score -= 5;
            }
        } else if matches!(bs, x if x == NJD_SET_DIGIT_HAIHUN1 || x == NJD_SET_DIGIT_HAIHUN2 || x == NJD_SET_DIGIT_HAIHUN3 || x == NJD_SET_DIGIT_HAIHUN4 || x == NJD_SET_DIGIT_HAIHUN5) {
            score -= 2;
        } else if bs == "（" {
            if nodes.get(s.wrapping_sub(2)).is_none_or(|n| n.pos_group1 != "数") {
                // +0
            } else {
                score -= 2;
            }
        } else if bs == "）" || bs == "番号" {
            score -= 2;
        }
        if s >= 2 && nodes[s - 2].string == "番号" {
            score -= 2;
        }
    }
    if let Some(next) = nodes.get(end + 1) {
        if next.pos_group2 == "助数詞" || next.pos_group1 == "副詞可能" {
            score += 2;
        }
        let bs = next.string.as_str();
        if bs == NJD_SET_DIGIT_HAIHUN1
            || bs == NJD_SET_DIGIT_HAIHUN2
            || bs == NJD_SET_DIGIT_HAIHUN3
            || bs == NJD_SET_DIGIT_HAIHUN4
            || bs == NJD_SET_DIGIT_HAIHUN5
            || bs == "（"
            || bs == "番号"
        {
            score -= 2;
        } else if bs == "）" {
            if nodes.get(end + 2).is_none_or(|n| n.pos_group1 != "数") {
                // +0
            } else {
                score -= 2;
            }
        } else if is_period(bs) {
            score += 4;
        }
    }
    score
}

/// Convert inclusive range `start..=end_incl` non-numerically (no list length change).
fn convert_non_numerical(nodes: &mut [NjdNode], start: usize, end_excl: usize) {
    if end_excl - start <= 1 {
        return;
    }
    for (k, idx) in (start..end_excl).enumerate() {
        let s = nodes[idx].string.as_str();
        if s == NJD_SET_DIGIT_ZERO1 || s == NJD_SET_DIGIT_ZERO2 {
            nodes[idx].pron = NJD_SET_DIGIT_ZERO_AFTER_DP.into();
            nodes[idx].mora_size = 2;
        } else if s == NJD_SET_DIGIT_TWO {
            nodes[idx].pron = NJD_SET_DIGIT_TWO_AFTER_DP.into();
            nodes[idx].mora_size = 2;
        } else if s == NJD_SET_DIGIT_FIVE {
            nodes[idx].pron = NJD_SET_DIGIT_FIVE_AFTER_DP.into();
            nodes[idx].mora_size = 2;
        }
        nodes[idx].chain_rule = "*".into();
        if k % 2 == 0 {
            nodes[idx].chain_flag = 0;
        } else {
            nodes[idx].chain_flag = 1;
            if idx > 0 {
                nodes[idx - 1].acc = 3;
            }
        }
    }
}

fn new_node_from_csv(csv: &str) -> NjdNode {
    NjdNode::parse_features(csv).into_iter().next().unwrap_or_default()
}

/// Convert inclusive prefix `start .. end_excl-1` numerically; returns new absolute end_excl of prefix.
fn convert_numerical(nodes: &mut Vec<NjdNode>, start: usize, end_excl: usize) -> usize {
    let size = end_excl - start;
    if size <= 1 {
        return end_excl;
    }
    let mut index: i32 = (size % 4) as i32;
    if index == 0 {
        index = 4;
    }
    let mut place: i32 = 0;
    if size > index as usize {
        place = ((size - index as usize) / 4) as i32;
    }
    index -= 1;
    if place > 17 {
        return end_excl;
    }

    let mut cur = start;
    let mut end_cur = end_excl;
    for _ in 0..size {
        if cur >= end_cur {
            break;
        }
        let digit = get_digit_readonly(&nodes[cur]);
        let mut advance = 1usize;
        if index == 0 {
            if digit == 0 {
                nodes[cur].pron = "*".into();
                nodes[cur].acc = 0;
                nodes[cur].mora_size = 0;
            } else {
                // have = 1
            }
            let have = digit != 0;
            if have && place > 0 {
                if let Some(csv) = NL3.get(place as usize).copied() {
                    if !csv.is_empty() {
                        let nn = new_node_from_csv(csv);
                        nodes.insert(cur + 1, nn);
                        end_cur += 1;
                        advance += 1;
                    }
                }
            }
            place -= 1;
        } else if digit <= 0 {
            nodes[cur].pron = "*".into();
            nodes[cur].acc = 0;
            nodes[cur].mora_size = 0;
        } else if digit == 1 {
            if let Some(csv) = NL2.get(index as usize).copied() {
                if !csv.is_empty() {
                    nodes[cur].load_csv(csv);
                }
            }
        } else if let Some(csv) = NL2.get(index as usize).copied() {
            if !csv.is_empty() {
                let nn = new_node_from_csv(csv);
                nodes.insert(cur + 1, nn);
                end_cur += 1;
                advance += 1;
            }
        }
        index -= 1;
        if index < 0 {
            index = 3;
        }
        cur += advance;
    }
    end_cur
}

/// Recursive port of `convert_digit_sequence(njd, s, e)` on half-open `[s, end_excl)`.
/// Returns new absolute end_excl of the processed range (before untouched tail).
fn convert_digit_sequence(nodes: &mut Vec<NjdNode>, s: usize, end_excl: usize) -> usize {
    if s >= end_excl || s >= nodes.len() {
        return end_excl.min(nodes.len());
    }
    let end_excl = end_excl.min(nodes.len());
    let seg_len = end_excl - s;
    if is_comma(&nodes[s].string) || is_period(&nodes[s].string) {
        if seg_len > 1 {
            return convert_digit_sequence(nodes, s + 1, end_excl);
        }
        return end_excl;
    }

    let mut fd_rel = 0usize;
    while fd_rel < seg_len - 1 && !is_period(&nodes[s + fd_rel + 1].string) {
        fd_rel += 1;
    }
    while fd_rel > 0 && is_comma(&nodes[s + fd_rel].string) {
        fd_rel -= 1;
    }

    let mut num_comma = 0usize;
    let mut first_comma_rel: Option<usize> = None;
    let mut numerical_reading: i32 = 1;
    for (rindex, off) in (0..=fd_rel).rev().enumerate() {
        if is_comma(&nodes[s + off].string) {
            first_comma_rel = Some(off);
            num_comma += 1;
            if numerical_reading == 1 && rindex % 4 != 3 {
                numerical_reading = 0;
            }
        } else if numerical_reading == 1 && rindex % 4 == 3 {
            numerical_reading = 0;
        }
    }

    if s != s + fd_rel && get_digit_readonly(&nodes[s]) == 0 {
        numerical_reading = -1;
    }
    if numerical_reading == 1 && num_comma == 0 {
        numerical_reading = 0;
    }

    if numerical_reading == 1 {
        // Tail after the original `final_digit_before_period` node (untouched by comma removal).
        let tail_len = (end_excl - s) - (fd_rel + 1);
        // Remove commas before `fd` (exclusive of fd).
        let mut k = 0usize;
        let mut fd_cur = fd_rel;
        while k < fd_cur {
            if is_comma(&nodes[s + k].string) {
                nodes.remove(s + k);
                fd_cur -= 1;
            } else {
                k += 1;
            }
        }
        let new_next = convert_numerical(nodes, s, s + fd_cur + 1);
        if tail_len > 0 {
            let res = convert_digit_sequence(nodes, new_next, new_next + tail_len);
            return res.min(nodes.len());
        }
        new_next.min(nodes.len())
    } else {
        let final_rel = match first_comma_rel {
            Some(fc) if fc > 0 => fc - 1,
            _ => fd_rel,
        };
        let tail_len = (end_excl - s) - (final_rel + 1);
        let mut nr = numerical_reading;
        if nr == 0 {
            nr = if get_digit_sequence_score(nodes, s, s + final_rel) >= 0 { 1 } else { -1 };
        }
        let new_next = if nr == 1 {
            convert_numerical(nodes, s, s + final_rel + 1)
        } else {
            convert_non_numerical(nodes, s, s + final_rel + 1);
            s + final_rel + 1
        };
        if tail_len > 0 {
            let res = convert_digit_sequence(nodes, new_next, new_next + tail_len);
            return res.min(nodes.len());
        }
        new_next.min(nodes.len())
    }
}

fn in_class(list: &[&str], node: &NjdNode) -> bool {
    if node.string == "*" {
        return false;
    }
    list.contains(&node.string.as_str())
}

fn convert_digit_pron(list: &[&str], node: &mut NjdNode) {
    if node.string == "*" {
        return;
    }
    for row in list.as_chunks::<4>().0 {
        if row[0] == node.string {
            node.pron = row[1].to_string();
            node.acc = row[2].parse::<i32>().unwrap_or(0);
            node.mora_size = row[3].parse::<i32>().unwrap_or(0);
            return;
        }
    }
}

fn prefix_len_of(s: &str, pat: &str) -> Option<usize> {
    if s.starts_with(pat) {
        Some(pat.len())
    } else {
        None
    }
}

fn convert_numerative_pron(list: &[&str], s1: &str, n2: &mut NjdNode) {
    if s1 == "*" {
        return;
    }
    let mut kind = 0i32;
    for row in list.as_chunks::<2>().0 {
        if row[0] == s1 {
            kind = row[1].parse::<i32>().unwrap_or(0);
            break;
        }
    }
    if kind != 1 && kind != 2 {
        return;
    }
    let table = if kind == 1 { &VOICED[..] } else { &SEMIVOICED[..] };
    for row in table.as_chunks::<2>().0 {
        if let Some(n) = prefix_len_of(&n2.pron, row[0]) {
            n2.pron = format!("{}{}", row[1], &n2.pron[n..]);
            break;
        }
    }
}

pub fn njd_set_digit(nodes: &mut Vec<NjdNode>) {
    let mut s: Option<usize> = None;
    let mut find = false;
    let mut i = 0usize;

    while i < nodes.len() {
        if !find && nodes[i].pos_group1 == "数" {
            find = true;
        }
        let d = get_digit(&mut nodes[i], true).is_some();
        let is_num_sym = nodes[i].pos_group1 == "数"
            && (is_period(&nodes[i].string) || is_comma(&nodes[i].string));
        let mut seg: Option<(usize, usize)> = None;
        if d || is_num_sym {
            if s.is_none() {
                s = Some(i);
            }
            if i + 1 == nodes.len() {
                if let Some(st) = s {
                    seg = Some((st, i + 1));
                }
            }
        } else if let Some(st) = s.take() {
            seg = Some((st, i));
        }
        if let Some((st, excl)) = seg {
            let old_len = nodes.len();
            let _ = convert_digit_sequence(nodes, st, excl);
            let delta = nodes.len() as isize - old_len as isize;
            i = (i as isize + delta).max(st as isize) as usize;
            s = None;
        }
        i += 1;
    }

    if !find {
        return;
    }
    remove_silent_nodes(nodes);
    if nodes.is_empty() {
        return;
    }

    // Decimal point processing.
    let mut i = 1usize;
    while i + 1 < nodes.len() {
        if nodes[i].string != "*"
            && nodes[i - 1].string != "*"
            && is_period(&nodes[i].string)
            && nodes[i - 1].pos_group1 == "数"
            && nodes[i + 1].pos_group1 == "数"
        {
            nodes[i].load_csv(NJD_SET_DIGIT_TEN_FEATURE);
            nodes[i].chain_flag = 1;
            let ps = nodes[i - 1].string.clone();
            if ps == NJD_SET_DIGIT_ZERO1 || ps == NJD_SET_DIGIT_ZERO2 {
                nodes[i - 1].pron = NJD_SET_DIGIT_ZERO_BEFORE_DP.into();
                nodes[i - 1].mora_size = 2;
            } else if ps == NJD_SET_DIGIT_TWO {
                nodes[i - 1].pron = NJD_SET_DIGIT_TWO_BEFORE_DP.into();
                nodes[i - 1].mora_size = 2;
            } else if ps == NJD_SET_DIGIT_FIVE {
                nodes[i - 1].pron = NJD_SET_DIGIT_FIVE_BEFORE_DP.into();
                nodes[i - 1].mora_size = 2;
            } else if ps == NJD_SET_DIGIT_SIX {
                nodes[i - 1].acc = 1;
            }
            i += 1;
            while i < nodes.len() && nodes[i].pos == "名詞" {
                i += 1;
            }
            if i < nodes.len() {
                i += 1;
            }
        } else {
            i += 1;
        }
    }

    // Counter sound changes and accent phrase linking.
    for i in 1..nodes.len() {
        if nodes[i - 1].pos_group1 != "数" {
            continue;
        }
        let g2 = nodes[i].pos_group2.as_str();
        let g1 = nodes[i].pos_group1.as_str();
        if g2 != "助数詞" && g1 != "副詞可能" {
            continue;
        }
        let mut p = nodes[i - 1].clone();
        if in_class(&NC1B, &nodes[i]) {
            convert_digit_pron(&CT1B, &mut p);
        } else if in_class(&NC1C1, &nodes[i]) {
            convert_digit_pron(&CT1C1, &mut p);
        } else if in_class(&NC1C2, &nodes[i]) {
            convert_digit_pron(&CT1C2, &mut p);
        } else if in_class(&NC1D, &nodes[i]) {
            convert_digit_pron(&CT1D, &mut p);
        } else if in_class(&NC1E, &nodes[i]) {
            convert_digit_pron(&CT1E, &mut p);
        } else if in_class(&NC1F, &nodes[i]) {
            convert_digit_pron(&CT1F, &mut p);
        } else if in_class(&NC1G, &nodes[i]) {
            convert_digit_pron(&CT1G, &mut p);
        } else if in_class(&NC1H, &nodes[i]) {
            convert_digit_pron(&CT1H, &mut p);
        } else if in_class(&NC1I, &nodes[i]) {
            convert_digit_pron(&CT1I, &mut p);
        } else if in_class(&NC1J, &nodes[i]) {
            convert_digit_pron(&CT1J, &mut p);
        } else if in_class(&NC1K, &nodes[i]) {
            convert_digit_pron(&CT1K, &mut p);
        }
        nodes[i - 1] = p;

        let cur = nodes[i].clone();
        if in_class(&NC2B, &cur) {
            convert_numerative_pron(&CT2B, &nodes[i - 1].string.clone(), &mut nodes[i]);
        } else if in_class(&NC2C, &cur) {
            convert_numerative_pron(&CT2C, &nodes[i - 1].string.clone(), &mut nodes[i]);
        } else if in_class(&NC2D, &cur) {
            convert_numerative_pron(&CT2D, &nodes[i - 1].string.clone(), &mut nodes[i]);
        } else if in_class(&NC2E, &cur) {
            convert_numerative_pron(&CT2E, &nodes[i - 1].string.clone(), &mut nodes[i]);
        } else if in_class(&NC2F, &cur) {
            convert_numerative_pron(&CT2F, &nodes[i - 1].string.clone(), &mut nodes[i]);
        }
        nodes[i - 1].chain_flag = 0;
        nodes[i].chain_flag = 1;
    }

    // Number-to-number accent phrase grouping.
    for i in 1..nodes.len() {
        if nodes[i - 1].pos_group1 != "数" {
            continue;
        }
        if nodes[i].pos_group1 == "数" {
            let ps = nodes[i - 1].string.clone();
            let cs = nodes[i].string.clone();
            let mut found = false;
            if NL4.contains(&ps.as_str()) && NL5.contains(&cs.as_str()) {
                nodes[i - 1].chain_flag = 0;
                nodes[i].chain_flag = 1;
                found = true;
            }
            if !found && NL5.contains(&ps.as_str()) && NL4.contains(&cs.as_str()) {
                nodes[i].chain_flag = 0;
            }
        }
        if in_class(&NL8, &nodes[i]) {
            convert_digit_pron(&NL9, &mut nodes[i - 1]);
        }
        if in_class(&NL10, &nodes[i]) {
            convert_digit_pron(&NL11, &mut nodes[i - 1]);
        }
        let cur = nodes[i].clone();
        if in_class(&NL6, &cur) {
            convert_numerative_pron(&NL7, &nodes[i - 1].string.clone(), &mut nodes[i]);
        }
    }

    // Class3 counters, person (人), and day of month (日, 日間).
    for i in 0..nodes.len() {
        if i + 1 >= nodes.len() {
            break;
        }
        if nodes[i + 1].string == "*" || nodes[i].pos_group1 != "数" {
            continue;
        }
        let prev_ok = i == 0 || nodes[i - 1].pos == "記号" || nodes[i - 1].pos_group1 != "数";
        if !(prev_ok
            && (nodes[i + 1].pos_group2 == "助数詞" || nodes[i + 1].pos_group1 == "副詞可能"))
        {
            continue;
        }
        let next_str = nodes[i + 1].string.clone();
        let next_read = nodes[i + 1].read.clone();
        for pair in NC3.as_chunks::<2>().0 {
            if pair[0] == next_str && pair[1] == next_read {
                for row in CT3.as_chunks::<4>().0 {
                    if row[0] == nodes[i].string {
                        nodes[i].read = row[1].to_string();
                        nodes[i].pron = row[1].to_string();
                        nodes[i].acc = row[2].parse::<i32>().unwrap_or(0);
                        nodes[i].mora_size = row[3].parse::<i32>().unwrap_or(0);
                        break;
                    }
                }
                break;
            }
        }

        if next_str == NJD_SET_DIGIT_NIN {
            for pair in CT4.as_chunks::<2>().0 {
                if pair[0] == nodes[i].string {
                    nodes[i].load_csv(pair[1]);
                    nodes[i + 1].pron = "*".into();
                    break;
                }
            }
        }

        if next_str == NJD_SET_DIGIT_NICHI && nodes[i].string != "*" {
            if i > 0 && nodes[i - 1].string.contains("月") && nodes[i].string == NJD_SET_DIGIT_ONE {
                nodes[i].load_csv(NJD_SET_DIGIT_TSUITACHI);
                nodes[i + 1].pron = "*".into();
            } else {
                for pair in CT5.as_chunks::<2>().0 {
                    if pair[0] == nodes[i].string {
                        nodes[i].load_csv(pair[1]);
                        nodes[i + 1].pron = "*".into();
                        break;
                    }
                }
            }
        } else if next_str == NJD_SET_DIGIT_NICHIKAN {
            for pair in CT6.as_chunks::<2>().0 {
                if pair[0] == nodes[i].string {
                    nodes[i].load_csv(pair[1]);
                    nodes[i + 1].pron = "*".into();
                    break;
                }
            }
        }
    }

    // Special date compounds: 十四(日/日間), 二十(日/日間), 二十四(日/日間).
    for i in 0..nodes.len() {
        if i > 0 && nodes[i - 1].pos_group1 == "数" {
            continue;
        }
        if i + 2 >= nodes.len() {
            continue;
        }
        let a = nodes[i].string.clone();
        let b = nodes[i + 1].string.clone();
        let c = nodes[i + 2].string.clone();
        if a == NJD_SET_DIGIT_TEN && b == NJD_SET_DIGIT_FOUR {
            if c == NJD_SET_DIGIT_NICHI {
                nodes[i].load_csv(NJD_SET_DIGIT_JUYOKKA);
                nodes[i + 1].pron = "*".into();
                nodes[i + 2].pron = "*".into();
            } else if c == NJD_SET_DIGIT_NICHIKAN {
                nodes[i].load_csv(NJD_SET_DIGIT_JUYOKKAKAN);
                nodes[i + 1].pron = "*".into();
                nodes[i + 2].pron = "*".into();
            }
        } else if a == NJD_SET_DIGIT_TWO && b == NJD_SET_DIGIT_TEN {
            if c == NJD_SET_DIGIT_NICHI {
                nodes[i].load_csv(NJD_SET_DITIT_HATSUKA);
                nodes[i + 1].pron = "*".into();
                nodes[i + 2].pron = "*".into();
            } else if c == NJD_SET_DIGIT_NICHIKAN {
                nodes[i].load_csv(NJD_SET_DIGIT_HATSUKAKAN);
                nodes[i + 1].pron = "*".into();
                nodes[i + 2].pron = "*".into();
            } else if c == NJD_SET_DIGIT_FOUR && i + 3 < nodes.len() {
                let d = nodes[i + 3].string.clone();
                if d == NJD_SET_DIGIT_NICHI {
                    nodes[i].load_csv(NJD_SET_DIGIT_NIJU);
                    nodes[i + 1].load_csv(NJD_SET_DITIT_YOKKA);
                    nodes[i + 2].pron = "*".into();
                    nodes[i + 3].pron = "*".into();
                } else if d == NJD_SET_DIGIT_NICHIKAN {
                    nodes[i].load_csv(NJD_SET_DIGIT_NIJU);
                    nodes[i + 1].load_csv(NJD_SET_DIGIT_YOKKAKAN);
                    nodes[i + 2].pron = "*".into();
                    nodes[i + 3].pron = "*".into();
                }
            }
        }
    }

    remove_silent_nodes(nodes);
}

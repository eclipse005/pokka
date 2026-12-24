//! Pure-Rust port of OpenJTalk `njd_set_accent_type.c`.

use super::node::NjdNode;

/// Equivalent of C `get_token_from_string` over delimiters `%`, `@`, `/`.
fn get_token(s: &[u8], idx: &mut usize) -> (Vec<u8>, u8) {
    let start = *idx;
    while *idx < s.len() && !matches!(s[*idx], b'%' | b'@' | b'/') {
        *idx += 1;
    }
    let tok = s[start..*idx].to_vec();
    let delim = if *idx < s.len() {
        let c = s[*idx];
        *idx += 1;
        c
    } else {
        0u8
    };
    (tok, delim)
}

fn get_rule(input_rule: &str, prev_pos: &str) -> (String, i32) {
    let bytes = input_rule.as_bytes();
    let mut idx = 0usize;
    let mut c = b' ';
    while c != 0 {
        let (buff, d) = get_token(bytes, &mut idx);
        c = d;
        if (c == b'%' && contains_subslice(prev_pos.as_bytes(), &buff))
            || c == b'@'
            || c == b'/'
            || c == 0
        {
            let rule_bytes: Vec<u8> = if c == b'%' {
                let (rb, rc) = get_token(bytes, &mut idx);
                c = rc;
                rb
            } else {
                buff.clone()
            };
            let add_type: i32 = if c == b'@' {
                let (ab, ac) = get_token(bytes, &mut idx);
                c = ac;
                std::str::from_utf8(&ab).ok().map(atoi_c).unwrap_or(0)
            } else {
                0
            };
            let _ = c;
            let rule = String::from_utf8(rule_bytes).unwrap_or_else(|_| "*".into());
            return (rule, add_type);
        } else {
            while c == b'%' || c == b'@' {
                let (_t, nc) = get_token(bytes, &mut idx);
                c = nc;
            }
        }
    }
    ("*".into(), 0)
}

fn atoi_c(s: &str) -> i32 {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && (b[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    let neg = if i < b.len() && (b[i] == b'-' || b[i] == b'+') {
        let n = b[i] == b'-';
        i += 1;
        n
    } else {
        false
    };
    let mut v: i64 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        v = (v * 10 + (b[i] - b'0') as i64).min(i32::MAX as i64);
        i += 1;
    }
    (if neg { -v } else { v }) as i32
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

pub fn njd_set_accent_type(nodes: &mut [NjdNode]) {
    if nodes.is_empty() {
        return;
    }
    let mut top_idx = 0usize;
    let mut mora_size: i32 = 0;

    for i in 0..nodes.len() {
        if i == 0 || nodes[i].chain_flag != 1 {
            top_idx = i;
            mora_size = 0;
        } else {
            let (rule, add_type) = get_rule(&nodes[i].chain_rule, &nodes[i - 1].pos);
            let top_acc = nodes[top_idx].acc;
            let cur_acc = nodes[i].acc;
            match rule.as_str() {
                "*" | "F1" | "C5" => {}
                "F2" => {
                    if top_acc == 0 {
                        nodes[top_idx].acc = mora_size + add_type;
                    }
                }
                "F3" => {
                    if top_acc != 0 {
                        nodes[top_idx].acc = mora_size + add_type;
                    }
                }
                "F4" => nodes[top_idx].acc = mora_size + add_type,
                "F5" => nodes[top_idx].acc = 0,
                "C1" => nodes[top_idx].acc = mora_size + cur_acc,
                "C2" => nodes[top_idx].acc = mora_size + 1,
                "C3" => nodes[top_idx].acc = mora_size,
                "C4" => nodes[top_idx].acc = 0,
                "P1" => {
                    if cur_acc == 0 {
                        nodes[top_idx].acc = 0;
                    } else {
                        nodes[top_idx].acc = mora_size + cur_acc;
                    }
                }
                "P2" => {
                    if cur_acc == 0 {
                        nodes[top_idx].acc = mora_size + 1;
                    } else {
                        nodes[top_idx].acc = mora_size + cur_acc;
                    }
                }
                "P6" => nodes[top_idx].acc = 0,
                "P14" if cur_acc != 0 => {
                    nodes[top_idx].acc = mora_size + cur_acc;
                }
                _ => {}
            }
        }

        // Digit accent adjustments
        if i > 0 && nodes[i].chain_flag == 1 && nodes[i - 1].pos_group1 == "数" && nodes[i].pos_group1 == "数" {
            let cur_s = nodes[i].string.clone();
            let prev_s = nodes[i - 1].string.clone();
            let prev_mora = nodes[i - 1].mora_size;
            match cur_s.as_str() {
                "十" => {
                    nodes[i - 1].acc = 1;
                    if matches!(prev_s.as_str(), "五" | "六" | "八") {
                        let next_s = nodes.get(i + 1).map_or("", |n| n.string.as_str());
                        if matches!(next_s, "一" | "二" | "三" | "四" | "五" | "六" | "七" | "八" | "九") {
                            nodes[i - 1].acc = 0;
                        }
                    }
                }
                "百" => {
                    if prev_s == "七" {
                        nodes[i - 1].acc = 2;
                    } else if matches!(prev_s.as_str(), "三" | "四" | "九" | "何") {
                        nodes[i - 1].acc = 1;
                    } else {
                        nodes[i - 1].acc = prev_mora + nodes[i].mora_size;
                    }
                }
                "千" | "万" => nodes[i - 1].acc = prev_mora + 1,
                "億" => {
                    if matches!(prev_s.as_str(), "一" | "六" | "七" | "八" | "幾") {
                        nodes[i - 1].acc = 2;
                    } else {
                        nodes[i - 1].acc = 1;
                    }
                }
                "兆" => {
                    if matches!(prev_s.as_str(), "六" | "七") {
                        nodes[i - 1].acc = 2;
                    } else {
                        nodes[i - 1].acc = 1;
                    }
                }
                _ => {}
            }
        }

        if nodes[i].string == "十"
            && nodes[i].chain_flag != 1
            && i + 1 < nodes.len()
            && nodes[i + 1].pos_group1 == "数"
        {
            nodes[i].acc = 0;
        }

        mora_size += nodes[i].mora_size;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chain_rule_lookup() {
        assert_eq!(get_rule("動詞%F2@1/名詞%F1", "動詞"), ("F2".into(), 1));
        assert_eq!(get_rule("動詞%F2@1/名詞%F1", "名詞"), ("F1".into(), 0));
        assert_eq!(get_rule("C3", "名詞"), ("C3".into(), 0));
        assert_eq!(get_rule("*", "助詞"), ("*".into(), 0));
    }
}

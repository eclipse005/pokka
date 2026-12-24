//! NJD node representation matching OpenJTalk's `NJDNode` and `NJDNode_load` semantics.
//! String fields use `"*"` for unset/NULL values, matching `NJDNode_get_*` getters.

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NjdNode {
    pub string: String,
    pub pos: String,
    pub pos_group1: String,
    pub pos_group2: String,
    pub pos_group3: String,
    pub ctype: String,
    pub cform: String,
    pub orig: String,
    pub read: String,
    pub pron: String,
    pub acc: i32,
    pub mora_size: i32,
    pub chain_rule: String,
    pub chain_flag: i32,
}

fn norm_field(s: &str) -> String {
    if s.is_empty() {
        "*".to_string()
    } else {
        s.to_string()
    }
}

fn atoi(s: &str) -> i32 {
    // C atoi: skip leading ASCII whitespace, optional sign, decimal digits until non-digit.
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && (b[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    let mut neg = false;
    if i < b.len() && (b[i] == b'-' || b[i] == b'+') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut v: i64 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        v = (v * 10 + (b[i] - b'0') as i64).min(i32::MAX as i64 + 1);
        i += 1;
    }
    let v = if neg { -v } else { v };
    v.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// Split like OpenJTalk's `get_token_from_string`: advance `cursor` past `delim`.
fn next_tok<'a>(parts: &[&'a str], cursor: &mut usize) -> &'a str {
    if *cursor < parts.len() {
        let s = parts[*cursor];
        *cursor += 1;
        s
    } else {
        ""
    }
}

impl Default for NjdNode {
    fn default() -> Self {
        Self {
            string: "*".into(),
            pos: "*".into(),
            pos_group1: "*".into(),
            pos_group2: "*".into(),
            pos_group3: "*".into(),
            ctype: "*".into(),
            cform: "*".into(),
            orig: "*".into(),
            read: "*".into(),
            pron: "*".into(),
            acc: 0,
            mora_size: 0,
            chain_rule: "*".into(),
            chain_flag: -1,
        }
    }
}

impl NjdNode {
    /// Parse a single NJD feature CSV string into one or more nodes (OpenJTalk `NJDNode_load`).
    /// Input columns: `surface, pos0..3, ctype, cform, orig, read, pron, acc/mora, chain_rule[, chain_flag]`.
    pub fn parse_features(csv: &str) -> Vec<Self> {
        parse_nodes_csv(csv)
    }

    /// Load CSV into this existing node (overwriting fields like `NJDNode_load(node, str)`;
    /// `chain_flag` is only updated when column 12 explicitly contains `0` or `1`, matching C).
    pub fn load_csv(&mut self, csv: &str) {
        let nodes = parse_nodes_csv(csv);
        if let Some(mut first) = nodes.into_iter().next() {
            let explicit_flag = csv
                .split(',')
                .nth(12)
                .is_some_and(|f| f == "0" || f == "1");
            if !explicit_flag {
                first.chain_flag = self.chain_flag;
            }
            *self = first;
        }
    }

    pub(crate) fn is_silent(&self) -> bool {
        self.pron == "*"
    }
}

fn parse_nodes_csv(csv: &str) -> Vec<NjdNode> {
    let cols: Vec<&str> = csv.split(',').collect();
    let mut cur = 0usize;
    let string_s = next_tok(&cols, &mut cur);
    let pos = next_tok(&cols, &mut cur);
    let g1 = next_tok(&cols, &mut cur);
    let g2 = next_tok(&cols, &mut cur);
    let g3 = next_tok(&cols, &mut cur);
    let ctype = next_tok(&cols, &mut cur);
    let cform = next_tok(&cols, &mut cur);
    let orig_s = next_tok(&cols, &mut cur);
    let read_s = next_tok(&cols, &mut cur);
    let pron_s = next_tok(&cols, &mut cur);
    let acc_s = next_tok(&cols, &mut cur);
    let chain_rule_s = next_tok(&cols, &mut cur);
    let flag_s = next_tok(&cols, &mut cur);

    let mut base = NjdNode {
        string: norm_field(string_s),
        pos: norm_field(pos),
        pos_group1: norm_field(g1),
        pos_group2: norm_field(g2),
        pos_group3: norm_field(g3),
        ctype: norm_field(ctype),
        cform: norm_field(cform),
        orig: norm_field(orig_s),
        read: norm_field(read_s),
        pron: norm_field(pron_s),
        acc: 0,
        mora_size: 0,
        chain_rule: norm_field(chain_rule_s),
        chain_flag: match flag_s {
            "1" => 1,
            "0" => 0,
            _ => -1,
        },
    };

    // Symbol / non-accent entries: `acc` contains `*` or has no `/`.
    if acc_s.contains('*') || !acc_s.contains('/') {
        return vec![base];
    }

    let slash_count = acc_s.bytes().filter(|&b| b == b'/').count();
    if slash_count == 1 {
        let mut it = acc_s.split('/');
        let a = it.next().unwrap_or("");
        let rest = it.next().unwrap_or("");
        let m = rest.split(':').next().unwrap_or("");
        base.acc = atoi(a);
        base.mora_size = atoi(m);
        return vec![base];
    }

    // Chained word: colon-separated fields in `orig`, `read`, `pron`, and `/`+`:` separated acc/mora.
    let count = slash_count;
    let orig_parts: Vec<&str> = orig_s.split(':').collect();
    let read_parts: Vec<&str> = read_s.split(':').collect();
    let pron_parts: Vec<&str> = pron_s.split(':').collect();

    // Verify orig alignment with surface prefixes like C NJDNode_load.
    // C checks count of ':' in buff_orig == count - 1 -> orig_parts.len() == count.
    let mut is_orig_aligned = orig_parts.len() == count;
    let mut char_byte_offset = 0usize;
    let sb = string_s.as_bytes();
    if is_orig_aligned {
        for &op in &orig_parts[..count.saturating_sub(1)] {
            if op.is_empty() || !sb[char_byte_offset.min(sb.len())..].starts_with(op.as_bytes()) {
                is_orig_aligned = false;
                break;
            }
            char_byte_offset += op.len();
        }
        if is_orig_aligned && char_byte_offset >= sb.len() {
            is_orig_aligned = false;
        }
    }

    let acc_parts: Vec<&str> = acc_s.split(['/', ':']).collect();
    // `acc_s` = `a0/m0:a1/m1:...`: tokens split on '/' and ':' alternate acc, mora, acc, mora...
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let mut n = if i == 0 { base.clone() } else {
            let mut c = base.clone();
            c.chain_flag = 0;
            c
        };
        let orig_i = orig_parts.get(i).copied().unwrap_or("");
        let read_i = read_parts.get(i).copied().unwrap_or("");
        let pron_i = pron_parts.get(i).copied().unwrap_or("");
        n.orig = norm_field(orig_i);
        n.read = norm_field(read_i);
        n.pron = norm_field(pron_i);
        if is_orig_aligned {
            if i + 1 < count {
                n.string = norm_field(orig_i);
            } else {
                n.string = norm_field(&string_s[char_byte_offset.min(sb.len())..]);
            }
        } else if i == 0 {
            n.string = norm_field(string_s);
        } else {
            n.string = norm_field(orig_i);
        }
        n.acc = acc_parts.get(2 * i).map_or(0, |s| atoi(s));
        n.mora_size = acc_parts.get(2 * i + 1).map_or(0, |s| atoi(s));
        out.push(n);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_single_and_symbol_and_chained() {
        let v = NjdNode::parse_features("今日,名詞,副詞可能,*,*,*,*,今日,キョウ,キョー,1/2,C3");
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].acc, 1);
        assert_eq!(v[0].mora_size, 2);
        assert_eq!(v[0].pron, "キョー");
        assert_eq!(v[0].chain_flag, -1);

        let s = NjdNode::parse_features("。,記号,句点,*,*,*,*,。,。,。,*/*,*");
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].acc, 0);
        assert_eq!(s[0].mora_size, 0);
        assert_eq!(s[0].pron, "。");

        let c = NjdNode::parse_features("笑止千万,名詞,形容動詞語幹,*,*,*,*,笑止:千万,ショウシ:センバン,ショーシ:センバン,1/3:0/4,C1");
        assert_eq!(c.len(), 2);
        assert_eq!(c[0].string, "笑止");
        assert_eq!(c[0].pron, "ショーシ");
        assert_eq!(c[0].acc, 1);
        assert_eq!(c[0].mora_size, 3);
        assert_eq!(c[1].string, "千万");
        assert_eq!(c[1].chain_flag, 0);
        assert_eq!(c[1].acc, 0);
        assert_eq!(c[1].mora_size, 4);
    }
}

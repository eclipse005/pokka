//! Pure-Rust port of OpenJTalk `njd_set_pronunciation.c`.

use super::node::NjdNode;
use super::tables::{
    NJD_SET_PRONUNCIATION_CHOUON, NJD_SET_PRONUNCIATION_DESU_PRON, NJD_SET_PRONUNCIATION_DESU_STR,
    NJD_SET_PRONUNCIATION_DOUSHI, NJD_SET_PRONUNCIATION_FILLER, NJD_SET_PRONUNCIATION_JODOUSHI,
    NJD_SET_PRONUNCIATION_KIGOU, NJD_SET_PRONUNCIATION_MASU_PRON, NJD_SET_PRONUNCIATION_MASU_STR,
    NJD_SET_PRONUNCIATION_QUESTION, NJD_SET_PRONUNCIATION_TOUTEN, NJD_SET_PRONUNCIATION_U,
    PRONUNCIATION_LIST, PRONUNCIATION_SYMBOL_LIST,
};

fn add_field(field: &mut String, s: &str) {
    if field == "*" {
        *field = s.to_string();
    } else {
        field.push_str(s);
    }
}

pub(crate) fn remove_silent_nodes(nodes: &mut Vec<NjdNode>) {
    nodes.retain(|n| !n.is_silent());
}

pub fn njd_set_pronunciation(nodes: &mut Vec<NjdNode>) {
    for node in nodes.iter_mut() {
        if node.mora_size == 0 {
            node.read = "*".into();
            node.pron = "*".into();
            let sb = node.string.as_bytes();
            let mut pos = 0usize;
            while pos < sb.len() {
                let mut found: Option<(usize, &str, i32)> = None;
                for &(key, kana, msize) in &PRONUNCIATION_LIST {
                    if sb[pos..].starts_with(key.as_bytes()) {
                        found = Some((key.len(), kana, msize));
                        break;
                    }
                }
                if let Some((n, kana, msize)) = found {
                    pos += n;
                    add_field(&mut node.read, kana);
                    add_field(&mut node.pron, kana);
                    node.mora_size += msize;
                } else {
                    pos += 1;
                }
            }
            if node.mora_size != 0 {
                node.pos = NJD_SET_PRONUNCIATION_FILLER.into();
                node.pos_group1 = "*".into();
                node.pos_group2 = "*".into();
                node.pos_group3 = "*".into();
            }
            if node.orig == "*" {
                node.orig = node.string.clone();
            }
        }
        if node.pron == "*" {
            for &(key, val) in &PRONUNCIATION_SYMBOL_LIST {
                if node.string == key {
                    node.read = val.into();
                    node.pron = val.into();
                    break;
                }
            }
        }
        if node.pron == "*" {
            node.read = NJD_SET_PRONUNCIATION_TOUTEN.into();
            node.pron = NJD_SET_PRONUNCIATION_TOUTEN.into();
            node.pos = NJD_SET_PRONUNCIATION_KIGOU.into();
        }
    }

    remove_silent_nodes(nodes);

    // Chain kana filler sequences whose surface strings are each single table keys.
    let mut head_idx: Option<usize> = None;
    for i in 0..nodes.len() {
        if nodes[i].pos == NJD_SET_PRONUNCIATION_FILLER {
            let s = &nodes[i].string;
            let find = PRONUNCIATION_LIST.iter().any(|&(k, _, _)| k == s.as_str());
            if find {
                if let Some(h) = head_idx {
                    if h != i {
                        let s_add = nodes[i].string.clone();
                        let o_add = nodes[i].orig.clone();
                        let r_add = nodes[i].read.clone();
                        let p_add = nodes[i].pron.clone();
                        let m_add = nodes[i].mora_size;
                        add_field(&mut nodes[h].string, &s_add);
                        add_field(&mut nodes[h].orig, &o_add);
                        add_field(&mut nodes[h].read, &r_add);
                        add_field(&mut nodes[h].pron, &p_add);
                        nodes[h].mora_size += m_add;
                        nodes[i].pron = "*".into();
                    }
                } else {
                    head_idx = Some(i);
                }
            } else {
                head_idx = None;
            }
        } else {
            head_idx = None;
        }
    }

    remove_silent_nodes(nodes);

    for i in 0..nodes.len() {
        if i + 1 >= nodes.len() {
            break;
        }
        if nodes[i + 1].pron == NJD_SET_PRONUNCIATION_U
            && nodes[i + 1].pos == NJD_SET_PRONUNCIATION_JODOUSHI
            && (nodes[i].pos == NJD_SET_PRONUNCIATION_DOUSHI || nodes[i].pos == NJD_SET_PRONUNCIATION_JODOUSHI)
            && nodes[i].mora_size > 0
        {
            nodes[i + 1].pron = NJD_SET_PRONUNCIATION_CHOUON.into();
        }
        if nodes[i].pos == NJD_SET_PRONUNCIATION_JODOUSHI
            && nodes[i + 1].string == NJD_SET_PRONUNCIATION_QUESTION
        {
            if nodes[i].string == NJD_SET_PRONUNCIATION_DESU_STR {
                nodes[i].pron = NJD_SET_PRONUNCIATION_DESU_PRON.into();
            } else if nodes[i].string == NJD_SET_PRONUNCIATION_MASU_STR {
                nodes[i].pron = NJD_SET_PRONUNCIATION_MASU_PRON.into();
            }
        }
    }
}

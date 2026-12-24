//! Pure-Rust port of OpenJTalk `njd_set_accent_phrase.c` (Rules 01–18).

use super::node::NjdNode;

pub fn njd_set_accent_phrase(nodes: &mut [NjdNode]) {
    // C iterates from `njd->head->next` (second node) with `node->prev` valid.
    for i in 1..nodes.len() {
        if nodes[i].chain_flag >= 0 {
            continue;
        }
        let cf = compute_chain_flag(&nodes[i - 1], &nodes[i]);
        nodes[i].chain_flag = cf;
    }
}

fn compute_chain_flag(prev: &NjdNode, cur: &NjdNode) -> i32 {
    let p_pos = prev.pos.as_str();
    let c_pos = cur.pos.as_str();
    let p_g1 = prev.pos_group1.as_str();
    let c_g1 = cur.pos_group1.as_str();

        // Rule 01
        let mut cf = 1i32;

        // Rule 02
        if p_pos == "名詞" && c_pos == "名詞" {
            cf = 1;
        }
        // Rule 03
        if p_pos == "形容詞" && c_pos == "名詞" {
            cf = 0;
        }
        // Rule 04
        if p_pos == "名詞" && p_g1 == "形容動詞語幹" && c_pos == "名詞" {
            cf = 0;
        }
        // Rule 05
        if p_pos == "動詞" && (c_pos == "形容詞" || c_pos == "名詞") {
            cf = 0;
        }
        // Rule 06
        if matches!(c_pos, "副詞" | "接続詞" | "連体詞") || matches!(p_pos, "副詞" | "接続詞" | "連体詞") {
            cf = 0;
        }
        // Rule 07
        if p_pos == "名詞" && p_g1 == "副詞可能" {
            cf = 0;
        }
        if c_pos == "名詞" && c_g1 == "副詞可能" {
            cf = 0;
        }
        // Rule 08
        if c_pos == "助動詞" || c_pos == "助詞" {
            cf = 1;
        }
        // Rule 09
        if (p_pos == "助動詞" || p_pos == "助詞") && c_pos != "助動詞" && c_pos != "助詞" {
            cf = 0;
        }
        // Rule 10
        if p_g1 == "接尾" && c_pos == "名詞" {
            cf = 0;
        }
        // Rule 11
        if c_pos == "形容詞"
            && c_g1 == "非自立"
            && (((p_pos == "動詞" || p_pos == "形容詞") && prev.cform.starts_with("連用"))
                || (p_pos == "助詞"
                    && p_g1 == "接続助詞"
                    && (prev.string == "て" || prev.string == "で")))
        {
            cf = 1;
        }
        // Rule 12
        if c_pos == "動詞"
            && c_g1 == "非自立"
            && ((p_pos == "動詞" && prev.cform.starts_with("連用"))
                || (p_pos == "名詞" && p_g1 == "サ変接続"))
        {
            cf = 1;
        }
        // Rule 13
        if p_pos == "名詞"
            && (c_pos == "動詞" || c_pos == "形容詞" || c_g1 == "形容動詞語幹")
        {
            cf = 0;
        }
        // Rule 14
        if c_pos == "記号" || p_pos == "記号" {
            cf = 0;
        }
        // Rule 15
        if c_pos == "接頭詞" {
            cf = 0;
        }
        // Rule 16
        if prev.pos_group3 == "姓" && c_pos == "名詞" {
            cf = 0;
        }
        // Rule 17
        if p_pos == "名詞" && cur.pos_group3 == "名" {
            cf = 0;
        }
        // Rule 18
        if c_g1 == "接尾" {
            cf = 1;
        }

        cf
}

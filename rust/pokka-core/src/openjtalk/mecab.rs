//! Pure-Rust MeCab binary dictionary reader, character category table, and Viterbi lattice.
//! Implements the MeCab 102 (`NAIST-jdic` / OpenJTalk `sys.dic` & `unk.dic`) binary layout:
//! - Header: 10 little-endian u32 (`magic`, `version`, `type`, `lexsize`, `lsize`, `rsize`,
//!   `dsize`, `tsize`, `fsize`, `dummy`) followed by 32-byte NUL-padded charset string (72 bytes total).
//!   `magic ^ 0xef718f77 == file_size` is verified strictly.
//! - Double-array: `dsize` bytes of 8-byte `{ i32 base, u32 check }` units (Darts `commonPrefixSearch`
//!   semantics: `check == node_base`, leaf when `base < 0` giving `value = -base - 1`).
//! - Token records: `tsize / 16` records of `{ u16 lcAttr, u16 rcAttr, u16 posid, i16 wcost, ... }`
//!   with `feature_offset` and `compound`; leaf `value >> 8` is start token index and `value & 0xff`
//!   is the run length. `feature_offset` indexes NUL-terminated CSV strings in the feature arena.
//!
//! `matrix.bin`: `u16 lsize`, `u16 rsize`, then `lsize * rsize` i16 connection costs indexed as
//! `matrix[right_node.rcAttr + lsize * left_node.lcAttr]`.
//! `char.bin`: `u32 csize`, `csize` 32-byte category names, then `0xffff` u32 `CharInfo` words
//! with LSB-first bitfields (`type:18, default_type:8, length:4, group:1, invoke:1`).

use std::collections::VecDeque;

use super::tables::TEXT2MECAB_CONV;

const DIC_MAGIC_XOR: u32 = 0xef718f77;
const DIC_VERSION: u32 = 102;
const HEADER_SIZE: usize = 72;
const MAX_UNK_GROUPING_SIZE: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Token {
    pub lc_attr: u16,
    pub rc_attr: u16,
    pub posid: u16,
    pub wcost: i16,
    pub feature: u32,
    pub compound: u32,
}

fn checked_range(len: usize, off: usize, size: usize, label: &str) -> Result<(), String> {
    let end = off
        .checked_add(size)
        .ok_or_else(|| format!("{label}: offset overflow"))?;
    if end > len {
        return Err(format!("{label}: range {off}..{end} exceeds buffer length {len}"));
    }
    Ok(())
}

fn read_u16(b: &[u8], off: usize) -> Result<u16, String> {
    checked_range(b.len(), off, 2, "u16")?;
    Ok(u16::from_le_bytes([b[off], b[off + 1]]))
}

fn read_i16(b: &[u8], off: usize) -> Result<i16, String> {
    Ok(read_u16(b, off)? as i16)
}

fn read_u32(b: &[u8], off: usize) -> Result<u32, String> {
    checked_range(b.len(), off, 4, "u32")?;
    Ok(u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]))
}

fn read_i32(b: &[u8], off: usize) -> Result<i32, String> {
    Ok(read_u32(b, off)? as i32)
}

pub struct BinaryDictionary {
    bytes: Vec<u8>,
    pub lsize: u16,
    pub rsize: u16,
    da_off: usize,
    da_units: usize,
    tok_off: usize,
    tok_count: usize,
    feat_off: usize,
    feat_size: usize,
}

impl BinaryDictionary {
    pub fn from_bytes(bytes: Vec<u8>, expected_type: u32, label: &str) -> Result<Self, String> {
        if bytes.len() < HEADER_SIZE {
            return Err(format!("{label}: file too small ({}) for 72-byte header", bytes.len()));
        }
        let magic = read_u32(&bytes, 0)?;
        if (magic ^ DIC_MAGIC_XOR) as u64 != bytes.len() as u64 {
            return Err(format!(
                "{label}: magic/size mismatch (magic={magic:#x}, xor={:#x}, size={})",
                magic ^ DIC_MAGIC_XOR,
                bytes.len()
            ));
        }
        let version = read_u32(&bytes, 4)?;
        if version != DIC_VERSION {
            return Err(format!("{label}: unsupported dictionary version {version} (expected {DIC_VERSION})"));
        }
        let dic_type = read_u32(&bytes, 8)?;
        if dic_type != expected_type {
            return Err(format!("{label}: dictionary type {dic_type} != expected {expected_type}"));
        }
        let _lexsize = read_u32(&bytes, 12)?;
        let lsize_u32 = read_u32(&bytes, 16)?;
        let rsize_u32 = read_u32(&bytes, 20)?;
        if lsize_u32 == 0 || rsize_u32 == 0 || lsize_u32 > u16::MAX as u32 || rsize_u32 > u16::MAX as u32 {
            return Err(format!("{label}: invalid context sizes lsize={lsize_u32}, rsize={rsize_u32}"));
        }
        let lsize = lsize_u32 as u16;
        let rsize = rsize_u32 as u16;
        let dsize = read_u32(&bytes, 24)? as usize;
        let tsize = read_u32(&bytes, 28)? as usize;
        let fsize = read_u32(&bytes, 32)? as usize;
        let charset_raw = &bytes[40..72];
        let nul = charset_raw.iter().position(|&b| b == 0).unwrap_or(32);
        let charset = std::str::from_utf8(&charset_raw[..nul])
            .map_err(|_| format!("{label}: invalid charset bytes"))?;
        if !charset.eq_ignore_ascii_case("UTF-8") {
            return Err(format!("{label}: unsupported charset '{charset}' (expected UTF-8)"));
        }
        if !dsize.is_multiple_of(8) || !tsize.is_multiple_of(16) {
            return Err(format!("{label}: misaligned section sizes dsize={dsize}, tsize={tsize}"));
        }
        let expected_end = HEADER_SIZE
            .checked_add(dsize)
            .and_then(|v| v.checked_add(tsize))
            .and_then(|v| v.checked_add(fsize))
            .ok_or_else(|| format!("{label}: section size overflow"))?;
        if expected_end != bytes.len() {
            return Err(format!(
                "{label}: section sizes sum to {expected_end}, file size is {}",
                bytes.len()
            ));
        }
        let da_units = dsize / 8;
        let tok_count = tsize / 16;
        if da_units == 0 {
            return Err(format!("{label}: empty double-array"));
        }
        Ok(Self {
            bytes,
            lsize,
            rsize,
            da_off: HEADER_SIZE,
            da_units,
            tok_off: HEADER_SIZE + dsize,
            tok_count,
            feat_off: HEADER_SIZE + dsize + tsize,
            feat_size: fsize,
        })
    }

    #[inline]
    fn da_base(&self, idx: usize) -> Result<i32, String> {
        if idx >= self.da_units {
            return Err(format!("double-array index {idx} out of bounds ({})", self.da_units));
        }
        read_i32(&self.bytes, self.da_off + idx * 8)
    }

    #[inline]
    fn da_check(&self, idx: usize) -> Result<u32, String> {
        if idx >= self.da_units {
            return Err(format!("double-array check index {idx} out of bounds ({})", self.da_units));
        }
        read_u32(&self.bytes, self.da_off + idx * 8 + 4)
    }

    pub fn token(&self, idx: usize) -> Result<Token, String> {
        if idx >= self.tok_count {
            return Err(format!("token index {idx} out of bounds ({})", self.tok_count));
        }
        let off = self.tok_off + idx * 16;
        Ok(Token {
            lc_attr: read_u16(&self.bytes, off)?,
            rc_attr: read_u16(&self.bytes, off + 2)?,
            posid: read_u16(&self.bytes, off + 4)?,
            wcost: read_i16(&self.bytes, off + 6)?,
            feature: read_u32(&self.bytes, off + 8)?,
            compound: read_u32(&self.bytes, off + 12)?,
        })
    }

    pub fn token_feature<'a>(&'a self, t: &Token) -> Result<&'a str, String> {
        let start = t.feature as usize;
        if start >= self.feat_size {
            return Err(format!("feature offset {start} out of bounds ({})", self.feat_size));
        }
        let abs = self.feat_off + start;
        let rel_end = self.bytes[abs..self.feat_off + self.feat_size]
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| "unterminated feature string in dictionary".to_string())?;
        std::str::from_utf8(&self.bytes[abs..abs + rel_end])
            .map_err(|e| format!("invalid UTF-8 in dictionary feature: {e}"))
    }

    /// Darts double-array commonPrefixSearch over UTF-8 bytes.
    /// Returns `(value, byte_length)` in ascending prefix length order.
    pub fn common_prefix_search(&self, key: &[u8]) -> Result<Vec<(u32, usize)>, String> {
        let mut out = Vec::new();
        if key.is_empty() || self.da_units == 0 {
            return Ok(out);
        }
        let mut b = self.da_base(0)?;
        for (i, &byte) in key.iter().enumerate() {
            let p0 = usize::try_from(b).map_err(|_| format!("negative trie node base {b}"))?;
            if p0 >= self.da_units {
                return Err(format!("trie node {p0} out of bounds"));
            }
            let n = self.da_base(p0)?;
            if self.da_check(p0)? == b as u32 && n < 0 {
                out.push(((-(n as i64) - 1) as u32, i));
            }
            let p_next = (b as i64) + (byte as i64) + 1;
            if p_next < 0 || p_next as usize >= self.da_units {
                return Ok(out);
            }
            let pn = p_next as usize;
            if self.da_check(pn)? == b as u32 {
                b = self.da_base(pn)?;
            } else {
                return Ok(out);
            }
        }
        let p0 = usize::try_from(b).map_err(|_| format!("negative trie node base {b}"))?;
        if p0 >= self.da_units {
            return Err(format!("trie final node {p0} out of bounds"));
        }
        let n = self.da_base(p0)?;
        if self.da_check(p0)? == b as u32 && n < 0 {
            out.push(((-(n as i64) - 1) as u32, key.len()));
        }
        Ok(out)
    }

    pub fn exact_match_search(&self, key: &[u8]) -> Result<Option<u32>, String> {
        if key.is_empty() || self.da_units == 0 {
            return Ok(None);
        }
        let mut b = self.da_base(0)?;
        for &byte in key {
            let p_next = (b as i64) + (byte as i64) + 1;
            if p_next < 0 || p_next as usize >= self.da_units {
                return Ok(None);
            }
            let pn = p_next as usize;
            if self.da_check(pn)? != b as u32 {
                return Ok(None);
            }
            b = self.da_base(pn)?;
        }
        let p0 = usize::try_from(b).map_err(|_| format!("negative trie node base {b}"))?;
        if p0 >= self.da_units {
            return Ok(None);
        }
        let n = self.da_base(p0)?;
        if self.da_check(p0)? == b as u32 && n < 0 {
            Ok(Some((-(n as i64) - 1) as u32))
        } else {
            Ok(None)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CharInfo {
    pub type_mask: u32,     // bits 0..17
    pub default_type: u8,   // bits 18..25 (category index)
    pub length: u8,         // bits 26..29
    pub group: bool,        // bit 30
    pub invoke: bool,       // bit 31
}

impl CharInfo {
    fn from_raw(raw: u32) -> Self {
        Self {
            type_mask: raw & 0x3ffff,
            default_type: ((raw >> 18) & 0xff) as u8,
            length: ((raw >> 26) & 0xf) as u8,
            group: ((raw >> 30) & 1) != 0,
            invoke: ((raw >> 31) & 1) != 0,
        }
    }

    #[inline]
    pub fn is_kind_of(&self, other: CharInfo) -> bool {
        (self.type_mask & other.type_mask) != 0
    }
}

pub struct CharProperty {
    categories: Vec<String>,
    map: Vec<u32>, // 0xffff entries
}

impl CharProperty {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 4 {
            return Err("char.bin: file too small for csize".into());
        }
        let csize = read_u32(bytes, 0)? as usize;
        let names_size = csize.checked_mul(32).ok_or("char.bin: csize overflow")?;
        let expected = 4usize
            .checked_add(names_size)
            .and_then(|v| v.checked_add(4 * 0xffff))
            .ok_or("char.bin: size overflow")?;
        if expected != bytes.len() {
            return Err(format!(
                "char.bin: expected file size {expected} (csize={csize}), got {}",
                bytes.len()
            ));
        }
        if csize == 0 || csize > 128 {
            return Err(format!("char.bin: invalid category count {csize}"));
        }
        let mut categories = Vec::with_capacity(csize);
        for i in 0..csize {
            let s = &bytes[4 + i * 32..4 + (i + 1) * 32];
            let end = s.iter().position(|&b| b == 0).unwrap_or(32);
            let name = std::str::from_utf8(&s[..end])
                .map_err(|_| format!("char.bin: invalid UTF-8 category name {i}"))?;
            categories.push(name.to_string());
        }
        let map_off = 4 + names_size;
        let mut map = Vec::with_capacity(0xffff);
        for i in 0..0xffff {
            map.push(read_u32(bytes, map_off + i * 4)?);
        }
        Ok(Self { categories, map })
    }

    pub fn category_count(&self) -> usize {
        self.categories.len()
    }

    pub fn category_name(&self, idx: usize) -> Option<&str> {
        self.categories.get(idx).map(|s| s.as_str())
    }

    #[inline]
    pub fn char_info_at(&self, bytes: &[u8], pos: usize) -> (CharInfo, usize) {
        if pos >= bytes.len() {
            return (CharInfo::from_raw(self.map[0]), 0);
        }
        let first = bytes[pos];
        let mblen = if first < 0x80 {
            1
        } else if first & 0xE0 == 0xC0 {
            2
        } else if first & 0xF0 == 0xE0 {
            3
        } else if first & 0xF8 == 0xF0 {
            4
        } else {
            1
        };
        let avail = (bytes.len() - pos).min(mblen);
        let slice = &bytes[pos..pos + avail];
        let cp: u32 = std::str::from_utf8(slice)
            .ok()
            .and_then(|s| s.chars().next())
            .map(|c| c as u32)
            .unwrap_or(0);
        // Out-of-BMP codepoints (>= 0xffff) fall back to DEFAULT category (index 0).
        let idx = if cp < 0xffff { cp as usize } else { 0 };
        (CharInfo::from_raw(self.map[idx]), avail)
    }

    /// Equivalent to MeCab `seekToOtherType`.
    pub fn seek_to_other_type(
        &self,
        bytes: &[u8],
        begin: usize,
        end: usize,
        initial_c: CharInfo,
    ) -> (usize, CharInfo, usize, usize) {
        let mut p = begin;
        let mut c = initial_c;
        let mut fail = initial_c;
        let mut mblen = 0usize;
        let mut clen = 0usize;
        while p < end {
            let (cur, len) = self.char_info_at(bytes, p);
            fail = cur;
            mblen = len;
            if !c.is_kind_of(cur) || len == 0 {
                break;
            }
            p += len;
            clen += 1;
            c = fail;
        }
        (p, fail, mblen, clen)
    }
}

pub struct ConnectionMatrix {
    pub lsize: usize,
    pub rsize: usize,
    costs: Vec<i16>,
}

impl ConnectionMatrix {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 4 {
            return Err("matrix.bin: file too small for header".into());
        }
        let lsize = read_u16(bytes, 0)? as usize;
        let rsize = read_u16(bytes, 2)? as usize;
        let count = lsize.checked_mul(rsize).ok_or("matrix.bin: dimension overflow")?;
        let expected = 4usize.checked_add(count * 2).ok_or("matrix.bin: size overflow")?;
        if expected != bytes.len() {
            return Err(format!(
                "matrix.bin: size mismatch, expected {expected} for {lsize}x{rsize}, got {}",
                bytes.len()
            ));
        }
        if lsize == 0 || rsize == 0 {
            return Err("matrix.bin: zero matrix dimension".into());
        }
        let mut costs = Vec::with_capacity(count);
        for i in 0..count {
            costs.push(read_i16(bytes, 4 + i * 2)?);
        }
        Ok(Self { lsize, rsize, costs })
    }

    #[inline]
    pub fn transition_cost(&self, rc_attr: u16, lc_attr: u16) -> Result<i32, String> {
        let rc = rc_attr as usize;
        let lc = lc_attr as usize;
        if rc >= self.rsize || lc >= self.lsize {
            return Err(format!(
                "connection id out of range (rcAttr={rc}, lcAttr={lc}, dims={}x{})",
                self.lsize, self.rsize
            ));
        }
        Ok(self.costs[rc + self.lsize * lc] as i32)
    }
}

/// OpenJTalk `text2mecab` input normalization (pure Rust, longest-match conversion table).
pub fn text2mecab(input: &str) -> String {
    let input = input.as_bytes();
    let mut out = Vec::with_capacity(input.len());
    let mut ordered: Vec<(usize, &str, &str)> = TEXT2MECAB_CONV
        .iter()
        .enumerate()
        .map(|(i, &(k, v))| (i, k, v))
        .collect();
    ordered.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(&b.0)));
    let mut s = 0usize;
    while s < input.len() {
        let mut matched: Option<(&str, usize)> = None;
        for &(_, k, v) in &ordered {
            if input[s..].starts_with(k.as_bytes()) {
                matched = Some((v, k.len()));
                break;
            }
        }
        if let Some((rep, n)) = matched {
            out.extend_from_slice(rep.as_bytes());
            s += n;
            continue;
        }
        let b0 = input[s];
        if b0 < 0x80 {
            // ASCII control characters not in conv_list are dropped by text2mecab.
            s += 1;
            continue;
        }
        let mblen = if b0 & 0xE0 == 0xC0 {
            2
        } else if b0 & 0xF0 == 0xE0 {
            3
        } else if b0 & 0xF8 == 0xF0 {
            4
        } else {
            1
        };
        if s + mblen <= input.len() && std::str::from_utf8(&input[s..s + mblen]).is_ok() {
            out.extend_from_slice(&input[s..s + mblen]);
            s += mblen;
        } else {
            s += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[derive(Clone, Debug)]
struct LatticeNode {
    rc_attr: u16,
    cost: i64,
    prev: Option<usize>,
    surface_start: usize,
    surface_len: usize,
    feature: String,
}

#[derive(Clone, Debug)]
struct CreatedNode {
    lc_attr: u16,
    rc_attr: u16,
    wcost: i32,
    surface_start: usize,
    surface_len: usize,
    rlength: usize,
    feature: String,
}

pub struct MeCabEngine {
    pub sys: BinaryDictionary,
    pub unk: BinaryDictionary,
    pub matrix: ConnectionMatrix,
    pub chars: CharProperty,
    unk_tokens: Vec<Vec<Token>>,
    space_info: CharInfo,
}

impl MeCabEngine {
    pub fn new(
        sys: BinaryDictionary,
        unk: BinaryDictionary,
        matrix: ConnectionMatrix,
        chars: CharProperty,
    ) -> Result<Self, String> {
        if sys.lsize as usize != matrix.lsize || sys.rsize as usize != matrix.rsize {
            return Err(format!(
                "sys.dic context sizes ({}, {}) do not match matrix.bin ({}, {})",
                sys.lsize, sys.rsize, matrix.lsize, matrix.rsize
            ));
        }
        let mut unk_tokens = Vec::with_capacity(chars.category_count());
        for i in 0..chars.category_count() {
            let name = chars
                .category_name(i)
                .ok_or_else(|| format!("missing category name {i}"))?;
            let val = unk
                .exact_match_search(name.as_bytes())?
                .ok_or_else(|| format!("unk.dic missing category entry '{name}'"))?;
            let start = (val >> 8) as usize;
            let count = (val & 0xff) as usize;
            let mut row = Vec::with_capacity(count);
            for k in 0..count {
                row.push(unk.token(start + k)?);
            }
            if row.is_empty() {
                return Err(format!("unk.dic category '{name}' has zero tokens"));
            }
            unk_tokens.push(row);
        }
        let (space_info, _) = chars.char_info_at(b" ", 0);
        Ok(Self {
            sys,
            unk,
            matrix,
            chars,
            unk_tokens,
            space_info,
        })
    }

    pub fn analyze(&self, raw_text: &str) -> Result<Vec<String>, String> {
        let norm = text2mecab(raw_text);
        self.analyze_normalized(&norm)
    }

    /// Run MeCab Viterbi on `text` that has already gone through `text2mecab`.
    /// Returns `surface,feature_csv` strings (all non-BOS/EOS nodes, matching `Mecab_get_feature`).
    pub fn analyze_normalized(&self, norm: &str) -> Result<Vec<String>, String> {
        let bytes = norm.as_bytes();
        let n = bytes.len();
        if n == 0 {
            return Ok(Vec::new());
        }

        let mut arena: Vec<LatticeNode> = vec![LatticeNode {
            rc_attr: 0,
            cost: 0,
            prev: None,
            surface_start: 0,
            surface_len: 0,
            feature: String::new(),
        }];
        let mut end_nodes: Vec<Vec<usize>> = vec![Vec::new(); n + 2];
        end_nodes[0].push(0);

        for pos in 0..n {
            if end_nodes[pos].is_empty() {
                continue;
            }
            if !norm.is_char_boundary(pos) {
                continue;
            }
            let candidates = self.lookup(bytes, pos)?;
            let lnodes = end_nodes[pos].clone();
            for node in candidates {
                let mut best_cost: i64 = i64::MAX;
                let mut best_node: Option<usize> = None;
                for &ln in &lnodes {
                    let l = &arena[ln];
                    let tc = self.matrix.transition_cost(l.rc_attr, node.lc_attr)? as i64;
                    let cost = l.cost + tc + node.wcost as i64;
                    if cost < best_cost {
                        best_cost = cost;
                        best_node = Some(ln);
                    }
                }
                let Some(best_prev) = best_node else {
                    return Err("MeCab Viterbi: no reachable predecessor node".into());
                };
                let end_pos = (pos + node.rlength).min(n);
                let idx = arena.len();
                arena.push(LatticeNode {
                    rc_attr: node.rc_attr,
                    cost: best_cost,
                    prev: Some(best_prev),
                    surface_start: node.surface_start,
                    surface_len: node.surface_len,
                    feature: node.feature,
                });
                end_nodes[end_pos].insert(0, idx);
            }
        }

        let mut eos_cost = i64::MAX;
        let mut eos_prev: Option<usize> = None;
        for p in (0..=n).rev() {
            if !end_nodes[p].is_empty() {
                for &ln in &end_nodes[p] {
                    let l = &arena[ln];
                    let tc = self.matrix.transition_cost(l.rc_attr, 0)? as i64;
                    let cost = l.cost + tc;
                    if cost < eos_cost {
                        eos_cost = cost;
                        eos_prev = Some(ln);
                    }
                }
                break;
            }
        }
        let Some(mut cur) = eos_prev else {
            return Err("MeCab Viterbi: no complete path to EOS".into());
        };

        let mut path: Vec<&LatticeNode> = Vec::new();
        while cur != 0 {
            let nd = arena.get(cur).ok_or("MeCab Viterbi: broken prev link")?;
            path.push(nd);
            match nd.prev {
                Some(p) => cur = p,
                None => break,
            }
        }
        path.reverse();

        let mut out = Vec::with_capacity(path.len());
        for nd in path {
            let s = nd.surface_start.min(n);
            let e = nd.surface_start.saturating_add(nd.surface_len).min(n).max(s);
            let surface = std::str::from_utf8(&bytes[s..e]).unwrap_or("");
            out.push(format!("{surface},{}", nd.feature));
        }
        Ok(out)
    }

    fn lookup(&self, bytes: &[u8], begin: usize) -> Result<Vec<CreatedNode>, String> {
        let n = bytes.len();
        let mut end = n.min(begin + 65535);
        while end > begin && std::str::from_utf8(&bytes[..end]).is_err() {
            end -= 1;
        }
        if begin >= end {
            return Ok(Vec::new());
        }

        let (begin2, cinfo, mblen, _) = self.chars.seek_to_other_type(bytes, begin, end, self.space_info);
        let mut pool: Vec<CreatedNode> = Vec::new();
        let mut bnext: VecDeque<usize> = VecDeque::new();

        if begin2 < end {
            let matches = self.sys.common_prefix_search(&bytes[begin2..end])?;
            for (val, mlen) in matches {
                if mlen == 0 || begin2 + mlen > end {
                    continue;
                }
                let tstart = (val >> 8) as usize;
                let cnt = (val & 0xff) as usize;
                for j in 0..cnt {
                    let t = self.sys.token(tstart + j)?;
                    let f = self.sys.token_feature(&t)?.to_string();
                    let node = CreatedNode {
                        lc_attr: t.lc_attr,
                        rc_attr: t.rc_attr,
                        wcost: t.wcost as i32,
                        surface_start: begin2,
                        surface_len: mlen,
                        rlength: (begin2 - begin) + mlen,
                        feature: f,
                    };
                    pool.push(node);
                    bnext.push_front(pool.len() - 1);
                }
            }
        }

        let has_known = !bnext.is_empty();
        if has_known && !cinfo.invoke {
            return Ok(bnext.iter().map(|&i| pool[i].clone()).collect());
        }

        let mut begin3 = begin2 + mblen;
        let mut group_begin3: Option<usize> = None;
        let default_type = cinfo.default_type as usize;
        let unk_row = self
            .unk_tokens
            .get(default_type)
            .ok_or_else(|| format!("unknown default_type category index {default_type}"))?;

        let unk_feats: Vec<String> = unk_row
            .iter()
            .map(|t| self.unk.token_feature(t).map(str::to_string))
            .collect::<Result<_, _>>()?;
        let add_unknown = |b3: usize,
                               pool: &mut Vec<CreatedNode>,
                               bnext: &mut VecDeque<usize>| {
            for (k, t) in unk_row.iter().enumerate() {
                let node = CreatedNode {
                    lc_attr: t.lc_attr,
                    rc_attr: t.rc_attr,
                    wcost: t.wcost as i32,
                    surface_start: begin2,
                    surface_len: b3.saturating_sub(begin2),
                    rlength: b3.saturating_sub(begin),
                    feature: unk_feats[k].clone(),
                };
                pool.push(node);
                bnext.push_front(pool.len() - 1);
            }
        };

        if begin3 > end {
            add_unknown(begin3, &mut pool, &mut bnext);
        } else {
            if cinfo.group {
                let tmp = begin3;
                let (g_end, _fail, _m, clen) =
                    self.chars.seek_to_other_type(bytes, begin3, end, cinfo);
                begin3 = g_end;
                if clen <= MAX_UNK_GROUPING_SIZE {
                    add_unknown(begin3, &mut pool, &mut bnext);
                }
                group_begin3 = Some(begin3);
                begin3 = tmp;
            }

            for _i in 1..=cinfo.length as usize {
                if begin3 > end {
                    break;
                }
                if group_begin3 == Some(begin3) {
                    continue;
                }
                add_unknown(begin3, &mut pool, &mut bnext);
                if begin3 >= end {
                    break;
                }
                let (next_ci, next_mblen) = self.chars.char_info_at(bytes, begin3);
                if next_mblen == 0 || !cinfo.is_kind_of(next_ci) {
                    break;
                }
                begin3 += next_mblen;
            }

            if bnext.is_empty() {
                add_unknown(begin3, &mut pool, &mut bnext);
            }
        }

        Ok(bnext.iter().map(|&i| pool[i].clone()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_dic_bytes(dsize: usize, tsize: usize, fsize: usize) -> Vec<u8> {
        let total = HEADER_SIZE + dsize + tsize + fsize;
        let mut b = vec![0u8; total];
        let magic = (total as u32) ^ DIC_MAGIC_XOR;
        b[0..4].copy_from_slice(&magic.to_le_bytes());
        b[4..8].copy_from_slice(&102u32.to_le_bytes());
        b[8..12].copy_from_slice(&0u32.to_le_bytes());
        b[12..16].copy_from_slice(&1u32.to_le_bytes());
        b[16..20].copy_from_slice(&1u32.to_le_bytes());
        b[20..24].copy_from_slice(&1u32.to_le_bytes());
        b[24..28].copy_from_slice(&(dsize as u32).to_le_bytes());
        b[28..32].copy_from_slice(&(tsize as u32).to_le_bytes());
        b[32..36].copy_from_slice(&(fsize as u32).to_le_bytes());
        b[40..45].copy_from_slice(b"UTF-8");
        if dsize >= 8 {
            // root base = 1, check = 0
            b[HEADER_SIZE..HEADER_SIZE + 4].copy_from_slice(&1i32.to_le_bytes());
        }
        b
    }

    #[test]
    fn binary_dictionary_strict_bounds_checks() {
        // Too short
        assert!(BinaryDictionary::from_bytes(vec![0u8; 40], 0, "t").is_err());

        let base = minimal_dic_bytes(8, 16, 16);
        assert!(BinaryDictionary::from_bytes(base.clone(), 0, "t").is_ok());

        // Wrong type (unk expected)
        assert!(BinaryDictionary::from_bytes(base.clone(), 2, "t").is_err());

        // Corrupt magic
        let mut m = base.clone();
        m[0] ^= 0xff;
        assert!(BinaryDictionary::from_bytes(m, 0, "t").is_err());

        // Truncated section size
        let mut m = base.clone();
        m[32..36].copy_from_slice(&999u32.to_le_bytes());
        assert!(BinaryDictionary::from_bytes(m, 0, "t").is_err());

        // Misaligned tsize
        let m = minimal_dic_bytes(8, 12, 16);
        assert!(BinaryDictionary::from_bytes(m, 0, "t").is_err());

        // Token feature offset out of range -> token_feature returns Err, never panics.
        let mut m = minimal_dic_bytes(8, 16, 16);
        let tok_off = HEADER_SIZE + 8;
        m[tok_off + 8..tok_off + 12].copy_from_slice(&500u32.to_le_bytes());
        let dic = BinaryDictionary::from_bytes(m, 0, "t").unwrap();
        let t = dic.token(0).unwrap();
        assert!(dic.token_feature(&t).is_err());
        assert!(dic.token(5).is_err());

        // Out-of-range trie unit index via root base -> common_prefix_search returns Err, never panics.
        let mut m = minimal_dic_bytes(8, 16, 16);
        m[HEADER_SIZE..HEADER_SIZE + 4].copy_from_slice(&999i32.to_le_bytes());
        let dic = BinaryDictionary::from_bytes(m, 0, "t").unwrap();
        assert!(dic.common_prefix_search("あ".as_bytes()).is_err());
    }

    #[test]
    fn char_property_and_matrix_bounds_and_non_bmp() {
        // matrix 2x2
        let mut m = vec![0u8; 4 + 8];
        m[0..2].copy_from_slice(&2u16.to_le_bytes());
        m[2..4].copy_from_slice(&2u16.to_le_bytes());
        m[4..6].copy_from_slice(&10i16.to_le_bytes());
        m[6..8].copy_from_slice(&20i16.to_le_bytes());
        m[8..10].copy_from_slice(&30i16.to_le_bytes());
        m[10..12].copy_from_slice(&40i16.to_le_bytes());
        let mat = ConnectionMatrix::from_bytes(&m).unwrap();
        assert_eq!(mat.transition_cost(0, 0).unwrap(), 10);
        assert_eq!(mat.transition_cost(0, 1).unwrap(), 30);
        assert_eq!(mat.transition_cost(1, 0).unwrap(), 20);
        assert!(mat.transition_cost(5, 0).is_err());
        assert!(ConnectionMatrix::from_bytes(&m[..10]).is_err());

        // char.bin synthetic with 2 categories
        let csize: u32 = 2;
        let size = 4 + csize as usize * 32 + 4 * 0xffff;
        let mut c = vec![0u8; size];
        c[0..4].copy_from_slice(&csize.to_le_bytes());
        c[4..11].copy_from_slice(b"DEFAULT");
        c[36..41].copy_from_slice(b"SPACE");
        // entry for codepoint 0: default_type = 0
        let cp0_off = 4 + 64;
        c[cp0_off..cp0_off + 4].copy_from_slice(&0u32.to_le_bytes());
        let cp = CharProperty::from_bytes(&c).unwrap();
        assert_eq!(cp.category_count(), 2);
        let (ci, mblen) = cp.char_info_at("😀".as_bytes(), 0);
        assert_eq!(ci.default_type, 0);
        assert_eq!(mblen, 4); // emoji handled gracefully with mblen=4 and DEFAULT category
        assert!(CharProperty::from_bytes(&c[..100]).is_err());
    }
}

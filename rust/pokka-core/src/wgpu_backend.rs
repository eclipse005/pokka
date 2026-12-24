//! Shared native and browser WebGPU inference. Prefix attention is batched
//! across tokens. Autoregressive frames share a command encoder until a
//! streaming boundary, where EOS is checked before committing vocoder state.

use crate::model::{GenParams, GenStats, PokkaModel, SimpleRng, Timer};
use crate::ops::{LinearWeights, QLinear};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

mod vocos;
const BATCH: usize = 8;

const WGSL_SHADERS: &str = r#"
struct GemvParams {
    in_dim: u32,
    out_dim: u32,
    n_groups: u32,
    has_bias: u32,
}

@group(0) @binding(0) var<uniform> gp: GemvParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> w_packed: array<u32>;
@group(0) @binding(3) var<storage, read> w_scales: array<f32>;
@group(0) @binding(4) var<storage, read> w_qbiases: array<f32>;
@group(0) @binding(5) var<storage, read> w_bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> y_out: array<f32>;

var<workgroup> smem: array<f32, 64>;

// 4 rows per workgroup, 16 threads per row (each thread processes 4 elements per 64-element group).
@compute @workgroup_size(16, 4)
fn q4_gemv(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.x * 4u + lid.y;
    let tx = lid.x; // 0..16 -> 4 elements [4*tx .. 4*tx+3] within each 64-element group
    let sm_idx = lid.y * 16u + tx;
    var acc: f32 = 0.0;
    if (row < gp.out_dim) {
        let ng = gp.n_groups;
        let row_words = ng * 8u;
        let word_in_grp = tx >> 1u;      // 0..8
        let half_shift = (tx & 1u) * 16u; // 0 or 16
        let w_row_base = row * row_words;
        let s_row_base = row * ng;
        for (var g: u32 = 0u; g < ng; g = g + 1u) {
            let word = w_packed[w_row_base + g * 8u + word_in_grp] >> half_shift;
            let sc = w_scales[s_row_base + g];
            let qb = w_qbiases[s_row_base + g];
            let xb = g * 64u + tx * 4u;
            let q0 = f32(word & 0xFu);
            let q1 = f32((word >> 4u) & 0xFu);
            let q2 = f32((word >> 8u) & 0xFu);
            let q3 = f32((word >> 12u) & 0xFu);
            acc = fma(fma(q0, sc, qb), x_in[xb], acc);
            acc = fma(fma(q1, sc, qb), x_in[xb + 1u], acc);
            acc = fma(fma(q2, sc, qb), x_in[xb + 2u], acc);
            acc = fma(fma(q3, sc, qb), x_in[xb + 3u], acc);
        }
    }
    smem[sm_idx] = acc;
    workgroupBarrier();
    if (tx < 8u) { smem[sm_idx] = smem[sm_idx] + smem[sm_idx + 8u]; }
    workgroupBarrier();
    if (tx < 4u) { smem[sm_idx] = smem[sm_idx] + smem[sm_idx + 4u]; }
    workgroupBarrier();
    if (tx < 2u) { smem[sm_idx] = smem[sm_idx] + smem[sm_idx + 2u]; }
    workgroupBarrier();
    if (tx == 0u && row < gp.out_dim) {
        var res = smem[sm_idx] + smem[sm_idx + 1u];
        if (gp.has_bias != 0u) { res = res + w_bias[row]; }
        y_out[row] = res;
    }
}

// 4 rows per workgroup, 16 threads per row (each thread reads ONE coalesced u32 = 4 u8s per group).
@compute @workgroup_size(16, 4)
fn q8_gemv(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.x * 4u + lid.y;
    let tx = lid.x; // 0..16 -> 1 u32 = 4 bytes = 4 elements per 64-element group
    let sm_idx = lid.y * 16u + tx;
    var acc: f32 = 0.0;
    if (row < gp.out_dim) {
        let ng = gp.n_groups;
        let row_words = ng * 16u;
        let w_row_base = row * row_words;
        let s_row_base = row * ng;
        for (var g: u32 = 0u; g < ng; g = g + 1u) {
            let word = w_packed[w_row_base + g * 16u + tx];
            let sc = w_scales[s_row_base + g];
            let qb = w_qbiases[s_row_base + g];
            let xb = g * 64u + tx * 4u;
            let q0 = f32(word & 0xFFu);
            let q1 = f32((word >> 8u) & 0xFFu);
            let q2 = f32((word >> 16u) & 0xFFu);
            let q3 = f32((word >> 24u) & 0xFFu);
            acc = fma(fma(q0, sc, qb), x_in[xb], acc);
            acc = fma(fma(q1, sc, qb), x_in[xb + 1u], acc);
            acc = fma(fma(q2, sc, qb), x_in[xb + 2u], acc);
            acc = fma(fma(q3, sc, qb), x_in[xb + 3u], acc);
        }
    }
    smem[sm_idx] = acc;
    workgroupBarrier();
    if (tx < 8u) { smem[sm_idx] = smem[sm_idx] + smem[sm_idx + 8u]; }
    workgroupBarrier();
    if (tx < 4u) { smem[sm_idx] = smem[sm_idx] + smem[sm_idx + 4u]; }
    workgroupBarrier();
    if (tx < 2u) { smem[sm_idx] = smem[sm_idx] + smem[sm_idx + 2u]; }
    workgroupBarrier();
    if (tx == 0u && row < gp.out_dim) {
        var res = smem[sm_idx] + smem[sm_idx + 1u];
        if (gp.has_bias != 0u) { res = res + w_bias[row]; }
        y_out[row] = res;
    }
}

@compute @workgroup_size(64)
fn f32_gemv(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.x;
    if (row >= gp.out_dim) { return; }
    let tid = lid.x;
    let in_dim = gp.in_dim;
    var acc: f32 = 0.0;
    let row_base = row * in_dim;
    var i: u32 = tid;
    while (i < in_dim) {
        // w_scales holds dense f32 weights for f32_gemv
        acc = fma(w_scales[row_base + i], x_in[i], acc);
        i = i + 64u;
    }
    smem[tid] = acc;
    workgroupBarrier();
    if (tid < 32u) { smem[tid] = smem[tid] + smem[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { smem[tid] = smem[tid] + smem[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { smem[tid] = smem[tid] + smem[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { smem[tid] = smem[tid] + smem[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { smem[tid] = smem[tid] + smem[tid + 2u]; }
    workgroupBarrier();
    if (tid == 0u) {
        var res = smem[0] + smem[1];
        if (gp.has_bias != 0u) { res = res + w_bias[row]; }
        y_out[row] = res;
    }
}
"#;

const WGSL_ELEM_SHADERS: &str = r#"
struct NormParams {
    dim: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> np: NormParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;
@group(0) @binding(4) var<storage, read_write> a8_xq: array<u32>;
@group(0) @binding(5) var<storage, read_write> a8_meta: array<vec2<f32>>;

var<workgroup> nsmem: array<f32, 64>;
var<workgroup> qmax: array<f32, 64>;
var<workgroup> qsum: array<f32, 64>;

// Each lane holds 4 consecutive values of one 64-element group (16 lanes per
// group). Reduce max-abs and f32 sum inside each 16-lane segment and emit the
// int8 quads plus per-group (scale, sum) metadata for the A8 GEMV path.
fn quant_seg(lid: u32, row: u32, g_base: u32, ng: u32, v: vec4f) {
    let seg = lid >> 4u;
    let tx = lid & 15u;
    let g = g_base + seg;
    qmax[lid] = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
    qsum[lid] = v.x + v.y + v.z + v.w;
    workgroupBarrier();
    var stride = 8u;
    loop {
        if (stride == 0u) { break; }
        if (tx < stride) {
            qmax[lid] = max(qmax[lid], qmax[lid + stride]);
            qsum[lid] = qsum[lid] + qsum[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (g < ng) {
        let gmax = qmax[seg * 16u];
        let scale = select(gmax / 127.0, 0.0, gmax == 0.0);
        let inv = select(127.0 / gmax, 0.0, gmax == 0.0);
        let q = clamp(vec4<i32>(round(v * inv)), vec4<i32>(-127), vec4<i32>(127));
        let packed = (bitcast<u32>(q.x) & 255u)
            | ((bitcast<u32>(q.y) & 255u) << 8u)
            | ((bitcast<u32>(q.z) & 255u) << 16u)
            | ((bitcast<u32>(q.w) & 255u) << 24u);
        a8_xq[(row * ng + g) * 16u + tx] = packed;
        if (tx == 0u) {
            a8_meta[row * ng + g] = vec2f(scale, qsum[seg * 16u]);
        }
    }
    workgroupBarrier();
}

@compute @workgroup_size(64)
fn rms_norm_op(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) lid: u32) {
    let tid = lid;
    let dim = np.dim;
    let row = wg.y;
    let base_row = row * dim;
    let chunks = (dim + 255u) / 256u;
    var ss: f32 = 0.0;
    for (var c = 0u; c < chunks; c = c + 1u) {
        let base = c * 256u + tid * 4u;
        if (base < dim) {
            let v = vec4f(src[base_row + base], src[base_row + base + 1u], src[base_row + base + 2u], src[base_row + base + 3u]);
            ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ss))));
        }
    }
    nsmem[tid] = ss;
    workgroupBarrier();
    if (tid < 32u) { nsmem[tid] = nsmem[tid] + nsmem[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { nsmem[tid] = nsmem[tid] + nsmem[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { nsmem[tid] = nsmem[tid] + nsmem[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { nsmem[tid] = nsmem[tid] + nsmem[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { nsmem[tid] = nsmem[tid] + nsmem[tid + 2u]; }
    workgroupBarrier();
    let inv = inverseSqrt((nsmem[0] + nsmem[1]) / f32(dim) + np.eps);
    let ng = dim / 64u;
    for (var c = 0u; c < chunks; c = c + 1u) {
        let base = c * 256u + tid * 4u;
        var o = vec4f(0.0);
        if (base < dim) {
            let v = vec4f(src[base_row + base], src[base_row + base + 1u], src[base_row + base + 2u], src[base_row + base + 3u]);
            let w = vec4f(weight[base], weight[base + 1u], weight[base + 2u], weight[base + 3u]);
            o = v * inv * w;
            dst[base_row + base] = o.x;
            dst[base_row + base + 1u] = o.y;
            dst[base_row + base + 2u] = o.z;
            dst[base_row + base + 3u] = o.w;
        }
        quant_seg(tid, row, c * 4u, ng, o);
    }
}

@compute @workgroup_size(64)
fn swiglu_op(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) lid: u32) {
    let ff = np.dim;
    let ng = ff / 64u;
    let row = wg.y;
    let base = wg.x * 256u + lid * 4u;
    var o = vec4f(0.0);
    if (base < ff) {
        let sg = row * 2u * ff;
        let g = vec4f(src[sg + base], src[sg + base + 1u], src[sg + base + 2u], src[sg + base + 3u]);
        let u = vec4f(src[sg + ff + base], src[sg + ff + base + 1u], src[sg + ff + base + 2u], src[sg + ff + base + 3u]);
        o = (g / (vec4f(1.0) + exp(-g))) * u;
        let db = row * ff + base;
        dst[db] = o.x;
        dst[db + 1u] = o.y;
        dst[db + 2u] = o.z;
        dst[db + 3u] = o.w;
    }
    quant_seg(lid, row, wg.x * 4u, ng, o);
}

@compute @workgroup_size(64)
fn add_silu_op(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) lid: u32) {
    let dim = np.dim;
    let ng = dim / 64u;
    let base = wg.x * 256u + lid * 4u;
    var o = vec4f(0.0);
    if (base < dim) {
        let s = vec4f(src[base], src[base + 1u], src[base + 2u], src[base + 3u]);
        let w = vec4f(weight[base], weight[base + 1u], weight[base + 2u], weight[base + 3u]);
        let v = s + w;
        o = v / (vec4f(1.0) + exp(-v));
        dst[base] = o.x;
        dst[base + 1u] = o.y;
        dst[base + 2u] = o.z;
        dst[base + 3u] = o.w;
    }
    quant_seg(lid, 0u, wg.x * 4u, ng, o);
}

@compute @workgroup_size(64)
fn add_vec_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= np.dim) { return; }
    dst[i] = src[i] + weight[i];
}

@compute @workgroup_size(64)
fn residual(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < np.dim) {
        let i = id.y * np.dim + id.x;
        dst[i] += src[i];
    }
}
"#;

const WGSL_RMS_FUSED_SHADER: &str = r#"
struct NormParams {
    dim: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
}
@group(0) @binding(0) var<uniform> np: NormParams;
@group(0) @binding(1) var<storage, read> delta: array<f32>;
@group(0) @binding(2) var<storage, read> post_w: array<f32>;
@group(0) @binding(3) var<storage, read> next_w: array<f32>;
@group(0) @binding(4) var<storage, read_write> x_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> norm_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> a8_xq: array<u32>;
@group(0) @binding(7) var<storage, read_write> a8_meta: array<vec2<f32>>;

var<workgroup> smem1: array<f32, 64>;
var<workgroup> smem2: array<f32, 64>;
var<workgroup> qmax: array<f32, 64>;
var<workgroup> qsum: array<f32, 64>;

fn quant_seg(lid: u32, row: u32, g_base: u32, ng: u32, v: vec4f) {
    let seg = lid >> 4u;
    let tx = lid & 15u;
    let g = g_base + seg;
    qmax[lid] = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
    qsum[lid] = v.x + v.y + v.z + v.w;
    workgroupBarrier();
    var stride = 8u;
    loop {
        if (stride == 0u) { break; }
        if (tx < stride) {
            qmax[lid] = max(qmax[lid], qmax[lid + stride]);
            qsum[lid] = qsum[lid] + qsum[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (g < ng) {
        let gmax = qmax[seg * 16u];
        let scale = select(gmax / 127.0, 0.0, gmax == 0.0);
        let inv = select(127.0 / gmax, 0.0, gmax == 0.0);
        let q = clamp(vec4<i32>(round(v * inv)), vec4<i32>(-127), vec4<i32>(127));
        let packed = (bitcast<u32>(q.x) & 255u)
            | ((bitcast<u32>(q.y) & 255u) << 8u)
            | ((bitcast<u32>(q.z) & 255u) << 16u)
            | ((bitcast<u32>(q.w) & 255u) << 24u);
        a8_xq[(row * ng + g) * 16u + tx] = packed;
        if (tx == 0u) {
            a8_meta[row * ng + g] = vec2f(scale, qsum[seg * 16u]);
        }
    }
    workgroupBarrier();
}

@compute @workgroup_size(64)
fn rms_post_pre(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) lid: u32) {
    let tid = lid;
    let dim = np.dim;
    let row = wg.y;
    let base_row = row * dim;
    let chunks = (dim + 255u) / 256u;
    var ss1: f32 = 0.0;
    for (var c = 0u; c < chunks; c = c + 1u) {
        let base = c * 256u + tid * 4u;
        if (base < dim) {
            let v = vec4f(delta[base_row + base], delta[base_row + base + 1u], delta[base_row + base + 2u], delta[base_row + base + 3u]);
            ss1 = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ss1))));
        }
    }
    smem1[tid] = ss1;
    workgroupBarrier();
    if (tid < 32u) { smem1[tid] = smem1[tid] + smem1[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { smem1[tid] = smem1[tid] + smem1[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { smem1[tid] = smem1[tid] + smem1[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { smem1[tid] = smem1[tid] + smem1[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { smem1[tid] = smem1[tid] + smem1[tid + 2u]; }
    workgroupBarrier();
    let inv1 = inverseSqrt((smem1[0] + smem1[1]) / f32(dim) + np.eps);

    var ss2: f32 = 0.0;
    for (var c = 0u; c < chunks; c = c + 1u) {
        let base = c * 256u + tid * 4u;
        if (base < dim) {
            let d = vec4f(delta[base_row + base], delta[base_row + base + 1u], delta[base_row + base + 2u], delta[base_row + base + 3u]);
            let pw = vec4f(post_w[base], post_w[base + 1u], post_w[base + 2u], post_w[base + 3u]);
            let a = vec4f(x_buf[base_row + base], x_buf[base_row + base + 1u], x_buf[base_row + base + 2u], x_buf[base_row + base + 3u]) + d * inv1 * pw;
            x_buf[base_row + base] = a.x;
            x_buf[base_row + base + 1u] = a.y;
            x_buf[base_row + base + 2u] = a.z;
            x_buf[base_row + base + 3u] = a.w;
            ss2 = fma(a.x, a.x, fma(a.y, a.y, fma(a.z, a.z, fma(a.w, a.w, ss2))));
        }
    }
    smem2[tid] = ss2;
    workgroupBarrier();
    if (tid < 32u) { smem2[tid] = smem2[tid] + smem2[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { smem2[tid] = smem2[tid] + smem2[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { smem2[tid] = smem2[tid] + smem2[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { smem2[tid] = smem2[tid] + smem2[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { smem2[tid] = smem2[tid] + smem2[tid + 2u]; }
    workgroupBarrier();
    let inv2 = inverseSqrt((smem2[0] + smem2[1]) / f32(dim) + np.eps);

    let ng = dim / 64u;
    for (var c = 0u; c < chunks; c = c + 1u) {
        let base = c * 256u + tid * 4u;
        var o = vec4f(0.0);
        if (base < dim) {
            let a = vec4f(x_buf[base_row + base], x_buf[base_row + base + 1u], x_buf[base_row + base + 2u], x_buf[base_row + base + 3u]);
            let nw = vec4f(next_w[base], next_w[base + 1u], next_w[base + 2u], next_w[base + 3u]);
            o = a * inv2 * nw;
            norm_out[base_row + base] = o.x;
            norm_out[base_row + base + 1u] = o.y;
            norm_out[base_row + base + 2u] = o.z;
            norm_out[base_row + base + 3u] = o.w;
        }
        quant_seg(tid, row, c * 4u, ng, o);
    }
}
"#;

const WGSL_ATTN_SHADERS: &str = r#"
struct AttnParams {
    d_model: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rope_dims: u32,
    capacity: u32,
    flags: u32, // bit0=gated, bit1=has_qk_norm, bit2=has_v_res, bit3=return_v0
    scale: f32,
}

@group(0) @binding(0) var<uniform> ap: AttnParams;
@group(0) @binding(1) var<storage, read> proj_buf: array<f32>;
@group(0) @binding(2) var<storage, read> q_norm_w: array<f32>;
@group(0) @binding(3) var<storage, read> k_norm_w: array<f32>;
@group(0) @binding(4) var<storage, read> v_res_lam: array<f32>;
@group(0) @binding(5) var<storage, read_write> v0_buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(7) var<storage, read_write> v_cache: array<f32>;
@group(0) @binding(8) var<storage, read_write> attn_out: array<f32>;

// xy = causal position and prefix length (zero during decoding)
@group(0) @binding(9) var<uniform> pos: vec2u;
@group(0) @binding(10) var<storage, read_write> a8_xq: array<u32>;
@group(0) @binding(11) var<storage, read_write> a8_meta: array<vec2<f32>>;
var<workgroup> scores: array<f32, 2048>;
var<workgroup> parts: array<vec2f, 256>;
var<workgroup> asmem: array<f32, 64>;
var<workgroup> kv_tmp: array<f32, 64>;

@compute @workgroup_size(64)
fn kv_update(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let kh = wg.x;
    if (kh >= ap.num_kv_heads) { return; }
    let d = lid.x; // assumes head_dim == 64
    let kv_dim = ap.num_kv_heads * ap.head_dim;
    let gated = (ap.flags & 1u) != 0u;
    let has_qk = (ap.flags & 2u) != 0u;
    let has_vres = (ap.flags & 4u) != 0u;
    let ret_v0 = (ap.flags & 8u) != 0u;
    let width = select(ap.d_model, 2u * ap.d_model, gated);
    let kv_off = width + wg.y * (width + 2u * kv_dim);

    // 1. K: load, RMSNorm, partial RoPE, store into k_cache[kh, slot, d]
    let k_raw = proj_buf[kv_off + kh * 64u + d];
    var k_val = k_raw;
    if (has_qk) {
        asmem[d] = k_raw * k_raw;
        workgroupBarrier();
        if (d < 32u) { asmem[d] = asmem[d] + asmem[d + 32u]; }
        workgroupBarrier();
        if (d < 16u) { asmem[d] = asmem[d] + asmem[d + 16u]; }
        workgroupBarrier();
        if (d < 8u) { asmem[d] = asmem[d] + asmem[d + 8u]; }
        workgroupBarrier();
        if (d < 4u) { asmem[d] = asmem[d] + asmem[d + 4u]; }
        workgroupBarrier();
        if (d < 2u) { asmem[d] = asmem[d] + asmem[d + 2u]; }
        workgroupBarrier();
        let inv = inverseSqrt((asmem[0] + asmem[1]) / 64.0 + 1e-6);
        k_val = k_raw * inv * k_norm_w[d];
    }
    kv_tmp[d] = k_val;
    workgroupBarrier();
    var k_rot = k_val;
    if (d < ap.rope_dims) {
        let pair = d >> 1u;
        let is_odd = (d & 1u) == 1u;
        let freq = 1.0 / pow(10000.0, f32(2u * pair) / f32(ap.rope_dims));
        let ang = f32((pos.x + wg.y)) * freq;
        let c = cos(ang);
        let s = sin(ang);
        let x0 = kv_tmp[2u * pair];
        let x1 = kv_tmp[2u * pair + 1u];
        k_rot = select(x0 * c - x1 * s, x0 * s + x1 * c, is_odd);
    }
    let cache_idx = (kh * ap.capacity + (pos.x + wg.y)) * 64u + d;
    k_cache[(kh*64u + d)*ap.capacity + pos.x + wg.y] = k_rot;

    // 2. V: raw v0 capture + optional value residual + store into v_cache[kh, slot, d]
    let v_raw = proj_buf[kv_off + kv_dim + kh * 64u + d];
    if (ret_v0) {
        v0_buf[wg.y * kv_dim + kh * 64u + d] = v_raw;
    }
    var v_val = v_raw;
    if (has_vres) {
        let lam = v_res_lam[kh];
        v_val = (1.0 - lam) * v_raw + lam * v0_buf[wg.y * kv_dim + kh * 64u + d];
    }
    v_cache[cache_idx] = v_val;
}

@compute @workgroup_size(256)
fn sdpa_step(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg.x;
    if (h >= ap.num_heads) { return; }
    let lane = lid.x;
    let d = lane%64u; // 0..64 (head_dim == 64)
    let heads_per_kv = ap.num_heads / ap.num_kv_heads;
    let kh = h / heads_per_kv;
    let gated = (ap.flags & 1u) != 0u;
    let has_qk = (ap.flags & 2u) != 0u;

    // 1. Q: load, RMSNorm, partial RoPE
    let offset = wg.y * (select(ap.d_model, 2u * ap.d_model, gated) + 128u * ap.num_kv_heads);
    let q_raw = proj_buf[offset + h * 64u + d];
    var q_val = q_raw;
    if (has_qk) {
        if (lane<64u) {asmem[d] = q_raw * q_raw;}
        workgroupBarrier();
        if (lane < 32u) { asmem[d] = asmem[d] + asmem[d + 32u]; }
        workgroupBarrier();
        if (lane < 16u) { asmem[d] = asmem[d] + asmem[d + 16u]; }
        workgroupBarrier();
        if (lane < 8u) { asmem[d] = asmem[d] + asmem[d + 8u]; }
        workgroupBarrier();
        if (lane < 4u) { asmem[d] = asmem[d] + asmem[d + 4u]; }
        workgroupBarrier();
        if (lane < 2u) { asmem[d] = asmem[d] + asmem[d + 2u]; }
        workgroupBarrier();
        let inv = inverseSqrt((asmem[0] + asmem[1]) / 64.0 + 1e-6);
        q_val = q_raw * inv * q_norm_w[d];
    }
    if (lane<64u) {kv_tmp[d] = q_val;}
    workgroupBarrier();
    var q_rot = q_val;
    if (d < ap.rope_dims) {
        let pair = d >> 1u;
        let is_odd = (d & 1u) == 1u;
        let freq = 1.0 / pow(10000.0, f32(2u * pair) / f32(ap.rope_dims));
        let ang = f32((pos.x + wg.y)) * freq;
        let c = cos(ang);
        let s = sin(ang);
        let x0 = kv_tmp[2u * pair];
        let x1 = kv_tmp[2u * pair + 1u];
        q_rot = select(x0 * c - x1 * s, x0 * s + x1 * c, is_odd);
    }

    // One lane per key, then one lane per output channel. Tiling keeps
    // workgroup storage bounded even for a large KV cache.
    let len = max(pos.y, pos.x + wg.y + 1u);
    let base = kh * ap.capacity * 64u;
    workgroupBarrier();
    if (lane<64u) {kv_tmp[d] = q_rot * ap.scale;}
    workgroupBarrier();
    var sum = 0.0;
    var value = 0.0;
    var peak = -1e30;
    for (var first = 0u; first < len; first += 2048u) {
        let end = min(first + 2048u, len);
        var local_max = peak;
        for (var t = first+lane; t < end; t += 256u) {
            var dotp = 0.;
            for (var c = 0u; c < 64u; c++) {
                dotp = fma(kv_tmp[c], k_cache[base+c*ap.capacity+t], dotp);
            }
            scores[t-first] = dotp;
            local_max = max(local_max,dotp);
        }
        parts[lane] = vec2f(local_max,0.);
        workgroupBarrier();
        for (var stride = 128u; stride > 0u; stride /= 2u) {
            if (lane < stride) { parts[lane] = max(parts[lane],parts[lane+stride]); }
            workgroupBarrier();
        }
        let next_peak = parts[0].x;
        let scale = exp(peak-next_peak);
        value *= scale;
        sum *= scale;
        peak = next_peak;
        for (var t = first+lane; t < end; t += 256u) {
            scores[t-first] = exp(scores[t-first]-peak);
        }
        workgroupBarrier();
        for (var t = first + lane/64u; t < end; t+=4u) {
            let w = scores[t-first];
            value = fma(w,v_cache[base+t*64u+d],value);
            sum += w;
        }
        workgroupBarrier();
    }
    parts[lane] = vec2f(value,sum);
    workgroupBarrier();
    if (lane < 64u) {
        let result = parts[d] + parts[d+64u] + parts[d+128u] + parts[d+192u];
        var out_v = result.x / result.y;
        if (gated) {
            let g = proj_buf[offset + ap.d_model + h * 64u + d];
            out_v = out_v * (1.0 / (1.0 + exp(-g)));
        }
        attn_out[wg.y * ap.d_model + h * 64u + d] = out_v;
        kv_tmp[d] = out_v;
    }
    workgroupBarrier();
    // One head produces exactly one 64-element activation group; quantize it
    // for the following Q8 out_proj with lanes 0..15.
    var qv = vec4f(0.0);
    if (lane < 16u) {
        let b = lane * 4u;
        qv = vec4f(kv_tmp[b], kv_tmp[b + 1u], kv_tmp[b + 2u], kv_tmp[b + 3u]);
        asmem[lane] = max(max(abs(qv.x), abs(qv.y)), max(abs(qv.z), abs(qv.w)));
    }
    workgroupBarrier();
    if (lane < 8u) { asmem[lane] = max(asmem[lane], asmem[lane + 8u]); }
    workgroupBarrier();
    if (lane < 4u) { asmem[lane] = max(asmem[lane], asmem[lane + 4u]); }
    workgroupBarrier();
    if (lane < 2u) { asmem[lane] = max(asmem[lane], asmem[lane + 2u]); }
    workgroupBarrier();
    if (lane == 0u) { asmem[0] = max(asmem[0], asmem[1]); }
    workgroupBarrier();
    let gmax = asmem[0];
    workgroupBarrier();
    if (lane < 16u) {
        asmem[lane] = qv.x + qv.y + qv.z + qv.w;
    }
    workgroupBarrier();
    if (lane < 8u) { asmem[lane] = asmem[lane] + asmem[lane + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { asmem[lane] = asmem[lane] + asmem[lane + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { asmem[lane] = asmem[lane] + asmem[lane + 2u]; }
    workgroupBarrier();
    if (lane == 0u) { asmem[0] = asmem[0] + asmem[1]; }
    workgroupBarrier();
    if (lane < 16u) {
        let scale = select(gmax / 127.0, 0.0, gmax == 0.0);
        let inv = select(127.0 / gmax, 0.0, gmax == 0.0);
        let q = clamp(vec4<i32>(round(qv * inv)), vec4<i32>(-127), vec4<i32>(127));
        let packed = (bitcast<u32>(q.x) & 255u)
            | ((bitcast<u32>(q.y) & 255u) << 8u)
            | ((bitcast<u32>(q.z) & 255u) << 16u)
            | ((bitcast<u32>(q.w) & 255u) << 24u);
        let gidx = wg.y * ap.num_heads + h;
        a8_xq[gidx * 16u + lane] = packed;
        if (lane == 0u) {
            a8_meta[gidx] = vec2f(scale, asmem[0]);
        }
    }
}
"#;

const WGSL_FLOW_SHADERS: &str = r#"
struct FlowOpParams {
    dim: u32,
    mod_offset: u32,
    has_affine: u32,
    eps: f32,
}

@group(0) @binding(0) var<uniform> fp: FlowOpParams;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> ln_w: array<f32>;
@group(0) @binding(3) var<storage, read> ln_b: array<f32>;
@group(0) @binding(4) var<storage, read> mods: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> a8_xq: array<u32>;
@group(0) @binding(7) var<storage, read_write> a8_meta: array<vec2<f32>>;

var<workgroup> fmean: array<f32, 64>;
var<workgroup> fvar: array<f32, 64>;
var<workgroup> qmax: array<f32, 64>;
var<workgroup> qsum: array<f32, 64>;

fn quant_seg(lid: u32, g_base: u32, ng: u32, v: vec4f) {
    let seg = lid >> 4u;
    let tx = lid & 15u;
    let g = g_base + seg;
    qmax[lid] = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
    qsum[lid] = v.x + v.y + v.z + v.w;
    workgroupBarrier();
    var stride = 8u;
    loop {
        if (stride == 0u) { break; }
        if (tx < stride) {
            qmax[lid] = max(qmax[lid], qmax[lid + stride]);
            qsum[lid] = qsum[lid] + qsum[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (g < ng) {
        let gmax = qmax[seg * 16u];
        let scale = select(gmax / 127.0, 0.0, gmax == 0.0);
        let inv = select(127.0 / gmax, 0.0, gmax == 0.0);
        let q = clamp(vec4<i32>(round(v * inv)), vec4<i32>(-127), vec4<i32>(127));
        let packed = (bitcast<u32>(q.x) & 255u)
            | ((bitcast<u32>(q.y) & 255u) << 8u)
            | ((bitcast<u32>(q.z) & 255u) << 16u)
            | ((bitcast<u32>(q.w) & 255u) << 24u);
        a8_xq[g * 16u + tx] = packed;
        if (tx == 0u) {
            a8_meta[g] = vec2f(scale, qsum[seg * 16u]);
        }
    }
    workgroupBarrier();
}

@compute @workgroup_size(64)
fn layernorm_mod(@builtin(local_invocation_index) lid: u32) {
    let tid = lid;
    let dim = fp.dim;
    let chunks = (dim + 255u) / 256u;
    var s: f32 = 0.0;
    for (var c = 0u; c < chunks; c = c + 1u) {
        let base = c * 256u + tid * 4u;
        if (base < dim) {
            s = s + x_buf[base] + x_buf[base + 1u] + x_buf[base + 2u] + x_buf[base + 3u];
        }
    }
    fmean[tid] = s;
    workgroupBarrier();
    if (tid < 32u) { fmean[tid] = fmean[tid] + fmean[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { fmean[tid] = fmean[tid] + fmean[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { fmean[tid] = fmean[tid] + fmean[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { fmean[tid] = fmean[tid] + fmean[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { fmean[tid] = fmean[tid] + fmean[tid + 2u]; }
    workgroupBarrier();
    let mean = (fmean[0] + fmean[1]) / f32(dim);

    var v: f32 = 0.0;
    for (var c = 0u; c < chunks; c = c + 1u) {
        let base = c * 256u + tid * 4u;
        if (base < dim) {
            let d0 = x_buf[base] - mean;
            let d1 = x_buf[base + 1u] - mean;
            let d2 = x_buf[base + 2u] - mean;
            let d3 = x_buf[base + 3u] - mean;
            v = fma(d0, d0, fma(d1, d1, fma(d2, d2, fma(d3, d3, v))));
        }
    }
    fvar[tid] = v;
    workgroupBarrier();
    if (tid < 32u) { fvar[tid] = fvar[tid] + fvar[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { fvar[tid] = fvar[tid] + fvar[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { fvar[tid] = fvar[tid] + fvar[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { fvar[tid] = fvar[tid] + fvar[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { fvar[tid] = fvar[tid] + fvar[tid + 2u]; }
    workgroupBarrier();
    let inv = inverseSqrt((fvar[0] + fvar[1]) / f32(dim) + fp.eps);

    let sh_off = fp.mod_offset;
    let sc_off = fp.mod_offset + dim;
    let ng = dim / 64u;
    for (var c = 0u; c < chunks; c = c + 1u) {
        let base = c * 256u + tid * 4u;
        var o = vec4f(0.0);
        if (base < dim) {
            let d = vec4f(x_buf[base], x_buf[base + 1u], x_buf[base + 2u], x_buf[base + 3u]) - vec4f(mean);
            var h = d * inv;
            if (fp.has_affine != 0u) {
                h = h * vec4f(ln_w[base], ln_w[base + 1u], ln_w[base + 2u], ln_w[base + 3u])
                    + vec4f(ln_b[base], ln_b[base + 1u], ln_b[base + 2u], ln_b[base + 3u]);
            }
            let sc = vec4f(1.0) + vec4f(mods[sc_off + base], mods[sc_off + base + 1u], mods[sc_off + base + 2u], mods[sc_off + base + 3u]);
            let sh = vec4f(mods[sh_off + base], mods[sh_off + base + 1u], mods[sh_off + base + 2u], mods[sh_off + base + 3u]);
            o = h * sc + sh;
            out_buf[base] = o.x;
            out_buf[base + 1u] = o.y;
            out_buf[base + 2u] = o.z;
            out_buf[base + 3u] = o.w;
        }
        quant_seg(tid, c * 4u, ng, o);
    }
}

@compute @workgroup_size(64)
fn silu_inplace(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) lid: u32) {
    let dim = fp.dim;
    let ng = dim / 64u;
    let base = wg.x * 256u + lid * 4u;
    var o = vec4f(0.0);
    if (base < dim) {
        let v = vec4f(out_buf[base], out_buf[base + 1u], out_buf[base + 2u], out_buf[base + 3u]);
        o = v / (vec4f(1.0) + exp(-v));
        out_buf[base] = o.x;
        out_buf[base + 1u] = o.y;
        out_buf[base + 2u] = o.z;
        out_buf[base + 3u] = o.w;
    }
    quant_seg(lid, wg.x * 4u, ng, o);
}

@compute @workgroup_size(64)
fn gated_res_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= fp.dim) { return; }
    let gt = mods[fp.mod_offset + 2u * fp.dim + i];
    out_buf[i] = out_buf[i] + gt * x_buf[i];
}
"#;

const WGSL_A8_SHARED: &str = r#"
struct PrepareParams {
    in_dim: u32,
    n_groups: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> pp: PrepareParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> xq_out: array<u32>;
@group(0) @binding(3) var<storage, read_write> xm_out: array<vec2<f32>>;

var<workgroup> prep_max: array<f32, 64>;
var<workgroup> prep_sum: array<f32, 64>;

// 4 segments of 16 lanes; each segment quantizes one 64-element group of
// one activation row into 16 int8 quads plus (scale, sum) metadata.
@compute @workgroup_size(64)
fn prepare_a8(
    @builtin(workgroup_id) wg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let seg = lid >> 4u;
    let tx = lid & 15u;
    let g = wg.x * 4u + seg;
    let row = wg.y;
    let ng = pp.n_groups;
    let valid = g < ng;
    var v = vec4f(0.0);
    if (valid) {
        let base = row * pp.in_dim + g * 64u + tx * 4u;
        v = vec4f(x_in[base], x_in[base + 1u], x_in[base + 2u], x_in[base + 3u]);
    }
    prep_max[lid] = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
    prep_sum[lid] = v.x + v.y + v.z + v.w;
    workgroupBarrier();
    var stride = 8u;
    loop {
        if (stride == 0u) { break; }
        if (tx < stride) {
            prep_max[lid] = max(prep_max[lid], prep_max[lid + stride]);
            prep_sum[lid] = prep_sum[lid] + prep_sum[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (valid) {
        let gmax = prep_max[seg * 16u];
        let scale = select(gmax / 127.0, 0.0, gmax == 0.0);
        let inv = select(127.0 / gmax, 0.0, gmax == 0.0);
        let q = clamp(vec4<i32>(round(v * inv)), vec4<i32>(-127), vec4<i32>(127));
        let packed = (bitcast<u32>(q.x) & 255u)
            | ((bitcast<u32>(q.y) & 255u) << 8u)
            | ((bitcast<u32>(q.z) & 255u) << 16u)
            | ((bitcast<u32>(q.w) & 255u) << 24u);
        xq_out[(row * ng + g) * 16u + tx] = packed;
        if (tx == 0u) {
            xm_out[row * ng + g] = vec2f(scale, prep_sum[seg * 16u]);
        }
    }
}

"#;

const WGSL_A8_SIMD: &str = r#"
struct A8Params {
    in_dim: u32,
    out_dim: u32,
    n_groups: u32,
    has_bias: u32,
}

@group(0) @binding(0) var<uniform> gp: A8Params;
@group(0) @binding(1) var<storage, read> xq: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> w_packed: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> w_sg: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> w_bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(6) var<storage, read> x_meta: array<vec2<f32>>;

var<workgroup> a8_red: array<f32, 128>;

// 8 lanes per output row, 16 rows per workgroup. Each lane loads one
// vec2<u32> (8 weights) per 64-element group and runs two DP4A ops. Q8 codes
// are shifted to signed int8 with xor 0x80; w_sg holds (scale, 128*scale+qbias)
// and x_meta holds (x_scale, sum_x). The bias term is folded into a separate
// per-group pass so the main loop stays branch-free.
fn a8_row(row: u32, l: u32) -> f32 {
    let ng = gp.n_groups;
    let w_row = row * ng * 8u;
    let s_row = row * ng;
    var acc = 0.0;
    var g = 0u;
    loop {
        if (g + 2u > ng) { break; }
        let w1 = w_packed[w_row + g * 8u + l];
        let w2 = w_packed[w_row + (g + 1u) * 8u + l];
        let x1 = xq[g * 8u + l];
        let x2 = xq[(g + 1u) * 8u + l];
        let d1 = dot4I8Packed(w1.x ^ 0x80808080u, x1.x) + dot4I8Packed(w1.y ^ 0x80808080u, x1.y);
        let d2 = dot4I8Packed(w2.x ^ 0x80808080u, x2.x) + dot4I8Packed(w2.y ^ 0x80808080u, x2.y);
        let s1 = w_sg[s_row + g];
        let s2 = w_sg[s_row + g + 1u];
        let m1 = x_meta[g];
        let m2 = x_meta[g + 1u];
        acc = fma(f32(d1), s1.x * m1.x, acc);
        acc = fma(f32(d2), s2.x * m2.x, acc);
        g = g + 2u;
    }
    if (g < ng) {
        let w1 = w_packed[w_row + g * 8u + l];
        let x1 = xq[g * 8u + l];
        let d1 = dot4I8Packed(w1.x ^ 0x80808080u, x1.x) + dot4I8Packed(w1.y ^ 0x80808080u, x1.y);
        let s1 = w_sg[s_row + g];
        let m1 = x_meta[g];
        acc = fma(f32(d1), s1.x * m1.x, acc);
    }
    var gl = l;
    loop {
        if (gl >= ng) { break; }
        let s = w_sg[s_row + gl];
        let m = x_meta[gl];
        acc = fma(s.y, m.y, acc);
        gl = gl + 8u;
    }
    return acc;
}

@compute @workgroup_size(128)
fn q8_a8_simd(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) lid: u32) {
    let row = wg.x * 16u + (lid >> 3u);
    let l = lid & 7u;
    var acc = 0.0;
    if (row < gp.out_dim) {
        acc = a8_row(row, l);
    }
    acc = acc + subgroupShuffleXor(acc, 4u);
    acc = acc + subgroupShuffleXor(acc, 2u);
    acc = acc + subgroupShuffleXor(acc, 1u);
    if (l == 0u && row < gp.out_dim) {
        var res = acc;
        if (gp.has_bias != 0u) { res = res + w_bias[row]; }
        y_out[row] = res;
    }
}

"#;

const WGSL_A8_PORTABLE: &str = r#"
struct A8Params {
    in_dim: u32,
    out_dim: u32,
    n_groups: u32,
    has_bias: u32,
}

@group(0) @binding(0) var<uniform> gp: A8Params;
@group(0) @binding(1) var<storage, read> xq: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> w_packed: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> w_sg: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> w_bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(6) var<storage, read> x_meta: array<vec2<f32>>;

var<workgroup> a8_red: array<f32, 128>;

// 8 lanes per output row, 16 rows per workgroup. Each lane loads one
// vec2<u32> (8 weights) per 64-element group and runs two DP4A ops. Q8 codes
// are shifted to signed int8 with xor 0x80; w_sg holds (scale, 128*scale+qbias)
// and x_meta holds (x_scale, sum_x). The bias term is folded into a separate
// per-group pass so the main loop stays branch-free.
fn a8_row(row: u32, l: u32) -> f32 {
    let ng = gp.n_groups;
    let w_row = row * ng * 8u;
    let s_row = row * ng;
    var acc = 0.0;
    var g = 0u;
    loop {
        if (g + 2u > ng) { break; }
        let w1 = w_packed[w_row + g * 8u + l];
        let w2 = w_packed[w_row + (g + 1u) * 8u + l];
        let x1 = xq[g * 8u + l];
        let x2 = xq[(g + 1u) * 8u + l];
        let d1 = dot4I8Packed(w1.x ^ 0x80808080u, x1.x) + dot4I8Packed(w1.y ^ 0x80808080u, x1.y);
        let d2 = dot4I8Packed(w2.x ^ 0x80808080u, x2.x) + dot4I8Packed(w2.y ^ 0x80808080u, x2.y);
        let s1 = w_sg[s_row + g];
        let s2 = w_sg[s_row + g + 1u];
        let m1 = x_meta[g];
        let m2 = x_meta[g + 1u];
        acc = fma(f32(d1), s1.x * m1.x, acc);
        acc = fma(f32(d2), s2.x * m2.x, acc);
        g = g + 2u;
    }
    if (g < ng) {
        let w1 = w_packed[w_row + g * 8u + l];
        let x1 = xq[g * 8u + l];
        let d1 = dot4I8Packed(w1.x ^ 0x80808080u, x1.x) + dot4I8Packed(w1.y ^ 0x80808080u, x1.y);
        let s1 = w_sg[s_row + g];
        let m1 = x_meta[g];
        acc = fma(f32(d1), s1.x * m1.x, acc);
    }
    var gl = l;
    loop {
        if (gl >= ng) { break; }
        let s = w_sg[s_row + gl];
        let m = x_meta[gl];
        acc = fma(s.y, m.y, acc);
        gl = gl + 8u;
    }
    return acc;
}

@compute @workgroup_size(128)
fn q8_a8_portable(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) lid: u32) {
    let row = wg.x * 16u + (lid >> 3u);
    let l = lid & 7u;
    var acc = 0.0;
    if (row < gp.out_dim) {
        acc = a8_row(row, l);
    }
    a8_red[lid] = acc;
    workgroupBarrier();
    if (l < 4u) { a8_red[lid] = a8_red[lid] + a8_red[lid + 4u]; }
    workgroupBarrier();
    if (l < 2u) { a8_red[lid] = a8_red[lid] + a8_red[lid + 2u]; }
    workgroupBarrier();
    if (l == 0u && row < gp.out_dim) {
        var res = a8_red[lid] + a8_red[lid + 1u];
        if (gp.has_bias != 0u) { res = res + w_bias[row]; }
        y_out[row] = res;
    }
}
"#;

const WGSL_A8_MM: &str = r#"
struct MmParams {
    in_dim: u32,
    out_dim: u32,
    n_groups: u32,
    has_bias: u32,
}

@group(0) @binding(0) var<uniform> gp: MmParams;
@group(0) @binding(1) var<storage, read> xq: array<u32>;
@group(0) @binding(2) var<storage, read> x_meta: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> w_packed: array<u32>;
@group(0) @binding(4) var<storage, read> w_sg: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> w_bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> y_out: array<f32>;

var<workgroup> sa: array<u32, 544>;      // 32 rows x 17 quads
var<workgroup> sw: array<u32, 1088>;     // 16 quads x 68 cols
var<workgroup> sw_meta: array<vec2<f32>, 64>;
var<workgroup> sa_meta: array<vec2<f32>, 32>;

// 32 tokens x 64 outputs per workgroup (16x8 threads, 4 rows x 4 cols each).
// Per 64-element group: stage 32 activation rows and the 64-column weight
// tile in shared memory, run DP4A, then apply the ordered FP32 group epilogue.
@compute @workgroup_size(16, 8)
fn q8_mm_a8(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
    let row0 = wg.y * 32u;
    let col0 = wg.x * 64u;
    let ng = gp.n_groups;
    let tid = lid.y * 16u + lid.x;
    let cq = lid.x;
    let rbase = lid.y * 4u;
    var acc0 = vec4f(0.0);
    var acc1 = vec4f(0.0);
    var acc2 = vec4f(0.0);
    var acc3 = vec4f(0.0);
    for (var g = 0u; g < ng; g = g + 1u) {
        for (var p = 0u; p < 4u; p = p + 1u) {
            let idx = tid + p * 128u;
            let r = idx >> 4u;
            let j = idx & 15u;
            sa[r * 17u + j] = xq[((row0 + r) * ng + g) * 16u + j];
        }
        for (var p = 0u; p < 8u; p = p + 1u) {
            let idx = tid + p * 128u;
            let c = idx >> 4u;
            let j = idx & 15u;
            let col = col0 + c;
            var v = 0u;
            if (col < gp.out_dim) {
                v = w_packed[(col * ng + g) * 16u + j] ^ 0x80808080u;
            }
            sw[j * 68u + c] = v;
        }
        if (tid < 64u) {
            let col = col0 + tid;
            var sm = vec2f(0.0);
            if (col < gp.out_dim) {
                sm = w_sg[col * ng + g];
            }
            sw_meta[tid] = sm;
        }
        if (tid < 32u) {
            sa_meta[tid] = x_meta[(row0 + tid) * ng + g];
        }
        workgroupBarrier();
        var d0 = vec4<i32>(0);
        var d1 = vec4<i32>(0);
        var d2 = vec4<i32>(0);
        var d3 = vec4<i32>(0);
        for (var j = 0u; j < 16u; j = j + 1u) {
            let wi = j * 68u + cq * 4u;
            let w0 = sw[wi];
            let w1 = sw[wi + 1u];
            let w2 = sw[wi + 2u];
            let w3 = sw[wi + 3u];
            let a0 = sa[(rbase + 0u) * 17u + j];
            let a1 = sa[(rbase + 1u) * 17u + j];
            let a2 = sa[(rbase + 2u) * 17u + j];
            let a3 = sa[(rbase + 3u) * 17u + j];
            d0 += vec4<i32>(dot4I8Packed(a0, w0), dot4I8Packed(a0, w1), dot4I8Packed(a0, w2), dot4I8Packed(a0, w3));
            d1 += vec4<i32>(dot4I8Packed(a1, w0), dot4I8Packed(a1, w1), dot4I8Packed(a1, w2), dot4I8Packed(a1, w3));
            d2 += vec4<i32>(dot4I8Packed(a2, w0), dot4I8Packed(a2, w1), dot4I8Packed(a2, w2), dot4I8Packed(a2, w3));
            d3 += vec4<i32>(dot4I8Packed(a3, w0), dot4I8Packed(a3, w1), dot4I8Packed(a3, w2), dot4I8Packed(a3, w3));
        }
        let m0 = sa_meta[rbase + 0u];
        let m1 = sa_meta[rbase + 1u];
        let m2 = sa_meta[rbase + 2u];
        let m3 = sa_meta[rbase + 3u];
        let s0 = sw_meta[cq * 4u];
        let s1 = sw_meta[cq * 4u + 1u];
        let s2 = sw_meta[cq * 4u + 2u];
        let s3 = sw_meta[cq * 4u + 3u];
        let wsc = vec4f(s0.x, s1.x, s2.x, s3.x);
        let wgb = vec4f(s0.y, s1.y, s2.y, s3.y);
        acc0 = fma(vec4f(d0), m0.x * wsc, acc0);
        acc0 = fma(wgb, vec4f(m0.y), acc0);
        acc1 = fma(vec4f(d1), m1.x * wsc, acc1);
        acc1 = fma(wgb, vec4f(m1.y), acc1);
        acc2 = fma(vec4f(d2), m2.x * wsc, acc2);
        acc2 = fma(wgb, vec4f(m2.y), acc2);
        acc3 = fma(vec4f(d3), m3.x * wsc, acc3);
        acc3 = fma(wgb, vec4f(m3.y), acc3);
        workgroupBarrier();
    }
    let c0 = col0 + cq * 4u;
    if (c0 < gp.out_dim) {
        var bv = vec4f(0.0);
        if (gp.has_bias != 0u) {
            bv = vec4f(
                w_bias[c0],
                w_bias[min(c0 + 1u, gp.out_dim - 1u)],
                w_bias[min(c0 + 2u, gp.out_dim - 1u)],
                w_bias[min(c0 + 3u, gp.out_dim - 1u)],
            );
        }
        let n = gp.out_dim;
        let r0 = row0 + rbase;
        let o0 = r0 * n + c0;
        if (c0 + 3u < n) {
            y_out[o0] = acc0.x + bv.x;
            y_out[o0 + 1u] = acc0.y + bv.y;
            y_out[o0 + 2u] = acc0.z + bv.z;
            y_out[o0 + 3u] = acc0.w + bv.w;
            let o1 = o0 + n;
            y_out[o1] = acc1.x + bv.x;
            y_out[o1 + 1u] = acc1.y + bv.y;
            y_out[o1 + 2u] = acc1.z + bv.z;
            y_out[o1 + 3u] = acc1.w + bv.w;
            let o2 = o1 + n;
            y_out[o2] = acc2.x + bv.x;
            y_out[o2 + 1u] = acc2.y + bv.y;
            y_out[o2 + 2u] = acc2.z + bv.z;
            y_out[o2 + 3u] = acc2.w + bv.w;
            let o3 = o2 + n;
            y_out[o3] = acc3.x + bv.x;
            y_out[o3 + 1u] = acc3.y + bv.y;
            y_out[o3 + 2u] = acc3.z + bv.z;
            y_out[o3 + 3u] = acc3.w + bv.w;
        } else {
            for (var r = 0u; r < 4u; r = r + 1u) {
                let a = select(select(acc2, acc3, r == 3u), select(acc0, acc1, r == 1u), r < 2u);
                let ob = (r0 + r) * n + c0;
                for (var k = 0u; k < 4u; k = k + 1u) {
                    if (c0 + k < n) {
                        y_out[ob + k] = a[k] + bv[k];
                    }
                }
            }
        }
    }
}
"#;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PrepareParams {
    in_dim: u32,
    n_groups: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GemvParams {
    in_dim: u32,
    out_dim: u32,
    n_groups: u32,
    has_bias: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct NormParams {
    dim: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct AttnParams {
    d_model: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rope_dims: u32,
    capacity: u32,
    flags: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FlowOpParams {
    dim: u32,
    mod_offset: u32,
    has_affine: u32,
    eps: f32,
}

#[derive(Clone, Copy)]
enum GpuLinearKind {
    Q4,
    Q8,
    F32,
}

struct GpuLinear {
    kind: GpuLinearKind,
    out_dim: u32,
    params: GemvParams,
    params_buf: wgpu::Buffer,
    packed_buf: wgpu::Buffer,
    scales_buf: wgpu::Buffer,
    qbiases_buf: wgpu::Buffer,
    sg_buf: wgpu::Buffer,
    bias_buf: wgpu::Buffer,
}

fn group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect::<Vec<_>>(),
    })
}

impl GpuLinear {
    /// True when this linear uses 64-element Q8 groups matching the A8 shaders.
    fn is_a8_q8(&self) -> bool {
        matches!(self.kind, GpuLinearKind::Q8)
            && self.params.n_groups > 0
            && self.params.in_dim == self.params.n_groups * 64
    }

    fn bind(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        group(
            device,
            layout,
            &[
                &self.params_buf,
                x,
                &self.packed_buf,
                &self.scales_buf,
                &self.qbiases_buf,
                &self.bias_buf,
                y,
            ],
        )
    }

    /// Bind the quantized-int8 activation scratch for the A8 GEMV path.
    fn bind_a8(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        xq: &wgpu::Buffer,
        x_meta: &wgpu::Buffer,
        y: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        group(
            device,
            layout,
            &[
                &self.params_buf,
                xq,
                &self.packed_buf,
                &self.sg_buf,
                &self.bias_buf,
                y,
                x_meta,
            ],
        )
    }

    fn bind_mm_a8(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        xq: &wgpu::Buffer,
        x_meta: &wgpu::Buffer,
        y: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        group(
            device,
            layout,
            &[
                &self.params_buf,
                xq,
                x_meta,
                &self.packed_buf,
                &self.sg_buf,
                &self.bias_buf,
                y,
            ],
        )
    }

    fn upload(device: &wgpu::Device, lin: &QLinear) -> Self {
        let dummy_u32 = [0u32; 1];
        let dummy_f32 = [0.0f32; 1];
        let (kind, n_groups, packed_bytes, scales_slice, qbiases_slice): (
            GpuLinearKind,
            u32,
            &[u8],
            &[f32],
            &[f32],
        ) = match &lin.weights {
            LinearWeights::Q4 {
                packed,
                scales,
                qbiases,
                group_size,
            } => (
                GpuLinearKind::Q4,
                (lin.in_dim / *group_size) as u32,
                packed.as_slice(),
                scales.as_slice(),
                qbiases.as_slice(),
            ),
            LinearWeights::Q8 {
                packed,
                scales,
                qbiases,
                group_size,
            } => (
                GpuLinearKind::Q8,
                (lin.in_dim / *group_size) as u32,
                packed.as_slice(),
                scales.as_slice(),
                qbiases.as_slice(),
            ),
            LinearWeights::F32 { weight } => (
                GpuLinearKind::F32,
                0,
                bytemuck::cast_slice(&dummy_u32),
                weight.as_slice(),
                &dummy_f32,
            ),
        };

        let has_bias = lin.bias.is_some();
        let params = GemvParams {
            in_dim: lin.in_dim as u32,
            out_dim: lin.out_dim as u32,
            n_groups,
            has_bias: u32::from(has_bias),
        };
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gemv_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let packed_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w_packed"),
            contents: packed_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let scales_padded: Vec<f32>;
        let scales_bytes = if scales_slice.len() % 4 != 0 {
            scales_padded = scales_slice
                .iter()
                .copied()
                .chain(std::iter::repeat_n(0.0, 4 - scales_slice.len() % 4))
                .collect();
            bytemuck::cast_slice(&scales_padded)
        } else {
            bytemuck::cast_slice(scales_slice)
        };
        let scales_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w_scales"),
            contents: scales_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let qbiases_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w_qbiases"),
            contents: bytemuck::cast_slice(qbiases_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let sg_packed: Vec<f32>;
        let sg_bytes = if matches!(kind, GpuLinearKind::Q8) {
            sg_packed = scales_slice
                .iter()
                .zip(qbiases_slice)
                .flat_map(|(&s, &b)| [s, 128.0 * s + b])
                .collect();
            bytemuck::cast_slice(&sg_packed)
        } else {
            bytemuck::cast_slice(&dummy_f32)
        };
        let sg_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w_sg"),
            contents: sg_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bias_slice = lin.bias.as_deref().unwrap_or(&dummy_f32);
        let bias_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w_bias"),
            contents: bytemuck::cast_slice(bias_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        Self {
            kind,
            out_dim: lin.out_dim as u32,
            params,
            params_buf,
            packed_buf,
            scales_buf,
            qbiases_buf,
            sg_buf,
            bias_buf,
        }
    }
}

struct GpuLayer {
    norm1_w: wgpu::Buffer,
    norm1_post_w: Option<wgpu::Buffer>,
    in_proj: GpuLinear,
    q_norm_w: wgpu::Buffer,
    k_norm_w: wgpu::Buffer,
    v_res_lam: wgpu::Buffer,
    out_proj: GpuLinear,
    norm2_w: wgpu::Buffer,
    norm2_post_w: Option<wgpu::Buffer>,
    linear1: GpuLinear,
    linear2: GpuLinear,
}

struct GpuFlowBlock {
    in_ln_w: wgpu::Buffer,
    in_ln_b: wgpu::Buffer,
    mlp0: GpuLinear,
    mlp2: GpuLinear,
}

struct PrebuiltDispatch {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    wg_x: u32,
    /// Prefill override: (pipeline, bind group, width).
    batched: Option<(wgpu::ComputePipeline, wgpu::BindGroup, u32)>,
    /// Whether the prefill dispatch uses rows as grid.y (false = 1).
    prefill_y_rows: bool,
}

pub struct WgpuEngine {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,

    step_ops: Vec<PrebuiltDispatch>,

    // Autoregressive state and batch staging buffers
    prev_buf: wgpu::Buffer,
    noise_buf: wgpu::Buffer,
    next_lat_buf: wgpu::Buffer,
    eos_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    frames: wgpu::Buffer,
    position: wgpu::Buffer,
    prefix: wgpu::Buffer,
    speaker: PrebuiltDispatch,
    speaker_input: wgpu::Buffer,
    speaker_output: wgpu::Buffer,
    vocoder: Option<vocos::GpuVocos>,
    prefill_start: usize,
    transformer_end: usize,
    kv_capacity: usize,
}

/// Compile trusted, statically embedded WGSL without injected runtime checks.
fn shader_module(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ShaderModule {
    // Safety: all embedded shaders are fixed, statically reviewed WGSL. Host
    // code allocates padded row buffers (`a8_rows`, `.next_multiple_of(32)`),
    // restricts A8 kernels via `GpuLinear::is_a8_q8()` (64-element groups),
    // and gates optional `w_sg`/`w_bias` reads with explicit `if` branches.
    unsafe {
        device.create_shader_module_trusted(
            wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            },
            wgpu::ShaderRuntimeChecks::unchecked(),
        )
    }
}

fn upload_f32(device: &wgpu::Device, data: &[f32]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("f32_storage"),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn alloc_rw(device: &wgpu::Device, len_f32: usize, extra: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rw_f32"),
        size: (len_f32.max(1) * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | extra,
        mapped_at_creation: false,
    })
}

impl WgpuEngine {
    /// Async constructor (works on both native and browser WebGPU!).
    pub async fn new_async(model: &PokkaModel, kv_capacity: usize) -> Result<Self, String> {
        Self::open(model, kv_capacity, false).await
    }

    async fn open(
        model: &PokkaModel,
        kv_capacity: usize,
        hardware_only: bool,
    ) -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|e| format!("No WebGPU/GPU adapter found: {e}"))?;
        let info = adapter.get_info();
        if hardware_only && info.device_type == wgpu::DeviceType::Cpu {
            return Err("WebGPU adapter is software-only".into());
        }
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        // Metal reports a conservative family-wide minimum of four lanes.
        // Apple M-series GPUs execute a full 32-lane SIMD group.
        let simd32 = info.subgroup_min_size >= 32
            || (info.backend == wgpu::Backend::Metal && info.name.starts_with("Apple M"));
        let subgroup = adapter.features().contains(wgpu::Features::SUBGROUP);
        let simd = subgroup && simd32;
        eprintln!(
            "wgpu adapter '{}': subgroup={} min_subgroup={} simd_q8={}",
            adapter_name, subgroup, info.subgroup_min_size, simd
        );

        let required_limits = adapter.limits();

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("pokka_wgpu"),
                required_features: if simd {
                    wgpu::Features::SUBGROUP
                } else {
                    wgpu::Features::empty()
                },
                required_limits,
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("Failed to request GPU device: {e}"))?;

        Self::from_device(device, queue, adapter_name, model, kv_capacity)
    }

    #[cfg(feature = "wgpu-gpu")]
    pub fn hardware(model: &PokkaModel, kv_capacity: usize) -> Result<Self, String> {
        pollster::block_on(Self::open(model, kv_capacity, true))
    }

    #[cfg(feature = "wgpu-gpu")]
    pub fn new_blocking(model: &PokkaModel, kv_capacity: usize) -> Result<Self, String> {
        pollster::block_on(Self::new_async(model, kv_capacity))
    }

    fn from_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_name: String,
        model: &PokkaModel,
        kv_capacity: usize,
    ) -> Result<Self, String> {
        let arch = &model.config.arch;
        if arch.head_dim() != 64 {
            return Err(format!(
                "wgpu backend currently expects head_dim=64, got {}",
                arch.head_dim()
            ));
        }

        let simd = device.features().contains(wgpu::Features::SUBGROUP);
        let reduce = simd.then(|| {
            shader_module(
                &device,
                "simd_reduce",
                include_str!("wgpu_backend/reduce.wgsl"),
            )
        });
        let mod_gemv = shader_module(
            &device,
            "pokka_gemv",
            &(WGSL_SHADERS.to_owned() + include_str!("wgpu_backend/matmul.wgsl")),
        );
        let mod_elem = shader_module(&device, "pokka_elem", WGSL_ELEM_SHADERS);
        let mod_rms_fused = shader_module(&device, "pokka_rms_fused", WGSL_RMS_FUSED_SHADER);
        let mod_attn = shader_module(&device, "pokka_attn", WGSL_ATTN_SHADERS);
        let mod_flow = shader_module(&device, "pokka_flow", WGSL_FLOW_SHADERS);
        let use_a8 = simd;
        let mod_a8_prep = shader_module(&device, "pokka_a8_prep", WGSL_A8_SHARED);
        let mod_a8_mm = shader_module(&device, "pokka_a8_mm", WGSL_A8_MM);
        let mod_a8 = shader_module(
            &device,
            "pokka_a8",
            if simd { WGSL_A8_SIMD } else { WGSL_A8_PORTABLE },
        );

        let u_ty = wgpu::BufferBindingType::Uniform;
        let ro_ty = wgpu::BufferBindingType::Storage { read_only: true };
        let rw_ty = wgpu::BufferBindingType::Storage { read_only: false };
        let make_layout = |label: &str, types: &[wgpu::BufferBindingType]| {
            let entries: Vec<_> = types
                .iter()
                .enumerate()
                .map(|(i, &ty)| wgpu::BindGroupLayoutEntry {
                    binding: i as u32,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect();
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &entries,
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            (bgl, pl)
        };

        let (bgl_gemv, pl_gemv) =
            make_layout("gemv", &[u_ty, ro_ty, ro_ty, ro_ty, ro_ty, ro_ty, rw_ty]);
        let (bgl_elem, pl_elem) =
            make_layout("elem", &[u_ty, ro_ty, ro_ty, rw_ty, rw_ty, rw_ty]);
        let (bgl_rms_fused, pl_rms_fused) = make_layout(
            "rms_fused",
            &[u_ty, ro_ty, ro_ty, ro_ty, rw_ty, rw_ty, rw_ty, rw_ty],
        );
        let (bgl_attn, pl_attn) = make_layout(
            "attn",
            &[
                u_ty, ro_ty, ro_ty, ro_ty, ro_ty, rw_ty, rw_ty, rw_ty, rw_ty, u_ty, rw_ty, rw_ty,
            ],
        );
        let (bgl_flow, pl_flow) = make_layout(
            "flow",
            &[u_ty, ro_ty, ro_ty, ro_ty, ro_ty, rw_ty, rw_ty, rw_ty],
        );
        let (bgl_gemv_a8, pl_gemv_a8) = make_layout(
            "gemv_a8",
            &[u_ty, ro_ty, ro_ty, ro_ty, ro_ty, rw_ty, ro_ty],
        );
        let (bgl_prep, pl_prep) = make_layout("prep_a8", &[u_ty, ro_ty, rw_ty, rw_ty]);
        let (bgl_mm_a8, pl_mm_a8) =
            make_layout("mm_a8", &[u_ty, ro_ty, ro_ty, ro_ty, ro_ty, ro_ty, rw_ty]);

        let mk_pipe = |module: &wgpu::ShaderModule, layout: &wgpu::PipelineLayout, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(layout),
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: None,
            })
        };

        let p_q4_gemv = mk_pipe(
            reduce.as_ref().unwrap_or(&mod_gemv),
            &pl_gemv,
            if simd { "simd_q4" } else { "q4_gemv" },
        );
        let p_q8_gemv = mk_pipe(
            reduce.as_ref().unwrap_or(&mod_gemv),
            &pl_gemv,
            if simd { "simd_q8" } else { "q8_gemv" },
        );
        let p_f32_gemv = mk_pipe(
            reduce.as_ref().unwrap_or(&mod_gemv),
            &pl_gemv,
            if simd { "simd_dense" } else { "f32_gemv" },
        );
        let p_q8_a8 = mk_pipe(
            &mod_a8,
            &pl_gemv_a8,
            if simd { "q8_a8_simd" } else { "q8_a8_portable" },
        );
        let p_prepare = mk_pipe(&mod_a8_prep, &pl_prep, "prepare_a8");
        let p_q8_mm_a8 = mk_pipe(&mod_a8_mm, &pl_mm_a8, "q8_mm_a8");
        let p_rms_norm = mk_pipe(&mod_elem, &pl_elem, "rms_norm_op");
        let p_rms_fused = mk_pipe(&mod_rms_fused, &pl_rms_fused, "rms_post_pre");
        let p_swiglu = mk_pipe(&mod_elem, &pl_elem, "swiglu_op");
        let p_add_silu = mk_pipe(&mod_elem, &pl_elem, "add_silu_op");
        let p_residual = mk_pipe(&mod_elem, &pl_elem, "residual");
        let p_add_vec = mk_pipe(&mod_elem, &pl_elem, "add_vec_op");
        let p_kv_update = mk_pipe(&mod_attn, &pl_attn, "kv_update");
        let p_sdpa = mk_pipe(&mod_attn, &pl_attn, "sdpa_step");
        let p_ln_mod = mk_pipe(&mod_flow, &pl_flow, "layernorm_mod");
        let p_silu_inplace = mk_pipe(&mod_flow, &pl_flow, "silu_inplace");
        let p_gated_res_add = mk_pipe(&mod_flow, &pl_flow, "gated_res_add");

        let dummy_f32_buf = upload_f32(&device, &[0.0f32; 64]);

        let input_linear = GpuLinear::upload(&device, &model.input_linear);
        let mut layers = Vec::with_capacity(arch.num_layers);
        let mut u_attn_params = Vec::with_capacity(arch.num_layers);
        for layer in &model.transformer.layers {
            let attn = &layer.self_attn;
            let mut flags = 0u32;
            if attn.gated_attn {
                flags |= 1;
            }
            if attn.q_norm.is_some() {
                flags |= 2;
            }
            if attn.v_res_lam.is_some() {
                flags |= 4;
            }
            if attn.return_v {
                flags |= 8;
            }

            let q_norm_w = attn
                .q_norm
                .as_deref()
                .map(|w| upload_f32(&device, w))
                .unwrap_or_else(|| upload_f32(&device, &[1.0; 64]));
            let k_norm_w = attn
                .k_norm
                .as_deref()
                .map(|w| upload_f32(&device, w))
                .unwrap_or_else(|| upload_f32(&device, &[1.0; 64]));
            let v_res_lam = attn
                .v_res_lam
                .as_deref()
                .map(|w| upload_f32(&device, w))
                .unwrap_or_else(|| upload_f32(&device, &[0.0; 16]));

            let ap = AttnParams {
                d_model: arch.d_model as u32,
                num_heads: arch.num_heads as u32,
                num_kv_heads: arch.num_kv_heads as u32,
                head_dim: arch.head_dim() as u32,
                rope_dims: arch.rope_dims() as u32,
                capacity: kv_capacity as u32,
                flags,
                scale: attn.scale,
            };
            let ap_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("attn_params"),
                contents: bytemuck::bytes_of(&ap),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            u_attn_params.push(ap_buf);

            layers.push(GpuLayer {
                norm1_w: upload_f32(&device, &layer.norm1),
                norm1_post_w: layer.norm1_post.as_deref().map(|w| upload_f32(&device, w)),
                in_proj: GpuLinear::upload(&device, &attn.in_proj),
                q_norm_w,
                k_norm_w,
                v_res_lam,
                out_proj: GpuLinear::upload(&device, &attn.out_proj),
                norm2_w: upload_f32(&device, &layer.norm2),
                norm2_post_w: layer.norm2_post.as_deref().map(|w| upload_f32(&device, w)),
                linear1: GpuLinear::upload(&device, &layer.linear1),
                linear2: GpuLinear::upload(&device, &layer.linear2),
            });
        }

        let out_norm_w = upload_f32(&device, &model.out_norm);
        let z_proj = model.z_proj.as_ref().map(|z| GpuLinear::upload(&device, z));
        let out_eos = GpuLinear::upload(&device, &model.out_eos);

        let fn_net = &model.flow_net;
        let flow_input_proj = GpuLinear::upload(&device, &fn_net.input_proj);
        let flow_cond_embed = GpuLinear::upload(&device, &fn_net.cond_embed);
        let flow_t_const = upload_f32(&device, &fn_net.t_const);
        let flow_fused_adaln = GpuLinear::upload(&device, &fn_net.fused_adaln);
        let flow_final_linear = GpuLinear::upload(&device, &fn_net.final_linear);

        let mut flow_blocks = Vec::with_capacity(fn_net.res_blocks.len());
        let mut u_flow_blk_params = Vec::with_capacity(fn_net.res_blocks.len());
        let c = fn_net.model_channels as u32;
        for (bi, blk) in fn_net.res_blocks.iter().enumerate() {
            flow_blocks.push(GpuFlowBlock {
                in_ln_w: upload_f32(&device, &blk.in_ln_w),
                in_ln_b: upload_f32(&device, &blk.in_ln_b),
                mlp0: GpuLinear::upload(&device, &blk.mlp0),
                mlp2: GpuLinear::upload(&device, &blk.mlp2),
            });
            let fp = FlowOpParams {
                dim: c,
                mod_offset: (bi as u32) * 3 * c,
                has_affine: 1,
                eps: 1e-6,
            };
            u_flow_blk_params.push(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("flow_blk_params"),
                    contents: bytemuck::bytes_of(&fp),
                    usage: wgpu::BufferUsages::UNIFORM,
                }),
            );
        }
        let u_flow_final_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("flow_final_params"),
            contents: bytemuck::bytes_of(&FlowOpParams {
                dim: c,
                mod_offset: (fn_net.res_blocks.len() as u32) * 3 * c,
                has_affine: 0,
                eps: 1e-6,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let d = arch.d_model;
        let kv_dim = arch.num_kv_heads * arch.head_dim();
        let proj_dim = 2 * d + 2 * kv_dim;
        let ff = arch.dim_feedforward;
        let cond_dim = arch.cond_dim();
        let ldim = arch.ldim();
        let fc = fn_net.model_channels;

        let prev_buf = alloc_rw(&device, ldim, wgpu::BufferUsages::COPY_DST);
        let position = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("position"),
            size: 8,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let rows = kv_capacity.next_multiple_of(32);
        let x_buf = alloc_rw(&device, rows * d, wgpu::BufferUsages::COPY_DST);
        let norm_buf = alloc_rw(&device, rows * d, wgpu::BufferUsages::COPY_SRC);
        let proj_buf = alloc_rw(&device, rows * proj_dim, wgpu::BufferUsages::empty());
        let v0_buf = alloc_rw(&device, rows * kv_dim, wgpu::BufferUsages::empty());
        let attn_out_buf = alloc_rw(&device, rows * d, wgpu::BufferUsages::empty());
        let proj_out_buf = alloc_rw(&device, rows * d, wgpu::BufferUsages::empty());
        let ffn_buf = alloc_rw(&device, rows * 2 * ff, wgpu::BufferUsages::empty());
        let ffn_act_buf = alloc_rw(&device, rows * ff, wgpu::BufferUsages::empty());
        let z_buf = alloc_rw(&device, cond_dim, wgpu::BufferUsages::empty());
        let eos_buf = alloc_rw(&device, 1, wgpu::BufferUsages::COPY_SRC);
        let noise_buf = alloc_rw(&device, ldim, wgpu::BufferUsages::COPY_DST);
        let hf_buf = alloc_rw(&device, fc, wgpu::BufferUsages::empty());
        let yf_buf = alloc_rw(&device, fc, wgpu::BufferUsages::empty());
        let yf_act_buf = alloc_rw(&device, fc, wgpu::BufferUsages::empty());
        let mods_buf = alloc_rw(
            &device,
            fn_net.fused_adaln.out_dim,
            wgpu::BufferUsages::empty(),
        );
        let u_buf = alloc_rw(&device, fc, wgpu::BufferUsages::empty());
        let m1_buf = alloc_rw(&device, fc, wgpu::BufferUsages::empty());
        let m2_buf = alloc_rw(&device, fc, wgpu::BufferUsages::empty());
        let vel_buf = alloc_rw(&device, ldim, wgpu::BufferUsages::empty());
        let next_lat_buf = alloc_rw(&device, ldim, wgpu::BufferUsages::COPY_SRC);
        let frames = alloc_rw(
            &device,
            (ldim + 2) * BATCH,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        );
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("decode_readback"),
            size: ((ldim + 1) * 4 * BATCH) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let kv_elems = arch.num_kv_heads * kv_capacity * arch.head_dim();
        let k_caches: Vec<wgpu::Buffer> = (0..arch.num_layers)
            .map(|_| alloc_rw(&device, kv_elems, wgpu::BufferUsages::COPY_DST))
            .collect();
        let v_caches: Vec<wgpu::Buffer> = (0..arch.num_layers)
            .map(|_| alloc_rw(&device, kv_elems, wgpu::BufferUsages::COPY_DST))
            .collect();

        let mk_norm_u = |dim: usize| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("norm_u"),
                contents: bytemuck::bytes_of(&NormParams {
                    dim: dim as u32,
                    eps: 1e-6,
                    pad0: 0,
                    pad1: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let u_norm_d = mk_norm_u(d);
        let u_swiglu = mk_norm_u(ff);
        let u_add_silu = mk_norm_u(fc);
        let u_add_lat = mk_norm_u(ldim);

        let matrix_pipelines = [
            mk_pipe(&mod_gemv, &pl_gemv, "q4_mm"),
            mk_pipe(&mod_gemv, &pl_gemv, "q8_mm"),
            mk_pipe(&mod_gemv, &pl_gemv, "dense_mm"),
        ];
        let max_in_dim = [
            d,
            ff,
            ldim,
            cond_dim,
            fc,
            model.vocos.cfg.dim,
            model.vocos.up_proj.in_dim,
            model.vocos.head.in_dim,
        ]
        .into_iter()
        .chain(model.vocos.blocks.iter().map(|b| b.intermediate_dim))
        .max()
        .unwrap_or(64);
        let max_ng = max_in_dim.div_ceil(64).max(1);
        let a8_rows = rows.max(vocos::max_hops(model).next_multiple_of(32));
        let a8_quads = alloc_rw(&device, a8_rows * max_ng * 16, wgpu::BufferUsages::COPY_DST);
        let a8_meta = alloc_rw(&device, a8_rows * max_ng * 2, wgpu::BufferUsages::empty());
        let vectors = [p_q4_gemv, p_q8_gemv, p_f32_gemv];
        let mut step_ops: Vec<PrebuiltDispatch> = Vec::with_capacity(256);
        let project = |lin: &GpuLinear, x: &wgpu::Buffer, y: &wgpu::Buffer| {
            let idx = lin.kind as usize;
            let width = match lin.kind {
                GpuLinearKind::Q4 | GpuLinearKind::Q8 if simd => lin.out_dim,
                GpuLinearKind::Q4 | GpuLinearKind::Q8 => lin.out_dim.div_ceil(4),
                GpuLinearKind::F32 => lin.out_dim,
            };
            let bg = lin.bind(&device, &bgl_gemv, x, y);
            PrebuiltDispatch {
                pipeline: vectors[idx].clone(),
                bind_group: bg.clone(),
                wg_x: width,
                batched: Some((
                    matrix_pipelines[idx].clone(),
                    bg,
                    lin.out_dim.div_ceil(32),
                )),
                prefill_y_rows: false,
            }
        };
        let push_project = |ops: &mut Vec<PrebuiltDispatch>,
                            lin: &GpuLinear,
                            x: &wgpu::Buffer,
                            y: &wgpu::Buffer| {
            if use_a8 && lin.is_a8_q8() {
                let decode_bg = lin.bind_a8(&device, &bgl_gemv_a8, &a8_quads, &a8_meta, y);
                let prefill_bg = lin.bind_mm_a8(&device, &bgl_mm_a8, &a8_quads, &a8_meta, y);
                ops.push(PrebuiltDispatch {
                    pipeline: p_q8_a8.clone(),
                    bind_group: decode_bg,
                    wg_x: lin.out_dim.div_ceil(16),
                    batched: Some((
                        p_q8_mm_a8.clone(),
                        prefill_bg,
                        lin.out_dim.div_ceil(64),
                    )),
                    prefill_y_rows: false,
                });
            } else {
                ops.push(project(lin, x, y));
            }
        };
        let push_elem = |ops: &mut Vec<PrebuiltDispatch>,
                         pipeline: &wgpu::ComputePipeline,
                         u: &wgpu::Buffer,
                         src: &wgpu::Buffer,
                         w: &wgpu::Buffer,
                         dst: &wgpu::Buffer,
                         wg_x: u32| {
            let bg = group(
                &device,
                &bgl_elem,
                &[u, src, w, dst, &a8_quads, &a8_meta],
            );
            ops.push(PrebuiltDispatch {
                batched: None,
                pipeline: pipeline.clone(),
                bind_group: bg,
                wg_x,
                prefill_y_rows: true,
            });
        };
        let push_flow = |ops: &mut Vec<PrebuiltDispatch>,
                         pipeline: &wgpu::ComputePipeline,
                         u: &wgpu::Buffer,
                         x: &wgpu::Buffer,
                         ln_w: &wgpu::Buffer,
                         ln_b: &wgpu::Buffer,
                         mods: &wgpu::Buffer,
                         out: &wgpu::Buffer,
                         wg_x: u32| {
            let bg = group(
                &device,
                &bgl_flow,
                &[u, x, ln_w, ln_b, mods, out, &a8_quads, &a8_meta],
            );
            ops.push(PrebuiltDispatch {
                batched: None,
                pipeline: pipeline.clone(),
                bind_group: bg,
                wg_x,
                prefill_y_rows: true,
            });
        };

        let push_rms_fused =
            |ops: &mut Vec<PrebuiltDispatch>, post_w: &wgpu::Buffer, next_w: &wgpu::Buffer| {
                let bg = group(
                    &device,
                    &bgl_rms_fused,
                    &[
                        &u_norm_d,
                        &proj_out_buf,
                        post_w,
                        next_w,
                        &x_buf,
                        &norm_buf,
                        &a8_quads,
                        &a8_meta,
                    ],
                );
                ops.push(PrebuiltDispatch {
                    batched: None,
                    pipeline: p_rms_fused.clone(),
                    bind_group: bg,
                    wg_x: 1,
                    prefill_y_rows: true,
                });
            };

        let d_u = d as u32;
        let ff_u = ff as u32;
        let fc_u = fc as u32;
        let ldim_u = ldim as u32;

        // 1. x = input_linear(prev) — prev_buf has no fused A8 producer.
        step_ops.push(project(&input_linear, &prev_buf, &x_buf));
        let prefill_start = step_ops.len();

        // 2. Transformer layers
        let mut prefill_end = step_ops.len();
        let mut norm_ready = false;
        for (l_idx, layer) in layers.iter().enumerate() {
            if !norm_ready {
                push_elem(
                    &mut step_ops,
                    &p_rms_norm,
                    &u_norm_d,
                    &x_buf,
                    &layer.norm1_w,
                    &norm_buf,
                    1,
                );
            }
            push_project(&mut step_ops, &layer.in_proj, &norm_buf, &proj_buf);

            let attention = group(
                &device,
                &bgl_attn,
                &[
                    &u_attn_params[l_idx],
                    &proj_buf,
                    &layer.q_norm_w,
                    &layer.k_norm_w,
                    &layer.v_res_lam,
                    &v0_buf,
                    &k_caches[l_idx],
                    &v_caches[l_idx],
                    &attn_out_buf,
                    &position,
                    &a8_quads,
                    &a8_meta,
                ],
            );
            step_ops.push(PrebuiltDispatch {
                batched: None,
                pipeline: p_kv_update.clone(),
                bind_group: attention.clone(),
                wg_x: arch.num_kv_heads as u32,
                prefill_y_rows: true,
            });
            // Prefix outputs are discarded; only the final layer's K/V cache is needed.
            if l_idx + 1 == layers.len() {
                prefill_end = step_ops.len();
            }
            step_ops.push(PrebuiltDispatch {
                batched: None,
                pipeline: p_sdpa.clone(),
                bind_group: attention,
                wg_x: arch.num_heads as u32,
                prefill_y_rows: true,
            });

            push_project(&mut step_ops, &layer.out_proj, &attn_out_buf, &proj_out_buf);
            if let Some(np) = &layer.norm1_post_w {
                push_rms_fused(&mut step_ops, np, &layer.norm2_w);
            } else {
                push_elem(
                    &mut step_ops,
                    &p_residual,
                    &u_norm_d,
                    &proj_out_buf,
                    &dummy_f32_buf,
                    &x_buf,
                    d_u.div_ceil(64),
                );
                push_elem(
                    &mut step_ops,
                    &p_rms_norm,
                    &u_norm_d,
                    &x_buf,
                    &layer.norm2_w,
                    &norm_buf,
                    1,
                );
            }

            push_project(&mut step_ops, &layer.linear1, &norm_buf, &ffn_buf);
            push_elem(
                &mut step_ops,
                &p_swiglu,
                &u_swiglu,
                &ffn_buf,
                &dummy_f32_buf,
                &ffn_act_buf,
                ff_u.div_ceil(256),
            );
            push_project(&mut step_ops, &layer.linear2, &ffn_act_buf, &proj_out_buf);
            if let Some(np) = &layer.norm2_post_w {
                let next_w = layers.get(l_idx + 1).map_or(&out_norm_w, |nl| &nl.norm1_w);
                push_rms_fused(&mut step_ops, np, next_w);
                norm_ready = true;
            } else {
                push_elem(
                    &mut step_ops,
                    &p_residual,
                    &u_norm_d,
                    &proj_out_buf,
                    &dummy_f32_buf,
                    &x_buf,
                    d_u.div_ceil(64),
                );
                norm_ready = false;
            }
        }

        let transformer_end = prefill_end;
        // 3. out_norm -> optional z_proj -> out_eos
        if !norm_ready {
            push_elem(
                &mut step_ops,
                &p_rms_norm,
                &u_norm_d,
                &x_buf,
                &out_norm_w,
                &norm_buf,
                1,
            );
        }
        let z_src = if let Some(zp) = &z_proj {
            push_project(&mut step_ops, zp, &norm_buf, &z_buf);
            if use_a8 && (out_eos.is_a8_q8() || flow_cond_embed.is_a8_q8()) {
                let target = if flow_cond_embed.is_a8_q8() {
                    &flow_cond_embed
                } else {
                    &out_eos
                };
                let pp = PrepareParams {
                    in_dim: target.params.in_dim,
                    n_groups: target.params.n_groups,
                    pad0: 0,
                    pad1: 0,
                };
                let pp_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("prepare_params"),
                    contents: bytemuck::bytes_of(&pp),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let prep_bg = group(
                    &device,
                    &bgl_prep,
                    &[&pp_buf, &z_buf, &a8_quads, &a8_meta],
                );
                step_ops.push(PrebuiltDispatch {
                    pipeline: p_prepare.clone(),
                    bind_group: prep_bg,
                    wg_x: target.params.n_groups.div_ceil(4),
                    batched: None,
                    prefill_y_rows: true,
                });
            }
            &z_buf
        } else {
            &norm_buf
        };
        push_project(&mut step_ops, &out_eos, z_src, &eos_buf);

        // 4. Fused 1-step FlowNet — noise_buf has no fused A8 producer, and
        // leaving A8 scratch intact keeps quantized z_src valid for flow_cond_embed.
        step_ops.push(project(&flow_input_proj, &noise_buf, &hf_buf));
        push_project(&mut step_ops, &flow_cond_embed, z_src, &yf_buf);
        push_elem(
            &mut step_ops,
            &p_add_silu,
            &u_add_silu,
            &yf_buf,
            &flow_t_const,
            &yf_act_buf,
            fc_u.div_ceil(256),
        );
        push_project(&mut step_ops, &flow_fused_adaln, &yf_act_buf, &mods_buf);

        for (bi, blk) in flow_blocks.iter().enumerate() {
            let u_p = &u_flow_blk_params[bi];
            push_flow(
                &mut step_ops,
                &p_ln_mod,
                u_p,
                &hf_buf,
                &blk.in_ln_w,
                &blk.in_ln_b,
                &mods_buf,
                &u_buf,
                1,
            );
            push_project(&mut step_ops, &blk.mlp0, &u_buf, &m1_buf);
            push_flow(
                &mut step_ops,
                &p_silu_inplace,
                u_p,
                &hf_buf,
                &blk.in_ln_w,
                &blk.in_ln_b,
                &mods_buf,
                &m1_buf,
                fc_u.div_ceil(256),
            );
            push_project(&mut step_ops, &blk.mlp2, &m1_buf, &m2_buf);
            push_flow(
                &mut step_ops,
                &p_gated_res_add,
                u_p,
                &m2_buf,
                &blk.in_ln_w,
                &blk.in_ln_b,
                &mods_buf,
                &hf_buf,
                fc_u.div_ceil(64),
            );
        }
        push_flow(
            &mut step_ops,
            &p_ln_mod,
            &u_flow_final_params,
            &hf_buf,
            &dummy_f32_buf,
            &dummy_f32_buf,
            &mods_buf,
            &u_buf,
            1,
        );
        push_project(&mut step_ops, &flow_final_linear, &u_buf, &vel_buf);
        push_elem(
            &mut step_ops,
            &p_add_vec,
            &u_add_lat,
            &noise_buf,
            &vel_buf,
            &next_lat_buf,
            ldim_u.div_ceil(64),
        );

        // Bind groups retain their buffers. Reuse the normalization scratch
        // for speaker projection before the transformer starts.
        let speaker_input = alloc_rw(&device, rows * ldim, wgpu::BufferUsages::COPY_DST);
        let speaker = project(
            &GpuLinear::upload(&device, &model.speaker_proj),
            &speaker_input,
            &norm_buf,
        );
        let vocoder = vocos::GpuVocos::new(
            &device,
            model,
            &bgl_gemv,
            &matrix_pipelines,
            vocos::A8Ctx {
                bgl_prep: &bgl_prep,
                p_prepare: &p_prepare,
                bgl_mm: &bgl_mm_a8,
                p_mm: &p_q8_mm_a8,
                quads: &a8_quads,
                meta: &a8_meta,
                rows: a8_rows,
            },
        );
        Ok(Self {
            vocoder,
            device,
            queue,
            adapter_name,

            step_ops,
            prev_buf,
            noise_buf,
            next_lat_buf,
            eos_buf,
            readback_buf,
            frames,
            position,
            prefix: x_buf,
            prefill_start,
            transformer_end,
            kv_capacity,
            speaker,
            speaker_input,
            speaker_output: norm_buf,
        })
    }

    /// Process the bidirectional prefix directly into the resident KV cache.
    /// The first audio BOS is decoded separately at slot "rows".
    fn prefill(
        &self,
        model: &PokkaModel,
        tokens: &[u32],
        voice: &[f32],
        voice_frames: usize,
    ) -> Result<(), String> {
        let arch = &model.config.arch;
        let d = arch.d_model;
        if voice_frames >= self.kv_capacity
            || voice.len() != voice_frames * arch.ldim()
            || tokens.len() + 1 >= self.kv_capacity - voice_frames
        {
            return Err("invalid voice length or prefix exceeds GPU cache capacity".into());
        }
        let rows = 1 + voice_frames + tokens.len();
        let bidirectional = arch.prefix_lm;
        let embeddings: Vec<f32> = tokens
            .iter()
            .flat_map(|&id| {
                let offset = (id as usize).min(model.embed_rows - 1) * d;
                model.embed_weight[offset..offset + d]
                    .iter()
                    .map(|&bits| half::f16::from_bits(bits).to_f32())
            })
            .collect();
        self.queue.write_buffer(
            &self.prefix,
            0,
            bytemuck::cast_slice(&model.bos_before_voice[..d]),
        );
        self.queue.write_buffer(
            &self.prefix,
            ((voice_frames + 1) * d * 4) as u64,
            bytemuck::cast_slice(&embeddings),
        );
        self.queue
            .write_buffer(&self.speaker_input, 0, bytemuck::cast_slice(voice));
        self.queue.write_buffer(
            &self.position,
            0,
            bytemuck::cast_slice(&[0, if bidirectional { rows as u32 } else { 0 }]),
        );
        let mut enc = self.device.create_command_encoder(&Default::default());
        if voice_frames > 0 {
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                self.prefill_op(&mut pass, &self.speaker, voice_frames);
            }
            enc.copy_buffer_to_buffer(
                &self.speaker_output,
                0,
                &self.prefix,
                (d * 4) as u64,
                (voice_frames * d * 4) as u64,
            );
        }
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for op in &self.step_ops[self.prefill_start..self.transformer_end] {
                self.prefill_op(&mut pass, op, rows);
            }
        }
        self.queue.submit(Some(enc.finish()));
        Ok(())
    }

    fn prefill_op(&self, pass: &mut wgpu::ComputePass, op: &PrebuiltDispatch, rows: usize) {
        if let Some((matrix, bg, width)) = &op.batched {
            pass.set_pipeline(matrix);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(*width, (rows as u32).div_ceil(32), 1);
        } else {
            pass.set_pipeline(&op.pipeline);
            pass.set_bind_group(0, &op.bind_group, &[]);
            let y = if op.prefill_y_rows { rows as u32 } else { 1 };
            pass.dispatch_workgroups(op.wg_x, y, 1);
        }
    }

    // Only EOS decisions cross back to the host on the GPU vocoder path.
    // The CPU vocoder fallback also requests the latent rows.
    async fn decode_batch(
        &self,
        slot: usize,
        noise: &[f32],
        dim: usize,
        output: Option<&wgpu::Buffer>,
    ) -> Result<Vec<f32>, String> {
        let n = noise.len() / dim;
        let stride = ((dim + 1) * 4) as u64;
        let mut input = Vec::<u32>::with_capacity(n * (dim + 2));
        for (i, row) in noise.chunks_exact(dim).enumerate() {
            input.extend([(slot + i) as u32, 0]);
            input.extend_from_slice(bytemuck::cast_slice(row));
        }
        self.queue
            .write_buffer(&self.frames, 0, bytemuck::cast_slice(&input));
        let mut enc = self.device.create_command_encoder(&Default::default());
        for i in 0..n as u64 {
            let offset = i * (stride + 4);
            enc.copy_buffer_to_buffer(&self.frames, offset, &self.position, 0, 8);
            enc.copy_buffer_to_buffer(&self.frames, offset + 8, &self.noise_buf, 0, stride - 4);
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                for op in &self.step_ops {
                    pass.set_pipeline(&op.pipeline);
                    pass.set_bind_group(0, &op.bind_group, &[]);
                    pass.dispatch_workgroups(op.wg_x, 1, 1);
                }
            }
            enc.copy_buffer_to_buffer(&self.next_lat_buf, 0, &self.prev_buf, 0, stride - 4);
            if let Some(latents) = output {
                enc.copy_buffer_to_buffer(
                    &self.next_lat_buf,
                    0,
                    latents,
                    i * (stride - 4),
                    stride - 4,
                );
                enc.copy_buffer_to_buffer(&self.eos_buf, 0, &self.readback_buf, i * 4, 4);
            } else {
                enc.copy_buffer_to_buffer(
                    &self.next_lat_buf,
                    0,
                    &self.readback_buf,
                    i * stride,
                    stride - 4,
                );
                enc.copy_buffer_to_buffer(
                    &self.eos_buf,
                    0,
                    &self.readback_buf,
                    (i + 1) * stride - 4,
                    4,
                );
            }
        }
        self.queue.submit(Some(enc.finish()));
        read_floats(
            &self.device,
            &self.readback_buf,
            if output.is_some() { n } else { n * (dim + 1) },
        )
        .await
    }
}

async fn read_floats(
    device: &wgpu::Device,
    buf: &wgpu::Buffer,
    count: usize,
) -> Result<Vec<f32>, String> {
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::{Arc, Mutex};
    use std::task::{Context, Poll, Waker};

    struct MapState {
        done: Option<Result<(), wgpu::BufferAsyncError>>,
        waker: Option<Waker>,
    }
    struct MapFuture(Arc<Mutex<MapState>>);
    impl Future for MapFuture {
        type Output = Result<(), wgpu::BufferAsyncError>;
        fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            let mut g = self.0.lock().unwrap();
            if let Some(res) = g.done.take() {
                Poll::Ready(res)
            } else {
                g.waker = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }

    let slice = buf.slice(..(count * 4) as u64);
    let state = Arc::new(Mutex::new(MapState {
        done: None,
        waker: None,
    }));
    let state_cb = state.clone();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let mut g = state_cb.lock().unwrap();
        g.done = Some(res);
        if let Some(w) = g.waker.take() {
            w.wake();
        }
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("GPU poll error: {e}"))?;

    MapFuture(state)
        .await
        .map_err(|e| format!("GPU map error: {e}"))?;
    let data = slice
        .get_mapped_range()
        .map_err(|e| format!("GPU mapped range error: {e}"))?;
    let floats = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    buf.unmap();
    Ok(floats)
}

impl WgpuEngine {
    #[cfg(feature = "wgpu-gpu")]
    #[allow(clippy::too_many_arguments)]
    pub fn stream_tokens_blocking<F: FnMut(&[f32])>(
        &self,
        model: &PokkaModel,
        token_ids: &[u32],
        voice_latents: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise_override: Option<&[f32]>,
        on_chunk: F,
    ) -> Result<GenStats, String> {
        pollster::block_on(self.stream_tokens_async(
            model,
            token_ids,
            voice_latents,
            voice_frames,
            params,
            noise_override,
            on_chunk,
        ))
    }

    #[cfg(feature = "wgpu-gpu")]
    #[allow(clippy::too_many_arguments)]
    pub fn stream_until<F: FnMut(&[f32]) -> bool>(
        &self,
        model: &PokkaModel,
        token_ids: &[u32],
        voice_latents: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise_override: Option<&[f32]>,
        on_chunk: F,
    ) -> Result<GenStats, String> {
        pollster::block_on(self.stream_until_async(
            model,
            token_ids,
            voice_latents,
            voice_frames,
            params,
            noise_override,
            on_chunk,
        ))
    }

    /// Decode up to eight frames per submission, honoring the smaller first
    /// audio window. Discard speculative frames beyond EOS before vocoding.
    #[allow(clippy::too_many_arguments)]
    pub async fn stream_tokens_async<F: FnMut(&[f32])>(
        &self,
        model: &PokkaModel,
        token_ids: &[u32],
        voice_latents: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise_override: Option<&[f32]>,
        mut on_chunk: F,
    ) -> Result<GenStats, String> {
        self.stream_until_async(
            model,
            token_ids,
            voice_latents,
            voice_frames,
            params,
            noise_override,
            |x| {
                on_chunk(x);
                true
            },
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn stream_until_async<F: FnMut(&[f32]) -> bool>(
        &self,
        model: &PokkaModel,
        token_ids: &[u32],
        voice_latents: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise_override: Option<&[f32]>,
        mut on_chunk: F,
    ) -> Result<GenStats, String> {
        let ldim = model.config.arch.ldim();
        let t_start = Timer::new();
        self.prefill(model, token_ids, voice_latents, voice_frames)?;
        let p_c = 1 + voice_frames + token_ids.len();
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("GPU poll error after prefill: {e}"))?;
        let prefill_ms = t_start.ms();

        let mut vocos_state = self.vocoder.is_none().then(|| model.vocos.new_state());
        let mut gpu_state = self.vocoder.as_ref().map(|v| (v, v.state()));
        let mut rng = SimpleRng::new(params.seed);
        self.queue
            .write_buffer(&self.prev_buf, 0, bytemuck::cast_slice(&model.bos_emb));
        let mut noise = vec![0.; ldim * BATCH];
        let mut denorm_buf = Vec::new();
        let std_dev = params.temp.max(0.0).sqrt();
        let chunk_sz = params.chunk_frames.max(1);
        let prime_frames = if model.vocos.has_lookahead {
            model.vocos.cfg.lookahead_frames + 1
        } else {
            1
        };

        let mut limit = params.max_steps.min(self.kv_capacity - p_c);
        let mut steps_done = 0;
        let mut eos_triggered = false;
        let mut total_samples = 0;
        let mut ttfa_ms = 0.;
        let mut decode_ms = 0.;
        let mut vocos_ms = 0.;
        while steps_done < limit {
            let target = if total_samples == 0 {
                prime_frames
            } else {
                chunk_sz
            };
            let n = (limit - steps_done).min(target).min(BATCH);
            let timer = Timer::new();
            for (i, row) in noise[..n * ldim].chunks_exact_mut(ldim).enumerate() {
                let offset = (steps_done + i) * ldim;
                if let Some(src) = noise_override.and_then(|x| x.get(offset..offset + ldim)) {
                    row.copy_from_slice(src);
                } else {
                    rng.fill_normal(row, std_dev);
                }
            }
            let output = self.vocoder.as_ref().map(|v| &v.latents);
            let frames = self
                .decode_batch(p_c + steps_done, &noise[..n * ldim], ldim, output)
                .await?;
            let start = steps_done;
            decode_ms += timer.ms();
            for row in frames.chunks_exact(if output.is_some() { 1 } else { ldim + 1 }) {
                if steps_done >= params.min_steps_before_eos
                    && row[row.len() - 1] > params.eos_threshold
                {
                    limit = limit.min(steps_done + params.steps_after_eos.max(1));
                    eos_triggered = true;
                }
                for (i, value) in row[..row.len() - 1].iter().enumerate() {
                    denorm_buf.push(value * model.emb_std[i] + model.emb_mean[i]);
                }
                steps_done += 1;
                if steps_done == limit {
                    break;
                }
            }
            let timer = Timer::new();
            let buffered = steps_done - start;
            let pcm = if let Some((gpu, state)) = &mut gpu_state {
                gpu.decode(&self.device, &self.queue, buffered, state, false)
                    .await?
            } else {
                model
                    .vocos
                    .decode_step(&denorm_buf, buffered, vocos_state.as_mut().unwrap())
            };
            denorm_buf.clear();
            vocos_ms += timer.ms();
            if !pcm.is_empty() {
                if total_samples == 0 {
                    ttfa_ms = t_start.ms();
                }
                total_samples += pcm.len();
                if !on_chunk(&pcm) {
                    return Ok(GenStats {
                        steps: steps_done,
                        samples: total_samples,
                        prefill_ms,
                        ttfa_ms,
                        total_ms: t_start.ms(),
                        hit_cap: false,
                        ..Default::default()
                    });
                }
            }
        }
        let timer = Timer::new();
        let tail = if let Some((gpu, state)) = &mut gpu_state {
            gpu.decode(&self.device, &self.queue, 0, state, true)
                .await?
        } else {
            model.vocos.flush(vocos_state.as_mut().unwrap())
        };
        vocos_ms += timer.ms();
        if !tail.is_empty() {
            if total_samples == 0 {
                ttfa_ms = t_start.ms();
            }
            total_samples += tail.len();
            on_chunk(&tail);
        }
        let total_ms = t_start.ms();
        Ok(GenStats {
            steps: steps_done,
            samples: total_samples,
            prefill_ms,
            ttfa_ms,
            total_ms,
            decode_ms_per_step: if steps_done > 0 {
                decode_ms / steps_done as f64
            } else {
                0.0
            },
            vocos_ms_per_step: if steps_done > 0 {
                vocos_ms / steps_done as f64
            } else {
                0.0
            },
            hit_cap: !eos_triggered && steps_done >= limit,
        })
    }
}

#[cfg(all(test, feature = "wgpu-gpu"))]
mod tests;

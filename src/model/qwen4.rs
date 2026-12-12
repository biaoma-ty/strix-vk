use anyhow::{anyhow, Context, Result};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use half::f16;
use std::path::Path;
use std::time::Instant;

use crate::model::dequant::dequantize_row_to_f32;
use crate::model::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::model::tokenizer::BpeTokenizer;
use crate::quant::{q4_tile, q8_tile};
use crate::vk::allocator::UmaBuffer;
use crate::vk::{ComputePipeline, GpuProfiler, UmaAllocator, VkContext};

const Q4_GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/q4_gemv.spv"));
const Q8_GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/q8_gemv.spv"));
const HC_FUSED_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/hc_fused.spv"));
const PLE_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/ple_ops.spv"));
const DELTANET_PRE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/deltanet_pre_fused.spv"));
const DELTANET_STEP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/deltanet_step_fused.spv"));
const QSA_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/qsa_ops.spv"));
const MOE_ROUTER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/moe_router.spv"));
const MOE_GATE_UP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/moe_gate_up_silu.spv"));
const MOE_DOWN_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/moe_down_reduce.spv"));
const ARGMAX_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/argmax.spv"));
const ARGMAX_BATCH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/argmax_batch.spv"));

// Push constant structs matching shaders byte-for-byte
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GemvPc {
    quants_bda: u64,
    scales_bda: u64,
    x_bda: u64,
    y_bda: u64,
    expert_ids_bda: u64,
    n: u32,
    k: u32,
    stride_x_elems: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct HcFusedPc {
    a_bda: u64,
    b_bda: u64,
    c_bda: u64,
    d_bda: u64,
    e_bda: u64,
    mode: u32,
    n: u32,
    k: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PleOpsPc {
    res_hc_bda: u64,
    key_bda: u64,
    value_bda: u64,
    norm_k_bda: u64,
    norm_q_bda: u64,
    norm_c_bda: u64,
    gated_bda: u64,
    norm_out_bda: u64,
    mode: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DeltaNetPrePc {
    qkvz_ba_bda: u64,
    conv_w_bda: u64,
    conv_hist_bda: u64,
    conv_out_bda: u64,
    dt_bias_bda: u64,
    ssm_a_bda: u64,
    gate_out_bda: u64,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DeltaNetStepFusedPc {
    state_bda: u64,
    conv_out_bda: u64,
    gate_bda: u64,
    z_bda: u64,
    ssm_norm_bda: u64,
    out_bda: u64,
    meta_bda: u64,
    mode: u32,
    layer_salt: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct QsaOpsPc {
    qkv_bda: u64,
    q_norm_bda: u64,
    k_norm_bda: u64,
    q_out_bda: u64,
    gate_bda: u64,
    k_cache_bda: u64,
    v_cache_bda: u64,
    meta_bda: u64,
    mode: u32,
    eps: f32,
    freq_base: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MoeRouterPc {
    w_router_f16_bda: u64,
    w_shexp_f16_bda: u64,
    x_bda: u64,
    logits_bda: u64,
    out_ids_bda: u64,
    out_w_bda: u64,
    mode: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MoeGateUpPc {
    gu_exps_q_bda: u64,
    gu_exps_s_bda: u64,
    gu_sh_q_bda: u64,
    gu_sh_s_bda: u64,
    x_bda: u64,
    mid_bda: u64,
    logits_bda: u64,
    out_ids_bda: u64,
    out_w_bda: u64,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MoeDownPc {
    down_exps_q_bda: u64,
    down_exps_s_bda: u64,
    down_sh_q_bda: u64,
    down_sh_s_bda: u64,
    mid_bda: u64,
    out_bda: u64,
    expert_ids_bda: u64,
    expert_w_bda: u64,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ArgmaxPc {
    logits_bda: u64,
    partial_val_bda: u64,
    partial_idx_bda: u64,
    out_id_bda: u64,
    mode: u32,
    vocab_size: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ArgmaxBatchPc {
    part_val_bda: u64,
    part_idx_bda: u64,
    out_ids_bda: u64,
    num_n_blocks: u32,
    _pad: u32,
}

/// Chunked zero-copy UMA arena respecting `maxBufferSize = 2.00 GiB`.
pub(crate) struct WeightArena {
    pub(crate) slabs: Vec<UmaBuffer>,
    slab_cap: u64,
    cur_off: u64,
    pub(crate) total_used: u64,
}

impl WeightArena {
    pub(crate) fn new(slab_cap: u64) -> Self {
        Self {
            slabs: Vec::new(),
            slab_cap,
            cur_off: 0,
            total_used: 0,
        }
    }

    pub(crate) fn alloc<'a>(
        &'a mut self,
        ctx: &VkContext,
        alloc: &UmaAllocator,
        bytes: usize,
    ) -> Result<(u64, &'a mut [u8])> {
        let aligned = (((bytes as u64) + 255) / 256) * 256;
        if aligned > self.slab_cap {
            return Err(anyhow!(
                "Single allocation {} bytes exceeds arena slab cap {}",
                aligned,
                self.slab_cap
            ));
        }
        if self.slabs.is_empty() || self.cur_off + aligned > self.slab_cap {
            let slab = alloc.alloc_zero_copy(ctx, self.slab_cap)?;
            self.slabs.push(slab);
            self.cur_off = 0;
        }
        let slab = self.slabs.last_mut().unwrap();
        let off = self.cur_off;
        self.cur_off += aligned;
        self.total_used += aligned;
        let bda = slab.bda + off;
        let slice = &mut slab.as_bytes_mut()[off as usize..off as usize + bytes];
        Ok((bda, slice))
    }

    pub(crate) fn destroy(self, device: &ash::Device) {
        for s in self.slabs {
            s.destroy(device);
        }
    }
}

#[derive(Copy, Clone)]
pub(crate) struct QMat {
    pub(crate) q_bda: u64,
    pub(crate) s_bda: u64,
    pub(crate) n: u32,
    pub(crate) k: u32,
    pub(crate) is_q8: bool,
}

pub(crate) struct HcWeights {
    pub(crate) norm_bda: u64,
    pub(crate) down_inject: QMat, // [8192 -> 260] (or 256 for output_hc_down)
    pub(crate) up: QMat,          // [256 -> 8192]
}

pub(crate) struct PleWeights {
    pub(crate) key: QMat,       // [2048 -> 8192]
    pub(crate) value: QMat,     // [2048 -> 2048]
    pub(crate) norm_key: u64,   // [8192] F32
    pub(crate) norm_query: u64, // [8192] F32
    pub(crate) norm_conv: u64,  // [8192] F32
    pub(crate) conv1d_f16: u64, // [4, 8192] F16
}

pub(crate) enum MixerWeights {
    DeltaNet {
        qkvz_ba: QMat,  // Fused [2048 -> 12288 + 64 = 12352]
        conv1d: u64,    // [4, 8192] F32
        dt_bias: u64,   // [32] F32
        ssm_a: u64,     // [32] F32
        ssm_norm: u64,  // [128] F32
        ssm_out: QMat,  // [4096 -> 2048]
        deltanet_idx: usize,
    },
    Qsa {
        qkv: QMat,      // Fused [2048 -> 8192 + 512 + 512 = 9216]
        wo: QMat,       // [4096 -> 2048]
        q_norm: u64,    // [256] F32
        k_norm: u64,    // [256] F32
        qsa_idx: usize,
    },
}

pub(crate) struct MoeWeights {
    pub(crate) router_f16: u64,     // [256, 2048] FP16 (2x less bandwidth!)
    pub(crate) shexp_gate_f16: u64, // [2048] FP16
    pub(crate) gu_exps: QMat,       // Interleaved [256, 32 N-tiles, 2(gate,up), 64 K-tiles]
    pub(crate) down_exps: QMat,     // [512 -> 2048 x 256]
    pub(crate) gu_shexp: QMat,      // Interleaved [1, 32 N-tiles, 2(gate,up), 64 K-tiles]
    pub(crate) down_shexp: QMat,    // [512 -> 2048]
}

pub(crate) struct LayerWeights {
    pub(crate) ple: Option<PleWeights>,
    pub(crate) hc_attn: HcWeights,
    pub(crate) mixer: MixerWeights,
    pub(crate) hc_ffn: HcWeights,
    pub(crate) moe: MoeWeights,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub n_layers: usize,
    pub n_embd: usize,
    pub hc_mult: usize,
    pub hc_low_rank: usize,
    pub vocab_size: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub ple_layer: usize,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_head_dim: usize,
    pub ple_eos_token_id: u32,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u32>,
    pub ple_head_vocab_sizes: Vec<u32>,
    pub is_recr: Vec<bool>,
}

struct Pipelines {
    q4_gemv_128: ComputePipeline,
    q4_gemv_256: ComputePipeline,
    q4_gemv_argmax: ComputePipeline,
    q8_gemv: ComputePipeline,
    q8_gemv_argmax: ComputePipeline,
    hc_fused: [ComputePipeline; 5],
    ple_ops: ComputePipeline,
    deltanet_pre: ComputePipeline,
    deltanet_step: ComputePipeline,
    qsa_ops_pre: ComputePipeline,
    qsa_ops_attn: ComputePipeline,
    moe_router: ComputePipeline,
    moe_gate_up: ComputePipeline,
    moe_down: ComputePipeline,
    argmax: ComputePipeline,
    argmax_batch: ComputePipeline,
}

struct ScratchBuffers {
    buf: UmaBuffer,
    host_buf: UmaBuffer,   // HOST_CACHED UMA for step_meta, emb, ple_emb, out_id (zero WC stalls!)
    logits_buf: UmaBuffer, // HOST_CACHED UMA (~1 MiB) for sub-0.2ms CPU temperature/top-p sampling!
    // Offsets into host_buf (all 256-byte aligned)
    step_meta_off: u64, // [pos: u32, step_seed: u32]
    emb_off: u64,       // [2048] F32
    ple_emb_off: u64,   // [2048] F32
    out_id_off: u64,    // [1] u32
    // Offsets into buf (all 256-byte aligned)
    res_hc_off: u64,    // [8192] F32
    xn_off: u64,        // [8192] F32
    lo_inject_off: u64, // [260*8 + 4] F32
    cur_off: u64,       // [2048] F32
    block_out_off: u64, // [2048] F32
    ple_key_off: u64,   // [8192] F32
    ple_val_off: u64,   // [2048] F32
    ple_gated_off: u64, // [8192] F32
    ple_norm_off: u64,  // [8192] F32
    qkvz_ba_off: u64,   // [12352] F32 (fused qkvz[12288] | ba[64])
    gdn_gate_off: u64,  // [64] F32
    conv_out_off: u64,  // [8192] F32 (Q[2048]|K[2048]|V[4096])
    gdn_norm_off: u64,  // [4096] F32
    qsa_qkv_off: u64,   // [9216] F32 (fused Q_full[8192]|K[512]|V[512])
    qsa_qout_off: u64,  // [4096] F32
    qsa_gate_off: u64,  // [4096] F32
    qsa_attn_off: u64,  // [4096] F32
    moe_logits_off: u64,// [257] F32
    moe_ids_off: u64,   // [8] u32
    moe_w_off: u64,     // [9] F32
    moe_mid_off: u64,   // [9 * 512] F32
    am_val_off: u64,    // [num_lm_tiles] F32
    am_idx_off: u64,    // [num_lm_tiles] u32
}

pub const KV_PAGE_SIZE_QSA: usize = 16;

/// Bytes per 16-token QSA KV page (per K or V buffer, across both KV heads x 256 dims).
/// - FP16: `16 * 2 * 256 * 2 = 16,384 B` (128-byte aligned)
/// - INT8: `16 * 2 * 256 * 1` quants (`8,192 B`) + `16 * 2 * 4` F32 `amax` scales (`128 B`) = `8,320 B` (-49.2%!)
#[inline]
pub fn kv_page_bytes(kv_int8: bool) -> u64 {
    if kv_int8 {
        8320
    } else {
        16384
    }
}

pub(crate) struct StateBuffers {
    pub(crate) deltanet_states: UmaBuffer,  // 30 layers x deltanet_layer_stride bytes
    pub(crate) deltanet_layer_stride: u64,
    pub(crate) deltanet_conv: UmaBuffer,    // 30 layers x 8192 x 8 bytes (packed uvec2 FP16 matching Path B!)
    pub(crate) ple_conv_hist: UmaBuffer,    // 9 x 8192 x 4 bytes
    pub(crate) qsa_k_cache: UmaBuffer,      // 10 layers x ceil(max_ctx/16) pages (FP16 or INT8)
    pub(crate) qsa_v_cache: UmaBuffer,      // 10 layers x ceil(max_ctx/16) pages (FP16 or INT8)
    pub(crate) qsa_layer_stride: u64,
    pub(crate) deltanet_mode: u32,          // 0=FP32, 1=FP16, 2=BF16-RTN, 3=BF16-SR, 4=INT8-SR
    pub(crate) kv_int8: bool,               // true=symmetric per-head-token INT8 (8320 B/page), false=FP16 (16384 B/page)
}

/// Pre-recorded static Command Buffers for zero-overhead CPU submission on Windows WDDM!
struct StaticExecution {
    cmd_pool: vk::CommandPool,
    cb_prefill: vk::CommandBuffer,       // 40 layers without LM head / argmax
    cb_decode: vk::CommandBuffer,        // 40 layers + output_hc + Fused Tile-Argmax LM head (greedy!)
    cb_decode_logits: vk::CommandBuffer, // 40 layers + output_hc + full FP32 logits_buf + argmax (temp > 0!)
    query_pool: vk::QueryPool,           // 2 hardware timestamps
    fence: vk::Fence,
}

pub struct Qwen4Engine {
    pub gguf: GgufFile,
    pub tokenizer: BpeTokenizer,
    pub cfg: Qwen4Config,
    pub(crate) tok_embd_info: TensorInfo,
    pub(crate) ple_embd_info: TensorInfo,
    arena: WeightArena,
    pub(crate) layers: Vec<LayerWeights>,
    pub(crate) output_hc: HcWeights,
    pub(crate) output_head: QMat,
    pipes: Pipelines,
    scratch: ScratchBuffers,
    pub(crate) state: StateBuffers,
    static_exec: StaticExecution,
    pub max_ctx: usize,
    token_history: Vec<u32>,
}

pub(crate) fn upload_raw_f32(
    gguf: &GgufFile,
    name: &str,
    ctx: &VkContext,
    alloc: &UmaAllocator,
    arena: &mut WeightArena,
) -> Result<u64> {
    let (info, bytes) = gguf.tensor_bytes(name)?;
    let n_elems: usize = info.dims.iter().map(|&d| d as usize).product();
    let (bda, dst) = arena.alloc(ctx, alloc, n_elems * 4)?;
    if info.ggml_type == GgmlType::F32 {
        dst.copy_from_slice(bytes);
    } else {
        dequantize_row_to_f32(info.ggml_type, bytes, bytemuck::cast_slice_mut::<u8, f32>(dst))?;
    }
    Ok(bda)
}

pub(crate) fn upload_raw_f16(
    gguf: &GgufFile,
    name: &str,
    ctx: &VkContext,
    alloc: &UmaAllocator,
    arena: &mut WeightArena,
) -> Result<u64> {
    let (info, bytes) = gguf.tensor_bytes(name)?;
    let n_elems: usize = info.dims.iter().map(|&d| d as usize).product();
    let (bda, dst) = arena.alloc(ctx, alloc, n_elems * 2)?;
    if info.ggml_type == GgmlType::F16 {
        dst.copy_from_slice(bytes);
    } else if info.ggml_type == GgmlType::F32 {
        let src = bytemuck::cast_slice::<u8, f32>(bytes);
        let out = bytemuck::cast_slice_mut::<u8, u16>(dst);
        for (o, &v) in out.iter_mut().zip(src.iter()) {
            *o = f16::from_f32(v).to_bits();
        }
    } else {
        let mut tmp = vec![0.0f32; n_elems];
        dequantize_row_to_f32(info.ggml_type, bytes, &mut tmp)?;
        let out = bytemuck::cast_slice_mut::<u8, u16>(dst);
        for (o, &v) in out.iter_mut().zip(tmp.iter()) {
            *o = f16::from_f32(v).to_bits();
        }
    }
    Ok(bda)
}

fn upload_raw_bytes(
    gguf: &GgufFile,
    name: &str,
    ctx: &VkContext,
    alloc: &UmaAllocator,
    arena: &mut WeightArena,
) -> Result<u64> {
    let (_info, bytes) = gguf.tensor_bytes(name)?;
    let (bda, dst) = arena.alloc(ctx, alloc, bytes.len())?;
    dst.copy_from_slice(bytes);
    Ok(bda)
}

pub(crate) fn upload_qmat(
    gguf: &GgufFile,
    name: &str,
    use_q8: bool,
    ctx: &VkContext,
    alloc: &UmaAllocator,
    arena: &mut WeightArena,
) -> Result<QMat> {
    let (info, bytes) = gguf.tensor_bytes(name)?;
    let k = info.dims[0] as usize;
    let n = info.dims[1] as usize;
    let slices = if info.dims.len() >= 3 {
        info.dims[2] as usize
    } else {
        1
    };

    if use_q8 {
        let q_len = slices * q8_tile::quants_byte_len(n, k);
        let s_len = slices * q8_tile::scales_byte_len(n, k);
        let (q_bda, q_dst) = arena.alloc(ctx, alloc, q_len)?;
        let q_ptr = q_dst.as_mut_ptr();
        let (s_bda, s_dst) = arena.alloc(ctx, alloc, s_len)?;
        let q_slice = unsafe { std::slice::from_raw_parts_mut(q_ptr, q_len) };
        let s_slice = bytemuck::cast_slice_mut::<u8, u16>(s_dst);
        q8_tile::repack_ggml_to_q8_t16x32(info.ggml_type, bytes, k, n, slices, q_slice, s_slice)?;
        Ok(QMat {
            q_bda,
            s_bda,
            n: n as u32,
            k: k as u32,
            is_q8: true,
        })
    } else {
        let q_len = slices * q4_tile::quants_byte_len(n, k);
        let s_len = slices * q4_tile::scales_byte_len(n, k);
        let (q_bda, q_dst) = arena.alloc(ctx, alloc, q_len)?;
        let q_ptr = q_dst.as_mut_ptr();
        let (s_bda, s_dst) = arena.alloc(ctx, alloc, s_len)?;
        let q_slice = unsafe { std::slice::from_raw_parts_mut(q_ptr, q_len) };
        let s_slice = bytemuck::cast_slice_mut::<u8, u16>(s_dst);
        q4_tile::repack_ggml_to_q4_t16x32(info.ggml_type, bytes, k, n, slices, q_slice, s_slice)?;
        Ok(QMat {
            q_bda,
            s_bda,
            n: n as u32,
            k: k as u32,
            is_q8: false,
        })
    }
}

/// Concatenate multiple 2D matrices sharing the same K (with each N divisible by 16) into ONE Q4_T16x32 QMat!
pub(crate) fn upload_qmat_concat_q4(
    gguf: &GgufFile,
    names: &[String],
    ctx: &VkContext,
    alloc: &UmaAllocator,
    arena: &mut WeightArena,
) -> Result<QMat> {
    let mut parts = Vec::with_capacity(names.len());
    let mut k_common = 0usize;
    let mut n_total = 0usize;
    for name in names {
        let (info, bytes) = gguf.tensor_bytes(name)?;
        let k = info.dims[0] as usize;
        let n = info.dims[1] as usize;
        if n % 16 != 0 {
            return Err(anyhow!("Concat tensor '{name}' has N={n} not divisible by 16"));
        }
        if k_common == 0 {
            k_common = k;
        } else if k != k_common {
            return Err(anyhow!("Concat tensor '{name}' K={k} != {k_common}"));
        }
        n_total += n;
        parts.push((info.ggml_type, bytes, n));
    }

    let total_q = q4_tile::quants_byte_len(n_total, k_common);
    let total_s = q4_tile::scales_byte_len(n_total, k_common);
    let (q_bda, q_dst) = arena.alloc(ctx, alloc, total_q)?;
    let q_ptr = q_dst.as_mut_ptr();
    let (s_bda, s_dst) = arena.alloc(ctx, alloc, total_s)?;
    let q_slice = unsafe { std::slice::from_raw_parts_mut(q_ptr, total_q) };
    let s_slice = bytemuck::cast_slice_mut::<u8, u16>(s_dst);

    let mut q_off = 0usize;
    let mut s_off = 0usize;
    for (ty, bytes, n) in parts {
        let ql = q4_tile::quants_byte_len(n, k_common);
        let sl = q4_tile::scales_byte_len(n, k_common) / 2; // u16 count
        q4_tile::repack_ggml_to_q4_t16x32(
            ty,
            bytes,
            k_common,
            n,
            1,
            &mut q_slice[q_off..q_off + ql],
            &mut s_slice[s_off..s_off + sl],
        )?;
        q_off += ql;
        s_off += sl;
    }

    Ok(QMat {
        q_bda,
        s_bda,
        n: n_total as u32,
        k: k_common as u32,
        is_q8: false,
    })
}

/// Interleave two matching matrices (e.g. MoE `gate_exps` + `up_exps`) tile-by-tile in Q4_T16x32.
pub(crate) fn upload_qmat_pair_interleaved_q4(
    gguf: &GgufFile,
    name_a: &str,
    name_b: &str,
    ctx: &VkContext,
    alloc: &UmaAllocator,
    arena: &mut WeightArena,
) -> Result<QMat> {
    let (info_a, bytes_a) = gguf.tensor_bytes(name_a)?;
    let (info_b, bytes_b) = gguf.tensor_bytes(name_b)?;
    let k = info_a.dims[0] as usize;
    let n = info_a.dims[1] as usize;
    let slices = if info_a.dims.len() >= 3 { info_a.dims[2] as usize } else { 1 };
    let q_len = slices * 2 * q4_tile::quants_byte_len(n, k);
    let s_len = slices * 2 * q4_tile::scales_byte_len(n, k);
    let (q_bda, q_dst) = arena.alloc(ctx, alloc, q_len)?;
    let q_ptr = q_dst.as_mut_ptr();
    let (s_bda, s_dst) = arena.alloc(ctx, alloc, s_len)?;
    let q_slice = unsafe { std::slice::from_raw_parts_mut(q_ptr, q_len) };
    let s_slice = bytemuck::cast_slice_mut::<u8, u16>(s_dst);
    q4_tile::repack_ggml_pair_interleaved_q4_t16x32(
        info_a.ggml_type, bytes_a, info_b.ggml_type, bytes_b, k, n, slices, q_slice, s_slice,
    )?;
    Ok(QMat { q_bda, s_bda, n: n as u32, k: k as u32, is_q8: false })
}

impl Qwen4Engine {
    pub fn load<P: AsRef<Path>>(
        ctx: &VkContext,
        alloc: &UmaAllocator,
        gguf_path: P,
        max_ctx: usize,
        deltanet_mode: u32,
        output_q8: bool,
    ) -> Result<Self> {
        Self::load_ext(ctx, alloc, gguf_path, max_ctx, deltanet_mode, output_q8, true)
    }

    pub fn load_ext<P: AsRef<Path>>(
        ctx: &VkContext,
        alloc: &UmaAllocator,
        gguf_path: P,
        max_ctx: usize,
        deltanet_mode: u32,
        output_q8: bool,
        kv_int8: bool,
    ) -> Result<Self> {
        let t0 = Instant::now();
        println!("Loading GGUF: {}", gguf_path.as_ref().display());
        let gguf = GgufFile::open(gguf_path)?;
        let tokenizer = BpeTokenizer::from_gguf(&gguf)?;

        let arch = gguf.meta("general.architecture")?.as_str()?;
        if arch != "qwen4exp" {
            return Err(anyhow!("Expected architecture 'qwen4exp', found '{arch}'"));
        }
        let block_count = gguf.meta("qwen4exp.block_count")?.as_u32()? as usize;
        let nextn = gguf
            .meta("qwen4exp.nextn_predict_layers")
            .and_then(|v| v.as_u32())
            .unwrap_or(0) as usize;
        let n_layers = block_count - nextn; // 41 - 1 = 40 main layers

        let is_recr_all = gguf.meta("qwen4exp.attention.recurrent_layers")?.as_bool_vec()?;
        let is_recr: Vec<bool> = is_recr_all.into_iter().take(n_layers).collect();
        let ple_layers = gguf.meta("qwen4exp.ple.layers")?.as_u32_vec()?;

        let cfg = Qwen4Config {
            n_layers,
            n_embd: gguf.meta("qwen4exp.embedding_length")?.as_u32()? as usize,
            hc_mult: gguf.meta("qwen4exp.hyper_connection.count")?.as_u32()? as usize,
            hc_low_rank: gguf.meta("qwen4exp.hyper_connection.low_rank")?.as_u32()? as usize,
            vocab_size: gguf.tensor_info("output.weight")?.dims[1] as usize,
            rms_eps: gguf.meta("qwen4exp.attention.layer_norm_rms_epsilon")?.as_f32()?,
            rope_freq_base: gguf.meta("qwen4exp.rope.freq_base")?.as_f32()?,
            ple_layer: ple_layers[0] as usize,
            ple_ngram_size: gguf.meta("qwen4exp.ple.ngram_size")?.as_u32()? as usize,
            ple_heads_per_ngram: gguf.meta("qwen4exp.ple.heads_per_ngram")?.as_u32()? as usize,
            ple_head_dim: gguf
                .meta("qwen4exp.embedding_length_per_layer_input")?
                .as_u32()? as usize,
            ple_eos_token_id: gguf.meta("qwen4exp.ple.eos_token_id")?.as_u32()?,
            ple_layer_multipliers: gguf.meta("qwen4exp.ple.layer_multipliers")?.as_u64_vec()?,
            ple_head_offsets: gguf
                .meta("qwen4exp.ple.head_offsets")?
                .as_u64_vec()?
                .into_iter()
                .map(|x| x as u32)
                .collect(),
            ple_head_vocab_sizes: gguf
                .meta("qwen4exp.ple.head_vocab_sizes")?
                .as_u64_vec()?
                .into_iter()
                .map(|x| x as u32)
                .collect(),
            is_recr,
        };

        println!(
            "  Config: {} layers ({} DeltaNet + {} QSA), d={}, hc={}x, vocab={}, PLE@blk.{}, deltanet_mode={}, output_head={}, kv_cache={}",
            cfg.n_layers,
            cfg.is_recr.iter().filter(|&&b| b).count(),
            cfg.is_recr.iter().filter(|&&b| !b).count(),
            cfg.n_embd,
            cfg.hc_mult,
            cfg.vocab_size,
            cfg.ple_layer,
            crate::model::path_b::deltanet_mode_name(deltanet_mode),
            if output_q8 { "Q8_T16x32" } else { "Q4_T16x32" },
            if kv_int8 { "INT8" } else { "FP16" }
        );

        let tok_embd_info = gguf.tensor_info("token_embd.weight")?.clone();
        let ple_embd_info = gguf.tensor_info("per_layer_token_embd.weight")?.clone();

        // Allocate weights in 1.5 GiB slabs (< 2.00 GiB maxBufferSize)
        let mut arena = WeightArena::new(1536 * 1024 * 1024);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut dn_idx = 0usize;
        let mut qsa_idx = 0usize;

        for il in 0..cfg.n_layers {
            if il % 10 == 0 {
                println!(
                    "  Repacking layers {il}..{} into Q4_T16x32 zero-copy UMA ({:.2} GiB used)...",
                    (il + 10).min(cfg.n_layers),
                    arena.total_used as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            }
            let ple = if il == cfg.ple_layer {
                Some(PleWeights {
                    key: upload_qmat(&gguf, &format!("blk.{il}.ple_key.weight"), false, ctx, alloc, &mut arena)?,
                    value: upload_qmat(&gguf, &format!("blk.{il}.ple_value.weight"), false, ctx, alloc, &mut arena)?,
                    norm_key: upload_raw_f32(&gguf, &format!("blk.{il}.ple_norm_key.weight"), ctx, alloc, &mut arena)?,
                    norm_query: upload_raw_f32(&gguf, &format!("blk.{il}.ple_norm_query.weight"), ctx, alloc, &mut arena)?,
                    norm_conv: upload_raw_f32(&gguf, &format!("blk.{il}.ple_norm_conv.weight"), ctx, alloc, &mut arena)?,
                    conv1d_f16: upload_raw_bytes(&gguf, &format!("blk.{il}.ple_conv1d.weight"), ctx, alloc, &mut arena)?,
                })
            } else {
                None
            };

            let hc_attn = HcWeights {
                norm_bda: upload_raw_f32(&gguf, &format!("blk.{il}.hc_attn_norm.weight"), ctx, alloc, &mut arena)?,
                down_inject: upload_qmat(&gguf, &format!("blk.{il}.hc_attn_down_inject.weight"), false, ctx, alloc, &mut arena)?,
                up: upload_qmat(&gguf, &format!("blk.{il}.hc_attn_up.weight"), false, ctx, alloc, &mut arena)?,
            };

            let mixer = if cfg.is_recr[il] {
                let qkvz_ba = upload_qmat_concat_q4(
                    &gguf,
                    &[
                        format!("blk.{il}.attn_qkv_gate.weight"),
                        format!("blk.{il}.ssm_beta_alpha.weight"),
                    ],
                    ctx,
                    alloc,
                    &mut arena,
                )?;
                let m = MixerWeights::DeltaNet {
                    qkvz_ba,
                    conv1d: upload_raw_f32(&gguf, &format!("blk.{il}.ssm_conv1d.weight"), ctx, alloc, &mut arena)?,
                    dt_bias: upload_raw_f32(&gguf, &format!("blk.{il}.ssm_dt.bias"), ctx, alloc, &mut arena)?,
                    ssm_a: upload_raw_f32(&gguf, &format!("blk.{il}.ssm_a"), ctx, alloc, &mut arena)?,
                    ssm_norm: upload_raw_f32(&gguf, &format!("blk.{il}.ssm_norm.weight"), ctx, alloc, &mut arena)?,
                    ssm_out: upload_qmat(&gguf, &format!("blk.{il}.ssm_out.weight"), false, ctx, alloc, &mut arena)?,
                    deltanet_idx: dn_idx,
                };
                dn_idx += 1;
                m
            } else {
                let qkv = upload_qmat_concat_q4(
                    &gguf,
                    &[
                        format!("blk.{il}.attn_q.weight"),
                        format!("blk.{il}.attn_k.weight"),
                        format!("blk.{il}.attn_v.weight"),
                    ],
                    ctx,
                    alloc,
                    &mut arena,
                )?;
                let m = MixerWeights::Qsa {
                    qkv,
                    wo: upload_qmat(&gguf, &format!("blk.{il}.attn_output.weight"), false, ctx, alloc, &mut arena)?,
                    q_norm: upload_raw_f32(&gguf, &format!("blk.{il}.attn_q_norm.weight"), ctx, alloc, &mut arena)?,
                    k_norm: upload_raw_f32(&gguf, &format!("blk.{il}.attn_k_norm.weight"), ctx, alloc, &mut arena)?,
                    qsa_idx,
                };
                qsa_idx += 1;
                m
            };

            let hc_ffn = HcWeights {
                norm_bda: upload_raw_f32(&gguf, &format!("blk.{il}.hc_ffn_norm.weight"), ctx, alloc, &mut arena)?,
                down_inject: upload_qmat(&gguf, &format!("blk.{il}.hc_ffn_down_inject.weight"), false, ctx, alloc, &mut arena)?,
                up: upload_qmat(&gguf, &format!("blk.{il}.hc_ffn_up.weight"), false, ctx, alloc, &mut arena)?,
            };

            let moe = MoeWeights {
                router_f16: upload_raw_f16(&gguf, &format!("blk.{il}.ffn_gate_inp.weight"), ctx, alloc, &mut arena)?,
                shexp_gate_f16: upload_raw_f16(&gguf, &format!("blk.{il}.ffn_gate_inp_shexp.weight"), ctx, alloc, &mut arena)?,
                gu_exps: upload_qmat_pair_interleaved_q4(
                    &gguf,
                    &format!("blk.{il}.ffn_gate_exps.weight"),
                    &format!("blk.{il}.ffn_up_exps.weight"),
                    ctx,
                    alloc,
                    &mut arena,
                )?,
                down_exps: upload_qmat(&gguf, &format!("blk.{il}.ffn_down_exps.weight"), false, ctx, alloc, &mut arena)?,
                gu_shexp: upload_qmat_pair_interleaved_q4(
                    &gguf,
                    &format!("blk.{il}.ffn_gate_shexp.weight"),
                    &format!("blk.{il}.ffn_up_shexp.weight"),
                    ctx,
                    alloc,
                    &mut arena,
                )?,
                down_shexp: upload_qmat(&gguf, &format!("blk.{il}.ffn_down_shexp.weight"), false, ctx, alloc, &mut arena)?,
            };

            layers.push(LayerWeights {
                ple,
                hc_attn,
                mixer,
                hc_ffn,
                moe,
            });
        }

        let output_hc = HcWeights {
            norm_bda: upload_raw_f32(&gguf, "output_hc_norm.weight", ctx, alloc, &mut arena)?,
            down_inject: upload_qmat(&gguf, "output_hc_down.weight", false, ctx, alloc, &mut arena)?,
            up: upload_qmat(&gguf, "output_hc_up.weight", false, ctx, alloc, &mut arena)?,
        };
        let output_head = upload_qmat(&gguf, "output.weight", output_q8, ctx, alloc, &mut arena)?;

        println!(
            "  Weights loaded & repacked in {:.2}s | GPU UMA used = {:.2} GiB ({} slabs) | PLE 14.1 GiB zero-VRAM mmap",
            t0.elapsed().as_secs_f64(),
            arena.total_used as f64 / (1024.0 * 1024.0 * 1024.0),
            arena.slabs.len()
        );

        // Compile high-occupancy Split-K & mode-specialized pipelines (all Wave32!)
        let pipes = Pipelines {
            q4_gemv_128: ComputePipeline::from_spv_with_specs(ctx, Q4_GEMV_SPV, std::mem::size_of::<GemvPc>() as u32, Some(32), &[(0, 128), (1, 0)])?,
            q4_gemv_256: ComputePipeline::from_spv_with_specs(ctx, Q4_GEMV_SPV, std::mem::size_of::<GemvPc>() as u32, Some(32), &[(0, 256), (1, 0)])?,
            q4_gemv_argmax: ComputePipeline::from_spv_with_specs(ctx, Q4_GEMV_SPV, std::mem::size_of::<GemvPc>() as u32, Some(32), &[(0, 128), (1, 1)])?,
            q8_gemv: ComputePipeline::from_spv_with_specs(ctx, Q8_GEMV_SPV, std::mem::size_of::<GemvPc>() as u32, Some(32), &[(0, 128), (1, 0)])?,
            q8_gemv_argmax: ComputePipeline::from_spv_with_specs(ctx, Q8_GEMV_SPV, std::mem::size_of::<GemvPc>() as u32, Some(32), &[(0, 128), (1, 1)])?,
            hc_fused: [
                ComputePipeline::from_spv_with_spec(ctx, HC_FUSED_SPV, std::mem::size_of::<HcFusedPc>() as u32, Some(32), Some(0))?,
                ComputePipeline::from_spv_with_spec(ctx, HC_FUSED_SPV, std::mem::size_of::<HcFusedPc>() as u32, Some(32), Some(1))?,
                ComputePipeline::from_spv_with_spec(ctx, HC_FUSED_SPV, std::mem::size_of::<HcFusedPc>() as u32, Some(32), Some(2))?,
                ComputePipeline::from_spv_with_spec(ctx, HC_FUSED_SPV, std::mem::size_of::<HcFusedPc>() as u32, Some(32), Some(3))?,
                ComputePipeline::from_spv_with_spec(ctx, HC_FUSED_SPV, std::mem::size_of::<HcFusedPc>() as u32, Some(32), Some(4))?,
            ],
            ple_ops: ComputePipeline::from_spv_bytes(ctx, PLE_OPS_SPV, std::mem::size_of::<PleOpsPc>() as u32, Some(32))?,
            deltanet_pre: ComputePipeline::from_spv_bytes(ctx, DELTANET_PRE_SPV, std::mem::size_of::<DeltaNetPrePc>() as u32, Some(32))?,
            deltanet_step: ComputePipeline::from_spv_with_spec(ctx, DELTANET_STEP_SPV, std::mem::size_of::<DeltaNetStepFusedPc>() as u32, Some(32), Some(deltanet_mode))?,
            qsa_ops_pre: ComputePipeline::from_spv_with_specs(ctx, QSA_OPS_SPV, std::mem::size_of::<QsaOpsPc>() as u32, Some(32), &[(0, 0), (1, 32)])?,
            qsa_ops_attn: ComputePipeline::from_spv_with_specs(ctx, QSA_OPS_SPV, std::mem::size_of::<QsaOpsPc>() as u32, Some(32), &[(0, 1), (1, 256)])?,
            moe_router: ComputePipeline::from_spv_bytes(ctx, MOE_ROUTER_SPV, std::mem::size_of::<MoeRouterPc>() as u32, Some(32))?,
            moe_gate_up: ComputePipeline::from_spv_with_spec(ctx, MOE_GATE_UP_SPV, std::mem::size_of::<MoeGateUpPc>() as u32, Some(32), Some(256))?,
            moe_down: ComputePipeline::from_spv_bytes(ctx, MOE_DOWN_SPV, std::mem::size_of::<MoeDownPc>() as u32, Some(32))?,
            argmax: ComputePipeline::from_spv_bytes(ctx, ARGMAX_SPV, std::mem::size_of::<ArgmaxPc>() as u32, Some(32))?,
            argmax_batch: ComputePipeline::from_spv_bytes(ctx, ARGMAX_BATCH_SPV, std::mem::size_of::<ArgmaxBatchPc>() as u32, Some(32))?,
        };

        // HOST_CACHED UMA buffer for CPU-written & CPU-read fields (zero WC stalls!)
        let mut h_cursor = 0u64;
        let mut h_reserve = |bytes: usize| -> u64 {
            let off = h_cursor;
            h_cursor += (((bytes as u64) + 255) / 256) * 256;
            off
        };
        let step_meta_off = h_reserve(16);
        let emb_off = h_reserve(2048 * 4);
        let ple_emb_off = h_reserve(2048 * 4);
        let out_id_off = h_reserve(16);
        let mut host_buf = alloc.alloc_host_cached(ctx, h_cursor)?;
        host_buf.as_bytes_mut().fill(0);

        // Single contiguous GPU scratch buffer (~0.6 MiB total!)
        let mut cursor = 0u64;
        let mut reserve = |bytes: usize| -> u64 {
            let off = cursor;
            cursor += (((bytes as u64) + 255) / 256) * 256;
            off
        };
        let num_lm_tiles = ((cfg.vocab_size + 15) / 16).max(256);
        let res_hc_off = reserve(8192 * 4);
        let xn_off = reserve(8192 * 4);
        let lo_inject_off = reserve(2112 * 4); // [260 x 8] Split-K partials + [4] reduced inject!
        let cur_off = reserve(2048 * 4);
        let block_out_off = reserve(2048 * 4);
        let ple_key_off = reserve(8192 * 4);
        let ple_val_off = reserve(2048 * 4);
        let ple_gated_off = reserve(8192 * 4);
        let ple_norm_off = reserve(8192 * 4);
        let qkvz_ba_off = reserve(12352 * 4);
        let gdn_gate_off = reserve(64 * 4);
        let conv_out_off = reserve(8192 * 4);
        let gdn_norm_off = reserve(4096 * 4);
        let qsa_qkv_off = reserve(9216 * 4);
        let qsa_qout_off = reserve(4096 * 4);
        let qsa_gate_off = reserve(4096 * 4);
        let qsa_attn_off = reserve(4096 * 4);
        let moe_logits_off = reserve(257 * 4);
        let moe_ids_off = reserve(8 * 4);
        let moe_w_off = reserve(9 * 4);
        let moe_mid_off = reserve(9 * 512 * 4);
        let am_val_off = reserve(num_lm_tiles * 4);
        let am_idx_off = reserve(num_lm_tiles * 4);

        let mut scratch_buf = alloc.alloc_zero_copy(ctx, cursor)?;
        scratch_buf.as_bytes_mut().fill(0);
        let mut logits_buf = alloc.alloc_host_cached(ctx, (cfg.vocab_size * 4) as u64)?;
        logits_buf.as_bytes_mut().fill(0);
        let scratch = ScratchBuffers {
            buf: scratch_buf,
            host_buf,
            logits_buf,
            step_meta_off,
            emb_off,
            ple_emb_off,
            out_id_off,
            res_hc_off,
            xn_off,
            lo_inject_off,
            cur_off,
            block_out_off,
            ple_key_off,
            ple_val_off,
            ple_gated_off,
            ple_norm_off,
            qkvz_ba_off,
            gdn_gate_off,
            conv_out_off,
            gdn_norm_off,
            qsa_qkv_off,
            qsa_qout_off,
            qsa_gate_off,
            qsa_attn_off,
            moe_logits_off,
            moe_ids_off,
            moe_w_off,
            moe_mid_off,
            am_val_off,
            am_idx_off,
        };

        // Recurrent + KV State Buffers
        let deltanet_layer_stride = crate::model::path_b::deltanet_layer_stride(deltanet_mode) as u64;
        let mut deltanet_states = alloc.alloc_zero_copy(ctx, dn_idx as u64 * deltanet_layer_stride)?;
        deltanet_states.as_bytes_mut().fill(0);

        // Unified packed uvec2 (4x FP16) DeltaNet Conv1D history matching Path B (zero conv_sync!)
        let mut deltanet_conv = alloc.alloc_zero_copy(ctx, dn_idx as u64 * 8192 * 8)?;
        deltanet_conv.as_bytes_mut().fill(0);

        let mut ple_conv_hist = alloc.alloc_zero_copy(ctx, 9 * 8192 * 4)?;
        ple_conv_hist.as_bytes_mut().fill(0);

        let n_kv_pages = (max_ctx + KV_PAGE_SIZE_QSA - 1) / KV_PAGE_SIZE_QSA;
        let qsa_layer_stride = (n_kv_pages as u64) * kv_page_bytes(kv_int8);
        let mut qsa_k_cache = alloc.alloc_zero_copy(ctx, qsa_idx as u64 * qsa_layer_stride)?;
        let mut qsa_v_cache = alloc.alloc_zero_copy(ctx, qsa_idx as u64 * qsa_layer_stride)?;
        qsa_k_cache.as_bytes_mut().fill(0);
        qsa_v_cache.as_bytes_mut().fill(0);

        let state = StateBuffers {
            deltanet_states,
            deltanet_layer_stride,
            deltanet_conv,
            ple_conv_hist,
            qsa_k_cache,
            qsa_v_cache,
            qsa_layer_stride,
            deltanet_mode,
            kv_int8,
        };

        // Create persistent command pool + 3 pre-recorded static Command Buffers!
        let dev = &ctx.device;
        let cpci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(ctx.compute_queue_family);
        let cmd_pool = unsafe { dev.create_command_pool(&cpci, None)? };
        let cbai = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(3);
        let cbs = unsafe { dev.allocate_command_buffers(&cbai)? };
        let qpci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(2);
        let query_pool = unsafe { dev.create_query_pool(&qpci, None)? };
        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None)? };

        let static_exec = StaticExecution {
            cmd_pool,
            cb_prefill: cbs[0],
            cb_decode: cbs[1],
            cb_decode_logits: cbs[2],
            query_pool,
            fence,
        };

        let engine = Self {
            gguf,
            tokenizer,
            cfg,
            tok_embd_info,
            ple_embd_info,
            arena,
            layers,
            output_hc,
            output_head,
            pipes,
            scratch,
            state,
            static_exec,
            max_ctx,
            token_history: Vec::with_capacity(max_ctx),
        };

        // Pre-record all 3 static Command Buffers ONCE! Zero CPU recording per token!
        engine.record_static_cb(dev, engine.static_exec.cb_prefill, false, false)?;
        engine.record_static_cb(dev, engine.static_exec.cb_decode, true, false)?;
        engine.record_static_cb(dev, engine.static_exec.cb_decode_logits, true, true)?;
        println!("  Pre-recorded static 40-layer Path A Command Buffers (prefill + fused-argmax decode + sampled decode)");

        Ok(engine)
    }

    pub fn uma_bytes(&self) -> u64 {
        self.arena.total_used
            + self.state.deltanet_states.size
            + self.state.deltanet_conv.size
            + self.state.ple_conv_hist.size
            + self.state.qsa_k_cache.size
            + self.state.qsa_v_cache.size
            + self.scratch.buf.size
            + self.scratch.host_buf.size
            + self.scratch.logits_buf.size
    }

    pub fn reset_state(&mut self) {
        self.state.deltanet_states.as_bytes_mut().fill(0);
        self.state.deltanet_conv.as_bytes_mut().fill(0);
        self.state.ple_conv_hist.as_bytes_mut().fill(0);
        self.token_history.clear();
    }

    pub fn set_token_history(&mut self, hist: &[u32]) {
        self.token_history.clear();
        self.token_history.extend_from_slice(hist);
    }

    #[allow(dead_code)]
    pub fn token_history(&self) -> &[u32] {
        &self.token_history
    }

    /// Zero-copy slice of the last Path A step's FP32 logits (`[vocab_size]`, HOST_CACHED UMA).
    pub fn logits_slice(&self) -> &[f32] {
        let bytes = self.scratch.logits_buf.as_bytes();
        bytemuck::cast_slice::<u8, f32>(&bytes[..self.cfg.vocab_size * 4])
    }

    /// Sample from the last Path A logits using temperature / top_k / top_p directly on zero-copy UMA.
    /// Falls back to exact GPU argmax ID when `temp <= 1e-4`.
    pub fn sample_last_logits(
        &self,
        argmax_id: u32,
        temp: f32,
        top_k: usize,
        top_p: f32,
        seed: u64,
    ) -> u32 {
        if temp <= 1e-4 {
            return argmax_id;
        }
        let logits = self.logits_slice();
        let k = top_k.clamp(1, 256);
        // Fast O(V) threshold pre-filter using max logit (eliminates O(V*k) linear scans!):
        // Any token below (max_l - 12.0 * temp) has exp(-12) < 6e-6 probability and can never enter top-p!
        let mut max_l = f32::NEG_INFINITY;
        for &v in logits {
            if v > max_l {
                max_l = v;
            }
        }
        let thresh = max_l - 12.0 * temp;
        let mut best: Vec<(f32, u32)> = Vec::with_capacity(k * 2);
        for (id, &val) in logits.iter().enumerate() {
            if val >= thresh {
                best.push((val, id as u32));
            }
        }
        if best.is_empty() {
            return argmax_id;
        }
        if best.len() > k {
            best.select_nth_unstable_by(k - 1, |a, b| {
                b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
            });
            best.truncate(k);
        }
        best.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let max_l = best[0].0;
        let inv_t = 1.0 / temp;
        let mut probs: Vec<(f32, u32)> = best
            .iter()
            .map(|&(l, id)| (((l - max_l) * inv_t).exp(), id))
            .collect();
        let sum: f32 = probs.iter().map(|(p, _)| *p).sum();
        if sum <= 0.0 || !sum.is_finite() {
            return argmax_id;
        }
        for (p, _) in &mut probs {
            *p /= sum;
        }
        // Top-p nucleus filter
        let mut cum = 0.0f32;
        let mut cut = probs.len();
        let tp = top_p.clamp(0.01, 1.0);
        for (i, &(p, _)) in probs.iter().enumerate() {
            cum += p;
            if cum >= tp {
                cut = i + 1;
                break;
            }
        }
        probs.truncate(cut.max(1));
        let norm: f32 = probs.iter().map(|(p, _)| *p).sum();
        // SplitMix64 hash RNG
        let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) * (1.0 / ((1u64 << 24) as f32)) * norm;
        let mut acc = 0.0f32;
        for &(p, id) in &probs {
            acc += p;
            if acc >= u {
                return id;
            }
        }
        probs.last().map(|&(_, id)| id).unwrap_or(argmax_id)
    }

    /// Sequentially warm the 14.1 GiB PLE mmap table into OS RAM page cache (zero VRAM used!)
    /// using a single sequential scan (avoiding Windows multi-thread page-fault PFN lock contention).
    pub fn warmup_ple_ram(&self) -> Result<()> {
        let t0 = Instant::now();
        let (_, bytes) = self.gguf.tensor_bytes("per_layer_token_embd.weight")?;
        let mut acc = 0u64;
        let mut i = 0usize;
        let len = bytes.len();
        while i < len {
            acc = acc.wrapping_add(bytes[i] as u64);
            i += 4096;
        }
        std::hint::black_box(acc);
        let gb = len as f64 / 1e9;
        let sec = t0.elapsed().as_secs_f64();
        println!(
            "  Warmed 14.1 GiB PLE table into OS RAM in {:.2}s ({:.2} GB/s) — zero NVMe decode stalls!",
            sec,
            gb / sec
        );
        Ok(())
    }

    /// CPU zero-copy lookup of token_embd (1.15 KiB) + 16 PLE n-gram rows (1.4 KiB) + StepMeta -> UMA!
    fn prepare_token_inputs(&mut self, tok: u32, pos: u32) -> Result<()> {
        let base_ptr = self.scratch.host_buf.as_bytes_mut();

        // 0. Write dynamic GPU StepMeta = [pos, step_seed]
        let meta_dst = bytemuck::cast_slice_mut::<u8, u32>(
            &mut base_ptr[self.scratch.step_meta_off as usize..self.scratch.step_meta_off as usize + 8],
        );
        meta_dst[0] = pos;
        meta_dst[1] = pos.wrapping_add(1);

        // 1. Dequantize token_embd[tok] -> scratch.emb
        let row_bytes = self.gguf.tensor_row_bytes(&self.tok_embd_info, tok as usize)?;
        let emb_dst = bytemuck::cast_slice_mut::<u8, f32>(
            &mut base_ptr[self.scratch.emb_off as usize..self.scratch.emb_off as usize + 2048 * 4],
        );
        dequantize_row_to_f32(self.tok_embd_info.ggml_type, row_bytes, emb_dst)?;

        // 2. Exact qwen4exp.cpp lines 1344-1369 PLE n-gram hash lookup -> scratch.ple_emb
        let n_gram = self.cfg.ple_ngram_size; // 3
        let per_gram = self.cfg.ple_heads_per_ngram; // 8
        let eos = self.cfg.ple_eos_token_id;
        let head_dim = self.cfg.ple_head_dim; // 128

        let mut window = [0u64; 4];
        window[0] = tok as u64;
        let mut cut = false;
        let hist_len = self.token_history.len();
        for s in 1..n_gram {
            let prev_tok = if !cut && s <= hist_len {
                let pt = self.token_history[hist_len - s];
                if pt == eos {
                    cut = true;
                    eos
                } else {
                    pt
                }
            } else {
                cut = true;
                eos
            };
            window[s] = prev_tok as u64;
        }

        let ple_dst = bytemuck::cast_slice_mut::<u8, f32>(
            &mut base_ptr
                [self.scratch.ple_emb_off as usize..self.scratch.ple_emb_off as usize + 2048 * 4],
        );
        for n in 2..=n_gram {
            let mut mixed = window[0].wrapping_mul(self.cfg.ple_layer_multipliers[0]);
            for j in 1..n {
                mixed ^= window[j].wrapping_mul(self.cfg.ple_layer_multipliers[j]);
            }
            let base_h = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h = base_h + g;
                let row = ((mixed % self.cfg.ple_head_vocab_sizes[h] as u64) as usize)
                    + self.cfg.ple_head_offsets[h] as usize;
                let prow = self.gguf.tensor_row_bytes(&self.ple_embd_info, row)?;
                dequantize_row_to_f32(
                    self.ple_embd_info.ggml_type,
                    prow,
                    &mut ple_dst[h * head_dim..(h + 1) * head_dim],
                )?;
            }
        }

        Ok(())
    }

    #[inline]
    fn dispatch_qmat(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        mat: QMat,
        x_bda: u64,
        y_bda: u64,
    ) {
        let pipe = if mat.is_q8 {
            &self.pipes.q8_gemv
        } else if mat.n >= 4096 && mat.n <= 16384 {
            &self.pipes.q4_gemv_256
        } else {
            &self.pipes.q4_gemv_128
        };
        let pc = GemvPc {
            quants_bda: mat.q_bda,
            scales_bda: mat.s_bda,
            x_bda,
            y_bda,
            expert_ids_bda: 0,
            n: mat.n,
            k: mat.k,
            stride_x_elems: 0,
            _pad: 0,
        };
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            dev.cmd_push_constants(
                cb,
                pipe.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc),
            );
            dev.cmd_dispatch(cb, (mat.n + 15) / 16, 1, 1);
        }
    }

    /// Ultra-Fused HC Mix (3 dispatches + 3 barriers, with specialized pipelines & optional fused HC combine!).
    fn record_hc_fused_mix(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        hc: &HcWeights,
        fuse_prev_combine: bool,
    ) {
        let s = self.scratch.buf.bda;
        let eps = self.cfg.rms_eps;

        // Mode 0: (Optional HC Combine of previous block_out) + Grouped 4-Stream RMSNorm -> xn[8192]
        let inject_bda = s + self.scratch.lo_inject_off + 260 * 8 * 4;
        let pc0 = HcFusedPc {
            a_bda: s + self.scratch.res_hc_off,
            b_bda: hc.norm_bda,
            c_bda: s + self.scratch.xn_off,
            d_bda: if fuse_prev_combine { s + self.scratch.block_out_off } else { 0 },
            e_bda: if fuse_prev_combine { inject_bda } else { 0 },
            mode: 0,
            n: 2048,
            k: 0,
            eps,
        };
        unsafe {
            let p0 = &self.pipes.hc_fused[0];
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p0.pipeline);
            dev.cmd_push_constants(cb, p0.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc0));
            dev.cmd_dispatch(cb, 4, 1, 1);
        }
        GpuProfiler::insert_compute_barrier(dev, cb);

        // Mode 1: 8-way Inter-WG x 8-Wave32 Split-K hc_down_inject [8192 -> 260/256] (136 WGs = 1,088 Wave32s!)
        let pc1 = HcFusedPc {
            a_bda: hc.down_inject.q_bda,
            b_bda: hc.down_inject.s_bda,
            c_bda: s + self.scratch.xn_off,
            d_bda: s + self.scratch.lo_inject_off,
            e_bda: 0,
            mode: 1,
            n: hc.down_inject.n,
            k: hc.down_inject.k,
            eps,
        };
        unsafe {
            let p1 = &self.pipes.hc_fused[1];
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p1.pipeline);
            dev.cmd_push_constants(cb, p1.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc1));
            dev.cmd_dispatch(cb, (hc.down_inject.n + 15) / 16, 8, 1);
        }
        GpuProfiler::insert_compute_barrier(dev, cb);

        // Mode 2: 1,024-Wave32 Fused 8-partial reduction + unrolled hc_up [256 -> 8192] + sigmoid + 0.25*mean -> cur[2048]
        let pc2 = HcFusedPc {
            a_bda: hc.up.q_bda,
            b_bda: hc.up.s_bda,
            c_bda: s + self.scratch.lo_inject_off,
            d_bda: s + self.scratch.xn_off,
            e_bda: s + self.scratch.cur_off,
            mode: 2,
            n: hc.down_inject.n,
            k: hc.up.k,
            eps,
        };
        unsafe {
            let p2 = &self.pipes.hc_fused[2];
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p2.pipeline);
            dev.cmd_push_constants(cb, p2.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc2));
            dev.cmd_dispatch(cb, 128, 1, 1);
        }
        GpuProfiler::insert_compute_barrier(dev, cb);
    }

    fn record_hc_standalone_combine(&self, dev: &ash::Device, cb: vk::CommandBuffer) {
        let s = self.scratch.buf.bda;
        let p = &self.pipes.hc_fused[4];
        let pc = HcFusedPc {
            a_bda: s + self.scratch.res_hc_off,
            b_bda: 0,
            c_bda: 0,
            d_bda: s + self.scratch.block_out_off,
            e_bda: s + self.scratch.lo_inject_off + 260 * 8 * 4,
            mode: 4,
            n: 8192,
            k: 0,
            eps: self.cfg.rms_eps,
        };
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
            dev.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc));
            dev.cmd_dispatch(cb, 8, 1, 1);
        }
        GpuProfiler::insert_compute_barrier(dev, cb);
    }

    fn record_forward_graph(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        compute_logits: bool,
        write_full_logits: bool,
        mut on_mark: impl FnMut(vk::CommandBuffer, &'static str),
    ) {
        let s = self.scratch.buf.bda;
        let h = self.scratch.host_buf.bda;
        let eps = self.cfg.rms_eps;
        let freq_base = self.cfg.rope_freq_base;

        unsafe {
            // 0. Vectorized 128-bit Init 4-stream res_hc from token_embd (HOST_CACHED)
            let pc_init = HcFusedPc {
                a_bda: h + self.scratch.emb_off,
                b_bda: s + self.scratch.res_hc_off,
                c_bda: 0,
                d_bda: 0,
                e_bda: 0,
                mode: 3,
                n: 8192,
                k: 0,
                eps,
            };
            let p3 = &self.pipes.hc_fused[3];
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p3.pipeline);
            dev.cmd_push_constants(cb, p3.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc_init));
            dev.cmd_dispatch(cb, 8, 1, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);
            on_mark(cb, "00_init");

            let mut pending_combine = false;

            // 1. 40 Hybrid Layers (30 Gated DeltaNet + 10 QSA)
            for (il, layer) in self.layers.iter().enumerate() {
                // Optional PLE block (blk.1) — runs on already-combined res_hc!
                if let Some(ple) = &layer.ple {
                    self.dispatch_qmat(dev, cb, ple.key, h + self.scratch.ple_emb_off, s + self.scratch.ple_key_off);
                    self.dispatch_qmat(dev, cb, ple.value, h + self.scratch.ple_emb_off, s + self.scratch.ple_val_off);
                    GpuProfiler::insert_compute_barrier(dev, cb);

                    let p0 = PleOpsPc {
                        res_hc_bda: s + self.scratch.res_hc_off,
                        key_bda: s + self.scratch.ple_key_off,
                        value_bda: s + self.scratch.ple_val_off,
                        norm_k_bda: ple.norm_key,
                        norm_q_bda: ple.norm_query,
                        norm_c_bda: ple.norm_conv,
                        gated_bda: s + self.scratch.ple_gated_off,
                        norm_out_bda: s + self.scratch.ple_norm_off,
                        mode: 0,
                        eps,
                    };
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.ple_ops.pipeline);
                    dev.cmd_push_constants(cb, self.pipes.ple_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p0));
                    dev.cmd_dispatch(cb, 4, 1, 1);
                    GpuProfiler::insert_compute_barrier(dev, cb);

                    let p1 = PleOpsPc {
                        res_hc_bda: s + self.scratch.res_hc_off,
                        key_bda: ple.conv1d_f16,
                        value_bda: self.state.ple_conv_hist.bda,
                        norm_k_bda: 0,
                        norm_q_bda: 0,
                        norm_c_bda: 0,
                        gated_bda: s + self.scratch.ple_gated_off,
                        norm_out_bda: s + self.scratch.ple_norm_off,
                        mode: 1,
                        eps,
                    };
                    dev.cmd_push_constants(cb, self.pipes.ple_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p1));
                    dev.cmd_dispatch(cb, 32, 1, 1);
                    GpuProfiler::insert_compute_barrier(dev, cb);
                    on_mark(cb, "01_ple_blk1");
                }

                // Pre-Attention HC Mix (fuses previous layer's MoE HC combine!)
                self.record_hc_fused_mix(dev, cb, &layer.hc_attn, pending_combine);
                on_mark(cb, "02_hc_mix");

                // Token Mixer -> block_out[2048]
                match &layer.mixer {
                    MixerWeights::DeltaNet {
                        qkvz_ba,
                        conv1d,
                        dt_bias,
                        ssm_a,
                        ssm_norm,
                        ssm_out,
                        deltanet_idx,
                    } => {
                        // 1. Single fused QKVZ+BA GEMV ([2048 -> 12352])!
                        self.dispatch_qmat(dev, cb, *qkvz_ba, s + self.scratch.cur_off, s + self.scratch.qkvz_ba_off);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "03_dn_qkvz_ba");

                        // 2. Single fused Conv1D (packed uvec2 FP16) + SiLU + L2-Norm(Q,K) + Alpha/Beta
                        let conv_hist_bda = self.state.deltanet_conv.bda + (*deltanet_idx as u64) * (8192 * 8);
                        let p_pre = DeltaNetPrePc {
                            qkvz_ba_bda: s + self.scratch.qkvz_ba_off,
                            conv_w_bda: *conv1d,
                            conv_hist_bda,
                            conv_out_bda: s + self.scratch.conv_out_off,
                            dt_bias_bda: *dt_bias,
                            ssm_a_bda: *ssm_a,
                            gate_out_bda: s + self.scratch.gdn_gate_off,
                            eps,
                            _pad: 0,
                        };
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.deltanet_pre.pipeline);
                        dev.cmd_push_constants(cb, self.pipes.deltanet_pre.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p_pre));
                        dev.cmd_dispatch(cb, 64, 1, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "04_dn_pre_fused");

                        // 3. Single fused State Step + LDS Gated RMSNorm * sigmoid(z) (32 WGs x 512 threads)
                        let st_bda = self.state.deltanet_states.bda + (*deltanet_idx as u64) * self.state.deltanet_layer_stride;
                        let p_step = DeltaNetStepFusedPc {
                            state_bda: st_bda,
                            conv_out_bda: s + self.scratch.conv_out_off,
                            gate_bda: s + self.scratch.gdn_gate_off,
                            z_bda: s + self.scratch.qkvz_ba_off + 8192 * 4,
                            ssm_norm_bda: *ssm_norm,
                            out_bda: s + self.scratch.gdn_norm_off,
                            meta_bda: h + self.scratch.step_meta_off,
                            mode: self.state.deltanet_mode,
                            layer_salt: (*deltanet_idx as u32).wrapping_mul(0x9E3779B9u32),
                            eps,
                            _pad: 0,
                        };
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.deltanet_step.pipeline);
                        dev.cmd_push_constants(cb, self.pipes.deltanet_step.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p_step));
                        dev.cmd_dispatch(cb, 32, 1, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "05_dn_step_norm");

                        // 4. Output projection -> block_out[2048]
                        self.dispatch_qmat(dev, cb, *ssm_out, s + self.scratch.gdn_norm_off, s + self.scratch.block_out_off);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "06_dn_ssm_out");
                    }
                    MixerWeights::Qsa {
                        qkv,
                        wo,
                        q_norm,
                        k_norm,
                        qsa_idx,
                    } => {
                        // 1. Single fused QKV GEMV ([2048 -> 9216])!
                        self.dispatch_qmat(dev, cb, *qkv, s + self.scratch.cur_off, s + self.scratch.qsa_qkv_off);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "07_qsa_qkv_gemv");

                        let kc_bda = self.state.qsa_k_cache.bda + (*qsa_idx as u64) * self.state.qsa_layer_stride;
                        let vc_bda = self.state.qsa_v_cache.bda + (*qsa_idx as u64) * self.state.qsa_layer_stride;

                        // 2. Specialized 32-thread Wave32 De-interleave + RMSNorm + IMRoPE + uvec4 KV write (0 idle waves!)
                        let pq0 = QsaOpsPc {
                            qkv_bda: s + self.scratch.qsa_qkv_off,
                            q_norm_bda: *q_norm,
                            k_norm_bda: *k_norm,
                            q_out_bda: s + self.scratch.qsa_qout_off,
                            gate_bda: s + self.scratch.qsa_gate_off,
                            k_cache_bda: kc_bda,
                            v_cache_bda: vc_bda,
                            meta_bda: h + self.scratch.step_meta_off,
                            mode: 0,
                            eps,
                            freq_base,
                            _pad: self.state.kv_int8 as u32,
                        };
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.qsa_ops_pre.pipeline);
                        dev.cmd_push_constants(cb, self.pipes.qsa_ops_pre.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pq0));
                        dev.cmd_dispatch(cb, 18, 1, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);

                        // 3. Specialized 256-thread 8-Wave32 Split-T FlashDecoding GQA + sigmoid(gate)
                        let pq1 = QsaOpsPc {
                            qkv_bda: s + self.scratch.qsa_qout_off,
                            q_norm_bda: kc_bda,
                            k_norm_bda: vc_bda,
                            q_out_bda: s + self.scratch.qsa_gate_off,
                            gate_bda: s + self.scratch.qsa_attn_off,
                            k_cache_bda: 0,
                            v_cache_bda: 0,
                            meta_bda: h + self.scratch.step_meta_off,
                            mode: 1,
                            eps,
                            freq_base,
                            _pad: self.state.kv_int8 as u32,
                        };
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.qsa_ops_attn.pipeline);
                        dev.cmd_push_constants(cb, self.pipes.qsa_ops_attn.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pq1));
                        dev.cmd_dispatch(cb, 16, 1, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "08_qsa_attn_op");

                        // 4. Output projection -> block_out[2048]
                        self.dispatch_qmat(dev, cb, *wo, s + self.scratch.qsa_attn_off, s + self.scratch.block_out_off);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "09_qsa_wo_gemv");
                    }
                }

                // Pre-FFN HC Mix (fuses post-attention HC combine!)
                self.record_hc_fused_mix(dev, cb, &layer.hc_ffn, true);
                on_mark(cb, "02_hc_mix");

                // Fast FP16 MoE Router Logits (mode 1 Top-8 is fused into moe_gate_up -> saves 40 dispatches + 40 barriers!)
                let pr0 = MoeRouterPc {
                    w_router_f16_bda: layer.moe.router_f16,
                    w_shexp_f16_bda: layer.moe.shexp_gate_f16,
                    x_bda: s + self.scratch.cur_off,
                    logits_bda: s + self.scratch.moe_logits_off,
                    out_ids_bda: s + self.scratch.moe_ids_off,
                    out_w_bda: s + self.scratch.moe_w_off,
                    mode: 0,
                    _pad: 0,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.moe_router.pipeline);
                dev.cmd_push_constants(cb, self.pipes.moe_router.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pr0));
                dev.cmd_dispatch(cb, 257, 1, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);
                on_mark(cb, "10_moe_router");

                // Ultra-Fused Top-8 Selection + Interleaved 9-Expert Gate + Up + SwiGLU -> moe_mid[9, 512]
                let pgu = MoeGateUpPc {
                    gu_exps_q_bda: layer.moe.gu_exps.q_bda,
                    gu_exps_s_bda: layer.moe.gu_exps.s_bda,
                    gu_sh_q_bda: layer.moe.gu_shexp.q_bda,
                    gu_sh_s_bda: layer.moe.gu_shexp.s_bda,
                    x_bda: s + self.scratch.cur_off,
                    mid_bda: s + self.scratch.moe_mid_off,
                    logits_bda: s + self.scratch.moe_logits_off,
                    out_ids_bda: s + self.scratch.moe_ids_off,
                    out_w_bda: s + self.scratch.moe_w_off,
                    n: 512,
                    k: 2048,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.moe_gate_up.pipeline);
                dev.cmd_push_constants(cb, self.pipes.moe_gate_up.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pgu));
                dev.cmd_dispatch(cb, 512 / 16, 9, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);
                on_mark(cb, "11_moe_gate_up");

                // Fused 9-Expert Down + Weighted Sum -> block_out[2048]
                let pd = MoeDownPc {
                    down_exps_q_bda: layer.moe.down_exps.q_bda,
                    down_exps_s_bda: layer.moe.down_exps.s_bda,
                    down_sh_q_bda: layer.moe.down_shexp.q_bda,
                    down_sh_s_bda: layer.moe.down_shexp.s_bda,
                    mid_bda: s + self.scratch.moe_mid_off,
                    out_bda: s + self.scratch.block_out_off,
                    expert_ids_bda: s + self.scratch.moe_ids_off,
                    expert_w_bda: s + self.scratch.moe_w_off,
                    n: 2048,
                    k: 512,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.moe_down.pipeline);
                dev.cmd_push_constants(cb, self.pipes.moe_down.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pd));
                dev.cmd_dispatch(cb, 2048 / 16, 1, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);
                on_mark(cb, "12_moe_down");

                // Before PLE layer (blk.1), flush standalone combine so PLE sees updated res_hc!
                if il + 1 == self.cfg.ple_layer {
                    self.record_hc_standalone_combine(dev, cb);
                    pending_combine = false;
                } else {
                    pending_combine = true;
                }
            }

            if compute_logits {
                // Final HC head mixer (fuses blk.39 MoE combine!) -> cur[2048]
                self.record_hc_fused_mix(dev, cb, &self.output_hc, pending_combine);
                on_mark(cb, "02_hc_mix");

                if !write_full_logits {
                    // Ultra-Fast Fused LM-Head + 16-Row Tile-Argmax -> 1-WG reduce (zero 1 MiB logits R+W & 1 fewer barrier!)
                    let pipe = if self.output_head.is_q8 {
                        &self.pipes.q8_gemv_argmax
                    } else {
                        &self.pipes.q4_gemv_argmax
                    };
                    let num_tiles = (self.output_head.n + 15) / 16;
                    let pc = GemvPc {
                        quants_bda: self.output_head.q_bda,
                        scales_bda: self.output_head.s_bda,
                        x_bda: s + self.scratch.cur_off,
                        y_bda: s + self.scratch.am_val_off,
                        expert_ids_bda: s + self.scratch.am_idx_off,
                        n: self.output_head.n,
                        k: self.output_head.k,
                        stride_x_elems: 0,
                        _pad: 0,
                    };
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                    dev.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc));
                    dev.cmd_dispatch(cb, num_tiles, 1, 1);
                    GpuProfiler::insert_compute_barrier(dev, cb);
                    on_mark(cb, "13_lm_head");

                    let pa = ArgmaxBatchPc {
                        part_val_bda: s + self.scratch.am_val_off,
                        part_idx_bda: s + self.scratch.am_idx_off,
                        out_ids_bda: h + self.scratch.out_id_off,
                        num_n_blocks: num_tiles,
                        _pad: 0,
                    };
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.argmax_batch.pipeline);
                    dev.cmd_push_constants(cb, self.pipes.argmax_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pa));
                    dev.cmd_dispatch(cb, 1, 1, 1);
                    on_mark(cb, "14_argmax");
                } else {
                    // Full FP32 logits to HOST_CACHED UMA for temperature / top-k / top-p sampling
                    self.dispatch_qmat(dev, cb, self.output_head, s + self.scratch.cur_off, self.scratch.logits_buf.bda);
                    GpuProfiler::insert_compute_barrier(dev, cb);
                    on_mark(cb, "13_lm_head");

                    let pa0 = ArgmaxPc {
                        logits_bda: self.scratch.logits_buf.bda,
                        partial_val_bda: s + self.scratch.am_val_off,
                        partial_idx_bda: s + self.scratch.am_idx_off,
                        out_id_bda: h + self.scratch.out_id_off,
                        mode: 0,
                        vocab_size: self.cfg.vocab_size as u32,
                    };
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.argmax.pipeline);
                    dev.cmd_push_constants(cb, self.pipes.argmax.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pa0));
                    dev.cmd_dispatch(cb, 256, 1, 1);
                    GpuProfiler::insert_compute_barrier(dev, cb);

                    let mut pa1 = pa0;
                    pa1.mode = 1;
                    dev.cmd_push_constants(cb, self.pipes.argmax.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pa1));
                    dev.cmd_dispatch(cb, 1, 1, 1);
                    on_mark(cb, "14_argmax");
                }
            }
        }
    }

    fn record_static_cb(&self, dev: &ash::Device, cb: vk::CommandBuffer, compute_logits: bool, write_full_logits: bool) -> Result<()> {
        unsafe {
            let bi = vk::CommandBufferBeginInfo::default();
            dev.begin_command_buffer(cb, &bi)?;
            dev.cmd_reset_query_pool(cb, self.static_exec.query_pool, 0, 2);
            dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, self.static_exec.query_pool, 0);

            self.record_forward_graph(dev, cb, compute_logits, write_full_logits, |_, _| {});

            dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.static_exec.query_pool, 1);
            dev.end_command_buffer(cb)?;
        }
        Ok(())
    }

    /// Execute ONE full 40-layer forward pass + greedy argmax via pre-recorded static Command Buffer!
    /// Uses ultra-fast Fused Tile-Argmax LM head (no 1 MiB logits R+W).
    pub fn step_single_cb(
        &mut self,
        ctx: &VkContext,
        prof: &GpuProfiler,
        tok: u32,
        compute_logits: bool,
    ) -> Result<(u32, f64, f64)> {
        self.step_single_cb_with_logits(ctx, prof, tok, compute_logits, false)
    }

    /// Execute ONE full 40-layer forward pass, optionally materializing full FP32 `logits_buf` for temperature sampling.
    pub fn step_single_cb_with_logits(
        &mut self,
        ctx: &VkContext,
        _prof: &GpuProfiler,
        tok: u32,
        compute_logits: bool,
        need_full_logits: bool,
    ) -> Result<(u32, f64, f64)> {
        let pos = self.token_history.len();
        if pos >= self.max_ctx {
            return Err(anyhow!("Context length {} exceeded max_ctx {}", pos, self.max_ctx));
        }
        let t_prep = Instant::now();
        self.prepare_token_inputs(tok, pos as u32)?;
        let prep_sec = t_prep.elapsed().as_secs_f64();
        self.token_history.push(tok);

        let dev = &ctx.device;
        let cb = if !compute_logits {
            self.static_exec.cb_prefill
        } else if need_full_logits {
            self.static_exec.cb_decode_logits
        } else {
            self.static_exec.cb_decode
        };

        let gpu_sec = unsafe {
            dev.reset_fences(&[self.static_exec.fence])?;
            let cbs = [cb];
            let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
            dev.queue_submit(ctx.queue, &si, self.static_exec.fence)
                .context("vkQueueSubmit static CB failed")?;
            dev.wait_for_fences(&[self.static_exec.fence], true, 15_000_000_000)
                .context("vkWaitForFences static CB failed")?;

            let mut ts = [0u64; 2];
            dev.get_query_pool_results(
                self.static_exec.query_pool,
                0,
                &mut ts,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
            ((ts[1].saturating_sub(ts[0])) as f64) * ctx.summary.timestamp_period_ns * 1e-9
        };

        let next_id = if compute_logits {
            let bytes = self.scratch.host_buf.as_bytes();
            let off = self.scratch.out_id_off as usize;
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        } else {
            0
        };

        Ok((next_id, gpu_sec, prep_sec))
    }

    /// Profile one decode step with per-component GPU hardware timestamps (accumulated across all 40 layers!).
    pub fn profile_step(&mut self, ctx: &VkContext, tok: u32) -> Result<()> {
        let pos = self.token_history.len();
        self.prepare_token_inputs(tok, pos as u32)?;
        self.token_history.push(tok);

        const MAX_Q: u32 = 1024;
        let dev = &ctx.device;
        let qpci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(MAX_Q);
        let qp = unsafe { dev.create_query_pool(&qpci, None)? };

        let cpci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(ctx.compute_queue_family);
        let cpool = unsafe { dev.create_command_pool(&cpci, None)? };
        let cbai = vk::CommandBufferAllocateInfo::default()
            .command_pool(cpool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cb = unsafe { dev.allocate_command_buffers(&cbai)?[0] };
        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None)? };

        let mut tags: Vec<&'static str> = Vec::with_capacity(600);
        let mut qi = 0u32;

        unsafe {
            let bi = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            dev.begin_command_buffer(cb, &bi)?;
            dev.cmd_reset_query_pool(cb, qp, 0, MAX_Q);
            dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, qi);
            qi += 1;

            self.record_forward_graph(dev, cb, true, false, |cb, tag| {
                dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, qi);
                qi += 1;
                tags.push(tag);
            });

            dev.end_command_buffer(cb)?;
            let cbs = [cb];
            let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
            dev.queue_submit(ctx.queue, &si, fence)?;
            dev.wait_for_fences(&[fence], true, 15_000_000_000)?;

            let mut ts = vec![0u64; qi as usize];
            dev.get_query_pool_results(qp, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;

            let mut sums: std::collections::BTreeMap<&'static str, (f64, usize)> = std::collections::BTreeMap::new();
            for i in 0..tags.len() {
                let dt_ms = (ts[i + 1].saturating_sub(ts[i]) as f64) * ctx.summary.timestamp_period_ns * 1e-6;
                let e = sums.entry(tags[i]).or_insert((0.0, 0));
                e.0 += dt_ms;
                e.1 += 1;
            }
            let total_ms = (ts[qi as usize - 1].saturating_sub(ts[0]) as f64) * ctx.summary.timestamp_period_ns * 1e-6;
            println!(
                "\n  --- GPU Hardware Timestamp Breakdown (1 Full Decode Step = {:.2} ms, {:.1} tok/s) ---",
                total_ms,
                1000.0 / total_ms
            );
            for (k, (ms, cnt)) in sums {
                println!(
                    "  {:<18} | {:>3} calls | {:>7.3} ms ({:>5.1}%)",
                    k,
                    cnt,
                    ms,
                    ms / total_ms * 100.0
                );
            }

            dev.destroy_fence(fence, None);
            dev.destroy_command_pool(cpool, None);
            dev.destroy_query_pool(qp, None);
        }
        Ok(())
    }

    pub fn destroy(self, device: &ash::Device) {
        unsafe {
            device.destroy_fence(self.static_exec.fence, None);
            device.destroy_query_pool(self.static_exec.query_pool, None);
            device.destroy_command_pool(self.static_exec.cmd_pool, None);
        }
        self.state.deltanet_states.destroy(device);
        self.state.deltanet_conv.destroy(device);
        self.state.ple_conv_hist.destroy(device);
        self.state.qsa_k_cache.destroy(device);
        self.state.qsa_v_cache.destroy(device);
        self.scratch.logits_buf.destroy(device);
        self.scratch.host_buf.destroy(device);
        self.scratch.buf.destroy(device);
        self.pipes.q4_gemv_128.destroy(device);
        self.pipes.q4_gemv_256.destroy(device);
        self.pipes.q4_gemv_argmax.destroy(device);
        self.pipes.q8_gemv.destroy(device);
        self.pipes.q8_gemv_argmax.destroy(device);
        for p in self.pipes.hc_fused { p.destroy(device); }
        self.pipes.ple_ops.destroy(device);
        self.pipes.deltanet_pre.destroy(device);
        self.pipes.deltanet_step.destroy(device);
        self.pipes.qsa_ops_pre.destroy(device);
        self.pipes.qsa_ops_attn.destroy(device);
        self.pipes.moe_router.destroy(device);
        self.pipes.moe_gate_up.destroy(device);
        self.pipes.moe_down.destroy(device);
        self.pipes.argmax.destroy(device);
        self.pipes.argmax_batch.destroy(device);
        self.arena.destroy(device);
    }
}

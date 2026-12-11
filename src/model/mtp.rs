use anyhow::{anyhow, Result};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use std::time::Instant;

use crate::model::dequant::dequantize_row_to_f32;
use crate::model::qwen4::{
    upload_qmat, upload_qmat_concat_q4, upload_qmat_pair_interleaved_q4, upload_raw_f16,
    upload_raw_f32, HcWeights, MixerWeights, MoeWeights, QMat, Qwen4Engine, WeightArena,
};
use crate::vk::allocator::UmaBuffer;
use crate::vk::{ComputePipeline, GpuProfiler, UmaAllocator, VkContext};

const Q4_GEMV_M_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/q4_gemv_m.spv"));
const Q8_GEMV_M_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/q8_gemv_m.spv"));
const HC_SPEC_M_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/hc_spec_m.spv"));
const DELTANET_SPEC_M_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/deltanet_spec_m.spv"));
const MOE_SPEC_M_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/moe_spec_m.spv"));
const SPEC_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/spec_ops.spv"));
const PLE_BATCH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/ple_batch.spv"));
const ARGMAX_BATCH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/argmax_batch.spv"));

pub const MAX_SPEC_M: usize = 5; // 1 base token + up to 4 draft tokens!

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecMode {
    Off,
    Lookup,
    Mtp,
    Hybrid,
}

impl SpecMode {
    pub fn parse(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "lookup" | "pl" => Self::Lookup,
            "mtp" => Self::Mtp,
            "hybrid" | "auto" | "on" => Self::Hybrid,
            _ => Self::Off,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SpecStats {
    pub verify_calls: u64,
    pub total_accepted_tokens: u64,
    pub draft_proposed: u64,
    pub draft_accepted: u64,
    pub lookup_triggers: u64,
    pub lookup_draft_proposed: u64,
    pub lookup_draft_accepted: u64,
    pub mtp_triggers: u64,
    pub mtp_draft_proposed: u64,
    pub mtp_draft_accepted: u64,
    pub full_accepts: u64,
    pub partial_accepts: u64,
    pub fallback_path_a_steps: u64,
    pub total_draft_ms: f64,
    pub total_verify_ms: f64,
    pub total_commit_ms: f64,
}

#[allow(dead_code)]
impl SpecStats {
    pub fn accept_rate(&self) -> f64 {
        if self.draft_proposed == 0 {
            0.0
        } else {
            self.draft_accepted as f64 / self.draft_proposed as f64
        }
    }
    pub fn mtp_accept_rate(&self) -> f64 {
        if self.mtp_draft_proposed == 0 {
            0.0
        } else {
            self.mtp_draft_accepted as f64 / self.mtp_draft_proposed as f64
        }
    }
    pub fn lookup_accept_rate(&self) -> f64 {
        if self.lookup_draft_proposed == 0 {
            0.0
        } else {
            self.lookup_draft_accepted as f64 / self.lookup_draft_proposed as f64
        }
    }
    pub fn mean_tokens_per_verify(&self) -> f64 {
        if self.verify_calls == 0 {
            1.0
        } else {
            self.total_accepted_tokens as f64 / self.verify_calls as f64
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GemvMPc {
    quants_bda: u64,
    scales_bda: u64,
    x_bda: u64,
    y_bda: u64,
    aux_bda: u64,
    m: u32,
    n: u32,
    k: u32,
    epilogue: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct HcSpecMPc {
    a_bda: u64,
    b_bda: u64,
    c_bda: u64,
    d_bda: u64,
    e_bda: u64,
    f_bda: u64,
    mode: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DeltaNetSpecMPc {
    s_src_bda: u64,
    s_dst_bda: u64,
    conv_out_bda: u64,
    qkvz_bda: u64,
    ssm_norm_bda: u64,
    out_bda: u64,
    m: u32,
    pos0: u32,
    dn_mode: u32,
    layer_salt: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MoeSpecMPc {
    a_bda: u64,
    b_bda: u64,
    c_bda: u64,
    d_bda: u64,
    e_bda: u64,
    f_bda: u64,
    g_bda: u64,
    h_bda: u64,
    mode: u32,
    m: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SpecOpsPc {
    a_bda: u64,
    b_bda: u64,
    c_bda: u64,
    d_bda: u64,
    e_bda: u64,
    f_bda: u64,
    g_bda: u64,
    mode: u32,
    m: u32,
    pos0: u32,
    aux_u0: u32,
    aux_u1: u32,
    eps: f32,
    freq_base: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PleBatchPc {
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
struct ArgmaxBatchPc {
    part_val_bda: u64,
    part_idx_bda: u64,
    out_ids_bda: u64,
    num_n_blocks: u32,
    _pad: u32,
}

struct MtpLayerWeights {
    arena: WeightArena,
    enorm: u64,         // [2048] F32
    hnorm: u64,         // [8192] F32
    eh_proj: QMat,      // [4096 -> 2048] Q4_T16x32
    hc_attn: HcWeights,
    qkv: QMat,          // [2048 -> 9216]
    wo: QMat,           // [4096 -> 2048]
    q_norm: u64,        // [256] F32
    k_norm: u64,        // [256] F32
    hc_ffn: HcWeights,
    moe: MoeWeights,
    hc_head: HcWeights, // nextn.hc_head_{norm,down,up}
    // 1-layer dedicated QSA KV cache for blk.40 ([max_ctx, 2, 256] FP16)
    k_cache: UmaBuffer,
    v_cache: UmaBuffer,
}

struct SpecPipelines {
    q4_gemv_m_128: Vec<ComputePipeline>, // SPEC_M = 1..=5 (single weight load from LPDDR5X!)
    q4_gemv_m_256: Vec<ComputePipeline>, // SPEC_M = 1..=5
    q8_gemv_m_128: Vec<ComputePipeline>, // SPEC_M = 1..=5
    hc_spec_m: ComputePipeline,          // L2-coalesced zero-spill tok=WG.x HC!
    deltanet_spec_m: ComputePipeline,
    moe_spec_m: Vec<ComputePipeline>,    // SPEC_M = 1..=5
    spec_ops: ComputePipeline,
    ple_batch: ComputePipeline,
    argmax_batch: ComputePipeline,
}

struct SpecScratch {
    buf: UmaBuffer,
    // Optimistic state buffers for zero-corruption verify & instant 0.15ms full-accept commit!
    dn_states_opt: UmaBuffer, // 30L x 1 or 2 MiB
    dn_conv_opt: UmaBuffer,   // 30L x 3 x 8192 x 4 B
    ple_conv_opt: UmaBuffer,  // 9 x 8192 x 4 B
    // Per-layer commit cache (12.5 MiB total) so partial accept rolls S_0 in 0.22ms with zero GEMVs!
    commit_conv_out: UmaBuffer, // 30L x (5 * 8192 + 5 * 64) * 4 B
    commit_qkvz: UmaBuffer,     // 30L x (5 * 12352) * 4 B
    // Offsets into `buf`
    emb_off: u64,          // [5, 2048] F32
    ple_emb_off: u64,      // [5, 2048] F32
    res_hc_off: u64,       // [5, 8192] F32 (also holds final trunk h_t after blk.39!)
    trunk_h_off: u64,      // [5, 8192] F32 snapshot of trunk h for blk.40 MTP!
    mtp_h_off: u64,        // [1, 8192] F32 autoregressive h_mtp for multi-step MTP drafts!
    eh_in_off: u64,        // [5 * 4, 4096] F32
    xn_off: u64,           // [5, 8192] F32
    hc_part_off: u64,      // [5, 260, 8] F32 Split-K partials (41.6 KiB!)
    inject_off: u64,       // [5, 4] F32
    cur_off: u64,          // [5, 2048] F32
    block_out_off: u64,    // [5, 2048] F32
    ple_key_off: u64,      // [5, 8192] F32
    ple_val_off: u64,      // [5, 2048] F32
    ple_gated_off: u64,    // [5, 8192] F32
    ple_norm_off: u64,     // [5, 8192] F32
    gdn_norm_off: u64,     // [5, 4096] F32
    qsa_qkv_off: u64,      // [5, 9216] F32
    qsa_qout_off: u64,     // [5, 4096] F32
    qsa_gate_off: u64,     // [5, 4096] F32
    qsa_attn_off: u64,     // [5, 4096] F32
    router_logits_off: u64,// [5, 257] F32
    moe_w_off: u64,        // [5, 9] F32
    unique_exps_off: u64,  // [64, 4] u32
    indirect_off: u64,     // [6] u32
    moe_mid_off: u64,      // [5, 9, 512] F32
    lm_part_val_off: u64,  // [5, num_n_tiles] F32
    lm_part_idx_off: u64,  // [5, num_n_tiles] u32
    out_ids_off: u64,      // [5] u32
    dn_conv_stride: u64,   // (5 * 8192 + 5 * 64) * 4 aligned
    qkvz_stride: u64,      // (5 * 12352) * 4 aligned
}

/// Lossless Speculative Decoding Engine for Path A (`Qwen4-35B-A3B`):
///   - Zero-overhead Prompt Lookup (n-gram 4..2 reverse match -> up to 4 draft tokens in < 0.01 ms!)
///   - Native `blk.40` Qwen4 MTP (1-layer QSA + 256-Expert MoE, ~1.8 ms/draft!)
///   - Small-M Multi-Token GEMV + Deduplicated MoE Verify + Bit-Exact DeltaNet Rollback (`0.15–0.22 ms`)!
pub struct SpeculativeEngine {
    pub mode: SpecMode,
    pub mtp_draft_len: usize, // 1..=3 (default 2)
    pub lookup_draft_len: usize, // 1..=4 (default 4)
    mtp: Option<MtpLayerWeights>,
    pipes: SpecPipelines,
    scratch: SpecScratch,
    mtp_kv_len: usize,
    cached_mtp_draft: Option<u32>,
    pub stats: SpecStats,
}

impl SpeculativeEngine {
    pub fn new(
        engine: &Qwen4Engine,
        ctx: &VkContext,
        alloc: &UmaAllocator,
        mode: SpecMode,
        mtp_draft_len: usize,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let load_mtp = matches!(mode, SpecMode::Mtp | SpecMode::Hybrid);

        let mtp = if load_mtp {
            let il = engine.cfg.n_layers; // blk.40!
            let mut arena = WeightArena::new(1024 * 1024 * 1024); // 1 GiB slab (needs ~0.46 GiB)
            let enorm = upload_raw_f32(&engine.gguf, &format!("blk.{il}.nextn.enorm.weight"), ctx, alloc, &mut arena)?;
            let hnorm = upload_raw_f32(&engine.gguf, &format!("blk.{il}.nextn.hnorm.weight"), ctx, alloc, &mut arena)?;
            let eh_proj = upload_qmat(&engine.gguf, &format!("blk.{il}.nextn.eh_proj.weight"), false, ctx, alloc, &mut arena)?;

            let hc_attn = HcWeights {
                norm_bda: upload_raw_f32(&engine.gguf, &format!("blk.{il}.hc_attn_norm.weight"), ctx, alloc, &mut arena)?,
                down_inject: upload_qmat(&engine.gguf, &format!("blk.{il}.hc_attn_down_inject.weight"), false, ctx, alloc, &mut arena)?,
                up: upload_qmat(&engine.gguf, &format!("blk.{il}.hc_attn_up.weight"), false, ctx, alloc, &mut arena)?,
            };
            let qkv = upload_qmat_concat_q4(
                &engine.gguf,
                &[
                    format!("blk.{il}.attn_q.weight"),
                    format!("blk.{il}.attn_k.weight"),
                    format!("blk.{il}.attn_v.weight"),
                ],
                ctx,
                alloc,
                &mut arena,
            )?;
            let wo = upload_qmat(&engine.gguf, &format!("blk.{il}.attn_output.weight"), false, ctx, alloc, &mut arena)?;
            let q_norm = upload_raw_f32(&engine.gguf, &format!("blk.{il}.attn_q_norm.weight"), ctx, alloc, &mut arena)?;
            let k_norm = upload_raw_f32(&engine.gguf, &format!("blk.{il}.attn_k_norm.weight"), ctx, alloc, &mut arena)?;

            let hc_ffn = HcWeights {
                norm_bda: upload_raw_f32(&engine.gguf, &format!("blk.{il}.hc_ffn_norm.weight"), ctx, alloc, &mut arena)?,
                down_inject: upload_qmat(&engine.gguf, &format!("blk.{il}.hc_ffn_down_inject.weight"), false, ctx, alloc, &mut arena)?,
                up: upload_qmat(&engine.gguf, &format!("blk.{il}.hc_ffn_up.weight"), false, ctx, alloc, &mut arena)?,
            };
            let moe = MoeWeights {
                router_f16: upload_raw_f16(&engine.gguf, &format!("blk.{il}.ffn_gate_inp.weight"), ctx, alloc, &mut arena)?,
                shexp_gate_f16: upload_raw_f16(&engine.gguf, &format!("blk.{il}.ffn_gate_inp_shexp.weight"), ctx, alloc, &mut arena)?,
                gu_exps: upload_qmat_pair_interleaved_q4(
                    &engine.gguf,
                    &format!("blk.{il}.ffn_gate_exps.weight"),
                    &format!("blk.{il}.ffn_up_exps.weight"),
                    ctx,
                    alloc,
                    &mut arena,
                )?,
                down_exps: upload_qmat(&engine.gguf, &format!("blk.{il}.ffn_down_exps.weight"), false, ctx, alloc, &mut arena)?,
                gu_shexp: upload_qmat_pair_interleaved_q4(
                    &engine.gguf,
                    &format!("blk.{il}.ffn_gate_shexp.weight"),
                    &format!("blk.{il}.ffn_up_shexp.weight"),
                    ctx,
                    alloc,
                    &mut arena,
                )?,
                down_shexp: upload_qmat(&engine.gguf, &format!("blk.{il}.ffn_down_shexp.weight"), false, ctx, alloc, &mut arena)?,
            };
            let hc_head = HcWeights {
                norm_bda: upload_raw_f32(&engine.gguf, &format!("blk.{il}.nextn.hc_head_norm.weight"), ctx, alloc, &mut arena)?,
                down_inject: upload_qmat(&engine.gguf, &format!("blk.{il}.nextn.hc_head_down.weight"), false, ctx, alloc, &mut arena)?,
                up: upload_qmat(&engine.gguf, &format!("blk.{il}.nextn.hc_head_up.weight"), false, ctx, alloc, &mut arena)?,
            };

            let kv_bytes = (engine.max_ctx as u64) * 2 * 256 * 2;
            let mut k_cache = alloc.alloc_zero_copy(ctx, kv_bytes)?;
            let mut v_cache = alloc.alloc_zero_copy(ctx, kv_bytes)?;
            k_cache.as_bytes_mut().fill(0);
            v_cache.as_bytes_mut().fill(0);

            println!(
                "  Loaded blk.{il} Native MTP weights ({:.2} GiB UMA + {:.1} MiB KV) in {:.2}s",
                arena.total_used as f64 / (1024.0 * 1024.0 * 1024.0),
                (kv_bytes * 2) as f64 / (1024.0 * 1024.0),
                t0.elapsed().as_secs_f64()
            );

            Some(MtpLayerWeights {
                arena,
                enorm,
                hnorm,
                eh_proj,
                hc_attn,
                qkv,
                wo,
                q_norm,
                k_norm,
                hc_ffn,
                moe,
                hc_head,
                k_cache,
                v_cache,
            })
        } else {
            None
        };

        let mut q4_gemv_m_128 = Vec::with_capacity(MAX_SPEC_M);
        let mut q4_gemv_m_256 = Vec::with_capacity(MAX_SPEC_M);
        let mut q8_gemv_m_128 = Vec::with_capacity(MAX_SPEC_M);
        let mut moe_spec_m = Vec::with_capacity(MAX_SPEC_M);
        for sm in 1..=(MAX_SPEC_M as u32) {
            q4_gemv_m_128.push(ComputePipeline::from_spv_with_specs(
                ctx, Q4_GEMV_M_SPV, std::mem::size_of::<GemvMPc>() as u32, Some(32), &[(0, 128), (1, sm)],
            )?);
            q4_gemv_m_256.push(ComputePipeline::from_spv_with_specs(
                ctx, Q4_GEMV_M_SPV, std::mem::size_of::<GemvMPc>() as u32, Some(32), &[(0, 256), (1, sm)],
            )?);
            q8_gemv_m_128.push(ComputePipeline::from_spv_with_specs(
                ctx, Q8_GEMV_M_SPV, std::mem::size_of::<GemvMPc>() as u32, Some(32), &[(0, 128), (1, sm)],
            )?);
            moe_spec_m.push(ComputePipeline::from_spv_with_specs(
                ctx, MOE_SPEC_M_SPV, std::mem::size_of::<MoeSpecMPc>() as u32, Some(32), &[(1, sm)],
            )?);
        }
        let pipes = SpecPipelines {
            q4_gemv_m_128,
            q4_gemv_m_256,
            q8_gemv_m_128,
            hc_spec_m: ComputePipeline::from_spv_bytes(
                ctx, HC_SPEC_M_SPV, std::mem::size_of::<HcSpecMPc>() as u32, Some(32),
            )?,
            deltanet_spec_m: ComputePipeline::from_spv_bytes(ctx, DELTANET_SPEC_M_SPV, std::mem::size_of::<DeltaNetSpecMPc>() as u32, Some(32))?,
            moe_spec_m,
            spec_ops: ComputePipeline::from_spv_bytes(ctx, SPEC_OPS_SPV, std::mem::size_of::<SpecOpsPc>() as u32, Some(32))?,
            ple_batch: ComputePipeline::from_spv_bytes(ctx, PLE_BATCH_SPV, std::mem::size_of::<PleBatchPc>() as u32, Some(32))?,
            argmax_batch: ComputePipeline::from_spv_bytes(ctx, ARGMAX_BATCH_SPV, std::mem::size_of::<ArgmaxBatchPc>() as u32, Some(32))?,
        };

        let n_dn = engine.cfg.is_recr.iter().filter(|&&b| b).count();
        let mut cursor = 0u64;
        let mut reserve = |bytes: usize| -> u64 {
            let off = cursor;
            cursor += (((bytes as u64) + 255) / 256) * 256;
            off
        };
        let num_lm_tiles = (engine.cfg.vocab_size + 15) / 16;

        let emb_off = reserve(MAX_SPEC_M * 2048 * 4);
        let ple_emb_off = reserve(MAX_SPEC_M * 2048 * 4);
        let res_hc_off = reserve(MAX_SPEC_M * 8192 * 4);
        let trunk_h_off = reserve(MAX_SPEC_M * 8192 * 4);
        let mtp_h_off = reserve(8192 * 4);
        let eh_in_off = reserve(MAX_SPEC_M * 4 * 4096 * 4);
        let xn_off = reserve(MAX_SPEC_M * 8192 * 4);
        let hc_part_off = reserve(MAX_SPEC_M * 260 * 8 * 4);
        let inject_off = reserve(MAX_SPEC_M * 4 * 4);
        let cur_off = reserve(MAX_SPEC_M * 2048 * 4);
        let block_out_off = reserve(MAX_SPEC_M * 2048 * 4);
        let ple_key_off = reserve(MAX_SPEC_M * 8192 * 4);
        let ple_val_off = reserve(MAX_SPEC_M * 2048 * 4);
        let ple_gated_off = reserve(MAX_SPEC_M * 8192 * 4);
        let ple_norm_off = reserve(MAX_SPEC_M * 8192 * 4);
        let gdn_norm_off = reserve(MAX_SPEC_M * 4096 * 4);
        let qsa_qkv_off = reserve(MAX_SPEC_M * 9216 * 4);
        let qsa_qout_off = reserve(MAX_SPEC_M * 4096 * 4);
        let qsa_gate_off = reserve(MAX_SPEC_M * 4096 * 4);
        let qsa_attn_off = reserve(MAX_SPEC_M * 4096 * 4);
        let router_logits_off = reserve(MAX_SPEC_M * 257 * 4);
        let moe_w_off = reserve(MAX_SPEC_M * 9 * 4);
        let unique_exps_off = reserve(64 * 16);
        let indirect_off = reserve(6 * 4);
        let moe_mid_off = reserve(MAX_SPEC_M * 9 * 512 * 4);
        let lm_part_val_off = reserve(MAX_SPEC_M * num_lm_tiles * 4);
        let lm_part_idx_off = reserve(MAX_SPEC_M * num_lm_tiles * 4);
        let out_ids_off = reserve(MAX_SPEC_M * 4);

        let mut buf = alloc.alloc_zero_copy(ctx, cursor)?;
        buf.as_bytes_mut().fill(0);

        let dn_states_opt = alloc.alloc_zero_copy(ctx, engine.state.deltanet_states.size)?;
        let dn_conv_opt = alloc.alloc_zero_copy(ctx, engine.state.deltanet_conv.size)?;
        let ple_conv_opt = alloc.alloc_zero_copy(ctx, engine.state.ple_conv_hist.size)?;

        let dn_conv_stride = (((((MAX_SPEC_M * 8192 + MAX_SPEC_M * 64) * 4) as u64) + 255) / 256) * 256;
        let qkvz_stride = ((((MAX_SPEC_M * 12352 * 4) as u64) + 255) / 256) * 256;
        let commit_conv_out = alloc.alloc_zero_copy(ctx, (n_dn as u64) * dn_conv_stride)?;
        let commit_qkvz = alloc.alloc_zero_copy(ctx, (n_dn as u64) * qkvz_stride)?;

        Ok(Self {
            mode,
            mtp_draft_len: mtp_draft_len.clamp(1, 3),
            lookup_draft_len: 4,
            mtp,
            pipes,
            scratch: SpecScratch {
                buf,
                dn_states_opt,
                dn_conv_opt,
                ple_conv_opt,
                commit_conv_out,
                commit_qkvz,
                emb_off,
                ple_emb_off,
                res_hc_off,
                trunk_h_off,
                mtp_h_off,
                eh_in_off,
                xn_off,
                hc_part_off,
                inject_off,
                cur_off,
                block_out_off,
                ple_key_off,
                ple_val_off,
                ple_gated_off,
                ple_norm_off,
                gdn_norm_off,
                qsa_qkv_off,
                qsa_qout_off,
                qsa_gate_off,
                qsa_attn_off,
                router_logits_off,
                moe_w_off,
                unique_exps_off,
                indirect_off,
                moe_mid_off,
                lm_part_val_off,
                lm_part_idx_off,
                out_ids_off,
                dn_conv_stride,
                qkvz_stride,
            },
            mtp_kv_len: 0,
            cached_mtp_draft: None,
            stats: SpecStats::default(),
        })
    }

    pub fn reset(&mut self) {
        self.mtp_kv_len = 0;
        self.cached_mtp_draft = None;
    }

    /// Zero-overhead reverse n-gram Prompt Lookup (n = 6, 5, 4, 3) over full token context.
    /// Returns `(draft_tokens, matched_ngram_len)`.
    pub fn propose_prompt_lookup(
        history: &[u32],
        last_tok: u32,
        max_draft: usize,
        eos_id: u32,
        eot_id: u32,
    ) -> (Vec<u32>, usize) {
        let total = history.len() + 1;
        if total < 4 || max_draft == 0 {
            return (Vec::new(), 0);
        }
        let get = |idx: usize| -> u32 {
            if idx < history.len() { history[idx] } else { last_tok }
        };

        for n in [6usize, 5, 4, 3] {
            if total <= n {
                continue;
            }
            let suffix_start = total - n;
            // Search backwards for most recent matching n-gram with at least 1 continuation token
            let mut pos = suffix_start.saturating_sub(1);
            loop {
                let mut matched = true;
                for k in 0..n {
                    if get(pos + k) != get(suffix_start + k) {
                        matched = false;
                        break;
                    }
                }
                if matched && pos + n < suffix_start {
                    let mut out = Vec::with_capacity(max_draft);
                    let avail = (suffix_start - (pos + n)).min(max_draft);
                    for j in 0..avail {
                        let t = get(pos + n + j);
                        if t == eos_id || t == eot_id {
                            break;
                        }
                        out.push(t);
                    }
                    if !out.is_empty() {
                        return (out, n);
                    }
                }
                if pos == 0 {
                    break;
                }
                pos -= 1;
            }
        }
        (Vec::new(), 0)
    }

    /// Prepare embeddings (+ PLE n-gram rows) for `tokens[0..M]` starting after `history_before`.
    fn prepare_tokens_emb_ple(
        &mut self,
        engine: &Qwen4Engine,
        history_before: &[u32],
        tokens: &[u32],
        need_ple: bool,
    ) -> Result<()> {
        let m = tokens.len();
        let base = self.scratch.buf.as_bytes_mut();
        let emb_off = self.scratch.emb_off as usize;
        let ple_off = self.scratch.ple_emb_off as usize;

        let n_gram = engine.cfg.ple_ngram_size;
        let per_gram = engine.cfg.ple_heads_per_ngram;
        let eos = engine.cfg.ple_eos_token_id;
        let head_dim = engine.cfg.ple_head_dim;

        for (i, &tok) in tokens.iter().enumerate() {
            let row_bytes = engine.gguf.tensor_row_bytes(&engine.tok_embd_info, tok as usize)?;
            let emb_dst = bytemuck::cast_slice_mut::<u8, f32>(
                &mut base[emb_off + i * 2048 * 4..emb_off + (i + 1) * 2048 * 4],
            );
            dequantize_row_to_f32(engine.tok_embd_info.ggml_type, row_bytes, emb_dst)?;

            if need_ple {
                let mut window = [0u64; 4];
                window[0] = tok as u64;
                let mut cut = false;
                let cur_hist_len = history_before.len() + i;
                for s in 1..n_gram {
                    let prev_tok = if !cut && s <= cur_hist_len {
                        let idx = cur_hist_len - s;
                        let pt = if idx < history_before.len() {
                            history_before[idx]
                        } else {
                            tokens[idx - history_before.len()]
                        };
                        if pt == eos { cut = true; eos } else { pt }
                    } else {
                        cut = true;
                        eos
                    };
                    window[s] = prev_tok as u64;
                }
                let ple_dst = bytemuck::cast_slice_mut::<u8, f32>(
                    &mut base[ple_off + i * 2048 * 4..ple_off + (i + 1) * 2048 * 4],
                );
                for n in 2..=n_gram {
                    let mut mixed = window[0].wrapping_mul(engine.cfg.ple_layer_multipliers[0]);
                    for j in 1..n {
                        mixed ^= window[j].wrapping_mul(engine.cfg.ple_layer_multipliers[j]);
                    }
                    let base_h = (n - 2) * per_gram;
                    for g in 0..per_gram {
                        let h = base_h + g;
                        let row = ((mixed % engine.cfg.ple_head_vocab_sizes[h] as u64) as usize)
                            + engine.cfg.ple_head_offsets[h] as usize;
                        let prow = engine.gguf.tensor_row_bytes(&engine.ple_embd_info, row)?;
                        dequantize_row_to_f32(
                            engine.ple_embd_info.ggml_type,
                            prow,
                            &mut ple_dst[h * head_dim..(h + 1) * head_dim],
                        )?;
                    }
                }
            }
        }
        let _ = m;
        Ok(())
    }

    #[inline]
    fn dispatch_qmat_m(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        mat: QMat,
        m: u32,
        x_bda: u64,
        y_bda: u64,
        aux_bda: u64,
        epilogue: u32,
    ) {
        let mi = (m as usize).saturating_sub(1).min(MAX_SPEC_M - 1);
        let pipe = if mat.is_q8 {
            &self.pipes.q8_gemv_m_128[mi]
        } else if mat.n < 4096 {
            &self.pipes.q4_gemv_m_256[mi]
        } else {
            &self.pipes.q4_gemv_m_128[mi]
        };
        let pc = GemvMPc {
            quants_bda: mat.q_bda,
            scales_bda: mat.s_bda,
            x_bda,
            y_bda,
            aux_bda,
            m,
            n: mat.n,
            k: mat.k,
            epilogue,
        };
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            dev.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc));
            dev.cmd_dispatch(cb, (mat.n + 15) / 16, 1, 1);
        }
    }

    /// Ultra-Fused 1,088-Wave32 Split-K HC Mix (3 dispatches + 3 barriers, matching Path A hc_fused!)
    fn record_hc_mix_m(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        hc: &HcWeights,
        m: u32,
        eps: f32,
        fuse_prev_combine: bool,
    ) {
        self.record_hc_mix_m_on(dev, cb, hc, m, self.scratch.buf.bda + self.scratch.res_hc_off, eps, fuse_prev_combine);
    }

    fn record_hc_mix_m_on(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        hc: &HcWeights,
        m: u32,
        res_hc_bda: u64,
        eps: f32,
        fuse_prev_combine: bool,
    ) {
        let s = self.scratch.buf.bda;
        let p_hc = &self.pipes.hc_spec_m;
        unsafe {
            // 1. Optional Combine + Grouped 4-Stream RMSNorm -> xn[M, 8192]
            let pc1 = SpecOpsPc {
                a_bda: res_hc_bda,
                b_bda: hc.norm_bda,
                c_bda: s + self.scratch.xn_off,
                d_bda: if fuse_prev_combine { s + self.scratch.block_out_off } else { 0 },
                e_bda: if fuse_prev_combine { s + self.scratch.inject_off } else { 0 },
                f_bda: 0, g_bda: 0,
                mode: 1, m, pos0: 0, aux_u0: 0, aux_u1: 0, eps, freq_base: 0.0, _pad: 0,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.spec_ops.pipeline);
            dev.cmd_push_constants(cb, self.pipes.spec_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc1));
            dev.cmd_dispatch(cb, 4, m, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            // 2. L2-Coalesced 8-Way Split-K hc_down_inject [8192 -> 260/256] (tok=WG.x hits 100% L2!)
            let ph1 = HcSpecMPc {
                a_bda: hc.down_inject.q_bda,
                b_bda: hc.down_inject.s_bda,
                c_bda: s + self.scratch.xn_off,
                d_bda: s + self.scratch.hc_part_off,
                e_bda: 0,
                f_bda: 0,
                mode: 1,
                n: hc.down_inject.n,
                k: hc.down_inject.k,
                _pad: 0,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_hc.pipeline);
            dev.cmd_push_constants(cb, p_hc.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&ph1));
            dev.cmd_dispatch(cb, m, (hc.down_inject.n + 15) / 16, 8);
            GpuProfiler::insert_compute_barrier(dev, cb);

            // 3. L2-Coalesced 2-burst hc_up [256 -> 8192] + sigmoid + 0.25*mean -> cur[M, 2048]
            let ph2 = HcSpecMPc {
                a_bda: hc.up.q_bda,
                b_bda: hc.up.s_bda,
                c_bda: s + self.scratch.hc_part_off,
                d_bda: s + self.scratch.xn_off,
                e_bda: s + self.scratch.cur_off,
                f_bda: s + self.scratch.inject_off,
                mode: 2,
                n: hc.down_inject.n,
                k: hc.up.k,
                _pad: 0,
            };
            dev.cmd_push_constants(cb, p_hc.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&ph2));
            dev.cmd_dispatch(cb, m, 128, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);
        }
    }

    fn record_moe_m_marked(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        moe: &MoeWeights,
        m: u32,
        mut on_mark: impl FnMut(vk::CommandBuffer, &'static str),
    ) {
        let s = self.scratch.buf.bda;
        let mi = (m as usize).saturating_sub(1).min(MAX_SPEC_M - 1);
        let p = &self.pipes.moe_spec_m[mi];
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
            // Mode 0: 1-Load Multi-Token Router + shared gate -> router_logits[M, 257]
            let pm0 = MoeSpecMPc {
                a_bda: moe.router_f16,
                b_bda: moe.shexp_gate_f16,
                c_bda: s + self.scratch.cur_off,
                d_bda: s + self.scratch.router_logits_off,
                e_bda: 0, f_bda: 0, g_bda: 0, h_bda: 0,
                mode: 0, m,
            };
            dev.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pm0));
            dev.cmd_dispatch(cb, 32, 1, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);
            on_mark(cb, "09_moe_router");

            // Mode 1: Top-8 + Exact 256-Expert Deduplication + Indirect Cmd Gen
            let pm1 = MoeSpecMPc {
                a_bda: s + self.scratch.router_logits_off,
                b_bda: s + self.scratch.moe_w_off,
                c_bda: s + self.scratch.unique_exps_off,
                d_bda: s + self.scratch.indirect_off,
                e_bda: 0, f_bda: 0, g_bda: 0, h_bda: 0,
                mode: 1, m,
            };
            dev.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pm1));
            dev.cmd_dispatch(cb, 1, 1, 1);
            GpuProfiler::insert_compute_to_indirect_barrier(dev, cb);
            on_mark(cb, "10_moe_dedup");

            // Mode 2: Indirect Deduplicated Gate+Up+SwiGLU
            let pm2 = MoeSpecMPc {
                a_bda: moe.gu_exps.q_bda,
                b_bda: moe.gu_exps.s_bda,
                c_bda: moe.gu_shexp.q_bda,
                d_bda: moe.gu_shexp.s_bda,
                e_bda: s + self.scratch.cur_off,
                f_bda: s + self.scratch.moe_mid_off,
                g_bda: s + self.scratch.unique_exps_off,
                h_bda: 0,
                mode: 2, m,
            };
            dev.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pm2));
            dev.cmd_dispatch_indirect(cb, self.scratch.buf.buffer, self.scratch.indirect_off);
            GpuProfiler::insert_compute_barrier(dev, cb);
            on_mark(cb, "11_moe_gate_up");

            // Mode 3: Fused 1,024-Wave32 Direct Down + Weighted Sum -> block_out[M, 2048] (ZERO mode 4, ZERO moe_slot_out!)
            let pm3 = MoeSpecMPc {
                a_bda: moe.down_exps.q_bda,
                b_bda: moe.down_exps.s_bda,
                c_bda: moe.down_shexp.q_bda,
                d_bda: moe.down_shexp.s_bda,
                e_bda: s + self.scratch.moe_mid_off,
                f_bda: s + self.scratch.block_out_off,
                g_bda: s + self.scratch.unique_exps_off,
                h_bda: s + self.scratch.moe_w_off,
                mode: 3, m,
            };
            dev.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pm3));
            dev.cmd_dispatch(cb, 128, 1, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);
            on_mark(cb, "12_moe_down_sum");
        }
    }

    fn record_moe_m(&self, dev: &ash::Device, cb: vk::CommandBuffer, moe: &MoeWeights, m: u32) {
        self.record_moe_m_marked(dev, cb, moe, m, |_, _| {});
    }

    fn record_lm_head_argmax_m(
        &self,
        engine: &Qwen4Engine,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        m: u32,
        cur_bda: u64,
    ) {
        let s = self.scratch.buf.bda;
        let num_n_tiles = (engine.cfg.vocab_size as u32 + 15) / 16;
        self.dispatch_qmat_m(
            dev,
            cb,
            engine.output_head,
            m,
            cur_bda,
            s + self.scratch.lm_part_val_off,
            s + self.scratch.lm_part_idx_off,
            1,
        );
        GpuProfiler::insert_compute_barrier(dev, cb);

        let pa = ArgmaxBatchPc {
            part_val_bda: s + self.scratch.lm_part_val_off,
            part_idx_bda: s + self.scratch.lm_part_idx_off,
            out_ids_bda: s + self.scratch.out_ids_off,
            num_n_blocks: num_n_tiles,
            _pad: 0,
        };
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.argmax_batch.pipeline);
            dev.cmd_push_constants(cb, self.pipes.argmax_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pa));
            dev.cmd_dispatch(cb, m, 1, 1);
        }
    }

    fn record_trunk_m_cb(
        &self,
        engine: &Qwen4Engine,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        m: u32,
        pos0: u32,
        commit_directly: bool,
        compute_logits: bool,
        mut on_mark: impl FnMut(vk::CommandBuffer, &'static str),
    ) {
        let s = self.scratch.buf.bda;
        let eps = engine.cfg.rms_eps;
        let freq_base = engine.cfg.rope_freq_base;
        let dn_mode = engine.state.deltanet_mode;
        let dn_stride = engine.state.deltanet_layer_stride;
        let conv_f32_stride = (3 * 8192 * 4) as u64;

        unsafe {
            // Mode 0: Init res_hc[M, 8192] from emb[M, 2048]
            let p0 = SpecOpsPc {
                a_bda: s + self.scratch.emb_off,
                b_bda: s + self.scratch.res_hc_off,
                c_bda: 0, d_bda: 0, e_bda: 0, f_bda: 0, g_bda: 0,
                mode: 0, m, pos0, aux_u0: 0, aux_u1: 0, eps, freq_base, _pad: 0,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.spec_ops.pipeline);
            dev.cmd_push_constants(cb, self.pipes.spec_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p0));
            dev.cmd_dispatch(cb, 8, m, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);
            on_mark(cb, "00_init_ple");

            let mut pending_combine = false;

            for (il, layer) in engine.layers.iter().enumerate() {
                if let Some(ple) = &layer.ple {
                    self.dispatch_qmat_m(dev, cb, ple.key, m, s + self.scratch.ple_emb_off, s + self.scratch.ple_key_off, 0, 0);
                    self.dispatch_qmat_m(dev, cb, ple.value, m, s + self.scratch.ple_emb_off, s + self.scratch.ple_val_off, 0, 0);
                    GpuProfiler::insert_compute_barrier(dev, cb);

                    let pb0 = PleBatchPc {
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
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.ple_batch.pipeline);
                    dev.cmd_push_constants(cb, self.pipes.ple_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pb0));
                    dev.cmd_dispatch(cb, 4, m, 1);
                    GpuProfiler::insert_compute_barrier(dev, cb);

                    let ple_dst = if commit_directly {
                        engine.state.ple_conv_hist.bda
                    } else {
                        self.scratch.ple_conv_opt.bda
                    };
                    let pp = SpecOpsPc {
                        a_bda: s + self.scratch.res_hc_off,
                        b_bda: ple.conv1d_f16,
                        c_bda: engine.state.ple_conv_hist.bda,
                        d_bda: ple_dst,
                        e_bda: s + self.scratch.ple_gated_off,
                        f_bda: s + self.scratch.ple_norm_off,
                        g_bda: 0,
                        mode: 5, m, pos0, aux_u0: 0, aux_u1: 0, eps, freq_base, _pad: 0,
                    };
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.spec_ops.pipeline);
                    dev.cmd_push_constants(cb, self.pipes.spec_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pp));
                    dev.cmd_dispatch(cb, 32, 1, 1);
                    GpuProfiler::insert_compute_barrier(dev, cb);
                    on_mark(cb, "00_init_ple");
                }

                self.record_hc_mix_m(dev, cb, &layer.hc_attn, m, eps, pending_combine);
                on_mark(cb, "01_hc_mix");

                match &layer.mixer {
                    MixerWeights::DeltaNet { qkvz_ba, conv1d, dt_bias, ssm_a, ssm_norm, ssm_out, deltanet_idx } => {
                        let di = *deltanet_idx as u64;
                        let qkvz_bda = self.scratch.commit_qkvz.bda + di * self.scratch.qkvz_stride;
                        let conv_out_bda = self.scratch.commit_conv_out.bda + di * self.scratch.dn_conv_stride;

                        self.dispatch_qmat_m(dev, cb, *qkvz_ba, m, s + self.scratch.cur_off, qkvz_bda, 0, 0);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "02_dn_qkvz");

                        let src_conv = engine.state.deltanet_conv.bda + di * conv_f32_stride;
                        let dst_conv = if commit_directly {
                            src_conv
                        } else {
                            self.scratch.dn_conv_opt.bda + di * conv_f32_stride
                        };
                        let ppre = SpecOpsPc {
                            a_bda: qkvz_bda,
                            b_bda: *conv1d,
                            c_bda: src_conv,
                            d_bda: dst_conv,
                            e_bda: conv_out_bda,
                            f_bda: *dt_bias,
                            g_bda: *ssm_a,
                            mode: 6, m, pos0, aux_u0: 0, aux_u1: 0, eps, freq_base, _pad: 0,
                        };
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.spec_ops.pipeline);
                        dev.cmd_push_constants(cb, self.pipes.spec_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&ppre));
                        dev.cmd_dispatch(cb, 64, 1, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "03_dn_pre_conv");

                        let src_st = engine.state.deltanet_states.bda + di * dn_stride;
                        let dst_st = if commit_directly {
                            src_st
                        } else {
                            self.scratch.dn_states_opt.bda + di * dn_stride
                        };
                        // Fused 16-Wave32 Bit-Exact DeltaNet Roll + LDS Gated RMSNorm * sigmoid(z) -> gdn_norm[M, 4096]!
                        let pdn = DeltaNetSpecMPc {
                            s_src_bda: src_st,
                            s_dst_bda: dst_st,
                            conv_out_bda,
                            qkvz_bda,
                            ssm_norm_bda: *ssm_norm,
                            out_bda: s + self.scratch.gdn_norm_off,
                            m,
                            pos0,
                            dn_mode,
                            layer_salt: (*deltanet_idx as u32).wrapping_mul(0x9E37_79B9),
                            eps,
                            _pad: 0,
                        };
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.deltanet_spec_m.pipeline);
                        dev.cmd_push_constants(cb, self.pipes.deltanet_spec_m.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pdn));
                        dev.cmd_dispatch(cb, 32, 1, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "04_dn_roll_norm");

                        self.dispatch_qmat_m(dev, cb, *ssm_out, m, s + self.scratch.gdn_norm_off, s + self.scratch.block_out_off, 0, 0);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "05_dn_ssm_out");
                    }
                    MixerWeights::Qsa { qkv, wo, q_norm, k_norm, qsa_idx } => {
                        self.dispatch_qmat_m(dev, cb, *qkv, m, s + self.scratch.cur_off, s + self.scratch.qsa_qkv_off, 0, 0);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "06_qsa_qkv");

                        let qi = *qsa_idx as u64;
                        let kc_bda = engine.state.qsa_k_cache.bda + qi * engine.state.qsa_layer_stride;
                        let vc_bda = engine.state.qsa_v_cache.bda + qi * engine.state.qsa_layer_stride;

                        let pq0 = SpecOpsPc {
                            a_bda: s + self.scratch.qsa_qkv_off,
                            b_bda: *q_norm,
                            c_bda: *k_norm,
                            d_bda: s + self.scratch.qsa_qout_off,
                            e_bda: s + self.scratch.qsa_gate_off,
                            f_bda: kc_bda,
                            g_bda: vc_bda,
                            mode: 9, m, pos0, aux_u0: 0, aux_u1: 0, eps, freq_base, _pad: 0,
                        };
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.spec_ops.pipeline);
                        dev.cmd_push_constants(cb, self.pipes.spec_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pq0));
                        dev.cmd_dispatch(cb, 18, m, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);

                        let pq1 = SpecOpsPc {
                            a_bda: s + self.scratch.qsa_qout_off,
                            b_bda: kc_bda,
                            c_bda: vc_bda,
                            d_bda: s + self.scratch.qsa_gate_off,
                            e_bda: s + self.scratch.qsa_attn_off,
                            f_bda: 0, g_bda: 0,
                            mode: 10, m, pos0, aux_u0: 0, aux_u1: 0, eps, freq_base, _pad: 0,
                        };
                        dev.cmd_push_constants(cb, self.pipes.spec_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pq1));
                        dev.cmd_dispatch(cb, 16, m, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "07_qsa_attn");

                        self.dispatch_qmat_m(dev, cb, *wo, m, s + self.scratch.qsa_attn_off, s + self.scratch.block_out_off, 0, 0);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "08_qsa_wo");
                    }
                }

                self.record_hc_mix_m(dev, cb, &layer.hc_ffn, m, eps, true);
                on_mark(cb, "01_hc_mix");
                self.record_moe_m_marked(dev, cb, &layer.moe, m, &mut on_mark);

                if il + 1 == engine.cfg.ple_layer {
                    let pcomb = SpecOpsPc {
                        a_bda: s + self.scratch.res_hc_off,
                        b_bda: 0, c_bda: 0,
                        d_bda: s + self.scratch.block_out_off,
                        e_bda: s + self.scratch.inject_off,
                        f_bda: 0, g_bda: 0,
                        mode: 2, m, pos0: 0, aux_u0: 0, aux_u1: 0, eps, freq_base, _pad: 0,
                    };
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.spec_ops.pipeline);
                    dev.cmd_push_constants(cb, self.pipes.spec_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pcomb));
                    dev.cmd_dispatch(cb, 32, m, 1);
                    GpuProfiler::insert_compute_barrier(dev, cb);
                    pending_combine = false;
                } else {
                    pending_combine = true;
                }
            }

            // Flush blk.39 MoE combine into res_hc[M, 8192] and snapshot to trunk_h_off for blk.40 MTP!
            if compute_logits {
                self.record_hc_mix_m(dev, cb, &engine.output_hc, m, eps, pending_combine);
                on_mark(cb, "01_hc_mix");
                dev.cmd_copy_buffer(
                    cb,
                    self.scratch.buf.buffer,
                    self.scratch.buf.buffer,
                    &[vk::BufferCopy {
                        src_offset: self.scratch.res_hc_off,
                        dst_offset: self.scratch.trunk_h_off,
                        size: (m as u64) * 8192 * 4,
                    }],
                );
                self.record_lm_head_argmax_m(engine, dev, cb, m, s + self.scratch.cur_off);
                on_mark(cb, "13_lm_head");
            } else {
                let pcomb = SpecOpsPc {
                    a_bda: s + self.scratch.res_hc_off,
                    b_bda: 0, c_bda: 0,
                    d_bda: s + self.scratch.block_out_off,
                    e_bda: s + self.scratch.inject_off,
                    f_bda: 0, g_bda: 0,
                    mode: 2, m, pos0: 0, aux_u0: 0, aux_u1: 0, eps, freq_base, _pad: 0,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.spec_ops.pipeline);
                dev.cmd_push_constants(cb, self.pipes.spec_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pcomb));
                dev.cmd_dispatch(cb, 32, m, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);
                dev.cmd_copy_buffer(
                    cb,
                    self.scratch.buf.buffer,
                    self.scratch.buf.buffer,
                    &[vk::BufferCopy {
                        src_offset: self.scratch.res_hc_off,
                        dst_offset: self.scratch.trunk_h_off,
                        size: (m as u64) * 8192 * 4,
                    }],
                );
            }
        }
    }

    /// Execute the 40-layer trunk forward pass on `M` tokens (`1 <= M <= 5`) starting at `pos0`.
    /// - If `commit_directly == true`: mutates Path A's committed states directly (used during prompt prefill!).
    /// - If `commit_directly == false`: keeps `S_0 / conv_0 / ple_0` read-only and writes optimistic `S_M` to `*_opt`!
    /// Always saves final post-blk.39 `res_hc[0..M]` into `scratch.trunk_h_off` for `blk.40` MTP!
    fn run_trunk_m(
        &mut self,
        engine: &Qwen4Engine,
        ctx: &VkContext,
        prof: &GpuProfiler,
        history_before: &[u32],
        tokens: &[u32],
        pos0: u32,
        commit_directly: bool,
        compute_logits: bool,
    ) -> Result<(Vec<u32>, f64)> {
        let m = tokens.len() as u32;
        if m == 0 || m as usize > MAX_SPEC_M {
            return Err(anyhow!("Invalid spec M={m}"));
        }
        self.prepare_tokens_emb_ple(engine, history_before, tokens, true)?;

        let gpu_sec = prof.record_and_run_timed(ctx, |dev, cb| {
            self.record_trunk_m_cb(engine, dev, cb, m, pos0, commit_directly, compute_logits, |_, _| {});
        })?;

        let preds = if compute_logits {
            let bytes = self.scratch.buf.as_bytes();
            let off = self.scratch.out_ids_off as usize;
            bytemuck::cast_slice::<u8, u32>(&bytes[off..off + (m as usize) * 4]).to_vec()
        } else {
            vec![0u32; m as usize]
        };

        Ok((preds, gpu_sec))
    }

    /// Hardware GPU timestamp breakdown of ONE `verify(M)` pass (read-only on committed states).
    pub fn profile_verify_m(
        &mut self,
        engine: &Qwen4Engine,
        ctx: &VkContext,
        tokens: &[u32],
        pos0: u32,
    ) -> Result<()> {
        let m = tokens.len() as u32;
        self.prepare_tokens_emb_ple(engine, engine.token_history(), tokens, true)?;
        let dev = &ctx.device;
        const MAX_Q: u32 = 1024;
        unsafe {
            let qp = dev.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(MAX_Q),
                None,
            )?;
            let cpool = dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                    .queue_family_index(ctx.compute_queue_family),
                None,
            )?;
            let cb = dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cpool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None)?;

            let mut tags: Vec<&'static str> = Vec::with_capacity(600);
            let mut qi = 0u32;

            dev.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            dev.cmd_reset_query_pool(cb, qp, 0, MAX_Q);
            dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, qi);
            qi += 1;

            self.record_trunk_m_cb(engine, dev, cb, m, pos0, false, true, |cb, tag| {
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
                "\n  --- Verify(M={m}) GPU Timestamp Breakdown (Total = {:.2} ms) ---",
                total_ms
            );
            for (k, (ms, cnt)) in sums {
                println!("  {:<18} | {:>3} calls | {:>7.3} ms ({:>5.1}%)", k, cnt, ms, ms / total_ms * 100.0);
            }

            dev.destroy_fence(fence, None);
            dev.destroy_command_pool(cpool, None);
            dev.destroy_query_pool(qp, None);
        }
        Ok(())
    }

    /// Record `blk.40` Native MTP commands into an existing Command Buffer (zero extra WDDM submit when fused with commit!).
    fn record_mtp_m_cb(
        &self,
        engine: &Qwen4Engine,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        h_bda: u64,
        m: u32,
        pos0: u32,
        compute_last_logit: bool,
    ) {
        let mtp = self.mtp.as_ref().expect("blk.40 MTP weights required");
        let s = self.scratch.buf.bda;
        let eps = engine.cfg.rms_eps;
        let freq_base = engine.cfg.rope_freq_base;

        unsafe {
            // 1. Mode 11: [enorm(emb[t]) ; hnorm(h[t, c])] -> eh_in[M*4, 4096]
            let p11 = SpecOpsPc {
                a_bda: s + self.scratch.emb_off,
                b_bda: h_bda,
                c_bda: mtp.enorm,
                d_bda: mtp.hnorm,
                e_bda: s + self.scratch.eh_in_off,
                f_bda: 0, g_bda: 0,
                mode: 11, m, pos0, aux_u0: 0, aux_u1: 0, eps, freq_base, _pad: 0,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.spec_ops.pipeline);
            dev.cmd_push_constants(cb, self.pipes.spec_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p11));
            dev.cmd_dispatch(cb, 4, m, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            // 2. eh_proj [4096 -> 2048] across all 4 streams of each token -> res_hc[M, 8192]
            for ti in 0..m {
                let x_off = s + self.scratch.eh_in_off + (ti as u64) * 4 * 4096 * 4;
                let y_off = s + self.scratch.res_hc_off + (ti as u64) * 8192 * 4;
                self.dispatch_qmat_m(dev, cb, mtp.eh_proj, 4, x_off, y_off, 0, 0);
            }
            GpuProfiler::insert_compute_barrier(dev, cb);

            // 3. hc_attn -> QSA -> hc_ffn -> 256-Expert MoE
            self.record_hc_mix_m(dev, cb, &mtp.hc_attn, m, eps, false);

            self.dispatch_qmat_m(dev, cb, mtp.qkv, m, s + self.scratch.cur_off, s + self.scratch.qsa_qkv_off, 0, 0);
            GpuProfiler::insert_compute_barrier(dev, cb);

            let pq0 = SpecOpsPc {
                a_bda: s + self.scratch.qsa_qkv_off,
                b_bda: mtp.q_norm,
                c_bda: mtp.k_norm,
                d_bda: s + self.scratch.qsa_qout_off,
                e_bda: s + self.scratch.qsa_gate_off,
                f_bda: mtp.k_cache.bda,
                g_bda: mtp.v_cache.bda,
                mode: 9, m, pos0, aux_u0: 0, aux_u1: 0, eps, freq_base, _pad: 0,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.spec_ops.pipeline);
            dev.cmd_push_constants(cb, self.pipes.spec_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pq0));
            dev.cmd_dispatch(cb, 18, m, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            let pq1 = SpecOpsPc {
                a_bda: s + self.scratch.qsa_qout_off,
                b_bda: mtp.k_cache.bda,
                c_bda: mtp.v_cache.bda,
                d_bda: s + self.scratch.qsa_gate_off,
                e_bda: s + self.scratch.qsa_attn_off,
                f_bda: 0, g_bda: 0,
                mode: 10, m, pos0, aux_u0: 0, aux_u1: 0, eps, freq_base, _pad: 0,
            };
            dev.cmd_push_constants(cb, self.pipes.spec_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pq1));
            dev.cmd_dispatch(cb, 16, m, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            self.dispatch_qmat_m(dev, cb, mtp.wo, m, s + self.scratch.qsa_attn_off, s + self.scratch.block_out_off, 0, 0);
            GpuProfiler::insert_compute_barrier(dev, cb);

            self.record_hc_mix_m(dev, cb, &mtp.hc_ffn, m, eps, true);
            self.record_moe_m(dev, cb, &mtp.moe, m);

            // 4. Standalone combine for blk.40 MoE -> updated res_hc[M, 8192]
            let pcomb = SpecOpsPc {
                a_bda: s + self.scratch.res_hc_off,
                b_bda: 0, c_bda: 0,
                d_bda: s + self.scratch.block_out_off,
                e_bda: s + self.scratch.inject_off,
                f_bda: 0, g_bda: 0,
                mode: 2, m, pos0: 0, aux_u0: 0, aux_u1: 0, eps, freq_base, _pad: 0,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.spec_ops.pipeline);
            dev.cmd_push_constants(cb, self.pipes.spec_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pcomb));
            dev.cmd_dispatch(cb, 32, m, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            // Save LAST token's h_nextn into mtp_h_off for autoregressive multi-step draft chaining!
            let last_off = ((m - 1) as u64) * 8192 * 4;
            dev.cmd_copy_buffer(
                cb,
                self.scratch.buf.buffer,
                self.scratch.buf.buffer,
                &[vk::BufferCopy {
                    src_offset: self.scratch.res_hc_off + last_off,
                    dst_offset: self.scratch.mtp_h_off,
                    size: 8192 * 4,
                }],
            );
            GpuProfiler::insert_compute_barrier(dev, cb);

            if compute_last_logit {
                self.record_hc_mix_m_on(dev, cb, &mtp.hc_head, 1, s + self.scratch.mtp_h_off, eps, false);
                self.record_lm_head_argmax_m(engine, dev, cb, 1, s + self.scratch.cur_off);
            }
        }
    }

    /// Run `blk.40` Native MTP standalone.
    fn run_mtp_m(
        &mut self,
        engine: &Qwen4Engine,
        ctx: &VkContext,
        prof: &GpuProfiler,
        h_bda: u64,
        next_toks: &[u32],
        pos0: u32,
        compute_last_logit: bool,
    ) -> Result<(u32, f64)> {
        let m = next_toks.len() as u32;
        if m == 0 || m as usize > MAX_SPEC_M {
            return Err(anyhow!("Invalid MTP M={m}"));
        }
        self.prepare_tokens_emb_ple(engine, &[], next_toks, false)?;
        if self.mtp.is_none() {
            return Err(anyhow!("blk.40 MTP weights not loaded"));
        }
        let gpu_sec = prof.record_and_run_timed(ctx, |dev, cb| {
            self.record_mtp_m_cb(engine, dev, cb, h_bda, m, pos0, compute_last_logit);
        })?;
        let draft_tok = if compute_last_logit {
            let bytes = self.scratch.buf.as_bytes();
            let off = self.scratch.out_ids_off as usize;
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        } else {
            0
        };
        Ok((draft_tok, gpu_sec))
    }

    /// FUSED Commit + Optional `blk.40` MTP Step inside ONE single Vulkan Command Buffer & Submit!
    /// Eliminates 1 full WDDM submit + fence round-trip (~0.5 ms) on every single speculative cycle!
    fn commit_and_optional_mtp(
        &mut self,
        engine: &Qwen4Engine,
        ctx: &VkContext,
        prof: &GpuProfiler,
        pos0: u32,
        m_verified: usize,
        accepted: &[u32],
        run_mtp: bool,
        compute_mtp_logit: bool,
    ) -> Result<(Option<u32>, f64)> {
        let n_acc = accepted.len();
        if run_mtp {
            self.prepare_tokens_emb_ple(engine, &[], accepted, false)?;
        }
        let s = self.scratch.buf.bda;
        let eps = engine.cfg.rms_eps;
        let dn_mode = engine.state.deltanet_mode;
        let dn_stride = engine.state.deltanet_layer_stride;
        let conv_f32_stride = (3 * 8192 * 4) as u64;
        let n_dn = engine.cfg.is_recr.iter().filter(|&&b| b).count();
        let h_bda = s + self.scratch.trunk_h_off;

        let gpu_sec = prof.record_and_run_timed(ctx, |dev, cb| unsafe {
            // Part A: Commit trunk recurrent states (0.15ms full accept copy / 0.22ms partial roll)
            if n_acc == m_verified {
                dev.cmd_copy_buffer(
                    cb,
                    self.scratch.dn_states_opt.buffer,
                    engine.state.deltanet_states.buffer,
                    &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: engine.state.deltanet_states.size }],
                );
                dev.cmd_copy_buffer(
                    cb,
                    self.scratch.dn_conv_opt.buffer,
                    engine.state.deltanet_conv.buffer,
                    &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: engine.state.deltanet_conv.size }],
                );
                dev.cmd_copy_buffer(
                    cb,
                    self.scratch.ple_conv_opt.buffer,
                    engine.state.ple_conv_hist.buffer,
                    &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: engine.state.ple_conv_hist.size }],
                );
            } else {
                let k = n_acc as u32;
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.spec_ops.pipeline);
                let pp = SpecOpsPc {
                    a_bda: 0, b_bda: 0,
                    c_bda: engine.state.ple_conv_hist.bda,
                    d_bda: engine.state.ple_conv_hist.bda,
                    e_bda: 0,
                    f_bda: s + self.scratch.ple_norm_off,
                    g_bda: 0,
                    mode: 5, m: k, pos0, aux_u0: 0, aux_u1: 0, eps, freq_base: 0.0, _pad: 0,
                };
                dev.cmd_push_constants(cb, self.pipes.spec_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pp));
                dev.cmd_dispatch(cb, 32, 1, 1);

                for di in 0..n_dn {
                    let di64 = di as u64;
                    let qkvz_bda = self.scratch.commit_qkvz.bda + di64 * self.scratch.qkvz_stride;
                    let conv_out_bda = self.scratch.commit_conv_out.bda + di64 * self.scratch.dn_conv_stride;
                    let conv_bda = engine.state.deltanet_conv.bda + di64 * conv_f32_stride;
                    let st_bda = engine.state.deltanet_states.bda + di64 * dn_stride;

                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.spec_ops.pipeline);
                    let pcv = SpecOpsPc {
                        a_bda: qkvz_bda, b_bda: 0,
                        c_bda: conv_bda, d_bda: conv_bda,
                        e_bda: 0, f_bda: 0, g_bda: 0,
                        mode: 6, m: k, pos0, aux_u0: 1, aux_u1: 0, eps, freq_base: 0.0, _pad: 0,
                    };
                    dev.cmd_push_constants(cb, self.pipes.spec_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pcv));
                    dev.cmd_dispatch(cb, 64, 1, 1);

                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.deltanet_spec_m.pipeline);
                    let pdn = DeltaNetSpecMPc {
                        s_src_bda: st_bda,
                        s_dst_bda: st_bda,
                        conv_out_bda,
                        qkvz_bda: 0,
                        ssm_norm_bda: 0,
                        out_bda: 0, // commit_only!
                        m: k,
                        pos0,
                        dn_mode,
                        layer_salt: (di as u32).wrapping_mul(0x9E37_79B9),
                        eps,
                        _pad: 0,
                    };
                    dev.cmd_push_constants(cb, self.pipes.deltanet_spec_m.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pdn));
                    dev.cmd_dispatch(cb, 32, 1, 1);
                }
            }

            // Part B (data-independent!): Run blk.40 MTP KV update + next draft right in the SAME CB!
            if run_mtp {
                self.record_mtp_m_cb(engine, dev, cb, h_bda, n_acc as u32, pos0, compute_mtp_logit);
            }
        })?;

        let next_d1 = if run_mtp && compute_mtp_logit {
            let bytes = self.scratch.buf.as_bytes();
            let off = self.scratch.out_ids_off as usize;
            Some(u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]))
        } else {
            None
        };
        Ok((next_d1, gpu_sec))
    }

    /// Prefill a prompt in `M=5` chunks through BOTH the 40-layer trunk AND `blk.40` MTP KV cache!
    /// Returns `(first_generated_token, total_gpu_sec)`.
    pub fn prefill_prompt(
        &mut self,
        engine: &mut Qwen4Engine,
        ctx: &VkContext,
        prof: &GpuProfiler,
        prompt_ids: &[u32],
    ) -> Result<(u32, f64)> {
        if prompt_ids.is_empty() {
            return Err(anyhow!("Empty prompt"));
        }
        engine.reset_state();
        self.reset();

        let mut total_gpu_s = 0.0f64;
        let mut first_tok = 0u32;
        let mut pos = 0usize;
        let n = prompt_ids.len();

        while pos < n {
            let chunk = (n - pos).min(MAX_SPEC_M);
            let is_last = pos + chunk == n;
            let (preds, gs) = self.run_trunk_m(
                engine,
                ctx,
                prof,
                &prompt_ids[..pos],
                &prompt_ids[pos..pos + chunk],
                pos as u32,
                true,
                is_last,
            )?;
            total_gpu_s += gs;
            if is_last {
                first_tok = *preds.last().unwrap();
            }

            // Synchronize blk.40 MTP KV cache ONLY when MTP/Hybrid mode is active!
            if matches!(self.mode, SpecMode::Mtp | SpecMode::Hybrid) && self.mtp.is_some() {
                let mut next_toks = Vec::with_capacity(chunk);
                for i in 0..chunk {
                    let nt = if pos + i + 1 < n {
                        prompt_ids[pos + i + 1]
                    } else {
                        first_tok
                    };
                    next_toks.push(nt);
                }
                let h_bda = self.scratch.buf.bda + self.scratch.trunk_h_off;
                let (d1, mgs) = self.run_mtp_m(engine, ctx, prof, h_bda, &next_toks, pos as u32, is_last)?;
                total_gpu_s += mgs;
                self.mtp_kv_len = pos + chunk;
                if is_last {
                    self.cached_mtp_draft = Some(d1);
                }
            }

            pos += chunk;
        }

        engine.set_token_history(prompt_ids);
        Ok((first_tok, total_gpu_s))
    }

    /// Execute ONE lossless Speculative Decode cycle given `last_tok` (not yet fed to trunk).
    /// Returns `(accepted_new_tokens, total_gpu_sec)` — guaranteed 100% bit-exact with greedy Path A!
    pub fn step_speculative(
        &mut self,
        engine: &mut Qwen4Engine,
        ctx: &VkContext,
        prof: &GpuProfiler,
        last_tok: u32,
        remaining_budget: usize,
    ) -> Result<(Vec<u32>, f64)> {
        let hist = engine.token_history().to_vec();
        let pos0 = hist.len();
        let max_ctx_rem = engine.max_ctx.saturating_sub(pos0 + 1);
        let max_draft = remaining_budget.saturating_sub(1).min(max_ctx_rem).min(MAX_SPEC_M - 1);

        if self.mode == SpecMode::Off || max_draft == 0 {
            let (pred, gs, _) = engine.step_single_cb(ctx, prof, last_tok, true)?;
            self.stats.fallback_path_a_steps += 1;
            self.stats.total_accepted_tokens += 1;
            return Ok((vec![pred], gs));
        }

        let mut total_gpu_s = 0.0f64;

        // 1. Propose drafts: Neural-Gated Prompt Lookup (0.00 ms!) in Lookup / Hybrid modes, then Native blk.40 MTP!
        let mut drafts: Vec<u32> = Vec::new();
        let mut used_lookup = false;

        if matches!(self.mode, SpecMode::Lookup | SpecMode::Hybrid) {
            let cap = self.lookup_draft_len.min(max_draft);
            let (pl, matched_n) = Self::propose_prompt_lookup(
                &hist,
                last_tok,
                cap,
                engine.tokenizer.eos_id,
                engine.tokenizer.eot_id,
            );
            let accept_pl = if self.mode == SpecMode::Hybrid && self.mtp.is_some() {
                // Neural-Gated Prompt Lookup:
                //   - Long exact >=5-gram match (verbatim copy/edit streak): accept immediately!
                //   - Shorter 3/4-gram match: ONLY accept when blk.40 MTP agrees on pl[0] (eliminates false trigram hijacks)!
                (matched_n >= 5 && pl.len() >= 2)
                    || (pl.len() >= 2 && self.cached_mtp_draft == Some(pl[0]))
            } else {
                !pl.is_empty()
            };
            if accept_pl {
                drafts = pl;
                used_lookup = true;
                self.cached_mtp_draft = None;
            }
        }

        if !used_lookup && matches!(self.mode, SpecMode::Mtp | SpecMode::Hybrid) && self.mtp.is_some() {
            let want_k = self.mtp_draft_len.min(max_draft);
            if let Some(d1) = self.cached_mtp_draft.take() {
                if !engine.tokenizer.is_stop_token(d1) {
                    drafts.push(d1);
                    // Autoregressive multi-step MTP chaining (d2, d3...) using h_mtp!
                    let mut cur_d = d1;
                    let mut cur_pos = pos0 as u32;
                    while drafts.len() < want_k {
                        let h_bda = self.scratch.buf.bda + self.scratch.mtp_h_off;
                        let (dk, dgs) = self.run_mtp_m(engine, ctx, prof, h_bda, &[cur_d], cur_pos, true)?;
                        total_gpu_s += dgs;
                        self.stats.total_draft_ms += dgs * 1e3;
                        if engine.tokenizer.is_stop_token(dk) {
                            break;
                        }
                        drafts.push(dk);
                        cur_d = dk;
                        cur_pos += 1;
                    }
                }
            }
        }

        // If no drafts proposed (e.g., Lookup mode with no n-gram match, or MTP hit EOS):
        // Fall straight back to full-speed Path A static CB (88.4 tok/s, zero waste)!
        if drafts.is_empty() {
            let (pred, gs, _) = engine.step_single_cb(ctx, prof, last_tok, true)?;
            self.stats.fallback_path_a_steps += 1;
            self.stats.total_accepted_tokens += 1;
            return Ok((vec![pred], gs));
        }

        // 2. Verify `[last_tok, draft_0, ..., draft_{K-1}]` in ONE single multi-token GPU CB!
        let n_draft = drafts.len();
        let mut verify_toks = Vec::with_capacity(n_draft + 1);
        verify_toks.push(last_tok);
        verify_toks.extend_from_slice(&drafts);
        let m = verify_toks.len();

        let (preds, vgs) = self.run_trunk_m(
            engine,
            ctx,
            prof,
            &hist,
            &verify_toks,
            pos0 as u32,
            false,
            true,
        )?;
        total_gpu_s += vgs;
        self.stats.total_verify_ms += vgs * 1e3;

        // 3. Exact lossless greedy verification!
        let mut accepted = Vec::with_capacity(m);
        let mut d_acc = 0usize;
        for i in 0..n_draft {
            accepted.push(preds[i]);
            if preds[i] == drafts[i] {
                d_acc += 1;
                if engine.tokenizer.is_stop_token(preds[i]) {
                    break;
                }
            } else {
                break;
            }
        }
        // Bonus token if ALL `n_draft` drafts matched (and didn't hit EOS early)!
        if d_acc == n_draft && accepted.len() == n_draft {
            accepted.push(preds[n_draft]);
        }
        let n_acc = accepted.len(); // 1 ..= M

        // 4 + 5 FUSED: Commit exact state + update blk.40 MTP KV & emit next_draft_1 in ONE single CB!
        let mut new_hist = hist;
        new_hist.extend_from_slice(&verify_toks[..n_acc]);
        engine.set_token_history(&new_hist);

        let last_accepted = *accepted.last().unwrap();
        let want_mtp = matches!(self.mode, SpecMode::Mtp | SpecMode::Hybrid)
            && self.mtp.is_some()
            && !engine.tokenizer.is_stop_token(last_accepted);
        let next_will_lookup = if want_mtp && self.mode == SpecMode::Hybrid {
            let (pl_next, mn) = Self::propose_prompt_lookup(
                &new_hist,
                last_accepted,
                self.lookup_draft_len,
                engine.tokenizer.eos_id,
                engine.tokenizer.eot_id,
            );
            // Only skip blk.40 logit head on high-confidence >=5-gram verbatim copy streaks;
            // otherwise compute d1 (~0.5ms) so shorter 3/4-gram lookups stay neural-gated!
            mn >= 5 && pl_next.len() >= 2
        } else {
            false
        };

        let (next_d1, cmgs) = self.commit_and_optional_mtp(
            engine,
            ctx,
            prof,
            pos0 as u32,
            m,
            &accepted,
            want_mtp,
            !next_will_lookup,
        )?;
        total_gpu_s += cmgs;
        if want_mtp {
            self.mtp_kv_len = pos0 + n_acc;
            self.cached_mtp_draft = next_d1;
            self.stats.total_draft_ms += cmgs * 1e3;
        } else {
            self.cached_mtp_draft = None;
            self.stats.total_commit_ms += cmgs * 1e3;
        }

        // 6. Update telemetry
        self.stats.verify_calls += 1;
        self.stats.total_accepted_tokens += n_acc as u64;
        self.stats.draft_proposed += n_draft as u64;
        self.stats.draft_accepted += d_acc as u64;
        if n_acc == m {
            self.stats.full_accepts += 1;
        } else {
            self.stats.partial_accepts += 1;
        }
        if used_lookup {
            self.stats.lookup_triggers += 1;
            self.stats.lookup_draft_proposed += n_draft as u64;
            self.stats.lookup_draft_accepted += d_acc as u64;
        } else {
            self.stats.mtp_triggers += 1;
            self.stats.mtp_draft_proposed += n_draft as u64;
            self.stats.mtp_draft_accepted += d_acc as u64;
        }

        Ok((accepted, total_gpu_s))
    }

    pub fn uma_bytes(&self) -> u64 {
        let mtp_b = self
            .mtp
            .as_ref()
            .map(|m| m.arena.total_used + m.k_cache.size + m.v_cache.size)
            .unwrap_or(0);
        mtp_b
            + self.scratch.buf.size
            + self.scratch.dn_states_opt.size
            + self.scratch.dn_conv_opt.size
            + self.scratch.ple_conv_opt.size
            + self.scratch.commit_conv_out.size
            + self.scratch.commit_qkvz.size
    }

    pub fn destroy(self, device: &ash::Device) {
        if let Some(mtp) = self.mtp {
            mtp.k_cache.destroy(device);
            mtp.v_cache.destroy(device);
            mtp.arena.destroy(device);
        }
        self.scratch.buf.destroy(device);
        self.scratch.dn_states_opt.destroy(device);
        self.scratch.dn_conv_opt.destroy(device);
        self.scratch.ple_conv_opt.destroy(device);
        self.scratch.commit_conv_out.destroy(device);
        self.scratch.commit_qkvz.destroy(device);
        for p in self.pipes.q4_gemv_m_128 { p.destroy(device); }
        for p in self.pipes.q4_gemv_m_256 { p.destroy(device); }
        for p in self.pipes.q8_gemv_m_128 { p.destroy(device); }
        self.pipes.hc_spec_m.destroy(device);
        self.pipes.deltanet_spec_m.destroy(device);
        for p in self.pipes.moe_spec_m { p.destroy(device); }
        self.pipes.spec_ops.destroy(device);
        self.pipes.ple_batch.destroy(device);
        self.pipes.argmax_batch.destroy(device);
    }
}

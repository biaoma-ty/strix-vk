use anyhow::{anyhow, Result};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use std::time::Instant;

use crate::model::dequant::dequantize_row_to_f32;
use crate::model::mtp::MtpLayerWeights;
use crate::model::qwen4::{kv_page_bytes, HcWeights, MixerWeights, QMat, Qwen4Engine};
use crate::vk::allocator::UmaBuffer;
use crate::vk::{ComputePipeline, GpuProfiler, UmaAllocator, VkContext};

const Q4_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/q4_wmma_gemm.spv"));
const Q8_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/q8_wmma_gemm.spv"));
const HC_UP_MIX_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/hc_up_mix_wmma.spv"));
const ARGMAX_BATCH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/argmax_batch.spv"));
const HC_BATCH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/hc_batch.spv"));
const PLE_BATCH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/ple_batch.spv"));
const DN_PRE_BATCH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/deltanet_pre_batch.spv"));
const DN_STEP_BATCH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/deltanet_step_batch.spv"));
const DN_SPEC_BATCH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/deltanet_spec_batch.spv"));
const QSA_BATCH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/qsa_batch.spv"));
const QSA_PREFILL_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/qsa_prefill_wmma.spv"));
const MOE_ROUTER_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/moe_router_wmma.spv"));
const MOE_SORT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/moe_sort.spv"));
const MOE_GU_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/moe_grouped_wmma_gu.spv"));
const MOE_DOWN_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/moe_grouped_wmma_down.spv"));
const MOE_COMBINE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/moe_combine_batch.spv"));
const PREFILL_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/prefill_ops.spv"));
const DN_WY_PREP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/deltanet_wy_prep.spv"));
const DN_WY_ROLL_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/deltanet_wy_roll.spv"));

pub const KV_PAGE_SIZE: usize = 16;

/// Exact byte stride of ONE slot × ONE layer of Gated DeltaNet state across all precision modes:
///   0=FP32 (2 MiB), 1..3=FP16/BF16 (1 MiB), 4=INT8-SR (528 KiB = 524,288 B i8 + 16,384 B f32 row scales).
#[inline]
pub fn deltanet_layer_stride(deltanet_mode: u32) -> usize {
    match deltanet_mode {
        0 => 32 * 128 * 128 * 4,
        4 => 32 * 128 * 128 + 32 * 128 * 4, // 540,672 B
        _ => 32 * 128 * 128 * 2,
    }
}

#[inline]
pub fn deltanet_mode_name(deltanet_mode: u32) -> &'static str {
    match deltanet_mode {
        0 => "FP32",
        1 => "FP16-RTN",
        2 => "BF16-RTN",
        4 => "INT8-SR",
        _ => "BF16-SR",
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct HcUpMixWmmaPc {
    up_q_bda: u64,
    up_s_bda: u64,
    lo_f16_bda: u64,
    xn_f16_bda: u64,
    cur_f16_bda: u64,
    m: u32,
    k: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct WmmaGemmPc {
    quants_bda: u64,
    scales_bda: u64,
    x_f16_bda: u64,
    y_bda: u64,
    aux_bda: u64,
    sample_bda: u64,
    m: u32,
    n: u32,
    k: u32,
    epilogue: u32,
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

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct HcBatchPc {
    a_bda: u64,
    b_bda: u64,
    c_bda: u64,
    d_bda: u64,
    e_bda: u64,
    mode: u32,
    n: u32,
    eps: f32,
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
struct DnPreBatchPc {
    qkvz_ba_bda: u64,
    conv_w_bda: u64,
    conv_hist_bda: u64,
    conv_out_bda: u64,
    dt_bias_bda: u64,
    ssm_a_bda: u64,
    gate_out_bda: u64,
    slot_ids_bda: u64,
    conv_opt_bda: u64,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DnStepBatchPc {
    state_bda: u64,
    conv_out_bda: u64,
    gate_bda: u64,
    qkvz_ba_bda: u64,
    ssm_norm_bda: u64,
    out_f16_bda: u64,
    slot_ids_bda: u64,
    seq_pos_bda: u64,
    mode: u32,
    layer_salt: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DnSpecBatchPc {
    state_bda: u64,
    state_opt_bda: u64,
    conv_out_bda: u64,
    gate_bda: u64,
    qkvz_ba_bda: u64,
    ssm_norm_bda: u64,
    out_f16_bda: u64,
    slot_ids_bda: u64,
    seq_pos_bda: u64,
    mode: u32,
    layer_salt: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct QsaBatchPc {
    qkv_bda: u64,
    q_norm_bda: u64,
    k_norm_bda: u64,
    q_out_bda: u64,
    gate_bda: u64,
    k_cache_bda: u64,
    v_cache_bda: u64,
    block_table_bda: u64,
    slot_ids_bda: u64,
    seq_pos_bda: u64,
    mode: u32,
    max_pages_per_seq: u32,
    eps: f32,
    freq_base: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct QsaPrefillWmmaPc {
    q_out_bda: u64,
    k_cache_bda: u64,
    v_cache_bda: u64,
    gate_bda: u64,
    attn_out_f16_bda: u64,
    block_table_bda: u64,
    slot_id: u32,
    start_pos: u32,
    chunk_len: u32,
    max_pages_per_seq: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MoeRouterWmmaPc {
    w_router_f16_bda: u64,
    x_f16_bda: u64,
    logits_bda: u64,
    exp_counts_bda: u64,
    m: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MoeSortPc {
    a_bda: u64,
    b_bda: u64,
    c_bda: u64,
    d_bda: u64,
    e_bda: u64,
    f_bda: u64,
    g_bda: u64,
    mode: u32,
    batch: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MoeGuWmmaPc {
    gu_exps_q_bda: u64,
    gu_exps_s_bda: u64,
    gu_sh_q_bda: u64,
    gu_sh_s_bda: u64,
    x_f16_bda: u64,
    mid_f16_bda: u64,
    sorted_tok_bda: u64,
    m_groups_bda: u64,
    batch: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MoeDownWmmaPc {
    down_exps_q_bda: u64,
    down_exps_s_bda: u64,
    down_sh_q_bda: u64,
    down_sh_s_bda: u64,
    mid_f16_bda: u64,
    out_f32_bda: u64,
    m_groups_bda: u64,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MoeCombinePc {
    sorted_out_bda: u64,
    tok_to_sorted_bda: u64,
    topk_w_bda: u64,
    shared_gate_bda: u64,
    block_out_bda: u64,
    batch: u32,
    _pad: u32,
}

/// True Paged State Pool for Continuous Batching:
///   - 30 per-layer paged Gated DeltaNet state buffers ([max_slots, 32, 128, 128] BF16/FP16/FP32)
///   - 30 per-layer paged DeltaNet Conv1D history buffers ([max_slots, 8192, 3] F32)
///   - 1 paged PLE Conv1D history buffer ([max_slots, 8192, 9] F32)
///   - 10 per-layer Paged QSA K/V pools (PAGE_SIZE=16 tokens) + GPU Block Table!
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PrefillOpsPc {
    a_bda: u64,
    b_bda: u64,
    c_bda: u64,
    d_bda: u64,
    e_bda: u64,
    f_bda: u64,
    g_bda: u64,
    mode: u32,
    slot_id: u32,
    chunk_len: u32,
    dn_mode: u32,
    seed_base: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DnWyPrepPc {
    conv_out_bda: u64,
    gate_bda: u64,
    w_f16_bda: u64,
    u_f16_bda: u64,
    qt_f16_bda: u64,
    kt_f16_bda: u64,
    m_f16_bda: u64,
    decay_bda: u64,
    chunk_len: u32,
    num_chunks: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DnWyRollPc {
    state_bda: u64,
    w_f16_bda: u64,
    u_f16_bda: u64,
    qt_f16_bda: u64,
    kt_f16_bda: u64,
    m_f16_bda: u64,
    decay_bda: u64,
    raw_out_bda: u64,
    slot_id: u32,
    chunk_len: u32,
    num_chunks: u32,
    seed_base: u32,
}

#[allow(dead_code)]
pub struct PagedStatePool {
    pub max_slots: usize,
    pub max_ctx: usize,
    pub max_pages_per_seq: usize,
    pub num_phys_pages: usize,
    pub deltanet_mode: u32,
    pub kv_int8: bool,
    pub(crate) dn_layer_stride: usize,
    // Per-layer buffers (< 2.00 GiB each even at max_slots = 512!)
    pub(crate) dn_states: Vec<UmaBuffer>, // 30 buffers
    pub(crate) dn_convs: Vec<UmaBuffer>,  // 30 buffers
    pub(crate) ple_conv: UmaBuffer,       // 1 buffer
    pub(crate) qsa_k: Vec<UmaBuffer>,     // 10 buffers
    pub(crate) qsa_v: Vec<UmaBuffer>,     // 10 buffers
    pub(crate) mtp_k: Option<UmaBuffer>,  // optional 1-layer blk.40 MTP K paged cache
    pub(crate) mtp_v: Option<UmaBuffer>,  // optional 1-layer blk.40 MTP V paged cache
    pub(crate) last_res_hc: UmaBuffer,    // [max_slots, 8192] F32 last trunk res_hc for blk.40 MTP!
    pub(crate) block_table: UmaBuffer,    // [max_slots, max_pages_per_seq] u32
    // Host-side slot & refcounted physical page allocators (supports zero-copy Prefix State Cache!)
    free_slots: Vec<u32>,
    free_pages: Vec<u32>,
    page_refcount: Vec<u32>,
    slot_pages: Vec<Vec<u32>>,
    pub total_bytes: u64,
}

impl PagedStatePool {
    #[allow(dead_code)]
    pub fn new(
        ctx: &VkContext,
        alloc: &UmaAllocator,
        n_dn_layers: usize,
        n_qsa_layers: usize,
        max_slots: usize,
        max_ctx: usize,
        deltanet_mode: u32,
    ) -> Result<Self> {
        Self::new_with_mtp(ctx, alloc, n_dn_layers, n_qsa_layers, max_slots, max_ctx, deltanet_mode, false, true)
    }

    pub fn new_with_mtp(
        ctx: &VkContext,
        alloc: &UmaAllocator,
        n_dn_layers: usize,
        n_qsa_layers: usize,
        max_slots: usize,
        max_ctx: usize,
        deltanet_mode: u32,
        enable_mtp_kv: bool,
        kv_int8: bool,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let max_pages_per_seq = (max_ctx.max(2048) + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
        let num_phys_pages = (max_slots * ((max_ctx + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE)).max(max_pages_per_seq);
        let dn_layer_stride = deltanet_layer_stride(deltanet_mode);
        let mut total_bytes = 0u64;

        let dn_state_layer_bytes = (max_slots * dn_layer_stride) as u64;
        let dn_conv_layer_bytes = (max_slots * 8192 * 8) as u64; // packed uvec2 (4x FP16) per channel!
        let ple_conv_bytes = (max_slots * 9 * 8192 * 4) as u64;
        let qsa_kv_layer_bytes = (num_phys_pages as u64) * kv_page_bytes(kv_int8);
        let bt_bytes = (max_slots * max_pages_per_seq * 4) as u64;

        let mut dn_states = Vec::with_capacity(n_dn_layers);
        let mut dn_convs = Vec::with_capacity(n_dn_layers);
        for _ in 0..n_dn_layers {
            let mut st = alloc.alloc_zero_copy(ctx, dn_state_layer_bytes)?;
            st.as_bytes_mut().fill(0);
            total_bytes += st.size;
            dn_states.push(st);

            let mut cv = alloc.alloc_zero_copy(ctx, dn_conv_layer_bytes)?;
            cv.as_bytes_mut().fill(0);
            total_bytes += cv.size;
            dn_convs.push(cv);
        }

        let mut ple_conv = alloc.alloc_zero_copy(ctx, ple_conv_bytes)?;
        ple_conv.as_bytes_mut().fill(0);
        total_bytes += ple_conv.size;

        let mut qsa_k = Vec::with_capacity(n_qsa_layers);
        let mut qsa_v = Vec::with_capacity(n_qsa_layers);
        for _ in 0..n_qsa_layers {
            let mut kb = alloc.alloc_zero_copy(ctx, qsa_kv_layer_bytes)?;
            kb.as_bytes_mut().fill(0);
            total_bytes += kb.size;
            qsa_k.push(kb);

            let mut vb = alloc.alloc_zero_copy(ctx, qsa_kv_layer_bytes)?;
            vb.as_bytes_mut().fill(0);
            total_bytes += vb.size;
            qsa_v.push(vb);
        }

        let (mtp_k, mtp_v) = if enable_mtp_kv {
            let mut mk = alloc.alloc_zero_copy(ctx, qsa_kv_layer_bytes)?;
            mk.as_bytes_mut().fill(0);
            total_bytes += mk.size;
            let mut mv = alloc.alloc_zero_copy(ctx, qsa_kv_layer_bytes)?;
            mv.as_bytes_mut().fill(0);
            total_bytes += mv.size;
            (Some(mk), Some(mv))
        } else {
            (None, None)
        };

        let mut last_res_hc = alloc.alloc_zero_copy(ctx, (max_slots * 8192 * 4) as u64)?;
        last_res_hc.as_bytes_mut().fill(0);
        total_bytes += last_res_hc.size;

        let mut block_table = alloc.alloc_zero_copy(ctx, bt_bytes)?;
        block_table.as_bytes_mut().fill(0);
        total_bytes += block_table.size;

        let free_slots: Vec<u32> = (0..max_slots as u32).rev().collect();
        let free_pages: Vec<u32> = (0..num_phys_pages as u32).rev().collect();
        let page_refcount = vec![0u32; num_phys_pages];
        let slot_pages = vec![Vec::new(); max_slots];

        println!(
            "  Allocated PagedStatePool (max_slots={}, max_ctx={}, pages={}, mode={}, kv={}) = {:.2} GiB UMA in {:.2}s",
            max_slots,
            max_ctx,
            num_phys_pages,
            deltanet_mode_name(deltanet_mode),
            if kv_int8 { "INT8" } else { "FP16" },
            total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            max_slots,
            max_ctx,
            max_pages_per_seq,
            num_phys_pages,
            deltanet_mode,
            kv_int8,
            dn_layer_stride,
            dn_states,
            dn_convs,
            ple_conv,
            qsa_k,
            qsa_v,
            mtp_k,
            mtp_v,
            last_res_hc,
            block_table,
            free_slots,
            free_pages,
            page_refcount,
            slot_pages,
            total_bytes,
        })
    }

    pub fn free_slot_count(&self) -> usize {
        self.free_slots.len()
    }

    pub fn free_page_count(&self) -> usize {
        self.free_pages.len()
    }

    pub fn slot_pages_slice(&self, slot: u32) -> &[u32] {
        &self.slot_pages[slot as usize]
    }

    pub fn alloc_slot(&mut self) -> Option<u32> {
        let slot = self.free_slots.pop()?;
        self.clear_slot_recurrent_state(slot);
        Some(slot)
    }

    /// Increment refcount on physical KV pages (zero-copy sharing with Prefix State Cache).
    pub fn retain_pages(&mut self, pages: &[u32]) {
        for &phys in pages {
            let p = phys as usize;
            debug_assert!(self.page_refcount[p] > 0, "retaining unallocated page {p}");
            self.page_refcount[p] += 1;
        }
    }

    /// Decrement refcount on physical KV pages; returns to free pool only when refcount reaches 0.
    pub fn release_pages(&mut self, pages: &[u32]) {
        for &phys in pages {
            let p = phys as usize;
            debug_assert!(self.page_refcount[p] > 0, "double-free of physical page {p}");
            self.page_refcount[p] -= 1;
            if self.page_refcount[p] == 0 {
                self.free_pages.push(phys);
            }
        }
    }

    pub fn last_res_hc_bda(&self, slot: u32) -> u64 {
        self.last_res_hc.bda + (slot as u64) * 8192 * 4
    }

    /// Attach zero-copy shared prefix physical KV pages to a freshly allocated slot.
    pub fn attach_shared_prefix_pages(&mut self, slot: u32, shared_pages: &[u32]) -> Result<()> {
        let s = slot as usize;
        if !self.slot_pages[s].is_empty() {
            return Err(anyhow!("attach_shared_prefix_pages called on non-empty slot {slot}"));
        }
        if shared_pages.len() > self.max_pages_per_seq {
            return Err(anyhow!("shared prefix pages {} exceed max_pages_per_seq {}", shared_pages.len(), self.max_pages_per_seq));
        }
        self.retain_pages(shared_pages);
        let bt = self.block_table.as_slice_mut::<u32>();
        for (lp, &phys) in shared_pages.iter().enumerate() {
            self.slot_pages[s].push(phys);
            bt[s * self.max_pages_per_seq + lp] = phys;
        }
        Ok(())
    }

    /// Zero-copy attach shared prefix pages `[0..N-1)` and allocate 1 private CoW page for the
    /// last logical page `N-1` (so `blk.40` MTP KV at position `P - 1` can be updated cleanly
    /// without mutating shared Prefix Cache pages!). Returns `Some((src_phys, dst_phys))` to copy.
    pub fn attach_shared_prefix_pages_cow_last(
        &mut self,
        slot: u32,
        shared_pages: &[u32],
    ) -> Result<Option<(u32, u32)>> {
        if shared_pages.is_empty() || self.mtp_k.is_none() || self.free_pages.is_empty() {
            self.attach_shared_prefix_pages(slot, shared_pages)?;
            return Ok(None);
        }
        let s = slot as usize;
        if !self.slot_pages[s].is_empty() {
            return Err(anyhow!("attach_shared_prefix_pages_cow_last called on non-empty slot {slot}"));
        }
        if shared_pages.len() > self.max_pages_per_seq {
            return Err(anyhow!(
                "shared prefix pages {} exceed max_pages_per_seq {}",
                shared_pages.len(),
                self.max_pages_per_seq
            ));
        }
        let n = shared_pages.len();
        if n > 1 {
            self.retain_pages(&shared_pages[..n - 1]);
        }
        let old_last = shared_pages[n - 1];
        let new_last = self.free_pages.pop().unwrap();
        self.page_refcount[new_last as usize] = 1;
        let bt = self.block_table.as_slice_mut::<u32>();
        for (lp, &phys) in shared_pages[..n - 1].iter().enumerate() {
            self.slot_pages[s].push(phys);
            bt[s * self.max_pages_per_seq + lp] = phys;
        }
        self.slot_pages[s].push(new_last);
        bt[s * self.max_pages_per_seq + (n - 1)] = new_last;
        Ok(Some((old_last, new_last)))
    }

    pub fn ensure_page_for_pos(&mut self, slot: u32, pos: usize) -> Result<()> {
        let lp = pos / KV_PAGE_SIZE;
        if lp >= self.max_pages_per_seq {
            return Err(anyhow!("pos {pos} exceeded max_pages_per_seq*16 {}", self.max_pages_per_seq * KV_PAGE_SIZE));
        }
        let s = slot as usize;
        while self.slot_pages[s].len() <= lp {
            let phys = self
                .free_pages
                .pop()
                .ok_or_else(|| anyhow!("Out of physical KV pages"))?;
            self.page_refcount[phys as usize] = 1;
            let cur_lp = self.slot_pages[s].len();
            self.slot_pages[s].push(phys);
            let bt = self.block_table.as_slice_mut::<u32>();
            bt[s * self.max_pages_per_seq + cur_lp] = phys;
        }
        Ok(())
    }

    pub fn page_refcount(&self, phys: u32) -> u32 {
        self.page_refcount[phys as usize]
    }

    pub fn free_slot(&mut self, slot: u32) {
        let s = slot as usize;
        let pages: Vec<u32> = self.slot_pages[s].drain(..).collect();
        self.release_pages(&pages);
        self.free_slots.push(slot);
    }

    fn clear_slot_recurrent_state(&mut self, slot: u32) {
        let s = slot as usize;
        let dn_stride = self.dn_layer_stride;
        let cv_stride = 8192 * 8;
        for st in &mut self.dn_states {
            st.as_bytes_mut()[s * dn_stride..(s + 1) * dn_stride].fill(0);
        }
        for cv in &mut self.dn_convs {
            cv.as_bytes_mut()[s * cv_stride..(s + 1) * cv_stride].fill(0);
        }
        let ple_stride = 9 * 8192 * 4;
        self.ple_conv.as_bytes_mut()[s * ple_stride..(s + 1) * ple_stride].fill(0);
    }

    pub fn destroy(self, device: &ash::Device) {
        for b in self.dn_states { b.destroy(device); }
        for b in self.dn_convs { b.destroy(device); }
        self.ple_conv.destroy(device);
        for b in self.qsa_k { b.destroy(device); }
        for b in self.qsa_v { b.destroy(device); }
        if let Some(b) = self.mtp_k { b.destroy(device); }
        if let Some(b) = self.mtp_v { b.destroy(device); }
        self.last_res_hc.destroy(device);
        self.block_table.destroy(device);
    }
}

struct PathBPipelines {
    q4_wmma: [ComputePipeline; 4], // specialized by EPILOGUE_SPEC: 0=F32, 1=F16, 2=Argmax, 3=HcDown
    q8_wmma: [ComputePipeline; 3], // specialized by EPILOGUE_SPEC: 0=F32, 1=F16, 2=Argmax
    hc_up_mix_wmma: ComputePipeline,
    argmax_batch: ComputePipeline,
    hc_batch: ComputePipeline,
    ple_batch: ComputePipeline,
    dn_pre_batch: ComputePipeline,
    dn_step_batch: ComputePipeline,
    dn_spec_batch: ComputePipeline,
    qsa_batch: ComputePipeline,
    qsa_prefill_wmma: ComputePipeline,
    moe_router_wmma: ComputePipeline,
    moe_sort: ComputePipeline,
    moe_gu_wmma: ComputePipeline,
    moe_down_wmma: ComputePipeline,
    moe_combine: ComputePipeline,
    prefill_ops: ComputePipeline,
    dn_wy_prep: ComputePipeline,
    dn_wy_roll: ComputePipeline,
}

struct PathBScratch {
    buf: UmaBuffer,      // GPU-resident DEVICE_LOCAL scratch
    host_buf: UmaBuffer, // HOST_CACHED UMA for CPU-written/CPU-read fields (zero WC readback stalls!)
    slot_ids_off: u64,
    seq_pos_off: u64,
    emb_f32_off: u64,
    mtp_emb_f32_off: u64,
    ple_emb_f32_off: u64,
    sample_cfg_off: u64,
    out_ids_off: u64,
    ple_emb_f16_off: u64,
    res_hc_off: u64,
    xn_f16_off: u64,
    lo_f16_off: u64,
    inject_f32_off: u64,
    cur_f16_off: u64,
    block_out_off: u64,
    ple_key_off: u64,
    ple_val_off: u64,
    ple_gated_off: u64,
    ple_norm_off: u64,
    qkvz_ba_off: u64,
    conv_out_off: u64,
    gdn_gate_off: u64,
    gdn_norm_f16_off: u64,
    qsa_qkv_off: u64,
    qsa_qout_off: u64,
    qsa_gate_off: u64,
    qsa_attn_f16_off: u64,
    router_logits_off: u64,
    topk_ids_off: u64,
    topk_w_off: u64,
    shared_gate_off: u64,
    exp_counts_off: u64,
    exp_write_ptr_off: u64,
    m_groups_off: u64,
    indirect_off: u64,
    sorted_tok_off: u64,
    tok_to_sorted_off: u64,
    moe_mid_f16_off: u64,
    moe_out_f16_off: u64,
    lm_part_val_off: u64,
    lm_part_idx_off: u64,
}

pub struct BatchTokenInput<'a> {
    pub slot_id: u32,
    pub pos: u32,
    pub tok: u32,
    pub history_before: &'a [u32], // tokens preceding `tok` in this sequence (for PLE n-gram hash!)
}

pub struct BatchSpecM2Input<'a> {
    pub slot_id: u32,
    pub pos0: u32,
    pub base_tok: u32,
    pub draft_tok: u32,
    pub history_before: &'a [u32],
    pub rem_budget: usize,
}

pub struct BatchSpecM2Output {
    pub accepted_tokens: Vec<Vec<u32>>,
    pub next_drafts: Vec<Option<u32>>,
    pub draft_accepted: usize,
    pub verify_gpu_s: f64,
    pub commit_draft_gpu_s: f64,
}

/// Optimistic step-2 staging buffers for Path B Batched MTP (`M = 2`, capped at `max_slots.min(16)`).
struct SpecBatchStaging {
    max_spec_b: usize,
    dn_states_opt: Vec<UmaBuffer>, // 30 layers x [max_spec_b, 32, 128, 128]
    dn_convs_opt: Vec<UmaBuffer>,  // 30 layers x [max_spec_b, 8192] uvec2
    ple_conv_opt: UmaBuffer,       // [max_spec_b, 9, 8192] F32
}

pub struct PathBEngine {
    pub max_batch: usize,
    pub pool: PagedStatePool,
    pipes: PathBPipelines,
    scratch: PathBScratch,
    spec_staging: Option<SpecBatchStaging>,
}

impl PathBEngine {
    #[allow(dead_code)]
    pub fn new(
        engine: &Qwen4Engine,
        ctx: &VkContext,
        alloc: &UmaAllocator,
        max_batch: usize,
        max_ctx: usize,
        deltanet_mode: u32,
    ) -> Result<Self> {
        Self::new_with_slots(engine, ctx, alloc, max_batch, max_batch, max_ctx, deltanet_mode)
    }

    pub fn new_with_slots(
        engine: &Qwen4Engine,
        ctx: &VkContext,
        alloc: &UmaAllocator,
        max_slots: usize,
        max_scratch_batch: usize,
        max_ctx: usize,
        deltanet_mode: u32,
    ) -> Result<Self> {
        Self::new_with_slots_mtp(engine, ctx, alloc, max_slots, max_scratch_batch, max_ctx, deltanet_mode, false)
    }

    pub fn new_with_slots_mtp(
        engine: &Qwen4Engine,
        ctx: &VkContext,
        alloc: &UmaAllocator,
        max_slots: usize,
        max_scratch_batch: usize,
        max_ctx: usize,
        deltanet_mode: u32,
        enable_mtp_kv: bool,
    ) -> Result<Self> {
        let n_dn = engine.cfg.is_recr.iter().filter(|&&b| b).count();
        let n_qsa = engine.cfg.is_recr.iter().filter(|&&b| !b).count();
        let pool = PagedStatePool::new_with_mtp(
            ctx,
            alloc,
            n_dn,
            n_qsa,
            max_slots,
            max_ctx,
            deltanet_mode,
            enable_mtp_kv,
            engine.state.kv_int8,
        )?;

        let pipes = PathBPipelines {
            q4_wmma: [
                ComputePipeline::from_spv_with_spec(ctx, Q4_WMMA_SPV, std::mem::size_of::<WmmaGemmPc>() as u32, Some(32), Some(0))?,
                ComputePipeline::from_spv_with_spec(ctx, Q4_WMMA_SPV, std::mem::size_of::<WmmaGemmPc>() as u32, Some(32), Some(1))?,
                ComputePipeline::from_spv_with_spec(ctx, Q4_WMMA_SPV, std::mem::size_of::<WmmaGemmPc>() as u32, Some(32), Some(2))?,
                ComputePipeline::from_spv_with_spec(ctx, Q4_WMMA_SPV, std::mem::size_of::<WmmaGemmPc>() as u32, Some(32), Some(3))?,
            ],
            q8_wmma: [
                ComputePipeline::from_spv_with_spec(ctx, Q8_WMMA_SPV, std::mem::size_of::<WmmaGemmPc>() as u32, Some(32), Some(0))?,
                ComputePipeline::from_spv_with_spec(ctx, Q8_WMMA_SPV, std::mem::size_of::<WmmaGemmPc>() as u32, Some(32), Some(1))?,
                ComputePipeline::from_spv_with_spec(ctx, Q8_WMMA_SPV, std::mem::size_of::<WmmaGemmPc>() as u32, Some(32), Some(2))?,
            ],
            hc_up_mix_wmma: ComputePipeline::from_spv_bytes(ctx, HC_UP_MIX_WMMA_SPV, std::mem::size_of::<HcUpMixWmmaPc>() as u32, Some(32))?,
            argmax_batch: ComputePipeline::from_spv_bytes(ctx, ARGMAX_BATCH_SPV, std::mem::size_of::<ArgmaxBatchPc>() as u32, Some(32))?,
            hc_batch: ComputePipeline::from_spv_bytes(ctx, HC_BATCH_SPV, std::mem::size_of::<HcBatchPc>() as u32, Some(32))?,
            ple_batch: ComputePipeline::from_spv_bytes(ctx, PLE_BATCH_SPV, std::mem::size_of::<PleBatchPc>() as u32, Some(32))?,
            dn_pre_batch: ComputePipeline::from_spv_bytes(ctx, DN_PRE_BATCH_SPV, std::mem::size_of::<DnPreBatchPc>() as u32, Some(32))?,
            dn_step_batch: ComputePipeline::from_spv_with_spec(ctx, DN_STEP_BATCH_SPV, std::mem::size_of::<DnStepBatchPc>() as u32, Some(32), Some(deltanet_mode))?,
            dn_spec_batch: ComputePipeline::from_spv_with_spec(ctx, DN_SPEC_BATCH_SPV, std::mem::size_of::<DnSpecBatchPc>() as u32, Some(32), Some(deltanet_mode))?,
            qsa_batch: ComputePipeline::from_spv_bytes(ctx, QSA_BATCH_SPV, std::mem::size_of::<QsaBatchPc>() as u32, Some(32))?,
            qsa_prefill_wmma: ComputePipeline::from_spv_bytes(ctx, QSA_PREFILL_WMMA_SPV, std::mem::size_of::<QsaPrefillWmmaPc>() as u32, Some(32))?,
            moe_router_wmma: ComputePipeline::from_spv_bytes(ctx, MOE_ROUTER_WMMA_SPV, std::mem::size_of::<MoeRouterWmmaPc>() as u32, Some(32))?,
            moe_sort: ComputePipeline::from_spv_bytes(ctx, MOE_SORT_SPV, std::mem::size_of::<MoeSortPc>() as u32, Some(32))?,
            moe_gu_wmma: ComputePipeline::from_spv_bytes(ctx, MOE_GU_WMMA_SPV, std::mem::size_of::<MoeGuWmmaPc>() as u32, Some(32))?,
            moe_down_wmma: ComputePipeline::from_spv_bytes(ctx, MOE_DOWN_WMMA_SPV, std::mem::size_of::<MoeDownWmmaPc>() as u32, Some(32))?,
            moe_combine: ComputePipeline::from_spv_bytes(ctx, MOE_COMBINE_SPV, std::mem::size_of::<MoeCombinePc>() as u32, Some(32))?,
            prefill_ops: ComputePipeline::from_spv_bytes(ctx, PREFILL_OPS_SPV, std::mem::size_of::<PrefillOpsPc>() as u32, Some(32))?,
            dn_wy_prep: ComputePipeline::from_spv_bytes(ctx, DN_WY_PREP_SPV, std::mem::size_of::<DnWyPrepPc>() as u32, Some(32))?,
            dn_wy_roll: ComputePipeline::from_spv_with_spec(ctx, DN_WY_ROLL_SPV, std::mem::size_of::<DnWyRollPc>() as u32, Some(32), Some(deltanet_mode))?,
        };

        let b = max_scratch_batch.max(max_slots);
        let max_batch = b;
        let num_lm_blocks = (engine.cfg.vocab_size + 63) / 64;

        // HOST_CACHED UMA buffer for CPU-written & CPU-read fields (zero WC readback/write stalls!)
        let mut h_cursor = 0u64;
        let mut h_reserve = |bytes: usize| -> u64 {
            let off = h_cursor;
            h_cursor += (((bytes as u64) + 255) / 256) * 256;
            off
        };
        let slot_ids_off = h_reserve(b * 4);
        let seq_pos_off = h_reserve(b * 4);
        let emb_f32_off = h_reserve(b * 2048 * 4);
        let mtp_emb_f32_off = h_reserve(b * 2048 * 4);
        let ple_emb_f32_off = h_reserve(b * 2048 * 4);
        let sample_cfg_off = h_reserve(b * 8);
        let out_ids_off = h_reserve(b * 4);

        let mut host_buf = alloc.alloc_host_cached(ctx, h_cursor)?;
        host_buf.as_bytes_mut().fill(0);

        // Pure GPU-resident scratch buffer (hc_gate_f16 deleted; block_out/qkvz_ba/qsa_qkv/qsa_gate halved to FP16!)
        let mut cursor = 0u64;
        let mut reserve = |bytes: usize| -> u64 {
            let off = cursor;
            cursor += (((bytes as u64) + 255) / 256) * 256;
            off
        };
        let ple_emb_f16_off = reserve(b * 2048 * 2);
        let res_hc_off = reserve(b * 8192 * 4);
        let xn_f16_off = reserve(b * 8192 * 2);
        let lo_f16_off = reserve(b * 256 * 2);
        let inject_f32_off = reserve(b * 4 * 4);
        let cur_f16_off = reserve(b * 2048 * 2);
        let block_out_off = reserve(b * 2048 * 2); // FP16!
        let ple_key_off = reserve(b * 8192 * 4);
        let ple_val_off = reserve(b * 2048 * 4);
        let ple_gated_off = reserve(b * 8192 * 4);
        let ple_norm_off = reserve(b * 8192 * 4);
        let qkvz_ba_off = reserve(b * 12352 * 2); // FP16!
        let conv_out_off = reserve(b * 8192 * 4);
        let gdn_gate_off = reserve(b * 64 * 4);
        let gdn_norm_f16_off = reserve(b * 4096 * 2);
        let qsa_qkv_off = reserve(b * 9216 * 2);  // FP16!
        let qsa_qout_off = reserve(b * 4096 * 4); // FP32 (also reused as prefill DeltaNet raw_out staging)
        let qsa_gate_off = reserve(b * 4096 * 2); // FP16!
        let qsa_attn_f16_off = reserve(b * 4096 * 2);
        let router_logits_off = reserve(b * 256 * 4);
        let topk_ids_off = reserve(b * 8 * 4);
        let topk_w_off = reserve(b * 8 * 4);
        let shared_gate_off = reserve(b * 4);
        let exp_counts_off = reserve(256 * 4);
        let exp_write_ptr_off = reserve(256 * 4);
        let max_m_groups = (b / 4 + 256 + (b + 31) / 32 + 64).max(512);
        let m_groups_off = reserve(max_m_groups * 16);
        let indirect_off = reserve(6 * 4);
        let sorted_tok_off = reserve(b * 8 * 4);
        let tok_to_sorted_off = reserve(b * 8 * 4);
        let moe_mid_f16_off = reserve(b * 9 * 512 * 2);
        let moe_out_f16_off = reserve(b * 9 * 2048 * 2);
        let lm_part_val_off = reserve(b * num_lm_blocks * 4);
        let lm_part_idx_off = reserve(b * num_lm_blocks * 4);

        let mut buf = alloc.alloc_zero_copy(ctx, cursor)?;
        buf.as_bytes_mut().fill(0);
        println!(
            "  Allocated PathBScratch (max_batch={}) = {:.1} MiB GPU + {:.1} MiB HOST_CACHED UMA",
            max_batch,
            buf.size as f64 / (1024.0 * 1024.0),
            host_buf.size as f64 / (1024.0 * 1024.0),
        );

        let scratch = PathBScratch {
            buf,
            host_buf,
            slot_ids_off,
            seq_pos_off,
            emb_f32_off,
            mtp_emb_f32_off,
            ple_emb_f32_off,
            sample_cfg_off,
            out_ids_off,
            ple_emb_f16_off,
            res_hc_off,
            xn_f16_off,
            lo_f16_off,
            inject_f32_off,
            cur_f16_off,
            block_out_off,
            ple_key_off,
            ple_val_off,
            ple_gated_off,
            ple_norm_off,
            qkvz_ba_off,
            conv_out_off,
            gdn_gate_off,
            gdn_norm_f16_off,
            qsa_qkv_off,
            qsa_qout_off,
            qsa_gate_off,
            qsa_attn_f16_off,
            router_logits_off,
            topk_ids_off,
            topk_w_off,
            shared_gate_off,
            exp_counts_off,
            exp_write_ptr_off,
            m_groups_off,
            indirect_off,
            sorted_tok_off,
            tok_to_sorted_off,
            moe_mid_f16_off,
            moe_out_f16_off,
            lm_part_val_off,
            lm_part_idx_off,
        };

        let spec_staging = if enable_mtp_kv {
            let max_spec_b = max_slots.min(16);
            if max_spec_b >= 2 {
                let dn_stride = pool.dn_layer_stride as u64;
                let mut dn_states_opt = Vec::with_capacity(n_dn);
                let mut dn_convs_opt = Vec::with_capacity(n_dn);
                let mut opt_bytes = 0u64;
                for _ in 0..n_dn {
                    let st = alloc.alloc_zero_copy(ctx, (max_spec_b as u64) * dn_stride)?;
                    opt_bytes += st.size;
                    dn_states_opt.push(st);
                    let cv = alloc.alloc_zero_copy(ctx, (max_spec_b as u64) * 8192 * 8)?;
                    opt_bytes += cv.size;
                    dn_convs_opt.push(cv);
                }
                let ple_conv_opt = alloc.alloc_zero_copy(ctx, (max_spec_b as u64) * 9 * 8192 * 4)?;
                opt_bytes += ple_conv_opt.size;
                println!(
                    "  Allocated Path B Batched MTP staging (max_spec_b={}) = {:.1} MiB UMA",
                    max_spec_b,
                    opt_bytes as f64 / (1024.0 * 1024.0)
                );
                Some(SpecBatchStaging {
                    max_spec_b,
                    dn_states_opt,
                    dn_convs_opt,
                    ple_conv_opt,
                })
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            max_batch,
            pool,
            pipes,
            scratch,
            spec_staging,
        })
    }

    pub fn max_spec_batch(&self) -> usize {
        self.spec_staging.as_ref().map(|s| s.max_spec_b).unwrap_or(0)
    }

    /// Parallel CPU zero-copy preparation of `B` token embeddings + `B` PLE n-gram lookups + metadata!
    fn prepare_batch_inputs(&mut self, engine: &Qwen4Engine, batch: &[BatchTokenInput<'_>]) -> Result<()> {
        let b = batch.len();
        for item in batch {
            self.pool.ensure_page_for_pos(item.slot_id, item.pos as usize)?;
        }

        let base = self.scratch.host_buf.as_bytes_mut();
        {
            let slots_dst = bytemuck::cast_slice_mut::<u8, u32>(
                &mut base[self.scratch.slot_ids_off as usize..self.scratch.slot_ids_off as usize + b * 4],
            );
            for (i, item) in batch.iter().enumerate() {
                slots_dst[i] = item.slot_id;
            }
            let pos_dst = bytemuck::cast_slice_mut::<u8, u32>(
                &mut base[self.scratch.seq_pos_off as usize..self.scratch.seq_pos_off as usize + b * 4],
            );
            for (i, item) in batch.iter().enumerate() {
                pos_dst[i] = item.pos;
            }
        }

        // Split mutable slices cleanly for Rayon parallel dequantization
        let emb_ptr = unsafe { base.as_mut_ptr().add(self.scratch.emb_f32_off as usize) as *mut f32 };
        let ple_ptr = unsafe { base.as_mut_ptr().add(self.scratch.ple_emb_f32_off as usize) as *mut f32 };
        let emb_slice = unsafe { std::slice::from_raw_parts_mut(emb_ptr, b * 2048) };
        let ple_slice = unsafe { std::slice::from_raw_parts_mut(ple_ptr, b * 2048) };

        let gguf = &engine.gguf;
        let tok_info = &engine.tok_embd_info;
        let ple_info = &engine.ple_embd_info;
        let cfg = &engine.cfg;
        let n_gram = cfg.ple_ngram_size;
        let per_gram = cfg.ple_heads_per_ngram;
        let eos = cfg.ple_eos_token_id;
        let head_dim = cfg.ple_head_dim;

        emb_slice
            .par_chunks_mut(2048)
            .zip(ple_slice.par_chunks_mut(2048))
            .zip(batch.par_iter())
            .try_for_each(|((emb_dst, ple_dst), item)| -> Result<()> {
                let row_bytes = gguf.tensor_row_bytes(tok_info, item.tok as usize)?;
                dequantize_row_to_f32(tok_info.ggml_type, row_bytes, emb_dst)?;

                let mut window = [0u64; 4];
                window[0] = item.tok as u64;
                let mut cut = false;
                let hist_len = item.history_before.len();
                for s in 1..n_gram {
                    let prev_tok = if !cut && s <= hist_len {
                        let pt = item.history_before[hist_len - s];
                        if pt == eos { cut = true; eos } else { pt }
                    } else {
                        cut = true;
                        eos
                    };
                    window[s] = prev_tok as u64;
                }
                for n in 2..=n_gram {
                    let mut mixed = window[0].wrapping_mul(cfg.ple_layer_multipliers[0]);
                    for j in 1..n {
                        mixed ^= window[j].wrapping_mul(cfg.ple_layer_multipliers[j]);
                    }
                    let base_h = (n - 2) * per_gram;
                    for g in 0..per_gram {
                        let h = base_h + g;
                        let row = ((mixed % cfg.ple_head_vocab_sizes[h] as u64) as usize)
                            + cfg.ple_head_offsets[h] as usize;
                        let prow = gguf.tensor_row_bytes(ple_info, row)?;
                        dequantize_row_to_f32(
                            ple_info.ggml_type,
                            prow,
                            &mut ple_dst[h * head_dim..(h + 1) * head_dim],
                        )?;
                    }
                }
                Ok(())
            })?;

        Ok(())
    }

    #[inline]
    fn dispatch_wmma_dense(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        mat: QMat,
        m: u32,
        x_f16_bda: u64,
        y_bda: u64,
        aux_bda: u64,
        epilogue: u32,
    ) {
        self.dispatch_wmma_dense_ext(dev, cb, mat, m, x_f16_bda, y_bda, aux_bda, 0, epilogue);
    }

    #[inline]
    fn dispatch_wmma_dense_ext(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        mat: QMat,
        m: u32,
        x_f16_bda: u64,
        y_bda: u64,
        aux_bda: u64,
        sample_bda: u64,
        epilogue: u32,
    ) {
        let pipe = if mat.is_q8 {
            &self.pipes.q8_wmma[(epilogue as usize).min(2)]
        } else {
            &self.pipes.q4_wmma[(epilogue as usize).min(3)]
        };
        let pc = WmmaGemmPc {
            quants_bda: mat.q_bda,
            scales_bda: mat.s_bda,
            x_f16_bda,
            y_bda,
            aux_bda,
            sample_bda,
            m,
            n: mat.n,
            k: mat.k,
            epilogue,
        };
        let bm = if epilogue == 3 { 32u32 } else { 64u32 };
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            dev.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc));
            dev.cmd_dispatch(cb, (mat.n + 63) / 64, (m + bm - 1) / bm, 1);
        }
    }

    fn record_hc_batch_mix(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        hc: &HcWeights,
        b: u32,
        eps: f32,
        fuse_prev_combine: bool,
    ) {
        let s = self.scratch.buf.bda;
        let p = &self.pipes.hc_batch;

        // 1. Optional Combine + Grouped RMSNorm -> xn_f16[B, 8192]
        let pc0 = HcBatchPc {
            a_bda: s + self.scratch.res_hc_off,
            b_bda: hc.norm_bda,
            c_bda: s + self.scratch.xn_f16_off,
            d_bda: if fuse_prev_combine { s + self.scratch.block_out_off } else { 0 },
            e_bda: if fuse_prev_combine { s + self.scratch.inject_f32_off } else { 0 },
            mode: 0,
            n: 2048,
            eps,
            _pad: 0,
        };
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
            dev.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc0));
            dev.cmd_dispatch(cb, 4, b, 1);
        }
        GpuProfiler::insert_compute_barrier(dev, cb);

        // 2. Fused BM=32 WMMA hc_down_inject + (*0.25) + silu([0..256)) -> lo_f16[B,256] + inject_f32[B,4]!
        //    Eliminates 81 hc_batch mode-1 dispatches + 81 barriers + lo_inj_f32 traffic, and 4x boosts CU occupancy!
        self.dispatch_wmma_dense(
            dev,
            cb,
            hc.down_inject,
            b,
            s + self.scratch.xn_f16_off,
            s + self.scratch.lo_f16_off,
            s + self.scratch.inject_f32_off,
            3,
        );
        GpuProfiler::insert_compute_barrier(dev, cb);

        // 3. Ultra-Fused HC Up + Sigmoid + 0.25*StreamMean WMMA -> cur_f16[B, 2048]!
        //    Eliminates hc_gate_f16 (8 MiB + 1.30 GiB DRAM round-trip + 81 barriers at B=512)!
        let pc_up = HcUpMixWmmaPc {
            up_q_bda: hc.up.q_bda,
            up_s_bda: hc.up.s_bda,
            lo_f16_bda: s + self.scratch.lo_f16_off,
            xn_f16_bda: s + self.scratch.xn_f16_off,
            cur_f16_bda: s + self.scratch.cur_f16_off,
            m: b,
            k: hc.up.k,
        };
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.hc_up_mix_wmma.pipeline);
            dev.cmd_push_constants(
                cb,
                self.pipes.hc_up_mix_wmma.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc_up),
            );
            dev.cmd_dispatch(cb, 64, (b + 63) / 64, 1);
        }
        GpuProfiler::insert_compute_barrier(dev, cb);
    }

    fn record_batch_graph(
        &self,
        engine: &Qwen4Engine,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        b: u32,
        compute_logits: bool,
        use_gumbel: bool,
        spec_m2: bool,
        mut on_mark: impl FnMut(vk::CommandBuffer, &'static str),
    ) {
        let s = self.scratch.buf.bda;
        let h = self.scratch.host_buf.bda;
        let eps = engine.cfg.rms_eps;
        let freq_base = engine.cfg.rope_freq_base;
        let n_seqs = if spec_m2 { b / 2 } else { b };
        let staging = if spec_m2 { self.spec_staging.as_ref() } else { None };

        unsafe {
            // 0. Vectorized 128-bit Init res_hc[B, 8192] + convert ple_emb_f32 -> ple_emb_f16
            let pc_init = HcBatchPc {
                a_bda: h + self.scratch.emb_f32_off,
                b_bda: s + self.scratch.res_hc_off,
                c_bda: h + self.scratch.ple_emb_f32_off,
                d_bda: s + self.scratch.ple_emb_f16_off,
                e_bda: 0,
                mode: 3,
                n: 8192,
                eps,
                _pad: 0,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.hc_batch.pipeline);
            dev.cmd_push_constants(cb, self.pipes.hc_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc_init));
            dev.cmd_dispatch(cb, 8, b, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);
            on_mark(cb, "00_init");

            let mut pending_combine = false;

            for (il, layer) in engine.layers.iter().enumerate() {
                if let Some(ple) = &layer.ple {
                    self.dispatch_wmma_dense(dev, cb, ple.key, b, s + self.scratch.ple_emb_f16_off, s + self.scratch.ple_key_off, 0, 0);
                    self.dispatch_wmma_dense(dev, cb, ple.value, b, s + self.scratch.ple_emb_f16_off, s + self.scratch.ple_val_off, 0, 0);
                    GpuProfiler::insert_compute_barrier(dev, cb);

                    let p0 = PleBatchPc {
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
                    dev.cmd_push_constants(cb, self.pipes.ple_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p0));
                    dev.cmd_dispatch(cb, 4, b, 1);
                    GpuProfiler::insert_compute_barrier(dev, cb);

                    let p1 = PleBatchPc {
                        res_hc_bda: s + self.scratch.res_hc_off,
                        key_bda: ple.conv1d_f16,
                        value_bda: self.pool.ple_conv.bda,
                        norm_k_bda: h + self.scratch.slot_ids_off,
                        norm_q_bda: staging.map(|st| st.ple_conv_opt.bda).unwrap_or(0),
                        norm_c_bda: 0,
                        gated_bda: s + self.scratch.ple_gated_off,
                        norm_out_bda: s + self.scratch.ple_norm_off,
                        mode: if spec_m2 { 2 } else { 1 },
                        eps,
                    };
                    dev.cmd_push_constants(cb, self.pipes.ple_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p1));
                    dev.cmd_dispatch(cb, 32, n_seqs, 1);
                    GpuProfiler::insert_compute_barrier(dev, cb);
                    on_mark(cb, "01_ple_blk1");
                }

                // Pre-Attention HC Mix
                self.record_hc_batch_mix(dev, cb, &layer.hc_attn, b, eps, pending_combine);
                on_mark(cb, "02_hc_mix");

                // Token Mixer -> block_out[B, 2048] FP16
                match &layer.mixer {
                    MixerWeights::DeltaNet {
                        qkvz_ba, conv1d, dt_bias, ssm_a, ssm_norm, ssm_out, deltanet_idx,
                    } => {
                        self.dispatch_wmma_dense(dev, cb, *qkvz_ba, b, s + self.scratch.cur_f16_off, s + self.scratch.qkvz_ba_off, 0, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "03_dn_qkvz_wmma");

                        let p_pre = DnPreBatchPc {
                            qkvz_ba_bda: s + self.scratch.qkvz_ba_off,
                            conv_w_bda: *conv1d,
                            conv_hist_bda: self.pool.dn_convs[*deltanet_idx].bda,
                            conv_out_bda: s + self.scratch.conv_out_off,
                            dt_bias_bda: *dt_bias,
                            ssm_a_bda: *ssm_a,
                            gate_out_bda: s + self.scratch.gdn_gate_off,
                            slot_ids_bda: h + self.scratch.slot_ids_off,
                            conv_opt_bda: staging.map(|st| st.dn_convs_opt[*deltanet_idx].bda).unwrap_or(0),
                            eps,
                            _pad: 0,
                        };
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.dn_pre_batch.pipeline);
                        dev.cmd_push_constants(cb, self.pipes.dn_pre_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p_pre));
                        dev.cmd_dispatch(cb, 64, n_seqs, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "04_dn_pre_batch");

                        if let Some(st) = staging {
                            let p_spec = DnSpecBatchPc {
                                state_bda: self.pool.dn_states[*deltanet_idx].bda,
                                state_opt_bda: st.dn_states_opt[*deltanet_idx].bda,
                                conv_out_bda: s + self.scratch.conv_out_off,
                                gate_bda: s + self.scratch.gdn_gate_off,
                                qkvz_ba_bda: s + self.scratch.qkvz_ba_off,
                                ssm_norm_bda: *ssm_norm,
                                out_f16_bda: s + self.scratch.gdn_norm_f16_off,
                                slot_ids_bda: h + self.scratch.slot_ids_off,
                                seq_pos_bda: h + self.scratch.seq_pos_off,
                                mode: self.pool.deltanet_mode,
                                layer_salt: (*deltanet_idx as u32).wrapping_mul(0x9E3779B9u32),
                                eps,
                                _pad: 0,
                            };
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.dn_spec_batch.pipeline);
                            dev.cmd_push_constants(cb, self.pipes.dn_spec_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p_spec));
                            dev.cmd_dispatch(cb, 32, n_seqs, 1);
                        } else {
                            let p_step = DnStepBatchPc {
                                state_bda: self.pool.dn_states[*deltanet_idx].bda,
                                conv_out_bda: s + self.scratch.conv_out_off,
                                gate_bda: s + self.scratch.gdn_gate_off,
                                qkvz_ba_bda: s + self.scratch.qkvz_ba_off,
                                ssm_norm_bda: *ssm_norm,
                                out_f16_bda: s + self.scratch.gdn_norm_f16_off,
                                slot_ids_bda: h + self.scratch.slot_ids_off,
                                seq_pos_bda: h + self.scratch.seq_pos_off,
                                mode: self.pool.deltanet_mode,
                                layer_salt: (*deltanet_idx as u32).wrapping_mul(0x9E3779B9u32),
                                eps,
                                _pad: 0,
                            };
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.dn_step_batch.pipeline);
                            dev.cmd_push_constants(cb, self.pipes.dn_step_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p_step));
                            dev.cmd_dispatch(cb, 32, b, 1);
                        }
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "05_dn_state_paged");

                        self.dispatch_wmma_dense(dev, cb, *ssm_out, b, s + self.scratch.gdn_norm_f16_off, s + self.scratch.block_out_off, 0, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "06_dn_out_wmma");
                    }
                    MixerWeights::Qsa { qkv, wo, q_norm, k_norm, qsa_idx } => {
                        self.dispatch_wmma_dense(dev, cb, *qkv, b, s + self.scratch.cur_f16_off, s + self.scratch.qsa_qkv_off, 0, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "07_qsa_qkv_wmma");

                        let kc_bda = self.pool.qsa_k[*qsa_idx].bda;
                        let vc_bda = self.pool.qsa_v[*qsa_idx].bda;

                        let pq0 = QsaBatchPc {
                            qkv_bda: s + self.scratch.qsa_qkv_off,
                            q_norm_bda: *q_norm,
                            k_norm_bda: *k_norm,
                            q_out_bda: s + self.scratch.qsa_qout_off,
                            gate_bda: s + self.scratch.qsa_gate_off,
                            k_cache_bda: kc_bda,
                            v_cache_bda: vc_bda,
                            block_table_bda: self.pool.block_table.bda,
                            slot_ids_bda: h + self.scratch.slot_ids_off,
                            seq_pos_bda: h + self.scratch.seq_pos_off,
                            mode: 0,
                            max_pages_per_seq: (self.pool.max_pages_per_seq as u32) | ((self.pool.kv_int8 as u32) << 31),
                            eps,
                            freq_base,
                        };
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.qsa_batch.pipeline);
                        dev.cmd_push_constants(cb, self.pipes.qsa_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pq0));
                        dev.cmd_dispatch(cb, 18, b, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);

                        let pq1 = QsaBatchPc {
                            qkv_bda: s + self.scratch.qsa_qout_off,
                            q_norm_bda: kc_bda,
                            k_norm_bda: vc_bda,
                            q_out_bda: s + self.scratch.qsa_gate_off,
                            gate_bda: s + self.scratch.qsa_attn_f16_off,
                            k_cache_bda: 0,
                            v_cache_bda: 0,
                            block_table_bda: self.pool.block_table.bda,
                            slot_ids_bda: h + self.scratch.slot_ids_off,
                            seq_pos_bda: h + self.scratch.seq_pos_off,
                            mode: 1,
                            max_pages_per_seq: (self.pool.max_pages_per_seq as u32) | ((self.pool.kv_int8 as u32) << 31),
                            eps,
                            freq_base,
                        };
                        dev.cmd_push_constants(cb, self.pipes.qsa_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pq1));
                        dev.cmd_dispatch(cb, 16, b, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "08_qsa_paged_gqa");

                        self.dispatch_wmma_dense(dev, cb, *wo, b, s + self.scratch.qsa_attn_f16_off, s + self.scratch.block_out_off, 0, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "09_qsa_wo_wmma");
                    }
                }

                // Pre-FFN HC Mix (fuses post-attention combine!)
                self.record_hc_batch_mix(dev, cb, &layer.hc_ffn, b, eps, true);
                on_mark(cb, "02_hc_mix");

                // 1. Batched FP16 WMMA MoE Router (+ zeroes expert_counts[256] in WG(0,0)!)
                let pr = MoeRouterWmmaPc {
                    w_router_f16_bda: layer.moe.router_f16,
                    x_f16_bda: s + self.scratch.cur_f16_off,
                    logits_bda: s + self.scratch.router_logits_off,
                    exp_counts_bda: s + self.scratch.exp_counts_off,
                    m: b,
                    _pad: 0,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.moe_router_wmma.pipeline);
                dev.cmd_push_constants(cb, self.pipes.moe_router_wmma.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pr));
                dev.cmd_dispatch(cb, 4, (b + 63) / 64, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);

                // 2. GPU Top-8 + Shared Gate + Counting Sort + Indirect MGroupDesc Generator!
                let ps0 = MoeSortPc {
                    a_bda: s + self.scratch.router_logits_off,
                    b_bda: layer.moe.shexp_gate_f16,
                    c_bda: s + self.scratch.cur_f16_off,
                    d_bda: s + self.scratch.topk_ids_off,
                    e_bda: s + self.scratch.topk_w_off,
                    f_bda: s + self.scratch.shared_gate_off,
                    g_bda: s + self.scratch.exp_counts_off,
                    mode: 0,
                    batch: b,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.moe_sort.pipeline);
                dev.cmd_push_constants(cb, self.pipes.moe_sort.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&ps0));
                dev.cmd_dispatch(cb, b, 1, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);

                let ps1 = MoeSortPc {
                    a_bda: s + self.scratch.exp_counts_off,
                    b_bda: s + self.scratch.exp_write_ptr_off,
                    c_bda: s + self.scratch.m_groups_off,
                    d_bda: s + self.scratch.indirect_off,
                    e_bda: 0, f_bda: 0, g_bda: 0,
                    mode: 1,
                    batch: b,
                };
                dev.cmd_push_constants(cb, self.pipes.moe_sort.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&ps1));
                dev.cmd_dispatch(cb, 1, 1, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);

                let ps2 = MoeSortPc {
                    a_bda: s + self.scratch.topk_ids_off,
                    b_bda: s + self.scratch.exp_write_ptr_off,
                    c_bda: s + self.scratch.sorted_tok_off,
                    d_bda: s + self.scratch.tok_to_sorted_off,
                    e_bda: 0, f_bda: 0, g_bda: 0,
                    mode: 2,
                    batch: b,
                };
                dev.cmd_push_constants(cb, self.pipes.moe_sort.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&ps2));
                dev.cmd_dispatch(cb, (b * 8 + 255) / 256, 1, 1);
                GpuProfiler::insert_compute_to_indirect_barrier(dev, cb);
                on_mark(cb, "10_moe_route_sort");

                // 3. Fused 256+1 Expert Grouped Interleaved Gate + Up + SwiGLU WMMA (Indirect!)
                let pgu = MoeGuWmmaPc {
                    gu_exps_q_bda: layer.moe.gu_exps.q_bda,
                    gu_exps_s_bda: layer.moe.gu_exps.s_bda,
                    gu_sh_q_bda: layer.moe.gu_shexp.q_bda,
                    gu_sh_s_bda: layer.moe.gu_shexp.s_bda,
                    x_f16_bda: s + self.scratch.cur_f16_off,
                    mid_f16_bda: s + self.scratch.moe_mid_f16_off,
                    sorted_tok_bda: s + self.scratch.sorted_tok_off,
                    m_groups_bda: s + self.scratch.m_groups_off,
                    batch: b,
                    n: 512,
                    k: 2048,
                    _pad: 0,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.moe_gu_wmma.pipeline);
                dev.cmd_push_constants(cb, self.pipes.moe_gu_wmma.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pgu));
                dev.cmd_dispatch_indirect(cb, self.scratch.buf.buffer, self.scratch.indirect_off);
                GpuProfiler::insert_compute_to_indirect_barrier(dev, cb);
                on_mark(cb, "11_moe_gu_wmma");

                // 4. 256+1 Expert Grouped Down WMMA -> FP16 (Indirect!)
                let pdn = MoeDownWmmaPc {
                    down_exps_q_bda: layer.moe.down_exps.q_bda,
                    down_exps_s_bda: layer.moe.down_exps.s_bda,
                    down_sh_q_bda: layer.moe.down_shexp.q_bda,
                    down_sh_s_bda: layer.moe.down_shexp.s_bda,
                    mid_f16_bda: s + self.scratch.moe_mid_f16_off,
                    out_f32_bda: s + self.scratch.moe_out_f16_off,
                    m_groups_bda: s + self.scratch.m_groups_off,
                    n: 2048,
                    k: 512,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.moe_down_wmma.pipeline);
                dev.cmd_push_constants(cb, self.pipes.moe_down_wmma.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pdn));
                dev.cmd_dispatch_indirect(cb, self.scratch.buf.buffer, self.scratch.indirect_off + 12);
                GpuProfiler::insert_compute_barrier(dev, cb);
                on_mark(cb, "12_moe_down_wmma");

                // 5. 128-bit FP16 Atomic-Free Deterministic Weighted Combine -> block_out[B, 2048]
                let pcomb = MoeCombinePc {
                    sorted_out_bda: s + self.scratch.moe_out_f16_off,
                    tok_to_sorted_bda: s + self.scratch.tok_to_sorted_off,
                    topk_w_bda: s + self.scratch.topk_w_off,
                    shared_gate_bda: s + self.scratch.shared_gate_off,
                    block_out_bda: s + self.scratch.block_out_off,
                    batch: b,
                    _pad: 0,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.moe_combine.pipeline);
                dev.cmd_push_constants(cb, self.pipes.moe_combine.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pcomb));
                dev.cmd_dispatch(cb, 1, b, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);
                on_mark(cb, "13_moe_combine");

                if il + 1 == engine.cfg.ple_layer {
                    let pc_comb = HcBatchPc {
                        a_bda: s + self.scratch.res_hc_off,
                        b_bda: 0,
                        c_bda: 0,
                        d_bda: s + self.scratch.block_out_off,
                        e_bda: s + self.scratch.inject_f32_off,
                        mode: 4,
                        n: 8192,
                        eps,
                        _pad: 0,
                    };
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.hc_batch.pipeline);
                    dev.cmd_push_constants(cb, self.pipes.hc_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc_comb));
                    dev.cmd_dispatch(cb, 8, b, 1);
                    GpuProfiler::insert_compute_barrier(dev, cb);
                    pending_combine = false;
                } else {
                    pending_combine = true;
                }
            }

            if compute_logits {
                self.record_hc_batch_mix(dev, cb, &engine.output_hc, b, eps, pending_combine);
                on_mark(cb, "02_hc_mix");

                // Fused LM-Head WMMA + Tile-Argmax (+ optional per-seq GPU Gumbel-Max temperature sampling!)
                let sample_bda = if use_gumbel { h + self.scratch.sample_cfg_off } else { 0 };
                self.dispatch_wmma_dense_ext(
                    dev,
                    cb,
                    engine.output_head,
                    b,
                    s + self.scratch.cur_f16_off,
                    s + self.scratch.lm_part_val_off,
                    s + self.scratch.lm_part_idx_off,
                    sample_bda,
                    2,
                );
                GpuProfiler::insert_compute_barrier(dev, cb);

                let pa = ArgmaxBatchPc {
                    part_val_bda: s + self.scratch.lm_part_val_off,
                    part_idx_bda: s + self.scratch.lm_part_idx_off,
                    out_ids_bda: h + self.scratch.out_ids_off,
                    num_n_blocks: (engine.cfg.vocab_size as u32 + 63) / 64,
                    _pad: 0,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.argmax_batch.pipeline);
                dev.cmd_push_constants(cb, self.pipes.argmax_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pa));
                dev.cmd_dispatch(cb, b, 1, 1);
                on_mark(cb, "14_lm_head_argmax");
            }
        }
    }

    fn record_chunked_prefill_graph(
        &self,
        engine: &Qwen4Engine,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        slot_id: u32,
        start_pos: u32,
        chunk_len: u32,
        compute_last_logit: bool,
        use_gumbel: bool,
        mtp: Option<&MtpLayerWeights>,
        mtp_count: u32,
        mut on_mark: impl FnMut(vk::CommandBuffer, &'static str),
    ) {
        let s = self.scratch.buf.bda;
        let h = self.scratch.host_buf.bda;
        let eps = engine.cfg.rms_eps;
        let freq_base = engine.cfg.rope_freq_base;
        let t = chunk_len;

        unsafe {
            let pc_init = HcBatchPc {
                a_bda: h + self.scratch.emb_f32_off,
                b_bda: s + self.scratch.res_hc_off,
                c_bda: h + self.scratch.ple_emb_f32_off,
                d_bda: s + self.scratch.ple_emb_f16_off,
                e_bda: 0,
                mode: 3,
                n: 8192,
                eps,
                _pad: 0,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.hc_batch.pipeline);
            dev.cmd_push_constants(cb, self.pipes.hc_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc_init));
            dev.cmd_dispatch(cb, 8, t, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            let mut pending_combine = false;

            for (il, layer) in engine.layers.iter().enumerate() {
                if let Some(ple) = &layer.ple {
                    self.dispatch_wmma_dense(dev, cb, ple.key, t, s + self.scratch.ple_emb_f16_off, s + self.scratch.ple_key_off, 0, 0);
                    self.dispatch_wmma_dense(dev, cb, ple.value, t, s + self.scratch.ple_emb_f16_off, s + self.scratch.ple_val_off, 0, 0);
                    GpuProfiler::insert_compute_barrier(dev, cb);

                    let p0 = PleBatchPc {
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
                    dev.cmd_push_constants(cb, self.pipes.ple_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p0));
                    dev.cmd_dispatch(cb, 4, t, 1);
                    GpuProfiler::insert_compute_barrier(dev, cb);

                    // Causal PLE Conv1D across T tokens of `slot_id` (kept in registers!)
                    let pp0 = PrefillOpsPc {
                        a_bda: s + self.scratch.res_hc_off,
                        b_bda: ple.conv1d_f16,
                        c_bda: self.pool.ple_conv.bda,
                        d_bda: s + self.scratch.ple_gated_off,
                        e_bda: s + self.scratch.ple_norm_off,
                        f_bda: 0,
                        g_bda: 0,
                        mode: 0,
                        slot_id,
                        chunk_len: t,
                        dn_mode: 0,
                        seed_base: 0,
                        eps,
                    };
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.prefill_ops.pipeline);
                    dev.cmd_push_constants(cb, self.pipes.prefill_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pp0));
                    dev.cmd_dispatch(cb, 64, 1, 1);
                    GpuProfiler::insert_compute_barrier(dev, cb);
                }

                    self.record_hc_batch_mix(dev, cb, &layer.hc_attn, t, eps, pending_combine);
                on_mark(cb, "01_hc_mix");

                match &layer.mixer {
                    MixerWeights::DeltaNet {
                        qkvz_ba, conv1d, dt_bias, ssm_a, ssm_norm, ssm_out, deltanet_idx,
                    } => {
                        self.dispatch_wmma_dense(dev, cb, *qkvz_ba, t, s + self.scratch.cur_f16_off, s + self.scratch.qkvz_ba_off, 0, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "02_dn_qkvz");

                        // Mode 1: Tiled-32 Parallel DeltaNet Causal Conv1D + SiLU + L2-Norm + Alpha/Beta!
                        let pp1 = PrefillOpsPc {
                            a_bda: s + self.scratch.qkvz_ba_off,
                            b_bda: *conv1d,
                            c_bda: self.pool.dn_convs[*deltanet_idx].bda,
                            d_bda: s + self.scratch.conv_out_off,
                            e_bda: *dt_bias,
                            f_bda: *ssm_a,
                            g_bda: s + self.scratch.gdn_gate_off,
                            mode: 1,
                            slot_id,
                            chunk_len: t,
                            dn_mode: 0,
                            seed_base: 0,
                            eps,
                        };
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.prefill_ops.pipeline);
                        dev.cmd_push_constants(cb, self.pipes.prefill_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pp1));
                        dev.cmd_dispatch(cb, 64, (t + 31) / 32, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "03_dn_conv");

                        // Mode 4: Race-free commit of final 3-token Conv1D history (runs in parallel with WY/Roll!)
                        let pp4 = PrefillOpsPc { mode: 4, ..pp1 };
                        dev.cmd_push_constants(cb, self.pipes.prefill_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pp4));
                        dev.cmd_dispatch(cb, 64, 1, 1);

                        if t >= 32 {
                            // Chunkwise Parallel WY Gated DeltaNet with 16x16x16 FP16 WMMA!
                            // Aliases contiguous moe_mid_f16 + moe_out_f16 (46 KB*B > 35 KB*T -> zero extra VRAM!)
                            let num_chunks = (t + 31) / 32;
                            let nc = num_chunks as u64;
                            let wy_base = s + self.scratch.moe_mid_f16_off;
                            let mat_bytes = nc * 32 * 32 * 128 * 2; // 262,144 B per chunk
                            let m_bytes = nc * 32 * 32 * 32 * 2;    //  65,536 B per chunk
                            let w_bda = wy_base;
                            let u_bda = w_bda + mat_bytes;
                            let qt_bda = u_bda + mat_bytes;
                            let kt_bda = qt_bda + mat_bytes;
                            let m_bda = kt_bda + mat_bytes;
                            let decay_bda = m_bda + m_bytes;

                            let pw0 = DnWyPrepPc {
                                conv_out_bda: s + self.scratch.conv_out_off,
                                gate_bda: s + self.scratch.gdn_gate_off,
                                w_f16_bda: w_bda,
                                u_f16_bda: u_bda,
                                qt_f16_bda: qt_bda,
                                kt_f16_bda: kt_bda,
                                m_f16_bda: m_bda,
                                decay_bda,
                                chunk_len: t,
                                num_chunks,
                            };
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.dn_wy_prep.pipeline);
                            dev.cmd_push_constants(cb, self.pipes.dn_wy_prep.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pw0));
                            dev.cmd_dispatch(cb, 32, num_chunks, 1);
                            GpuProfiler::insert_compute_barrier(dev, cb);

                            let pw1 = DnWyRollPc {
                                state_bda: self.pool.dn_states[*deltanet_idx].bda,
                                w_f16_bda: w_bda,
                                u_f16_bda: u_bda,
                                qt_f16_bda: qt_bda,
                                kt_f16_bda: kt_bda,
                                m_f16_bda: m_bda,
                                decay_bda,
                                raw_out_bda: s + self.scratch.qsa_qout_off,
                                slot_id,
                                chunk_len: t,
                                num_chunks,
                                seed_base: (start_pos + t) ^ ((*deltanet_idx as u32).wrapping_mul(0x9E3779B9u32)),
                            };
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.dn_wy_roll.pipeline);
                            dev.cmd_push_constants(cb, self.pipes.dn_wy_roll.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pw1));
                            dev.cmd_dispatch(cb, 32, 4, 1);
                            GpuProfiler::insert_compute_barrier(dev, cb);
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.prefill_ops.pipeline);
                        } else {
                            // Mode 2: In-Register DeltaNet State Roll for tiny chunks (T < 32)
                            let pp2 = PrefillOpsPc {
                                a_bda: self.pool.dn_states[*deltanet_idx].bda,
                                b_bda: s + self.scratch.conv_out_off,
                                c_bda: s + self.scratch.gdn_gate_off,
                                d_bda: s + self.scratch.qsa_qout_off,
                                e_bda: 0,
                                f_bda: 0,
                                g_bda: 0,
                                mode: 2,
                                slot_id,
                                chunk_len: t,
                                dn_mode: self.pool.deltanet_mode,
                                seed_base: (start_pos + t) ^ ((*deltanet_idx as u32).wrapping_mul(0x9E3779B9u32)),
                                eps,
                            };
                            dev.cmd_push_constants(cb, self.pipes.prefill_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pp2));
                            dev.cmd_dispatch(cb, 32, 4, 1);
                            GpuProfiler::insert_compute_barrier(dev, cb);
                        }
                        on_mark(cb, "04_dn_roll");

                        // Mode 3: Gated RMSNorm * sigmoid(z) -> gdn_norm_f16[T, 4096]
                        let pp3 = PrefillOpsPc {
                            a_bda: s + self.scratch.qsa_qout_off,
                            b_bda: *ssm_norm,
                            c_bda: s + self.scratch.qkvz_ba_off,
                            d_bda: s + self.scratch.gdn_norm_f16_off,
                            e_bda: 0,
                            f_bda: 0,
                            g_bda: 0,
                            mode: 3,
                            slot_id,
                            chunk_len: t,
                            dn_mode: 0,
                            seed_base: 0,
                            eps,
                        };
                        dev.cmd_push_constants(cb, self.pipes.prefill_ops.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pp3));
                        dev.cmd_dispatch(cb, 32, t, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "05_dn_norm");

                        self.dispatch_wmma_dense(dev, cb, *ssm_out, t, s + self.scratch.gdn_norm_f16_off, s + self.scratch.block_out_off, 0, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "06_dn_out");
                    }
                    MixerWeights::Qsa { qkv, wo, q_norm, k_norm, qsa_idx } => {
                        self.dispatch_wmma_dense(dev, cb, *qkv, t, s + self.scratch.cur_f16_off, s + self.scratch.qsa_qkv_off, 0, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "07_qsa_qkv");

                        let kc_bda = self.pool.qsa_k[*qsa_idx].bda;
                        let vc_bda = self.pool.qsa_v[*qsa_idx].bda;
                        let packed_mp = (self.pool.max_pages_per_seq as u32) | ((self.pool.kv_int8 as u32) << 31);
                        let pq0 = QsaBatchPc {
                            qkv_bda: s + self.scratch.qsa_qkv_off,
                            q_norm_bda: *q_norm,
                            k_norm_bda: *k_norm,
                            q_out_bda: s + self.scratch.qsa_qout_off,
                            gate_bda: s + self.scratch.qsa_gate_off,
                            k_cache_bda: kc_bda,
                            v_cache_bda: vc_bda,
                            block_table_bda: self.pool.block_table.bda,
                            slot_ids_bda: h + self.scratch.slot_ids_off,
                            seq_pos_bda: h + self.scratch.seq_pos_off,
                            mode: 0,
                            max_pages_per_seq: packed_mp,
                            eps,
                            freq_base,
                        };
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.qsa_batch.pipeline);
                        dev.cmd_push_constants(cb, self.pipes.qsa_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pq0));
                        dev.cmd_dispatch(cb, 18, t, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);

                        if t >= 16 {
                            // Tiled 8-Wave32 WMMA FlashAttention-2 Prefill (25.2 KiB LDS, FP16/INT8 KV + FP16 gate!)
                            let pqw = QsaPrefillWmmaPc {
                                q_out_bda: s + self.scratch.qsa_qout_off,
                                k_cache_bda: kc_bda,
                                v_cache_bda: vc_bda,
                                gate_bda: s + self.scratch.qsa_gate_off,
                                attn_out_f16_bda: s + self.scratch.qsa_attn_f16_off,
                                block_table_bda: self.pool.block_table.bda,
                                slot_id,
                                start_pos,
                                chunk_len: t,
                                max_pages_per_seq: packed_mp,
                            };
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.qsa_prefill_wmma.pipeline);
                            dev.cmd_push_constants(cb, self.pipes.qsa_prefill_wmma.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pqw));
                            dev.cmd_dispatch(cb, 16, (t + 15) / 16, 1);
                            GpuProfiler::insert_compute_barrier(dev, cb);
                        } else {
                            let pq1 = QsaBatchPc {
                                qkv_bda: s + self.scratch.qsa_qout_off,
                                q_norm_bda: kc_bda,
                                k_norm_bda: vc_bda,
                                q_out_bda: s + self.scratch.qsa_gate_off,
                                gate_bda: s + self.scratch.qsa_attn_f16_off,
                                k_cache_bda: 0,
                                v_cache_bda: 0,
                                block_table_bda: self.pool.block_table.bda,
                                slot_ids_bda: h + self.scratch.slot_ids_off,
                                seq_pos_bda: h + self.scratch.seq_pos_off,
                                mode: 1,
                                max_pages_per_seq: packed_mp,
                                eps,
                                freq_base,
                            };
                            dev.cmd_push_constants(cb, self.pipes.qsa_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pq1));
                            dev.cmd_dispatch(cb, 16, t, 1);
                            GpuProfiler::insert_compute_barrier(dev, cb);
                        }
                        on_mark(cb, "08_qsa_attn");

                        self.dispatch_wmma_dense(dev, cb, *wo, t, s + self.scratch.qsa_attn_f16_off, s + self.scratch.block_out_off, 0, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                        on_mark(cb, "09_qsa_wo");
                    }
                }

                self.record_hc_batch_mix(dev, cb, &layer.hc_ffn, t, eps, true);
                on_mark(cb, "01_hc_mix");

                let pr = MoeRouterWmmaPc {
                    w_router_f16_bda: layer.moe.router_f16,
                    x_f16_bda: s + self.scratch.cur_f16_off,
                    logits_bda: s + self.scratch.router_logits_off,
                    exp_counts_bda: s + self.scratch.exp_counts_off,
                    m: t,
                    _pad: 0,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.moe_router_wmma.pipeline);
                dev.cmd_push_constants(cb, self.pipes.moe_router_wmma.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pr));
                dev.cmd_dispatch(cb, 4, (t + 63) / 64, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);

                let ps0 = MoeSortPc {
                    a_bda: s + self.scratch.router_logits_off,
                    b_bda: layer.moe.shexp_gate_f16,
                    c_bda: s + self.scratch.cur_f16_off,
                    d_bda: s + self.scratch.topk_ids_off,
                    e_bda: s + self.scratch.topk_w_off,
                    f_bda: s + self.scratch.shared_gate_off,
                    g_bda: s + self.scratch.exp_counts_off,
                    mode: 0,
                    batch: t,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.moe_sort.pipeline);
                dev.cmd_push_constants(cb, self.pipes.moe_sort.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&ps0));
                dev.cmd_dispatch(cb, t, 1, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);

                let ps1 = MoeSortPc {
                    a_bda: s + self.scratch.exp_counts_off,
                    b_bda: s + self.scratch.exp_write_ptr_off,
                    c_bda: s + self.scratch.m_groups_off,
                    d_bda: s + self.scratch.indirect_off,
                    e_bda: 0, f_bda: 0, g_bda: 0,
                    mode: 1,
                    batch: t,
                };
                dev.cmd_push_constants(cb, self.pipes.moe_sort.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&ps1));
                dev.cmd_dispatch(cb, 1, 1, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);

                let ps2 = MoeSortPc {
                    a_bda: s + self.scratch.topk_ids_off,
                    b_bda: s + self.scratch.exp_write_ptr_off,
                    c_bda: s + self.scratch.sorted_tok_off,
                    d_bda: s + self.scratch.tok_to_sorted_off,
                    e_bda: 0, f_bda: 0, g_bda: 0,
                    mode: 2,
                    batch: t,
                };
                dev.cmd_push_constants(cb, self.pipes.moe_sort.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&ps2));
                dev.cmd_dispatch(cb, (t * 8 + 255) / 256, 1, 1);
                GpuProfiler::insert_compute_to_indirect_barrier(dev, cb);

                let pgu = MoeGuWmmaPc {
                    gu_exps_q_bda: layer.moe.gu_exps.q_bda,
                    gu_exps_s_bda: layer.moe.gu_exps.s_bda,
                    gu_sh_q_bda: layer.moe.gu_shexp.q_bda,
                    gu_sh_s_bda: layer.moe.gu_shexp.s_bda,
                    x_f16_bda: s + self.scratch.cur_f16_off,
                    mid_f16_bda: s + self.scratch.moe_mid_f16_off,
                    sorted_tok_bda: s + self.scratch.sorted_tok_off,
                    m_groups_bda: s + self.scratch.m_groups_off,
                    batch: t,
                    n: 512,
                    k: 2048,
                    _pad: 0,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.moe_gu_wmma.pipeline);
                dev.cmd_push_constants(cb, self.pipes.moe_gu_wmma.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pgu));
                dev.cmd_dispatch_indirect(cb, self.scratch.buf.buffer, self.scratch.indirect_off);
                GpuProfiler::insert_compute_to_indirect_barrier(dev, cb);

                let pdn = MoeDownWmmaPc {
                    down_exps_q_bda: layer.moe.down_exps.q_bda,
                    down_exps_s_bda: layer.moe.down_exps.s_bda,
                    down_sh_q_bda: layer.moe.down_shexp.q_bda,
                    down_sh_s_bda: layer.moe.down_shexp.s_bda,
                    mid_f16_bda: s + self.scratch.moe_mid_f16_off,
                    out_f32_bda: s + self.scratch.moe_out_f16_off,
                    m_groups_bda: s + self.scratch.m_groups_off,
                    n: 2048,
                    k: 512,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.moe_down_wmma.pipeline);
                dev.cmd_push_constants(cb, self.pipes.moe_down_wmma.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pdn));
                dev.cmd_dispatch_indirect(cb, self.scratch.buf.buffer, self.scratch.indirect_off + 12);
                GpuProfiler::insert_compute_barrier(dev, cb);

                let pcomb = MoeCombinePc {
                    sorted_out_bda: s + self.scratch.moe_out_f16_off,
                    tok_to_sorted_bda: s + self.scratch.tok_to_sorted_off,
                    topk_w_bda: s + self.scratch.topk_w_off,
                    shared_gate_bda: s + self.scratch.shared_gate_off,
                    block_out_bda: s + self.scratch.block_out_off,
                    batch: t,
                    _pad: 0,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.moe_combine.pipeline);
                dev.cmd_push_constants(cb, self.pipes.moe_combine.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pcomb));
                dev.cmd_dispatch(cb, 1, t, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);
                on_mark(cb, "10_moe_all");

                if il + 1 == engine.cfg.ple_layer {
                    let pc_comb = HcBatchPc {
                        a_bda: s + self.scratch.res_hc_off,
                        b_bda: 0,
                        c_bda: 0,
                        d_bda: s + self.scratch.block_out_off,
                        e_bda: s + self.scratch.inject_f32_off,
                        mode: 4,
                        n: 8192,
                        eps,
                        _pad: 0,
                    };
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.hc_batch.pipeline);
                    dev.cmd_push_constants(cb, self.pipes.hc_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc_comb));
                    dev.cmd_dispatch(cb, 8, t, 1);
                    GpuProfiler::insert_compute_barrier(dev, cb);
                    pending_combine = false;
                } else {
                    pending_combine = true;
                }
            }

            // Always fold blk.39 MoE combine into res_hc[0..T] so we can snapshot last_res_hc
            // AND feed exact post-blk.39 res_hc[0..mtp_count] directly into blk.40 MTP KV prefill!
            if pending_combine {
                let pc_comb = HcBatchPc {
                    a_bda: s + self.scratch.res_hc_off,
                    b_bda: 0,
                    c_bda: 0,
                    d_bda: s + self.scratch.block_out_off,
                    e_bda: s + self.scratch.inject_f32_off,
                    mode: 4,
                    n: 8192,
                    eps,
                    _pad: 0,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.hc_batch.pipeline);
                dev.cmd_push_constants(cb, self.pipes.hc_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc_comb));
                dev.cmd_dispatch(cb, 8, t, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);
            }

            // Snapshot final token's trunk res_hc[T - 1] (32 KiB) into pool.last_res_hc[slot_id]
            // (used by both PrefixStateCache checkpoints and final-token blk.40 MTP priming!)
            let last = (t - 1) as u64;
            dev.cmd_copy_buffer(
                cb,
                self.scratch.buf.buffer,
                self.pool.last_res_hc.buffer,
                &[vk::BufferCopy {
                    src_offset: self.scratch.res_hc_off + last * 8192 * 4,
                    dst_offset: (slot_id as u64) * 8192 * 4,
                    size: 8192 * 4,
                }],
            );

            // Fused KV-Only blk.40 MTP Prefill right in the SAME CB (~1.8 ms/512 tok = 0.5% overhead!):
            // Skips QSA attention/Wo/FFN/MoE/LM-head — ONLY populates pool.mtp_k/v[start_pos..start_pos+mtp_count]!
            if let (Some(mtp_w), Some(mtp_k), Some(mtp_v)) = (mtp, self.pool.mtp_k.as_ref(), self.pool.mtp_v.as_ref()) {
                if mtp_count > 0 {
                    self.record_mtp_kv_only_cb(
                        engine,
                        mtp_w,
                        mtp_k.bda,
                        mtp_v.bda,
                        dev,
                        cb,
                        mtp_count,
                        s + self.scratch.res_hc_off,
                    );
                    on_mark(cb, "11_mtp_kv_pf");
                }
            }

            if compute_last_logit {
                // Only compute output_hc + LM head + argmax/Gumbel on the LAST token (index t - 1)!
                let p = &self.pipes.hc_batch;
                let pc0 = HcBatchPc {
                    a_bda: s + self.scratch.res_hc_off + last * 8192 * 4,
                    b_bda: engine.output_hc.norm_bda,
                    c_bda: s + self.scratch.xn_f16_off,
                    d_bda: 0,
                    e_bda: 0,
                    mode: 0,
                    n: 2048,
                    eps,
                    _pad: 0,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
                dev.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc0));
                dev.cmd_dispatch(cb, 4, 1, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);

                self.dispatch_wmma_dense(dev, cb, engine.output_hc.down_inject, 1, s + self.scratch.xn_f16_off, s + self.scratch.lo_f16_off, s + self.scratch.inject_f32_off, 3);
                GpuProfiler::insert_compute_barrier(dev, cb);

                let pc_up = HcUpMixWmmaPc {
                    up_q_bda: engine.output_hc.up.q_bda,
                    up_s_bda: engine.output_hc.up.s_bda,
                    lo_f16_bda: s + self.scratch.lo_f16_off,
                    xn_f16_bda: s + self.scratch.xn_f16_off,
                    cur_f16_bda: s + self.scratch.cur_f16_off,
                    m: 1,
                    k: engine.output_hc.up.k,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.hc_up_mix_wmma.pipeline);
                dev.cmd_push_constants(cb, self.pipes.hc_up_mix_wmma.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc_up));
                dev.cmd_dispatch(cb, 64, 1, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);

                self.dispatch_wmma_dense_ext(
                    dev,
                    cb,
                    engine.output_head,
                    1,
                    s + self.scratch.cur_f16_off,
                    s + self.scratch.lm_part_val_off,
                    s + self.scratch.lm_part_idx_off,
                    if use_gumbel { h + self.scratch.sample_cfg_off } else { 0 },
                    2,
                );
                GpuProfiler::insert_compute_barrier(dev, cb);

                let pa = ArgmaxBatchPc {
                    part_val_bda: s + self.scratch.lm_part_val_off,
                    part_idx_bda: s + self.scratch.lm_part_idx_off,
                    out_ids_bda: h + self.scratch.out_ids_off,
                    num_n_blocks: (engine.cfg.vocab_size as u32 + 63) / 64,
                    _pad: 0,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.argmax_batch.pipeline);
                dev.cmd_push_constants(cb, self.pipes.argmax_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pa));
                dev.cmd_dispatch(cb, 1, 1, 1);
            }
        }
    }

    /// KV-only `blk.40` MTP prefill step (`enorm/hnorm -> eh_proj -> hc_attn -> qkv -> qsa_batch mode 0`)
    /// writing directly into `PagedStatePool`'s paged `mtp_k` / `mtp_v` buffers!
    fn record_mtp_kv_only_cb(
        &self,
        engine: &Qwen4Engine,
        mtp: &MtpLayerWeights,
        mtp_k_bda: u64,
        mtp_v_bda: u64,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        count: u32,
        h_src_bda: u64,
    ) {
        let s = self.scratch.buf.bda;
        let h = self.scratch.host_buf.bda;
        let eps = engine.cfg.rms_eps;
        let freq_base = engine.cfg.rope_freq_base;
        let eh_in_f16_bda = s + self.scratch.conv_out_off;     // b*32,768 B (exact fit; conv_out is dead after trunk!)
        let mtp_res_hc_bda = s + self.scratch.moe_out_f16_off; // b*36,864 B >= b*32,768 B!

        unsafe {
            // 1. Mode 5: [enorm(mtp_emb) ; hnorm(h_src)] -> eh_in_f16[count*4, 4096]
            let p5 = HcBatchPc {
                a_bda: h + self.scratch.mtp_emb_f32_off,
                b_bda: h_src_bda,
                c_bda: mtp.enorm,
                d_bda: mtp.hnorm,
                e_bda: eh_in_f16_bda,
                mode: 5,
                n: 2048,
                eps,
                _pad: 0,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.hc_batch.pipeline);
            dev.cmd_push_constants(cb, self.pipes.hc_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p5));
            dev.cmd_dispatch(cb, 4, count, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            // 2. eh_proj [4096 -> 2048] across 4*count rows -> mtp_res_hc[count, 8192] F32
            self.dispatch_wmma_dense(dev, cb, mtp.eh_proj, count * 4, eh_in_f16_bda, mtp_res_hc_bda, 0, 0);
            GpuProfiler::insert_compute_barrier(dev, cb);

            // 3. hc_attn mix on mtp_res_hc -> cur_f16[count, 2048] (ultra-fused hc_up_mix_wmma!)
            let pc0 = HcBatchPc {
                a_bda: mtp_res_hc_bda,
                b_bda: mtp.hc_attn.norm_bda,
                c_bda: s + self.scratch.xn_f16_off,
                d_bda: 0,
                e_bda: 0,
                mode: 0,
                n: 2048,
                eps,
                _pad: 0,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.hc_batch.pipeline);
            dev.cmd_push_constants(cb, self.pipes.hc_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc0));
            dev.cmd_dispatch(cb, 4, count, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            self.dispatch_wmma_dense(dev, cb, mtp.hc_attn.down_inject, count, s + self.scratch.xn_f16_off, s + self.scratch.lo_f16_off, s + self.scratch.inject_f32_off, 3);
            GpuProfiler::insert_compute_barrier(dev, cb);

            let pc_up = HcUpMixWmmaPc {
                up_q_bda: mtp.hc_attn.up.q_bda,
                up_s_bda: mtp.hc_attn.up.s_bda,
                lo_f16_bda: s + self.scratch.lo_f16_off,
                xn_f16_bda: s + self.scratch.xn_f16_off,
                cur_f16_bda: s + self.scratch.cur_f16_off,
                m: count,
                k: mtp.hc_attn.up.k,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.hc_up_mix_wmma.pipeline);
            dev.cmd_push_constants(cb, self.pipes.hc_up_mix_wmma.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc_up));
            dev.cmd_dispatch(cb, 64, (count + 63) / 64, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            // 4. mtp.qkv (FP16 output!) -> qsa_batch mode 0 (RoPE + write paged mtp_k / mtp_v!)
            self.dispatch_wmma_dense(dev, cb, mtp.qkv, count, s + self.scratch.cur_f16_off, s + self.scratch.qsa_qkv_off, 0, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            let pq0 = QsaBatchPc {
                qkv_bda: s + self.scratch.qsa_qkv_off,
                q_norm_bda: mtp.q_norm,
                k_norm_bda: mtp.k_norm,
                q_out_bda: s + self.scratch.qsa_qout_off,
                gate_bda: s + self.scratch.qsa_gate_off,
                k_cache_bda: mtp_k_bda,
                v_cache_bda: mtp_v_bda,
                block_table_bda: self.pool.block_table.bda,
                slot_ids_bda: h + self.scratch.slot_ids_off,
                seq_pos_bda: h + self.scratch.seq_pos_off,
                mode: 0,
                max_pages_per_seq: (self.pool.max_pages_per_seq as u32) | ((self.pool.kv_int8 as u32) << 31),
                eps,
                freq_base,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.qsa_batch.pipeline);
            dev.cmd_push_constants(cb, self.pipes.qsa_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pq0));
            dev.cmd_dispatch(cb, 18, count, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);
        }
    }

    /// Single-token `blk.40` MTP KV boundary fixup right after a Prefix State Cache hit of length `P`:
    /// overwrites ONLY `pool.mtp_k/v[P - 1]` (inside the slot's private CoW last page) using
    /// `(pool.last_res_hc[slot_id], next_tok = prompt[P])` (~0.15 ms)!
    pub(crate) fn prime_mtp_kv_single(
        &mut self,
        engine: &Qwen4Engine,
        mtp: &MtpLayerWeights,
        ctx: &VkContext,
        prof: &GpuProfiler,
        slot_id: u32,
        pos: u32,
        next_tok: u32,
    ) -> Result<f64> {
        let (Some(mtp_k), Some(mtp_v)) = (self.pool.mtp_k.as_ref(), self.pool.mtp_v.as_ref()) else {
            return Ok(0.0);
        };
        let mtp_k_bda = mtp_k.bda;
        let mtp_v_bda = mtp_v.bda;
        let last_h_bda = self.pool.last_res_hc_bda(slot_id);

        let base = self.scratch.host_buf.as_bytes_mut();
        bytemuck::cast_slice_mut::<u8, u32>(
            &mut base[self.scratch.slot_ids_off as usize..self.scratch.slot_ids_off as usize + 4],
        )[0] = slot_id;
        bytemuck::cast_slice_mut::<u8, u32>(
            &mut base[self.scratch.seq_pos_off as usize..self.scratch.seq_pos_off as usize + 4],
        )[0] = pos;
        let row_bytes = engine.gguf.tensor_row_bytes(&engine.tok_embd_info, next_tok as usize)?;
        let emb_dst = bytemuck::cast_slice_mut::<u8, f32>(
            &mut base[self.scratch.mtp_emb_f32_off as usize..self.scratch.mtp_emb_f32_off as usize + 2048 * 4],
        );
        dequantize_row_to_f32(engine.tok_embd_info.ggml_type, row_bytes, emb_dst)?;

        prof.record_and_run_timed(ctx, |dev, cb| {
            self.record_mtp_kv_only_cb(engine, mtp, mtp_k_bda, mtp_v_bda, dev, cb, 1, last_h_bda);
        })
    }

    /// Full batched `blk.40` Native MTP layer (`enorm/hnorm -> eh_proj -> hc_attn -> QSA Paged KV+GQA -> wo -> hc_ffn -> MoE -> hc_head -> LM head -> argmax`)
    /// updating `pool.mtp_k/v` AND outputting `out_ids[0..count]` in ONE GPU pass!
    fn record_mtp_full_batch_cb(
        &self,
        engine: &Qwen4Engine,
        mtp: &MtpLayerWeights,
        mtp_k_bda: u64,
        mtp_v_bda: u64,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        count: u32,
        h_src_bda: u64,
    ) {
        let s = self.scratch.buf.bda;
        let h = self.scratch.host_buf.bda;
        let eps = engine.cfg.rms_eps;
        let freq_base = engine.cfg.rope_freq_base;
        let eh_in_f16_bda = s + self.scratch.moe_out_f16_off; // b*36,864 B >= b*32,768 B; dead before MoE!
        let packed_mp = (self.pool.max_pages_per_seq as u32) | ((self.pool.kv_int8 as u32) << 31);

        unsafe {
            // 1. Mode 5: [enorm(mtp_emb) ; hnorm(h_src)] -> eh_in_f16[count*4, 4096]
            let p5 = HcBatchPc {
                a_bda: h + self.scratch.mtp_emb_f32_off,
                b_bda: h_src_bda,
                c_bda: mtp.enorm,
                d_bda: mtp.hnorm,
                e_bda: eh_in_f16_bda,
                mode: 5,
                n: 2048,
                eps,
                _pad: 0,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.hc_batch.pipeline);
            dev.cmd_push_constants(cb, self.pipes.hc_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p5));
            dev.cmd_dispatch(cb, 4, count, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            // 2. eh_proj [4096 -> 2048] across 4*count rows -> res_hc[count, 8192] F32
            self.dispatch_wmma_dense(dev, cb, mtp.eh_proj, count * 4, eh_in_f16_bda, s + self.scratch.res_hc_off, 0, 0);
            GpuProfiler::insert_compute_barrier(dev, cb);

            // 3. hc_attn -> QKV (FP16!) -> Paged QSA KV write + Causal GQA -> wo (FP16!)
            self.record_hc_batch_mix(dev, cb, &mtp.hc_attn, count, eps, false);
            self.dispatch_wmma_dense(dev, cb, mtp.qkv, count, s + self.scratch.cur_f16_off, s + self.scratch.qsa_qkv_off, 0, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            let pq0 = QsaBatchPc {
                qkv_bda: s + self.scratch.qsa_qkv_off,
                q_norm_bda: mtp.q_norm,
                k_norm_bda: mtp.k_norm,
                q_out_bda: s + self.scratch.qsa_qout_off,
                gate_bda: s + self.scratch.qsa_gate_off,
                k_cache_bda: mtp_k_bda,
                v_cache_bda: mtp_v_bda,
                block_table_bda: self.pool.block_table.bda,
                slot_ids_bda: h + self.scratch.slot_ids_off,
                seq_pos_bda: h + self.scratch.seq_pos_off,
                mode: 0,
                max_pages_per_seq: packed_mp,
                eps,
                freq_base,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.qsa_batch.pipeline);
            dev.cmd_push_constants(cb, self.pipes.qsa_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pq0));
            dev.cmd_dispatch(cb, 18, count, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            let pq1 = QsaBatchPc {
                qkv_bda: s + self.scratch.qsa_qout_off,
                q_norm_bda: mtp_k_bda,
                k_norm_bda: mtp_v_bda,
                q_out_bda: s + self.scratch.qsa_gate_off,
                gate_bda: s + self.scratch.qsa_attn_f16_off,
                k_cache_bda: 0,
                v_cache_bda: 0,
                block_table_bda: self.pool.block_table.bda,
                slot_ids_bda: h + self.scratch.slot_ids_off,
                seq_pos_bda: h + self.scratch.seq_pos_off,
                mode: 1,
                max_pages_per_seq: packed_mp,
                eps,
                freq_base,
            };
            dev.cmd_push_constants(cb, self.pipes.qsa_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pq1));
            dev.cmd_dispatch(cb, 16, count, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            self.dispatch_wmma_dense(dev, cb, mtp.wo, count, s + self.scratch.qsa_attn_f16_off, s + self.scratch.block_out_off, 0, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            // 4. hc_ffn (fuses attn combine) -> blk.40 MoE
            self.record_hc_batch_mix(dev, cb, &mtp.hc_ffn, count, eps, true);

            let pr = MoeRouterWmmaPc {
                w_router_f16_bda: mtp.moe.router_f16,
                x_f16_bda: s + self.scratch.cur_f16_off,
                logits_bda: s + self.scratch.router_logits_off,
                exp_counts_bda: s + self.scratch.exp_counts_off,
                m: count,
                _pad: 0,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.moe_router_wmma.pipeline);
            dev.cmd_push_constants(cb, self.pipes.moe_router_wmma.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pr));
            dev.cmd_dispatch(cb, 4, (count + 63) / 64, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            let ps0 = MoeSortPc {
                a_bda: s + self.scratch.router_logits_off,
                b_bda: mtp.moe.shexp_gate_f16,
                c_bda: s + self.scratch.cur_f16_off,
                d_bda: s + self.scratch.topk_ids_off,
                e_bda: s + self.scratch.topk_w_off,
                f_bda: s + self.scratch.shared_gate_off,
                g_bda: s + self.scratch.exp_counts_off,
                mode: 0,
                batch: count,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.moe_sort.pipeline);
            dev.cmd_push_constants(cb, self.pipes.moe_sort.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&ps0));
            dev.cmd_dispatch(cb, count, 1, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            let ps1 = MoeSortPc {
                a_bda: s + self.scratch.exp_counts_off,
                b_bda: s + self.scratch.exp_write_ptr_off,
                c_bda: s + self.scratch.m_groups_off,
                d_bda: s + self.scratch.indirect_off,
                e_bda: 0, f_bda: 0, g_bda: 0,
                mode: 1,
                batch: count,
            };
            dev.cmd_push_constants(cb, self.pipes.moe_sort.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&ps1));
            dev.cmd_dispatch(cb, 1, 1, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            let ps2 = MoeSortPc {
                a_bda: s + self.scratch.topk_ids_off,
                b_bda: s + self.scratch.exp_write_ptr_off,
                c_bda: s + self.scratch.sorted_tok_off,
                d_bda: s + self.scratch.tok_to_sorted_off,
                e_bda: 0, f_bda: 0, g_bda: 0,
                mode: 2,
                batch: count,
            };
            dev.cmd_push_constants(cb, self.pipes.moe_sort.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&ps2));
            dev.cmd_dispatch(cb, (count * 8 + 255) / 256, 1, 1);
            GpuProfiler::insert_compute_to_indirect_barrier(dev, cb);

            let pgu = MoeGuWmmaPc {
                gu_exps_q_bda: mtp.moe.gu_exps.q_bda,
                gu_exps_s_bda: mtp.moe.gu_exps.s_bda,
                gu_sh_q_bda: mtp.moe.gu_shexp.q_bda,
                gu_sh_s_bda: mtp.moe.gu_shexp.s_bda,
                x_f16_bda: s + self.scratch.cur_f16_off,
                mid_f16_bda: s + self.scratch.moe_mid_f16_off,
                sorted_tok_bda: s + self.scratch.sorted_tok_off,
                m_groups_bda: s + self.scratch.m_groups_off,
                batch: count,
                n: 512,
                k: 2048,
                _pad: 0,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.moe_gu_wmma.pipeline);
            dev.cmd_push_constants(cb, self.pipes.moe_gu_wmma.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pgu));
            dev.cmd_dispatch_indirect(cb, self.scratch.buf.buffer, self.scratch.indirect_off);
            GpuProfiler::insert_compute_to_indirect_barrier(dev, cb);

            let pdn = MoeDownWmmaPc {
                down_exps_q_bda: mtp.moe.down_exps.q_bda,
                down_exps_s_bda: mtp.moe.down_exps.s_bda,
                down_sh_q_bda: mtp.moe.down_shexp.q_bda,
                down_sh_s_bda: mtp.moe.down_shexp.s_bda,
                mid_f16_bda: s + self.scratch.moe_mid_f16_off,
                out_f32_bda: s + self.scratch.moe_out_f16_off,
                m_groups_bda: s + self.scratch.m_groups_off,
                n: 2048,
                k: 512,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.moe_down_wmma.pipeline);
            dev.cmd_push_constants(cb, self.pipes.moe_down_wmma.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pdn));
            dev.cmd_dispatch_indirect(cb, self.scratch.buf.buffer, self.scratch.indirect_off + 12);
            GpuProfiler::insert_compute_barrier(dev, cb);

            let pcomb = MoeCombinePc {
                sorted_out_bda: s + self.scratch.moe_out_f16_off,
                tok_to_sorted_bda: s + self.scratch.tok_to_sorted_off,
                topk_w_bda: s + self.scratch.topk_w_off,
                shared_gate_bda: s + self.scratch.shared_gate_off,
                block_out_bda: s + self.scratch.block_out_off,
                batch: count,
                _pad: 0,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.moe_combine.pipeline);
            dev.cmd_push_constants(cb, self.pipes.moe_combine.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pcomb));
            dev.cmd_dispatch(cb, 1, count, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            // 5. blk.40 hc_head (fuses MoE combine) -> LM head -> argmax -> out_ids[0..count]!
            self.record_hc_batch_mix(dev, cb, &mtp.hc_head, count, eps, true);
            self.dispatch_wmma_dense_ext(
                dev,
                cb,
                engine.output_head,
                count,
                s + self.scratch.cur_f16_off,
                s + self.scratch.lm_part_val_off,
                s + self.scratch.lm_part_idx_off,
                0,
                2,
            );
            GpuProfiler::insert_compute_barrier(dev, cb);

            let pa = ArgmaxBatchPc {
                part_val_bda: s + self.scratch.lm_part_val_off,
                part_idx_bda: s + self.scratch.lm_part_idx_off,
                out_ids_bda: h + self.scratch.out_ids_off,
                num_n_blocks: (engine.cfg.vocab_size as u32 + 63) / 64,
                _pad: 0,
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.argmax_batch.pipeline);
            dev.cmd_push_constants(cb, self.pipes.argmax_batch.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pa));
            dev.cmd_dispatch(cb, count, 1, 1);
        }
    }

    /// Batched `blk.40` MTP priming for `B` sequences whose `pool.last_res_hc[slot]` holds trunk `h[pos]`:
    /// updates `pool.mtp_k/v[slot, pos]` AND returns initial `next_draft[0..B]` in ONE GPU pass (~2.2 ms)!
    pub(crate) fn step_batch_mtp_prime(
        &mut self,
        engine: &Qwen4Engine,
        mtp: &MtpLayerWeights,
        ctx: &VkContext,
        prof: &GpuProfiler,
        entries: &[(u32, u32, u32)], // (slot_id, pos, next_tok)
    ) -> Result<(Vec<u32>, f64)> {
        let count = entries.len();
        if count == 0 || count > self.max_batch {
            return Err(anyhow!("Invalid MTP prime count {count}"));
        }
        for &(slot_id, pos, _) in entries {
            self.pool.ensure_page_for_pos(slot_id, pos as usize)?;
        }
        let (Some(mtp_k), Some(mtp_v)) = (self.pool.mtp_k.as_ref(), self.pool.mtp_v.as_ref()) else {
            return Err(anyhow!("PagedStatePool MTP KV not enabled"));
        };
        let mtp_k_bda = mtp_k.bda;
        let mtp_v_bda = mtp_v.bda;

        {
            let base = self.scratch.host_buf.as_bytes_mut();
            let slots_dst = bytemuck::cast_slice_mut::<u8, u32>(
                &mut base[self.scratch.slot_ids_off as usize..self.scratch.slot_ids_off as usize + count * 4],
            );
            for (i, &(sl, _, _)) in entries.iter().enumerate() {
                slots_dst[i] = sl;
            }
            let pos_dst = bytemuck::cast_slice_mut::<u8, u32>(
                &mut base[self.scratch.seq_pos_off as usize..self.scratch.seq_pos_off as usize + count * 4],
            );
            for (i, &(_, p, _)) in entries.iter().enumerate() {
                pos_dst[i] = p;
            }
            let emb_off = self.scratch.mtp_emb_f32_off as usize;
            let mtp_slice = bytemuck::cast_slice_mut::<u8, f32>(&mut base[emb_off..emb_off + count * 2048 * 4]);
            for (i, &(_, _, nt)) in entries.iter().enumerate() {
                let row = engine.gguf.tensor_row_bytes(&engine.tok_embd_info, nt as usize)?;
                dequantize_row_to_f32(engine.tok_embd_info.ggml_type, row, &mut mtp_slice[i * 2048..(i + 1) * 2048])?;
            }
        }

        let s = self.scratch.buf.bda;
        let gpu_sec = prof.record_and_run_timed(ctx, |dev, cb| unsafe {
            let hc_bytes = 8192 * 4u64;
            for (i, &(slot_id, _, _)) in entries.iter().enumerate() {
                dev.cmd_copy_buffer(
                    cb,
                    self.pool.last_res_hc.buffer,
                    self.scratch.buf.buffer,
                    &[vk::BufferCopy {
                        src_offset: (slot_id as u64) * hc_bytes,
                        dst_offset: self.scratch.conv_out_off + (i as u64) * hc_bytes,
                        size: hc_bytes,
                    }],
                );
            }
            GpuProfiler::insert_transfer_to_compute_barrier(dev, cb);
            self.record_mtp_full_batch_cb(
                engine,
                mtp,
                mtp_k_bda,
                mtp_v_bda,
                dev,
                cb,
                count as u32,
                s + self.scratch.conv_out_off,
            );
        })?;

        let bytes = self.scratch.host_buf.as_bytes();
        let off = self.scratch.out_ids_off as usize;
        let drafts = bytemuck::cast_slice::<u8, u32>(&bytes[off..off + count * 4]).to_vec();
        Ok((drafts, gpu_sec))
    }

    /// Execute ONE Path B Batched Speculative MTP (`M = 2`) step across `B` concurrent sequences:
    ///   1. Single `2*B`-token WMMA verify pass with 1x DeltaNet state read + zero-rollback S_1 commit + S_2 staging.
    ///   2. Single fused GPU Commit (accepted slots only!) + Batched `blk.40` MTP KV update + Next Draft pass!
    /// Bit-exact lossless match with standard greedy Path B, yielding +35%..+65% higher throughput for `B = 2..16`!
    pub(crate) fn step_batch_spec_m2(
        &mut self,
        engine: &Qwen4Engine,
        mtp: &MtpLayerWeights,
        ctx: &VkContext,
        prof: &GpuProfiler,
        batch: &[BatchSpecM2Input<'_>],
    ) -> Result<BatchSpecM2Output> {
        let b = batch.len();
        let max_sb = self.max_spec_batch();
        if b == 0 || b > max_sb || 2 * b > self.max_batch {
            return Err(anyhow!(
                "Invalid Path B spec_m2 batch size {b} (max_spec_b={max_sb}, max_batch={})",
                self.max_batch
            ));
        }
        if self.pool.mtp_k.is_none() || self.pool.mtp_v.is_none() {
            return Err(anyhow!("PagedStatePool MTP KV not enabled"));
        }

        // Build tiny 3-token PLE tail buffers for each tok1 = 2*i + 1 (zero full-history cloning!)
        let hist1_tails: Vec<([u32; 3], usize)> = batch
            .iter()
            .map(|item| {
                let h = item.history_before;
                let mut arr = [0u32; 3];
                let mut len = 0usize;
                if h.len() >= 2 {
                    arr[0] = h[h.len() - 2];
                    arr[1] = h[h.len() - 1];
                    len = 2;
                } else if h.len() == 1 {
                    arr[0] = h[0];
                    len = 1;
                }
                arr[len] = item.base_tok;
                (arr, len + 1)
            })
            .collect();

        let mut inputs: Vec<BatchTokenInput<'_>> = Vec::with_capacity(2 * b);
        for (i, item) in batch.iter().enumerate() {
            inputs.push(BatchTokenInput {
                slot_id: item.slot_id,
                pos: item.pos0,
                tok: item.base_tok,
                history_before: item.history_before,
            });
            inputs.push(BatchTokenInput {
                slot_id: item.slot_id,
                pos: item.pos0 + 1,
                tok: item.draft_tok,
                history_before: &hist1_tails[i].0[..hist1_tails[i].1],
            });
        }
        self.prepare_batch_inputs(engine, &inputs)?;

        // Pass 1: 40-layer 2*B WMMA Verify + 1x DeltaNet State Read (commits S_1, stages S_2!)
        let verify_gpu_s = prof.record_and_run_timed(ctx, |dev, cb| {
            self.record_batch_graph(engine, dev, cb, (2 * b) as u32, true, false, true, |_, _| {});
        })?;

        let preds = {
            let bytes = self.scratch.host_buf.as_bytes();
            let off = self.scratch.out_ids_off as usize;
            bytemuck::cast_slice::<u8, u32>(&bytes[off..off + 2 * b * 4]).to_vec()
        };

        // CPU Greedy Verification + build commit & batched blk.40 MTP entry lists
        let mut accepted_tokens: Vec<Vec<u32>> = Vec::with_capacity(b);
        let mut accepted_seqs: Vec<(usize, u32)> = Vec::with_capacity(b);
        let mut mtp_entries: Vec<(u32, u32, usize, u32)> = Vec::with_capacity(2 * b);
        let mut last_mtp_idx: Vec<(usize, bool)> = Vec::with_capacity(b);
        let mut last_h_copies: Vec<(usize, u32)> = Vec::with_capacity(b);

        for (i, item) in batch.iter().enumerate() {
            let pred0 = preds[2 * i];
            let pred1 = preds[2 * i + 1];
            let stop0 = engine.tokenizer.is_stop_token(pred0);
            if pred0 == item.draft_tok && item.rem_budget >= 2 && !stop0 {
                accepted_tokens.push(vec![pred0, pred1]);
                accepted_seqs.push((i, item.slot_id));
                mtp_entries.push((item.slot_id, item.pos0, 2 * i, pred0));
                mtp_entries.push((item.slot_id, item.pos0 + 1, 2 * i + 1, pred1));
                let stop1 = engine.tokenizer.is_stop_token(pred1);
                last_mtp_idx.push((mtp_entries.len() - 1, stop1));
                last_h_copies.push((2 * i + 1, item.slot_id));
            } else {
                accepted_tokens.push(vec![pred0]);
                mtp_entries.push((item.slot_id, item.pos0, 2 * i, pred0));
                last_mtp_idx.push((mtp_entries.len() - 1, stop0));
                last_h_copies.push((2 * i, item.slot_id));
            }
        }
        let draft_accepted = accepted_seqs.len();
        let t_mtp = mtp_entries.len();

        // Populate metadata + next_tok embeddings for batched blk.40 MTP pass
        {
            let base = self.scratch.host_buf.as_bytes_mut();
            let slots_dst = bytemuck::cast_slice_mut::<u8, u32>(
                &mut base[self.scratch.slot_ids_off as usize..self.scratch.slot_ids_off as usize + t_mtp * 4],
            );
            for (mi, &(sl, _, _, _)) in mtp_entries.iter().enumerate() {
                slots_dst[mi] = sl;
            }
            let pos_dst = bytemuck::cast_slice_mut::<u8, u32>(
                &mut base[self.scratch.seq_pos_off as usize..self.scratch.seq_pos_off as usize + t_mtp * 4],
            );
            for (mi, &(_, p, _, _)) in mtp_entries.iter().enumerate() {
                pos_dst[mi] = p;
            }
            let emb_off = self.scratch.mtp_emb_f32_off as usize;
            let mtp_slice = bytemuck::cast_slice_mut::<u8, f32>(&mut base[emb_off..emb_off + t_mtp * 2048 * 4]);
            for (mi, &(_, _, _, nt)) in mtp_entries.iter().enumerate() {
                let row = engine.gguf.tensor_row_bytes(&engine.tok_embd_info, nt as usize)?;
                dequantize_row_to_f32(engine.tok_embd_info.ggml_type, row, &mut mtp_slice[mi * 2048..(mi + 1) * 2048])?;
            }
        }

        // Pass 2: ONE single CB for (1) Accepted State Commits + (2) h Gather + (3) Batched blk.40 MTP Draft!
        let mtp_k_bda = self.pool.mtp_k.as_ref().unwrap().bda;
        let mtp_v_bda = self.pool.mtp_v.as_ref().unwrap().bda;
        let staging = self.spec_staging.as_ref().unwrap();
        let dn_stride = self.pool.dn_layer_stride as u64;
        let cv_stride = 8192 * 8u64;
        let ple_stride = 9 * 8192 * 4u64;
        let hc_stride = 8192 * 4u64;
        let n_dn = self.pool.dn_states.len();
        let s = self.scratch.buf.bda;

        let commit_draft_gpu_s = prof.record_and_run_timed(ctx, |dev, cb| unsafe {
            // 1. Commit S_2 / conv_2 / ple_2 ONLY for sequences that accepted their draft!
            if !accepted_seqs.is_empty() {
                let dn_regs: Vec<vk::BufferCopy> = accepted_seqs
                    .iter()
                    .map(|&(seq_i, slot_i)| vk::BufferCopy {
                        src_offset: (seq_i as u64) * dn_stride,
                        dst_offset: (slot_i as u64) * dn_stride,
                        size: dn_stride,
                    })
                    .collect();
                let cv_regs: Vec<vk::BufferCopy> = accepted_seqs
                    .iter()
                    .map(|&(seq_i, slot_i)| vk::BufferCopy {
                        src_offset: (seq_i as u64) * cv_stride,
                        dst_offset: (slot_i as u64) * cv_stride,
                        size: cv_stride,
                    })
                    .collect();
                let ple_regs: Vec<vk::BufferCopy> = accepted_seqs
                    .iter()
                    .map(|&(seq_i, slot_i)| vk::BufferCopy {
                        src_offset: (seq_i as u64) * ple_stride,
                        dst_offset: (slot_i as u64) * ple_stride,
                        size: ple_stride,
                    })
                    .collect();
                for l in 0..n_dn {
                    dev.cmd_copy_buffer(cb, staging.dn_states_opt[l].buffer, self.pool.dn_states[l].buffer, &dn_regs);
                    dev.cmd_copy_buffer(cb, staging.dn_convs_opt[l].buffer, self.pool.dn_convs[l].buffer, &cv_regs);
                }
                dev.cmd_copy_buffer(cb, staging.ple_conv_opt.buffer, self.pool.ple_conv.buffer, &ple_regs);
            }

            // 2. Gather accepted trunk res_hc -> conv_out_off[0..t_mtp] + save last_res_hc[slot]!
            let h_gather_regs: Vec<vk::BufferCopy> = mtp_entries
                .iter()
                .enumerate()
                .map(|(mi, &(_, _, h_idx, _))| vk::BufferCopy {
                    src_offset: self.scratch.res_hc_off + (h_idx as u64) * hc_stride,
                    dst_offset: self.scratch.conv_out_off + (mi as u64) * hc_stride,
                    size: hc_stride,
                })
                .collect();
            dev.cmd_copy_buffer(cb, self.scratch.buf.buffer, self.scratch.buf.buffer, &h_gather_regs);

            let last_h_regs: Vec<vk::BufferCopy> = last_h_copies
                .iter()
                .map(|&(h_idx, slot_i)| vk::BufferCopy {
                    src_offset: self.scratch.res_hc_off + (h_idx as u64) * hc_stride,
                    dst_offset: (slot_i as u64) * hc_stride,
                    size: hc_stride,
                })
                .collect();
            dev.cmd_copy_buffer(cb, self.scratch.buf.buffer, self.pool.last_res_hc.buffer, &last_h_regs);

            // 3. Transfer -> Compute barrier before batched blk.40 MTP reads conv_out_off!
            GpuProfiler::insert_transfer_to_compute_barrier(dev, cb);

            // 4. Batched blk.40 MTP KV update + Next Draft tokens!
            self.record_mtp_full_batch_cb(
                engine,
                mtp,
                mtp_k_bda,
                mtp_v_bda,
                dev,
                cb,
                t_mtp as u32,
                s + self.scratch.conv_out_off,
            );
        })?;

        let draft_ids = {
            let bytes = self.scratch.host_buf.as_bytes();
            let off = self.scratch.out_ids_off as usize;
            bytemuck::cast_slice::<u8, u32>(&bytes[off..off + t_mtp * 4]).to_vec()
        };
        let next_drafts: Vec<Option<u32>> = last_mtp_idx
            .iter()
            .map(|&(mi, is_stop)| if is_stop { None } else { Some(draft_ids[mi]) })
            .collect();

        Ok(BatchSpecM2Output {
            accepted_tokens,
            next_drafts,
            draft_accepted,
            verify_gpu_s,
            commit_draft_gpu_s,
        })
    }

    /// Execute high-throughput Single-Sequence Chunked Prefill (`T <= max_batch`, e.g., 512 tokens/chunk)!
    /// Returns `(next_token_id_after_last, gpu_elapsed_sec, cpu_prep_sec)`.
    pub fn prefill_chunk(
        &mut self,
        engine: &Qwen4Engine,
        ctx: &VkContext,
        prof: &GpuProfiler,
        slot_id: u32,
        full_tokens: &[u32],
        start_pos: usize,
        chunk_len: usize,
        compute_last_logit: bool,
    ) -> Result<(u32, f64, f64)> {
        self.prefill_chunk_ext(
            engine,
            ctx,
            prof,
            slot_id,
            full_tokens,
            start_pos,
            chunk_len,
            compute_last_logit,
            None,
            None,
        )
    }

    /// Extended Chunked Prefill with fused `blk.40` MTP KV population AND optional GPU Gumbel-Max sampling!
    pub(crate) fn prefill_chunk_ext(
        &mut self,
        engine: &Qwen4Engine,
        ctx: &VkContext,
        prof: &GpuProfiler,
        slot_id: u32,
        full_tokens: &[u32],
        start_pos: usize,
        chunk_len: usize,
        compute_last_logit: bool,
        sample_cfg: Option<(f32, u32)>,
        mtp: Option<&MtpLayerWeights>,
    ) -> Result<(u32, f64, f64)> {
        if chunk_len == 0 || chunk_len > self.max_batch {
            return Err(anyhow!("Invalid chunk_len {chunk_len} (max_batch={})", self.max_batch));
        }
        let inputs: Vec<BatchTokenInput<'_>> = (0..chunk_len)
            .map(|i| BatchTokenInput {
                slot_id,
                pos: (start_pos + i) as u32,
                tok: full_tokens[start_pos + i],
                history_before: &full_tokens[..start_pos + i],
            })
            .collect();

        let t_prep = Instant::now();
        self.prepare_batch_inputs(engine, &inputs)?;

        // Prepare next-token embeddings for fused blk.40 MTP KV prefill (zero extra GPU submit!)
        let mtp_count = if mtp.is_some() && self.pool.mtp_k.is_some() {
            let avail = full_tokens.len().saturating_sub(start_pos + 1);
            chunk_len.min(avail)
        } else {
            0
        };
        if mtp_count > 0 {
            let base = self.scratch.host_buf.as_bytes_mut();
            let emb_off = self.scratch.mtp_emb_f32_off as usize;
            let tok_info = &engine.tok_embd_info;
            let gguf = &engine.gguf;
            let mtp_slice = bytemuck::cast_slice_mut::<u8, f32>(&mut base[emb_off..emb_off + mtp_count * 2048 * 4]);
            mtp_slice
                .par_chunks_mut(2048)
                .enumerate()
                .try_for_each(|(i, dst)| -> Result<()> {
                    let nt = full_tokens[start_pos + i + 1];
                    let row = gguf.tensor_row_bytes(tok_info, nt as usize)?;
                    dequantize_row_to_f32(tok_info.ggml_type, row, dst)
                })?;
        }

        let mut use_gumbel = false;
        if compute_last_logit {
            if let Some((temp, seed)) = sample_cfg {
                if temp > 1e-4 {
                    use_gumbel = true;
                    let off = self.scratch.sample_cfg_off as usize;
                    let dst = bytemuck::cast_slice_mut::<u8, u32>(
                        &mut self.scratch.host_buf.as_bytes_mut()[off..off + 8],
                    );
                    dst[0] = temp.to_bits();
                    dst[1] = seed;
                }
            }
        }
        let prep_sec = t_prep.elapsed().as_secs_f64();

        let gpu_sec = prof.record_and_run_timed(ctx, |dev, cb| {
            self.record_chunked_prefill_graph(
                engine,
                dev,
                cb,
                slot_id,
                start_pos as u32,
                chunk_len as u32,
                compute_last_logit,
                use_gumbel,
                mtp,
                mtp_count as u32,
                |_, _| {},
            );
        })?;

        let next_id = if compute_last_logit {
            let bytes = self.scratch.host_buf.as_bytes();
            let off = self.scratch.out_ids_off as usize;
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        } else {
            0
        };
        Ok((next_id, gpu_sec, prep_sec))
    }

    /// Hardware GPU timestamp breakdown of ONE Chunked Prefill chunk (`T <= max_batch`).
    pub fn profile_prefill_chunk(
        &mut self,
        engine: &Qwen4Engine,
        ctx: &VkContext,
        slot_id: u32,
        full_tokens: &[u32],
        start_pos: usize,
        chunk_len: usize,
    ) -> Result<()> {
        let inputs: Vec<BatchTokenInput<'_>> = (0..chunk_len)
            .map(|i| BatchTokenInput {
                slot_id,
                pos: (start_pos + i) as u32,
                tok: full_tokens[start_pos + i],
                history_before: &full_tokens[..start_pos + i],
            })
            .collect();
        self.prepare_batch_inputs(engine, &inputs)?;
        const MAX_Q: u32 = 1024;
        let dev = &ctx.device;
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

            self.record_chunked_prefill_graph(
                engine,
                dev,
                cb,
                slot_id,
                start_pos as u32,
                chunk_len as u32,
                true,
                false,
                None,
                0,
                |cb, tag| {
                    dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, qi);
                    qi += 1;
                    tags.push(tag);
                },
            );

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
                "\n  --- Chunked Prefill(T={chunk_len}, start={start_pos}) GPU Breakdown (Total = {:.2} ms | {:.1} tok/s) ---",
                total_ms,
                (chunk_len as f64) / (total_ms * 1e-3)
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

    /// Execute ONE full batched Path B step for `B` active sequences (`1 <= B <= max_batch`)!
    /// Returns `(next_token_ids, gpu_elapsed_sec, cpu_prep_sec)`.
    pub fn step_batch(
        &mut self,
        engine: &Qwen4Engine,
        ctx: &VkContext,
        prof: &GpuProfiler,
        batch: &[BatchTokenInput<'_>],
        compute_logits: bool,
    ) -> Result<(Vec<u32>, f64, f64)> {
        self.step_batch_sampled(engine, ctx, prof, batch, compute_logits, None)
    }

    /// Execute ONE batched Path B step with optional per-sequence GPU Gumbel-Max temperature sampling!
    /// `sample_cfgs`: optional slice of `(temperature, seed)` matching `batch.len()`.
    pub fn step_batch_sampled(
        &mut self,
        engine: &Qwen4Engine,
        ctx: &VkContext,
        prof: &GpuProfiler,
        batch: &[BatchTokenInput<'_>],
        compute_logits: bool,
        sample_cfgs: Option<&[(f32, u32)]>,
    ) -> Result<(Vec<u32>, f64, f64)> {
        let b = batch.len();
        if b == 0 || b > self.max_batch {
            return Err(anyhow!("Invalid batch size {b} (max_batch={})", self.max_batch));
        }

        let t_prep = Instant::now();
        self.prepare_batch_inputs(engine, batch)?;
        let mut use_gumbel = false;
        if let Some(cfgs) = sample_cfgs {
            if cfgs.iter().any(|&(t, _)| t > 1e-4) {
                use_gumbel = true;
                let off = self.scratch.sample_cfg_off as usize;
                let dst = bytemuck::cast_slice_mut::<u8, u32>(
                    &mut self.scratch.host_buf.as_bytes_mut()[off..off + b * 8],
                );
                for (i, &(temp, seed)) in cfgs.iter().enumerate() {
                    dst[i * 2] = temp.to_bits();
                    dst[i * 2 + 1] = seed;
                }
            }
        }
        let prep_sec = t_prep.elapsed().as_secs_f64();

        let gpu_sec = prof.record_and_run_timed(ctx, |dev, cb| {
            self.record_batch_graph(engine, dev, cb, b as u32, compute_logits, use_gumbel, false, |_, _| {});
        })?;

        let out_ids = if compute_logits {
            let bytes = self.scratch.host_buf.as_bytes();
            let off = self.scratch.out_ids_off as usize;
            bytemuck::cast_slice::<u8, u32>(&bytes[off..off + b * 4]).to_vec()
        } else {
            vec![0u32; b]
        };

        Ok((out_ids, gpu_sec, prep_sec))
    }

    /// Hardware timestamp profiling for ONE Path B batched step!
    pub fn profile_batch_step(
        &mut self,
        engine: &Qwen4Engine,
        ctx: &VkContext,
        batch: &[BatchTokenInput<'_>],
    ) -> Result<()> {
        let b = batch.len();
        self.prepare_batch_inputs(engine, batch)?;

        const MAX_Q: u32 = 1024;
        let dev = &ctx.device;
        let qp = unsafe {
            dev.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(MAX_Q),
                None,
            )?
        };
        let cpool = unsafe {
            dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                    .queue_family_index(ctx.compute_queue_family),
                None,
            )?
        };
        let cb = unsafe {
            dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cpool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0]
        };
        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None)? };

        let mut tags: Vec<&'static str> = Vec::with_capacity(600);
        let mut qi = 0u32;

        unsafe {
            dev.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            dev.cmd_reset_query_pool(cb, qp, 0, MAX_Q);
            dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, qi);
            qi += 1;

            self.record_batch_graph(engine, dev, cb, b as u32, true, false, false, |cb, tag| {
                dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, qi);
                qi += 1;
                tags.push(tag);
            });

            dev.end_command_buffer(cb)?;
            let cbs = [cb];
            dev.queue_submit(ctx.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence)?;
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
            let agg_tps = (b as f64) * 1000.0 / total_ms;
            println!(
                "\n  --- Path B (B={}) GPU Hardware Timestamp Breakdown (1 Step = {:.2} ms, {:.1} tok/s total, {:.2} tok/s/seq) ---",
                b,
                total_ms,
                agg_tps,
                agg_tps / (b as f64)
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

    /// GPU-accelerated state sync: Path B `PagedStatePool[slot_id]` -> Path A `Qwen4Engine::state`!
    /// Executes all 30L DeltaNet states, 30L packed->F32 conv histories, 1L PLE conv, and 10L Paged QSA K/V
    /// inside ONE single Vulkan Command Buffer (~0.20 ms at 200 GB/s).
    #[allow(dead_code)]
    pub fn sync_slot_to_path_a(
        &self,
        engine: &mut Qwen4Engine,
        ctx: &VkContext,
        prof: &GpuProfiler,
        slot_id: u32,
        seq_len: usize,
        history: &[u32],
    ) -> Result<f64> {
        self.sync_slot_to_path_a_mtp(engine, ctx, prof, slot_id, seq_len, history, None)
    }

    pub(crate) fn sync_slot_to_path_a_mtp(
        &self,
        engine: &mut Qwen4Engine,
        ctx: &VkContext,
        prof: &GpuProfiler,
        slot_id: u32,
        seq_len: usize,
        history: &[u32],
        mtp_kv: Option<(&UmaBuffer, &UmaBuffer)>,
    ) -> Result<f64> {
        if seq_len > engine.max_ctx {
            return Err(anyhow!(
                "sync_slot_to_path_a: seq_len {seq_len} exceeds Path A max_ctx {}",
                engine.max_ctx
            ));
        }
        let s = slot_id as u64;
        let dn_stride = engine.state.deltanet_layer_stride;
        let n_dn = self.pool.dn_states.len();
        let n_qsa = self.pool.qsa_k.len();
        let pages = self.pool.slot_pages_slice(slot_id);
        let num_pages = (seq_len + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
        if num_pages > pages.len() {
            return Err(anyhow!(
                "sync_slot_to_path_a: slot {slot_id} has {} pages, need {} for seq_len {seq_len}",
                pages.len(),
                num_pages
            ));
        }

        // Pre-build QSA BufferCopy regions (full 16-token pages — identical layout for both FP16 and INT8!)
        let page_bytes = kv_page_bytes(self.pool.kv_int8);
        let mut base_regions: Vec<vk::BufferCopy> = Vec::with_capacity(num_pages);
        for lp in 0..num_pages {
            let phys = pages[lp] as u64;
            base_regions.push(vk::BufferCopy {
                src_offset: phys * page_bytes,
                dst_offset: (lp as u64) * page_bytes,
                size: page_bytes,
            });
        }

        let gpu_sec = prof.record_and_run_timed(ctx, |dev, cb| unsafe {
            // 1. 30L DeltaNet states (identical layout)
            for l in 0..n_dn {
                let reg = [vk::BufferCopy {
                    src_offset: s * dn_stride,
                    dst_offset: (l as u64) * dn_stride,
                    size: dn_stride,
                }];
                dev.cmd_copy_buffer(
                    cb,
                    self.pool.dn_states[l].buffer,
                    engine.state.deltanet_states.buffer,
                    &reg,
                );
            }

            // 2. 1L PLE conv history (identical 9 * 8192 * 4 = 294,912 B layout)
            let ple_stride = 9 * 8192 * 4u64;
            dev.cmd_copy_buffer(
                cb,
                self.pool.ple_conv.buffer,
                engine.state.ple_conv_hist.buffer,
                &[vk::BufferCopy {
                    src_offset: s * ple_stride,
                    dst_offset: 0,
                    size: ple_stride,
                }],
            );

            // 3. 10L QSA K/V paged -> contiguous
            if !base_regions.is_empty() {
                let mut layer_regions = base_regions.clone();
                for l in 0..n_qsa {
                    let dst_base = (l as u64) * engine.state.qsa_layer_stride;
                    for (dst_r, src_r) in layer_regions.iter_mut().zip(base_regions.iter()) {
                        dst_r.dst_offset = dst_base + src_r.dst_offset;
                    }
                    dev.cmd_copy_buffer(
                        cb,
                        self.pool.qsa_k[l].buffer,
                        engine.state.qsa_k_cache.buffer,
                        &layer_regions,
                    );
                    dev.cmd_copy_buffer(
                        cb,
                        self.pool.qsa_v[l].buffer,
                        engine.state.qsa_v_cache.buffer,
                        &layer_regions,
                    );
                }
                if let (Some((dst_mk, dst_mv)), Some(src_mk), Some(src_mv)) =
                    (mtp_kv, self.pool.mtp_k.as_ref(), self.pool.mtp_v.as_ref())
                {
                    dev.cmd_copy_buffer(cb, src_mk.buffer, dst_mk.buffer, &base_regions);
                    dev.cmd_copy_buffer(cb, src_mv.buffer, dst_mv.buffer, &base_regions);
                }
            }

            // 4. 30L DeltaNet Conv1D (unified packed uvec2 FP16 layout -> direct vkCmdCopyBuffer, ZERO compute dispatches!)
            let pk_slot_bytes = 8192 * 8u64;
            for l in 0..n_dn {
                dev.cmd_copy_buffer(
                    cb,
                    self.pool.dn_convs[l].buffer,
                    engine.state.deltanet_conv.buffer,
                    &[vk::BufferCopy {
                        src_offset: s * pk_slot_bytes,
                        dst_offset: (l as u64) * pk_slot_bytes,
                        size: pk_slot_bytes,
                    }],
                );
            }
        })?;

        engine.set_token_history(history);
        Ok(gpu_sec)
    }

    /// GPU-accelerated state sync: Path A `Qwen4Engine::state` -> Path B `PagedStatePool[slot_id]`!
    /// Only writes new QSA KV tokens `[kv_from_pos..kv_to_pos)` into private pages (`refcount == 1`),
    /// leaving any shared Prefix State Cache pages `[0..kv_from_pos)` completely untouched!
    #[allow(dead_code)]
    pub fn sync_path_a_to_slot(
        &mut self,
        engine: &Qwen4Engine,
        ctx: &VkContext,
        prof: &GpuProfiler,
        slot_id: u32,
        kv_from_pos: usize,
        kv_to_pos: usize,
    ) -> Result<f64> {
        self.sync_path_a_to_slot_mtp(engine, ctx, prof, slot_id, kv_from_pos, kv_to_pos, None)
    }

    pub(crate) fn sync_path_a_to_slot_mtp(
        &mut self,
        engine: &Qwen4Engine,
        ctx: &VkContext,
        prof: &GpuProfiler,
        slot_id: u32,
        kv_from_pos: usize,
        kv_to_pos: usize,
        mtp_kv: Option<(&UmaBuffer, &UmaBuffer)>,
    ) -> Result<f64> {
        if kv_to_pos > kv_from_pos {
            for pos in kv_from_pos..kv_to_pos {
                self.pool.ensure_page_for_pos(slot_id, pos)?;
            }
        }
        let s = slot_id as u64;
        let dn_stride = engine.state.deltanet_layer_stride;
        let n_dn = self.pool.dn_states.len();
        let n_qsa = self.pool.qsa_k.len();
        let pages = self.pool.slot_pages_slice(slot_id);

        let page_bytes = kv_page_bytes(self.pool.kv_int8);
        let mut base_regions: Vec<vk::BufferCopy> = Vec::new();
        if kv_to_pos > kv_from_pos {
            let first_lp = kv_from_pos / KV_PAGE_SIZE;
            let last_lp = (kv_to_pos - 1) / KV_PAGE_SIZE;
            for lp in first_lp..=last_lp {
                let phys = pages[lp];
                if self.pool.page_refcount(phys) != 1 {
                    return Err(anyhow!(
                        "CoW violation: attempted to write shared page phys={phys} (ref={}) at lp={lp}",
                        self.pool.page_refcount(phys)
                    ));
                }
                base_regions.push(vk::BufferCopy {
                    src_offset: (lp as u64) * page_bytes,
                    dst_offset: (phys as u64) * page_bytes,
                    size: page_bytes,
                });
            }
        }

        let gpu_sec = prof.record_and_run_timed(ctx, |dev, cb| unsafe {
            // 1. 30L DeltaNet states
            for l in 0..n_dn {
                let reg = [vk::BufferCopy {
                    src_offset: (l as u64) * dn_stride,
                    dst_offset: s * dn_stride,
                    size: dn_stride,
                }];
                dev.cmd_copy_buffer(
                    cb,
                    engine.state.deltanet_states.buffer,
                    self.pool.dn_states[l].buffer,
                    &reg,
                );
            }

            // 2. 1L PLE conv history
            let ple_stride = 9 * 8192 * 4u64;
            dev.cmd_copy_buffer(
                cb,
                engine.state.ple_conv_hist.buffer,
                self.pool.ple_conv.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: s * ple_stride,
                    size: ple_stride,
                }],
            );

            // 3. New QSA KV tokens [kv_from_pos..kv_to_pos)
            if !base_regions.is_empty() {
                let mut layer_regions = base_regions.clone();
                for l in 0..n_qsa {
                    let src_base = (l as u64) * engine.state.qsa_layer_stride;
                    for (dst_r, src_r) in layer_regions.iter_mut().zip(base_regions.iter()) {
                        dst_r.src_offset = src_base + src_r.src_offset;
                    }
                    dev.cmd_copy_buffer(
                        cb,
                        engine.state.qsa_k_cache.buffer,
                        self.pool.qsa_k[l].buffer,
                        &layer_regions,
                    );
                    dev.cmd_copy_buffer(
                        cb,
                        engine.state.qsa_v_cache.buffer,
                        self.pool.qsa_v[l].buffer,
                        &layer_regions,
                    );
                }
                if let (Some((src_mk, src_mv)), Some(dst_mk), Some(dst_mv)) =
                    (mtp_kv, self.pool.mtp_k.as_ref(), self.pool.mtp_v.as_ref())
                {
                    dev.cmd_copy_buffer(cb, src_mk.buffer, dst_mk.buffer, &base_regions);
                    dev.cmd_copy_buffer(cb, src_mv.buffer, dst_mv.buffer, &base_regions);
                }
            }

            // 4. 30L DeltaNet Conv1D (unified packed uvec2 FP16 layout -> direct vkCmdCopyBuffer, ZERO compute dispatches!)
            let pk_slot_bytes = 8192 * 8u64;
            for l in 0..n_dn {
                dev.cmd_copy_buffer(
                    cb,
                    engine.state.deltanet_conv.buffer,
                    self.pool.dn_convs[l].buffer,
                    &[vk::BufferCopy {
                        src_offset: (l as u64) * pk_slot_bytes,
                        dst_offset: s * pk_slot_bytes,
                        size: pk_slot_bytes,
                    }],
                );
            }
        })?;

        Ok(gpu_sec)
    }

    pub fn last_moe_tile_count(&self) -> u32 {
        let bytes = self.scratch.buf.as_bytes();
        let off = self.scratch.indirect_off as usize;
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    }

    pub fn uma_bytes(&self) -> u64 {
        let mut sum = self.scratch.buf.size + self.scratch.host_buf.size;
        for b in &self.pool.dn_states { sum += b.size; }
        for b in &self.pool.dn_convs { sum += b.size; }
        sum += self.pool.ple_conv.size;
        for b in &self.pool.qsa_k { sum += b.size; }
        for b in &self.pool.qsa_v { sum += b.size; }
        if let Some(b) = &self.pool.mtp_k { sum += b.size; }
        if let Some(b) = &self.pool.mtp_v { sum += b.size; }
        sum += self.pool.last_res_hc.size;
        sum += self.pool.block_table.size;
        if let Some(ref st) = self.spec_staging {
            for b in &st.dn_states_opt { sum += b.size; }
            for b in &st.dn_convs_opt { sum += b.size; }
            sum += st.ple_conv_opt.size;
        }
        sum
    }

    pub fn destroy(self, device: &ash::Device) {
        if let Some(st) = self.spec_staging {
            for b in st.dn_states_opt { b.destroy(device); }
            for b in st.dn_convs_opt { b.destroy(device); }
            st.ple_conv_opt.destroy(device);
        }
        self.pool.destroy(device);
        self.scratch.buf.destroy(device);
        self.scratch.host_buf.destroy(device);
        for p in self.pipes.q4_wmma { p.destroy(device); }
        for p in self.pipes.q8_wmma { p.destroy(device); }
        self.pipes.hc_up_mix_wmma.destroy(device);
        self.pipes.argmax_batch.destroy(device);
        self.pipes.hc_batch.destroy(device);
        self.pipes.ple_batch.destroy(device);
        self.pipes.dn_pre_batch.destroy(device);
        self.pipes.dn_step_batch.destroy(device);
        self.pipes.dn_spec_batch.destroy(device);
        self.pipes.qsa_batch.destroy(device);
        self.pipes.qsa_prefill_wmma.destroy(device);
        self.pipes.moe_router_wmma.destroy(device);
        self.pipes.moe_sort.destroy(device);
        self.pipes.moe_gu_wmma.destroy(device);
        self.pipes.moe_down_wmma.destroy(device);
        self.pipes.moe_combine.destroy(device);
        self.pipes.prefill_ops.destroy(device);
        self.pipes.dn_wy_prep.destroy(device);
        self.pipes.dn_wy_roll.destroy(device);
    }
}

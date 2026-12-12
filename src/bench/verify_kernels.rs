use anyhow::{anyhow, Result};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use half::f16;

use crate::bench::Rng;
use crate::quant::{q4_tile, q8_tile};
use crate::vk::{ComputePipeline, GpuProfiler, UmaAllocator, VkContext};

const Q4_GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/q4_gemv.spv"));
const Q8_GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/q8_gemv.spv"));
const HC_FUSED_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/hc_fused.spv"));
const MOE_GU_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/moe_gate_up_silu.spv"));
const MOE_DOWN_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/moe_down_reduce.spv"));
const Q4_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/q4_wmma_gemm.spv"));
const Q8_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/q8_wmma_gemm.spv"));
const HC_UP_MIX_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/hc_up_mix_wmma.spv"));
const MOE_GU_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/moe_grouped_wmma_gu.spv"));
const MOE_DOWN_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/moe_grouped_wmma_down.spv"));
const MOE_COMBINE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/moe_combine_batch.spv"));
const DN_WY_PREP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/deltanet_wy_prep.spv"));
const DN_WY_ROLL_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/deltanet_wy_roll.spv"));
const QSA_PREFILL_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/qsa_prefill_wmma.spv"));
const Q4_GEMV_M_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/q4_gemv_m.spv"));
const Q8_GEMV_M_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/q8_gemv_m.spv"));
const HC_SPEC_M_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/hc_spec_m.spv"));
const MOE_SPEC_M_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/moe_spec_m.spv"));
const DN_PRE_FUSED_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/deltanet_pre_fused.spv"));
const DN_STEP_FUSED_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/deltanet_step_fused.spv"));
const DN_SPEC_M_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/deltanet_spec_m.spv"));
const DN_PRE_BATCH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/deltanet_pre_batch.spv"));
const DN_STEP_BATCH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/deltanet_step_batch.spv"));
const DN_SPEC_BATCH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/deltanet_spec_batch.spv"));
const QSA_BATCH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/qsa_batch.spv"));
const HC_BATCH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/hc_batch.spv"));
const SPEC_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/spec_ops.spv"));
const ARGMAX_BATCH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/argmax_batch.spv"));

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct GemvPc { q: u64, s: u64, x: u64, y: u64, aux: u64, n: u32, k: u32, stride_x: u32, _pad: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct ArgmaxBatchPc { pval: u64, pidx: u64, out_ids: u64, num_blocks: u32, _pad: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct HcFusedPc { a: u64, b: u64, c: u64, d: u64, e: u64, mode: u32, n: u32, k: u32, eps: f32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct MoeGuPc { gu_eq: u64, gu_es: u64, gu_sq: u64, gu_ss: u64, x: u64, mid: u64, logits: u64, out_ids: u64, out_w: u64, n: u32, k: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct MoeDownPc { d_eq: u64, d_es: u64, d_sq: u64, d_ss: u64, mid: u64, out: u64, eids: u64, ew: u64, n: u32, k: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct WmmaGemmPc { q: u64, s: u64, x: u64, y: u64, aux: u64, sample: u64, m: u32, n: u32, k: u32, epilogue: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct HcUpMixWmmaPc { up_q: u64, up_s: u64, lo: u64, xn: u64, cur: u64, m: u32, k: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct MGroupDesc { expert_id: u32, token_start: u32, token_count: u32, _pad: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct MoeGuWmmaPc { gu_eq: u64, gu_es: u64, gu_sq: u64, gu_ss: u64, x: u64, mid: u64, stok: u64, mg: u64, b: u32, n: u32, k: u32, _p: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct MoeDownWmmaPc { d_eq: u64, d_es: u64, d_sq: u64, d_ss: u64, mid: u64, out: u64, mg: u64, n: u32, k: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct MoeCombinePc { sout: u64, t2s: u64, tw: u64, shg: u64, bout: u64, b: u32, _p: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct DnWyPrepPc { conv_out: u64, gate: u64, w: u64, u: u64, qt: u64, kt: u64, m: u64, dec: u64, t: u32, nc: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct DnWyRollPc { st: u64, w: u64, u: u64, qt: u64, kt: u64, m: u64, dec: u64, raw_out: u64, slot: u32, t: u32, nc: u32, seed: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct QsaPrefillWmmaPc { q_in: u64, kc: u64, vc: u64, gate: u64, out: u64, bt: u64, slot: u32, start_pos: u32, t: u32, max_pages: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct GemvMPc { q: u64, s: u64, x: u64, y: u64, aux: u64, m: u32, n: u32, k: u32, epilogue: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct HcSpecMPc { a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, mode: u32, n: u32, k: u32, _p: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct MoeSpecMPc { a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64, h: u64, mode: u32, m: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct DnPreFusedPc { qkvz: u64, cw: u64, hist: u64, out: u64, dtb: u64, ssma: u64, gout: u64, eps: f32, _p: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct DnStepFusedPc { st: u64, conv: u64, gate: u64, z: u64, norm: u64, out: u64, meta: u64, mode: u32, salt: u32, eps: f32, _p: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct DnSpecMPc { s_src: u64, s_dst: u64, conv: u64, qkvz: u64, norm: u64, out: u64, meta: u64, m: u32, pos0: u32, mode: u32, salt: u32, eps: f32, _p: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct SpecOpsPc { a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64, meta: u64, mode: u32, m: u32, pos0: u32, aux0: u32, aux1: u32, eps: f32, freq: f32, _p: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct DnPreBatchPc { qkvz: u64, cw: u64, hist: u64, out: u64, dtb: u64, ssma: u64, gout: u64, slots: u64, conv_opt: u64, eps: f32, _p: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct DnStepBatchPc { st: u64, conv: u64, gate: u64, qkvz: u64, norm: u64, out: u64, slots: u64, pos: u64, mode: u32, salt: u32, eps: f32, _p: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct DnSpecBatchPc { st: u64, st_opt: u64, conv: u64, gate: u64, qkvz: u64, norm: u64, out: u64, slots: u64, pos: u64, mode: u32, salt: u32, eps: f32, _p: u32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct QsaBatchPc { qkv: u64, qn: u64, kn: u64, qout: u64, gate: u64, kc: u64, vc: u64, bt: u64, slots: u64, pos: u64, mode: u32, mp: u32, eps: f32, freq: f32 }

#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]
struct HcBatchPc { a: u64, b: u64, c: u64, d: u64, e: u64, mode: u32, n: u32, eps: f32, _p: u32 }

#[inline] fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }
#[inline] fn silu(x: f32) -> f32 { x * sigmoid(x) }

/// Dequantize Q4_T16x32 pair-interleaved weights back to row-major F32 for exact CPU ground truth.
fn dequant_q4_t16x32(q: &[u8], s: &[u16], n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * k];
    let num_k_tiles = k / 32;
    for row in 0..n {
        let nt = row / 16;
        let r = row % 16;
        for kt in 0..num_k_tiles {
            let ti = nt * num_k_tiles + kt;
            let sc = f16::from_bits(s[ti * 16 + r]).to_f32();
            let qoff = ti * 256 + r * 16;
            for w_idx in 0..4 {
                let word = u32::from_le_bytes(q[qoff + w_idx * 4..qoff + w_idx * 4 + 4].try_into().unwrap());
                for lane in 0..8 {
                    let shift = ((lane >> 1) * 4) + ((lane & 1) * 16);
                    let nib = ((word >> shift) & 0xF) as i32 - 8;
                    out[row * k + kt * 32 + w_idx * 8 + lane] = (nib as f32) * sc;
                }
            }
        }
    }
    out
}

fn dequant_q8_t16x32(q: &[u8], s: &[u16], n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * k];
    let num_k_tiles = k / 32;
    for row in 0..n {
        let nt = row / 16;
        let r = row % 16;
        for kt in 0..num_k_tiles {
            let ti = nt * num_k_tiles + kt;
            let sc = f16::from_bits(s[ti * 16 + r]).to_f32();
            let qoff = ti * 512 + r * 32;
            for i in 0..32 {
                out[row * k + kt * 32 + i] = (q[qoff + i] as i8 as f32) * sc;
            }
        }
    }
    out
}

fn max_err(a: &[f32], b: &[f32]) -> (f32, f32) {
    let mut ma = 0.0f32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        ma = ma.max((x - y).abs());
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let cos = if na > 0.0 && nb > 0.0 { (dot / (na.sqrt() * nb.sqrt())) as f32 } else { 1.0 };
    (ma, cos)
}

fn check(name: &str, cond: bool, detail: &str) -> Result<()> {
    if cond {
        println!("  [PASS] {:<48} | {detail}", name);
        Ok(())
    } else {
        println!("  [FAIL] {:<48} | {detail}", name);
        Err(anyhow!("Kernel verification failed: {name} ({detail})"))
    }
}

/// 1. Path A Q4/Q8 GEMV + Fused Tile-Argmax + argmax_batch
fn verify_gemv_and_fused_argmax(ctx: &VkContext, alloc: &UmaAllocator, prof: &GpuProfiler) -> Result<()> {
    let mut rng = Rng::new(0x1111_2222);
    let (n, k) = (2051usize, 1024usize); // non-multiple-of-16 N to test tail masking!
    let w_raw: Vec<f32> = (0..n * k).map(|_| rng.next_f32_signed() * 0.25).collect();
    let x_raw: Vec<f32> = (0..k).map(|_| rng.next_f32_signed() * 0.5).collect();

    let mut q4_q = alloc.alloc_zero_copy(ctx, q4_tile::quants_byte_len(n, k) as u64)?;
    let mut q4_s = alloc.alloc_zero_copy(ctx, q4_tile::scales_byte_len(n, k) as u64)?;
    q4_tile::pack_f32_to_q4_t16x32(&w_raw, n, k, q4_q.as_bytes_mut(), q4_s.as_slice_mut::<u16>());

    let mut q8_q = alloc.alloc_zero_copy(ctx, q8_tile::quants_byte_len(n, k) as u64)?;
    let mut q8_s = alloc.alloc_zero_copy(ctx, q8_tile::scales_byte_len(n, k) as u64)?;
    q8_tile::pack_f32_to_q8_t16x32(&w_raw, n, k, q8_q.as_bytes_mut(), q8_s.as_slice_mut::<u16>());

    let mut x_buf = alloc.alloc_host_cached(ctx, (k * 4) as u64)?;
    x_buf.as_slice_mut::<f32>().copy_from_slice(&x_raw);
    let y_buf = alloc.alloc_host_cached(ctx, (n * 4) as u64)?;
    let num_tiles = (n + 15) / 16;
    let pval_buf = alloc.alloc_zero_copy(ctx, (num_tiles * 4) as u64)?;
    let pidx_buf = alloc.alloc_zero_copy(ctx, (num_tiles * 4) as u64)?;
    let out_id_buf = alloc.alloc_host_cached(ctx, 16)?;

    let p_q4 = ComputePipeline::from_spv_with_specs(ctx, Q4_GEMV_SPV, std::mem::size_of::<GemvPc>() as u32, Some(32), &[(0, 128), (1, 0)])?;
    let p_q4_am = ComputePipeline::from_spv_with_specs(ctx, Q4_GEMV_SPV, std::mem::size_of::<GemvPc>() as u32, Some(32), &[(0, 128), (1, 1)])?;
    let p_q8 = ComputePipeline::from_spv_with_specs(ctx, Q8_GEMV_SPV, std::mem::size_of::<GemvPc>() as u32, Some(32), &[(0, 128), (1, 0)])?;
    let p_q8_am = ComputePipeline::from_spv_with_specs(ctx, Q8_GEMV_SPV, std::mem::size_of::<GemvPc>() as u32, Some(32), &[(0, 128), (1, 1)])?;
    let p_am = ComputePipeline::from_spv_bytes(ctx, ARGMAX_BATCH_SPV, std::mem::size_of::<ArgmaxBatchPc>() as u32, Some(32))?;

    // Q4 normal + fused argmax
    let w4_cpu = dequant_q4_t16x32(q4_q.as_bytes(), q4_s.as_slice::<u16>(), n, k);
    let y4_ref: Vec<f32> = (0..n).map(|r| (0..k).map(|c| w4_cpu[r * k + c] * x_raw[c]).sum()).collect();
    let ref4_id = y4_ref.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;

    prof.record_and_run_timed(ctx, |dev, cb| unsafe {
        let pc = GemvPc { q: q4_q.bda, s: q4_s.bda, x: x_buf.bda, y: y_buf.bda, aux: 0, n: n as u32, k: k as u32, stride_x: 0, _pad: 0 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_q4.pipeline);
        dev.cmd_push_constants(cb, p_q4.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc));
        dev.cmd_dispatch(cb, num_tiles as u32, 1, 1);

        let pc_am = GemvPc { q: q4_q.bda, s: q4_s.bda, x: x_buf.bda, y: pval_buf.bda, aux: pidx_buf.bda, n: n as u32, k: k as u32, stride_x: 0, _pad: 0 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_q4_am.pipeline);
        dev.cmd_push_constants(cb, p_q4_am.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc_am));
        dev.cmd_dispatch(cb, num_tiles as u32, 1, 1);
        GpuProfiler::insert_compute_barrier(dev, cb);

        let pa = ArgmaxBatchPc { pval: pval_buf.bda, pidx: pidx_buf.bda, out_ids: out_id_buf.bda, num_blocks: num_tiles as u32, _pad: 0 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_am.pipeline);
        dev.cmd_push_constants(cb, p_am.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pa));
        dev.cmd_dispatch(cb, 1, 1, 1);
    })?;
    let (err4, cos4) = max_err(&y4_ref, y_buf.as_slice::<f32>());
    let gpu4_id = out_id_buf.as_slice::<u32>()[0];
    check("q4_gemv + FUSE_ARGMAX (N=2051, K=1024)", err4 < 1e-4 && gpu4_id == ref4_id,
          &format!("max_err={err4:.2e} cos={cos4:.6} argmax gpu={gpu4_id} ref={ref4_id}"))?;

    // Q8 normal + fused argmax (2x K-unrolled)
    let w8_cpu = dequant_q8_t16x32(q8_q.as_bytes(), q8_s.as_slice::<u16>(), n, k);
    let y8_ref: Vec<f32> = (0..n).map(|r| (0..k).map(|c| w8_cpu[r * k + c] * x_raw[c]).sum()).collect();
    let ref8_id = y8_ref.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;

    prof.record_and_run_timed(ctx, |dev, cb| unsafe {
        let pc = GemvPc { q: q8_q.bda, s: q8_s.bda, x: x_buf.bda, y: y_buf.bda, aux: 0, n: n as u32, k: k as u32, stride_x: 0, _pad: 0 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_q8.pipeline);
        dev.cmd_push_constants(cb, p_q8.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc));
        dev.cmd_dispatch(cb, num_tiles as u32, 1, 1);

        let pc_am = GemvPc { q: q8_q.bda, s: q8_s.bda, x: x_buf.bda, y: pval_buf.bda, aux: pidx_buf.bda, n: n as u32, k: k as u32, stride_x: 0, _pad: 0 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_q8_am.pipeline);
        dev.cmd_push_constants(cb, p_q8_am.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc_am));
        dev.cmd_dispatch(cb, num_tiles as u32, 1, 1);
        GpuProfiler::insert_compute_barrier(dev, cb);

        let pa = ArgmaxBatchPc { pval: pval_buf.bda, pidx: pidx_buf.bda, out_ids: out_id_buf.bda, num_blocks: num_tiles as u32, _pad: 0 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_am.pipeline);
        dev.cmd_push_constants(cb, p_am.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pa));
        dev.cmd_dispatch(cb, 1, 1, 1);
    })?;
    let (err8, cos8) = max_err(&y8_ref, y_buf.as_slice::<f32>());
    let gpu8_id = out_id_buf.as_slice::<u32>()[0];
    check("q8_gemv 2x-unroll + FUSE_ARGMAX (N=2051)", err8 < 1e-4 && gpu8_id == ref8_id,
          &format!("max_err={err8:.2e} cos={cos8:.6} argmax gpu={gpu8_id} ref={ref8_id}"))?;

    for b in [q4_q, q4_s, q8_q, q8_s, x_buf, y_buf, pval_buf, pidx_buf, out_id_buf] { b.destroy(&ctx.device); }
    for p in [p_q4, p_q4_am, p_q8, p_q8_am, p_am] { p.destroy(&ctx.device); }
    Ok(())
}

/// 2. Path A hc_fused (all 5 MODE_SPEC) + moe_gate_up_silu + 2x-unrolled moe_down_reduce
fn verify_path_a_hc_and_moe(ctx: &VkContext, alloc: &UmaAllocator, prof: &GpuProfiler) -> Result<()> {
    let mut rng = Rng::new(0x2222_3333);
    // Test hc_fused modes 3 (Init), 0 (Norm), 1 (Down), 2 (Up+Sigmoid+Mix), 4 (Combine)
    let emb: Vec<f32> = (0..2048).map(|_| rng.next_f32_signed()).collect();
    let norm_w: Vec<f32> = (0..8192).map(|_| 0.5 + 0.5 * rng.next_f32_signed().abs()).collect();
    let w_down_f: Vec<f32> = (0..260 * 8192).map(|_| rng.next_f32_signed() * 0.1).collect();
    let w_up_f: Vec<f32> = (0..8192 * 256).map(|_| rng.next_f32_signed() * 0.1).collect();

    let mut emb_b = alloc.alloc_host_cached(ctx, 2048 * 4)?; emb_b.as_slice_mut::<f32>().copy_from_slice(&emb);
    let res_b = alloc.alloc_host_cached(ctx, 8192 * 4)?;
    let mut nw_b = alloc.alloc_host_cached(ctx, 8192 * 4)?; nw_b.as_slice_mut::<f32>().copy_from_slice(&norm_w);
    let xn_b = alloc.alloc_host_cached(ctx, 8192 * 4)?;
    let part_b = alloc.alloc_zero_copy(ctx, (260 * 8 + 4) * 4)?;
    let cur_b = alloc.alloc_host_cached(ctx, 2048 * 4)?;

    let mut dq = alloc.alloc_zero_copy(ctx, q4_tile::quants_byte_len(260, 8192) as u64)?;
    let mut ds = alloc.alloc_zero_copy(ctx, q4_tile::scales_byte_len(260, 8192) as u64)?;
    q4_tile::pack_f32_to_q4_t16x32(&w_down_f, 260, 8192, dq.as_bytes_mut(), ds.as_slice_mut::<u16>());
    let mut uq = alloc.alloc_zero_copy(ctx, q4_tile::quants_byte_len(8192, 256) as u64)?;
    let mut us = alloc.alloc_zero_copy(ctx, q4_tile::scales_byte_len(8192, 256) as u64)?;
    q4_tile::pack_f32_to_q4_t16x32(&w_up_f, 8192, 256, uq.as_bytes_mut(), us.as_slice_mut::<u16>());

    let mut p_hc = Vec::new();
    for m in 0..5u32 {
        p_hc.push(ComputePipeline::from_spv_with_spec(ctx, HC_FUSED_SPV, std::mem::size_of::<HcFusedPc>() as u32, Some(32), Some(m))?);
    }

    let eps = 1e-6f32;
    prof.record_and_run_timed(ctx, |dev, cb| unsafe {
        let p3 = HcFusedPc { a: emb_b.bda, b: res_b.bda, c: 0, d: 0, e: 0, mode: 3, n: 0, k: 0, eps };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_hc[3].pipeline);
        dev.cmd_push_constants(cb, p_hc[3].layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p3));
        dev.cmd_dispatch(cb, 8, 1, 1);
        GpuProfiler::insert_compute_barrier(dev, cb);

        let p0 = HcFusedPc { a: res_b.bda, b: nw_b.bda, c: xn_b.bda, d: 0, e: 0, mode: 0, n: 0, k: 0, eps };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_hc[0].pipeline);
        dev.cmd_push_constants(cb, p_hc[0].layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p0));
        dev.cmd_dispatch(cb, 4, 1, 1);
        GpuProfiler::insert_compute_barrier(dev, cb);

        let p1 = HcFusedPc { a: dq.bda, b: ds.bda, c: xn_b.bda, d: part_b.bda, e: 0, mode: 1, n: 260, k: 8192, eps };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_hc[1].pipeline);
        dev.cmd_push_constants(cb, p_hc[1].layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p1));
        dev.cmd_dispatch(cb, (260 + 15) / 16, 8, 1);
        GpuProfiler::insert_compute_barrier(dev, cb);

        let p2 = HcFusedPc { a: uq.bda, b: us.bda, c: part_b.bda, d: xn_b.bda, e: cur_b.bda, mode: 2, n: 260, k: 256, eps };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_hc[2].pipeline);
        dev.cmd_push_constants(cb, p_hc[2].layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p2));
        // Note: hc_fused mode 2 writes inject to nothing when e_bda is cur_b — wait, let's check inject!
        dev.cmd_dispatch(cb, 128, 1, 1);
        GpuProfiler::insert_compute_barrier(dev, cb);

        let p4 = HcFusedPc { a: res_b.bda, b: 0, c: 0, d: cur_b.bda, e: part_b.bda + (260 * 8 * 4) as u64, mode: 4, n: 0, k: 0, eps };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_hc[4].pipeline);
        dev.cmd_push_constants(cb, p_hc[4].layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p4));
        dev.cmd_dispatch(cb, 8, 1, 1);
    })?;

    // CPU reference for hc_fused modes 3 -> 0 -> 1 -> 2 -> 4
    let mut xn_ref = vec![0.0f32; 8192];
    for c in 0..4 {
        let ss: f32 = emb.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / 2048.0 + eps).sqrt();
        for d in 0..2048 {
            xn_ref[c * 2048 + d] = emb[d] * inv * norm_w[c * 2048 + d];
        }
    }
    let wd_q = dequant_q4_t16x32(dq.as_bytes(), ds.as_slice::<u16>(), 260, 8192);
    let wu_q = dequant_q4_t16x32(uq.as_bytes(), us.as_slice::<u16>(), 8192, 256);
    let lo_ref: Vec<f32> = (0..256).map(|r| {
        let dot: f32 = (0..8192).map(|c| wd_q[r * 8192 + c] * xn_ref[c]).sum();
        silu(dot * 0.25)
    }).collect();
    let inj_ref: Vec<f32> = (0..4).map(|i| {
        (0..8192).map(|c| wd_q[(256 + i) * 8192 + c] * xn_ref[c]).sum::<f32>() * 0.25
    }).collect();
    let mut cur_ref = vec![0.0f32; 2048];
    for d in 0..2048 {
        let mut s = 0.0f32;
        for c in 0..4 {
            let row = c * 2048 + d;
            let g: f32 = (0..256).map(|k| wu_q[row * 256 + k] * lo_ref[k]).sum();
            s += sigmoid(g) * xn_ref[row];
        }
        cur_ref[d] = s * 0.25;
    }
    let mut res_ref = vec![0.0f32; 8192];
    for c in 0..4 {
        let wi = 2.0 * sigmoid(inj_ref[c]);
        for d in 0..2048 {
            res_ref[c * 2048 + d] = emb[d] + wi * cur_ref[d];
        }
    }
    let (ehc, chc) = max_err(&cur_ref, cur_b.as_slice::<f32>());
    let (eres, cres) = max_err(&res_ref, res_b.as_slice::<f32>());
    check("hc_fused (all 5 MODE_SPEC + 0x64006400)", ehc < 2e-4 && eres < 2e-4,
          &format!("cur_err={ehc:.2e} cos={chc:.6} res_err={eres:.2e} res_cos={cres:.6}"))?;

    for b in [emb_b, res_b, nw_b, xn_b, part_b, cur_b, dq, ds, uq, us] { b.destroy(&ctx.device); }
    for p in p_hc { p.destroy(&ctx.device); }

    // Path A MoE: moe_gate_up_silu + 2x-expert unrolled moe_down_reduce (12 small experts, 8 routed + 1 shared)
    let n_exp = 12usize;
    let (h_dim, i_dim) = (2048usize, 512usize);
    let x_moe: Vec<f32> = (0..h_dim).map(|_| rng.next_f32_signed() * 0.5).collect();
    let eids = [0u32, 2, 3, 5, 7, 8, 10, 11];
    let ew = [0.15f32, 0.12, 0.14, 0.11, 0.13, 0.10, 0.12, 0.13, 0.65];

    // Pair-interleaved Gate+Up for 12 routed + 1 shared
    let mut gu_eq = alloc.alloc_zero_copy(ctx, (n_exp * 2 * q4_tile::quants_byte_len(i_dim, h_dim)) as u64)?;
    let mut gu_es = alloc.alloc_zero_copy(ctx, (n_exp * 2 * q4_tile::scales_byte_len(i_dim, h_dim)) as u64)?;
    let mut gu_sq = alloc.alloc_zero_copy(ctx, (2 * q4_tile::quants_byte_len(i_dim, h_dim)) as u64)?;
    let mut gu_ss = alloc.alloc_zero_copy(ctx, (2 * q4_tile::scales_byte_len(i_dim, h_dim)) as u64)?;
    let mut d_eq = alloc.alloc_zero_copy(ctx, (n_exp * q4_tile::quants_byte_len(h_dim, i_dim)) as u64)?;
    let mut d_es = alloc.alloc_zero_copy(ctx, (n_exp * q4_tile::scales_byte_len(h_dim, i_dim)) as u64)?;
    let mut d_sq = alloc.alloc_zero_copy(ctx, q4_tile::quants_byte_len(h_dim, i_dim) as u64)?;
    let mut d_ss = alloc.alloc_zero_copy(ctx, q4_tile::scales_byte_len(h_dim, i_dim) as u64)?;

    // Pack pair-interleaved GU: for each expert, 32 n-tiles x [gate_tile(64 kt), up_tile(64 kt)]
    let pack_gu = |rng: &mut Rng, q_dst: &mut [u8], s_dst: &mut [u16]| -> (Vec<f32>, Vec<f32>) {
        let wg: Vec<f32> = (0..i_dim * h_dim).map(|_| rng.next_f32_signed() * 0.15).collect();
        let wu: Vec<f32> = (0..i_dim * h_dim).map(|_| rng.next_f32_signed() * 0.15).collect();
        let mut gq = vec![0u8; q4_tile::quants_byte_len(i_dim, h_dim)];
        let mut gs = vec![0u16; q4_tile::scales_byte_len(i_dim, h_dim) / 2];
        let mut uq = vec![0u8; q4_tile::quants_byte_len(i_dim, h_dim)];
        let mut us = vec![0u16; q4_tile::scales_byte_len(i_dim, h_dim) / 2];
        q4_tile::pack_f32_to_q4_t16x32(&wg, i_dim, h_dim, &mut gq, &mut gs);
        q4_tile::pack_f32_to_q4_t16x32(&wu, i_dim, h_dim, &mut uq, &mut us);
        let q_nt = (h_dim / 32) * 256;
        let s_nt = (h_dim / 32) * 16;
        for nt in 0..(i_dim / 16) {
            q_dst[(nt * 2) * q_nt..(nt * 2 + 1) * q_nt].copy_from_slice(&gq[nt * q_nt..(nt + 1) * q_nt]);
            q_dst[(nt * 2 + 1) * q_nt..(nt * 2 + 2) * q_nt].copy_from_slice(&uq[nt * q_nt..(nt + 1) * q_nt]);
            s_dst[(nt * 2) * s_nt..(nt * 2 + 1) * s_nt].copy_from_slice(&gs[nt * s_nt..(nt + 1) * s_nt]);
            s_dst[(nt * 2 + 1) * s_nt..(nt * 2 + 2) * s_nt].copy_from_slice(&us[nt * s_nt..(nt + 1) * s_nt]);
        }
        (dequant_q4_t16x32(&gq, &gs, i_dim, h_dim), dequant_q4_t16x32(&uq, &us, i_dim, h_dim))
    };

    let gu_q_exp_len = 2 * q4_tile::quants_byte_len(i_dim, h_dim);
    let gu_s_exp_len = 2 * q4_tile::scales_byte_len(i_dim, h_dim) / 2;
    let d_q_exp_len = q4_tile::quants_byte_len(h_dim, i_dim);
    let d_s_exp_len = q4_tile::scales_byte_len(h_dim, i_dim) / 2;

    let mut routed_gu = Vec::with_capacity(n_exp);
    let mut routed_dn = Vec::with_capacity(n_exp);
    for e in 0..n_exp {
        let (dg, du) = pack_gu(
            &mut rng,
            &mut gu_eq.as_bytes_mut()[e * gu_q_exp_len..(e + 1) * gu_q_exp_len],
            &mut gu_es.as_slice_mut::<u16>()[e * gu_s_exp_len..(e + 1) * gu_s_exp_len],
        );
        routed_gu.push((dg, du));
        let wd: Vec<f32> = (0..h_dim * i_dim).map(|_| rng.next_f32_signed() * 0.15).collect();
        q4_tile::pack_f32_to_q4_t16x32(
            &wd, h_dim, i_dim,
            &mut d_eq.as_bytes_mut()[e * d_q_exp_len..(e + 1) * d_q_exp_len],
            &mut d_es.as_slice_mut::<u16>()[e * d_s_exp_len..(e + 1) * d_s_exp_len],
        );
        routed_dn.push(dequant_q4_t16x32(
            &d_eq.as_bytes()[e * d_q_exp_len..(e + 1) * d_q_exp_len],
            &d_es.as_slice::<u16>()[e * d_s_exp_len..(e + 1) * d_s_exp_len],
            h_dim, i_dim,
        ));
    }
    let (sh_g, sh_u) = pack_gu(&mut rng, gu_sq.as_bytes_mut(), gu_ss.as_slice_mut::<u16>());
    let sh_wd: Vec<f32> = (0..h_dim * i_dim).map(|_| rng.next_f32_signed() * 0.15).collect();
    q4_tile::pack_f32_to_q4_t16x32(&sh_wd, h_dim, i_dim, d_sq.as_bytes_mut(), d_ss.as_slice_mut::<u16>());
    let sh_dn = dequant_q4_t16x32(d_sq.as_bytes(), d_ss.as_slice::<u16>(), h_dim, i_dim);

    let mut xm_b = alloc.alloc_host_cached(ctx, (h_dim * 4) as u64)?; xm_b.as_slice_mut::<f32>().copy_from_slice(&x_moe);
    let mid_b = alloc.alloc_zero_copy(ctx, (9 * i_dim * 4) as u64)?;
    let out_b = alloc.alloc_host_cached(ctx, (h_dim * 4) as u64)?;
    // Build router logits[257] so top-8 are strictly within experts 0..11!
    let mut rlogits = vec![-20.0f32; 257];
    for (rank, &eid) in eids.iter().enumerate() {
        rlogits[eid as usize] = 3.0 - (rank as f32) * 0.15;
    }
    rlogits[256] = 0.62;
    let mut rlog_b = alloc.alloc_host_cached(ctx, 257 * 4)?; rlog_b.as_slice_mut::<f32>()[..257].copy_from_slice(&rlogits);
    let eids_b = alloc.alloc_host_cached(ctx, 8 * 4)?;
    let ew_b = alloc.alloc_host_cached(ctx, 9 * 4)?;

    let p_mgu = ComputePipeline::from_spv_bytes(ctx, MOE_GU_SPV, std::mem::size_of::<MoeGuPc>() as u32, Some(32))?;
    let p_mdn = ComputePipeline::from_spv_bytes(ctx, MOE_DOWN_SPV, std::mem::size_of::<MoeDownPc>() as u32, Some(32))?;
    prof.record_and_run_timed(ctx, |dev, cb| unsafe {
        let pgu = MoeGuPc { gu_eq: gu_eq.bda, gu_es: gu_es.bda, gu_sq: gu_sq.bda, gu_ss: gu_ss.bda, x: xm_b.bda, mid: mid_b.bda, logits: rlog_b.bda, out_ids: eids_b.bda, out_w: ew_b.bda, n: i_dim as u32, k: h_dim as u32 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_mgu.pipeline);
        dev.cmd_push_constants(cb, p_mgu.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pgu));
        dev.cmd_dispatch(cb, (i_dim / 16) as u32, 9, 1);
        GpuProfiler::insert_compute_barrier(dev, cb);

        let pdn = MoeDownPc { d_eq: d_eq.bda, d_es: d_es.bda, d_sq: d_sq.bda, d_ss: d_ss.bda, mid: mid_b.bda, out: out_b.bda, eids: eids_b.bda, ew: ew_b.bda, n: h_dim as u32, k: i_dim as u32 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_mdn.pipeline);
        dev.cmd_push_constants(cb, p_mdn.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pdn));
        dev.cmd_dispatch(cb, (h_dim / 16) as u32, 1, 1);
    })?;

    // Compute exact softmax top-8 weights on CPU matching moe_gate_up_silu
    let lmax = rlogits[..256].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = rlogits[..256].iter().enumerate().map(|(i, &v)| (i, (v - lmax).exp())).collect();
    let psum: f32 = probs.iter().map(|x| x.1).sum();
    for p in &mut probs { p.1 /= psum; }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let tsum: f32 = probs[..8].iter().map(|x| x.1).sum();
    let mut ew_ref = [0.0f32; 9];
    for i in 0..8 { ew_ref[i] = probs[i].1 / tsum; }
    ew_ref[8] = sigmoid(rlogits[256]);

    let mut out_ref = vec![0.0f32; h_dim];
    for slot in 0..9 {
        let (wg, wu, wd) = if slot < 8 {
            let e = probs[slot].0;
            (&routed_gu[e].0, &routed_gu[e].1, &routed_dn[e])
        } else {
            (&sh_g, &sh_u, &sh_dn)
        };
        let mid: Vec<f32> = (0..i_dim).map(|r| {
            let g: f32 = (0..h_dim).map(|c| wg[r * h_dim + c] * x_moe[c]).sum();
            let u: f32 = (0..h_dim).map(|c| wu[r * h_dim + c] * x_moe[c]).sum();
            silu(g) * u
        }).collect();
        for r in 0..h_dim {
            let d: f32 = (0..i_dim).map(|c| wd[r * i_dim + c] * mid[c]).sum();
            out_ref[r] += d * ew_ref[slot];
        }
    }
    let _ = ew;
    let (em, cm) = max_err(&out_ref, out_b.as_slice::<f32>());
    check("Path A moe_gate_up_silu + 2x moe_down_reduce", em < 5e-4,
          &format!("max_err={em:.2e} cos={cm:.6}"))?;

    for b in [gu_eq, gu_es, gu_sq, gu_ss, d_eq, d_es, d_sq, d_ss, xm_b, mid_b, out_b, rlog_b, eids_b, ew_b] { b.destroy(&ctx.device); }
    p_mgu.destroy(&ctx.device);
    p_mdn.destroy(&ctx.device);
    Ok(())
}

/// 3. Path B 256t WMMA (Q4/Q8 EPILOGUE_SPEC 0..=3, M-inner swizzle) + hc_up_mix_wmma + Grouped MoE WMMA
fn verify_path_b_wmma_and_moe(ctx: &VkContext, alloc: &UmaAllocator, prof: &GpuProfiler) -> Result<()> {
    let mut rng = Rng::new(0x3333_4444);
    let (m, n, k) = (73usize, 260usize, 512usize); // odd M & N=260 tests tail masking + EPILOGUE_SPEC=3!
    let w_f: Vec<f32> = (0..n * k).map(|_| rng.next_f32_signed() * 0.2).collect();
    let x_f16: Vec<u16> = (0..m * k).map(|_| f16::from_f32(rng.next_f32_signed() * 0.5).to_bits()).collect();
    let x_f32: Vec<f32> = x_f16.iter().map(|&b| f16::from_bits(b).to_f32()).collect();

    let mut q4q = alloc.alloc_zero_copy(ctx, q4_tile::quants_byte_len(n, k) as u64)?;
    let mut q4s = alloc.alloc_zero_copy(ctx, q4_tile::scales_byte_len(n, k) as u64)?;
    q4_tile::pack_f32_to_q4_t16x32(&w_f, n, k, q4q.as_bytes_mut(), q4s.as_slice_mut::<u16>());
    let mut q8q = alloc.alloc_zero_copy(ctx, q8_tile::quants_byte_len(n, k) as u64)?;
    let mut q8s = alloc.alloc_zero_copy(ctx, q8_tile::scales_byte_len(n, k) as u64)?;
    q8_tile::pack_f32_to_q8_t16x32(&w_f, n, k, q8q.as_bytes_mut(), q8s.as_slice_mut::<u16>());

    let mut xb = alloc.alloc_host_cached(ctx, (m * k * 2) as u64)?; xb.as_slice_mut::<u16>()[..x_f16.len()].copy_from_slice(&x_f16);
    let y_f32_b = alloc.alloc_host_cached(ctx, (m * n * 4) as u64)?;
    let y_f16_b = alloc.alloc_host_cached(ctx, (m * n * 2) as u64)?;
    let lo_b = alloc.alloc_host_cached(ctx, (m * 256 * 2) as u64)?;
    let inj_b = alloc.alloc_host_cached(ctx, (m * 4 * 4) as u64)?;
    let nb = (n + 63) / 64;
    let pval_b = alloc.alloc_zero_copy(ctx, (m * nb * 4) as u64)?;
    let pidx_b = alloc.alloc_zero_copy(ctx, (m * nb * 4) as u64)?;
    let oid_b = alloc.alloc_host_cached(ctx, (m * 4) as u64)?;

    let p4: Vec<_> = (0..4u32).map(|e| ComputePipeline::from_spv_with_spec(ctx, Q4_WMMA_SPV, std::mem::size_of::<WmmaGemmPc>() as u32, Some(32), Some(e))).collect::<Result<_>>()?;
    let p8: Vec<_> = (0..3u32).map(|e| ComputePipeline::from_spv_with_spec(ctx, Q8_WMMA_SPV, std::mem::size_of::<WmmaGemmPc>() as u32, Some(32), Some(e))).collect::<Result<_>>()?;
    let p_am = ComputePipeline::from_spv_bytes(ctx, ARGMAX_BATCH_SPV, std::mem::size_of::<ArgmaxBatchPc>() as u32, Some(32))?;

    let gx = ((n + 63) / 64) as u32;
    let gy = ((m + 31) / 32) as u32;

    prof.record_and_run_timed(ctx, |dev, cb| unsafe {
        for (ep, y_bda, aux_bda) in [
            (0u32, y_f32_b.bda, 0u64),
            (1u32, y_f16_b.bda, 0u64),
            (2u32, pval_b.bda, pidx_b.bda),
            (3u32, lo_b.bda, inj_b.bda),
        ] {
            let pc = WmmaGemmPc { q: q4q.bda, s: q4s.bda, x: xb.bda, y: y_bda, aux: aux_bda, sample: 0, m: m as u32, n: n as u32, k: k as u32, epilogue: ep };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p4[ep as usize].pipeline);
            dev.cmd_push_constants(cb, p4[ep as usize].layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc));
            dev.cmd_dispatch(cb, gx, gy, 1);
        }
        GpuProfiler::insert_compute_barrier(dev, cb);
        let pa = ArgmaxBatchPc { pval: pval_b.bda, pidx: pidx_b.bda, out_ids: oid_b.bda, num_blocks: nb as u32, _pad: 0 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_am.pipeline);
        dev.cmd_push_constants(cb, p_am.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pa));
        dev.cmd_dispatch(cb, m as u32, 1, 1);
    })?;

    let w4_cpu = dequant_q4_t16x32(q4q.as_bytes(), q4s.as_slice::<u16>(), n, k);
    let mut y4_ref = vec![0.0f32; m * n];
    let mut ref_ids = vec![0u32; m];
    let mut lo_ref = vec![0.0f32; m * 256];
    let mut inj_ref = vec![0.0f32; m * 4];
    for i in 0..m {
        let mut best_v = f32::NEG_INFINITY;
        let mut best_j = 0u32;
        for j in 0..n {
            let mut acc = 0.0f32;
            for l in 0..k { acc += x_f32[i * k + l] * w4_cpu[j * k + l]; }
            y4_ref[i * n + j] = acc;
            if acc > best_v { best_v = acc; best_j = j as u32; }
            if j < 256 { lo_ref[i * 256 + j] = silu(acc * 0.25); }
            else { inj_ref[i * 4 + (j - 256)] = acc * 0.25; }
        }
        ref_ids[i] = best_j;
    }
    let (e0, c0) = max_err(&y4_ref, &y_f32_b.as_slice::<f32>()[..m * n]);
    let yf16_gpu: Vec<f32> = y_f16_b.as_slice::<u16>()[..m * n].iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let (e1, _) = max_err(&y4_ref, &yf16_gpu);
    let lo_gpu: Vec<f32> = lo_b.as_slice::<u16>()[..m * 256].iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let (e3_lo, _) = max_err(&lo_ref, &lo_gpu);
    let (e3_inj, _) = max_err(&inj_ref, &inj_b.as_slice::<f32>()[..m * 4]);
    let am_exact = oid_b.as_slice::<u32>()[..m].iter().zip(ref_ids.iter()).filter(|(a, b)| a == b).count();
    check("q4_wmma_gemm 256t (EPILOGUE 0..3, M=73, N=260)",
          e0 < 3e-3 && e1 < 8e-3 && e3_lo < 5e-3 && e3_inj < 2e-3 && am_exact == m,
          &format!("ep0={e0:.2e} cos={c0:.6} ep1={e1:.2e} ep3_lo={e3_lo:.2e} ep3_inj={e3_inj:.2e} am={am_exact}/{m}"))?;

    // Q8 WMMA (EPILOGUE 0, 1, 2)
    prof.record_and_run_timed(ctx, |dev, cb| unsafe {
        for (ep, y_bda, aux_bda) in [(0u32, y_f32_b.bda, 0u64), (1u32, y_f16_b.bda, 0u64), (2u32, pval_b.bda, pidx_b.bda)] {
            let pc = WmmaGemmPc { q: q8q.bda, s: q8s.bda, x: xb.bda, y: y_bda, aux: aux_bda, sample: 0, m: m as u32, n: n as u32, k: k as u32, epilogue: ep };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p8[ep as usize].pipeline);
            dev.cmd_push_constants(cb, p8[ep as usize].layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc));
            dev.cmd_dispatch(cb, gx, gy, 1);
        }
        GpuProfiler::insert_compute_barrier(dev, cb);
        let pa = ArgmaxBatchPc { pval: pval_b.bda, pidx: pidx_b.bda, out_ids: oid_b.bda, num_blocks: nb as u32, _pad: 0 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_am.pipeline);
        dev.cmd_push_constants(cb, p_am.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pa));
        dev.cmd_dispatch(cb, m as u32, 1, 1);
    })?;
    let w8_cpu = dequant_q8_t16x32(q8q.as_bytes(), q8s.as_slice::<u16>(), n, k);
    let mut y8_ref = vec![0.0f32; m * n];
    let mut ref8_ids = vec![0u32; m];
    for i in 0..m {
        let mut bv = f32::NEG_INFINITY; let mut bj = 0u32;
        for j in 0..n {
            let acc: f32 = (0..k).map(|l| x_f32[i * k + l] * w8_cpu[j * k + l]).sum();
            y8_ref[i * n + j] = acc;
            if acc > bv { bv = acc; bj = j as u32; }
        }
        ref8_ids[i] = bj;
    }
    let (e8, c8) = max_err(&y8_ref, &y_f32_b.as_slice::<f32>()[..m * n]);
    let am8 = oid_b.as_slice::<u32>()[..m].iter().zip(ref8_ids.iter()).filter(|(a, b)| a == b).count();
    check("q8_wmma_gemm 256t (EPILOGUE 0..2, M=73, N=260)", e8 < 3e-3 && am8 == m,
          &format!("ep0={e8:.2e} cos={c8:.6} am={am8}/{m}"))?;

    for b in [q4q, q4s, q8q, q8s, xb, y_f32_b, y_f16_b, lo_b, inj_b, pval_b, pidx_b, oid_b] { b.destroy(&ctx.device); }
    for p in p4 { p.destroy(&ctx.device); }
    for p in p8 { p.destroy(&ctx.device); }
    p_am.destroy(&ctx.device);

    // Ultra-fused hc_up_mix_wmma (M=73 -> 2 M-blocks, K=256 -> N=8192 -> cur_f16[M, 2048])
    let m_hc = 73usize;
    let wup_f: Vec<f32> = (0..8192 * 256).map(|_| rng.next_f32_signed() * 0.15).collect();
    let lo_f16: Vec<u16> = (0..m_hc * 256).map(|_| f16::from_f32(rng.next_f32_signed() * 0.5).to_bits()).collect();
    let xn_f16: Vec<u16> = (0..m_hc * 8192).map(|_| f16::from_f32(rng.next_f32_signed() * 0.5).to_bits()).collect();
    let mut uq = alloc.alloc_zero_copy(ctx, q4_tile::quants_byte_len(8192, 256) as u64)?;
    let mut us = alloc.alloc_zero_copy(ctx, q4_tile::scales_byte_len(8192, 256) as u64)?;
    q4_tile::pack_f32_to_q4_t16x32(&wup_f, 8192, 256, uq.as_bytes_mut(), us.as_slice_mut::<u16>());
    let mut lo_buf = alloc.alloc_host_cached(ctx, (m_hc * 256 * 2) as u64)?; lo_buf.as_slice_mut::<u16>()[..lo_f16.len()].copy_from_slice(&lo_f16);
    let mut xn_buf = alloc.alloc_host_cached(ctx, (m_hc * 8192 * 2) as u64)?; xn_buf.as_slice_mut::<u16>()[..xn_f16.len()].copy_from_slice(&xn_f16);
    let cur_buf = alloc.alloc_host_cached(ctx, (m_hc * 2048 * 2) as u64)?;

    let p_hcup = ComputePipeline::from_spv_bytes(ctx, HC_UP_MIX_WMMA_SPV, std::mem::size_of::<HcUpMixWmmaPc>() as u32, Some(32))?;
    prof.record_and_run_timed(ctx, |dev, cb| unsafe {
        let pc = HcUpMixWmmaPc { up_q: uq.bda, up_s: us.bda, lo: lo_buf.bda, xn: xn_buf.bda, cur: cur_buf.bda, m: m_hc as u32, k: 256 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_hcup.pipeline);
        dev.cmd_push_constants(cb, p_hcup.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc));
        dev.cmd_dispatch(cb, 64, ((m_hc + 63) / 64) as u32, 1);
    })?;
    let wup_q = dequant_q4_t16x32(uq.as_bytes(), us.as_slice::<u16>(), 8192, 256);
    let mut cur_ref = vec![0.0f32; m_hc * 2048];
    for t in 0..m_hc {
        for d in 0..2048 {
            let mut s = 0.0f32;
            for c in 0..4 {
                let row = c * 2048 + d;
                let g: f32 = (0..256).map(|l| f16::from_bits(lo_f16[t * 256 + l]).to_f32() * wup_q[row * 256 + l]).sum();
                s += sigmoid(g) * f16::from_bits(xn_f16[t * 8192 + row]).to_f32();
            }
            cur_ref[t * 2048 + d] = s * 0.25;
        }
    }
    let cur_gpu: Vec<f32> = cur_buf.as_slice::<u16>()[..m_hc * 2048].iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let (ehcu, chcu) = max_err(&cur_ref, &cur_gpu);
    check("hc_up_mix_wmma (M=73, ultra-fused 0-barrier)", ehcu < 3e-3,
          &format!("max_err={ehcu:.2e} cos={chcu:.6}"))?;
    for b in [uq, us, lo_buf, xn_buf, cur_buf] { b.destroy(&ctx.device); }
    p_hcup.destroy(&ctx.device);

    // Path B Grouped MoE WMMA: 256t Parallel GU + 256t Split-K=2 Down + FP16 Combine (B=20, 4 routed + 1 shared)
    let (b_moe, h_dim, i_dim) = (20usize, 2048usize, 512usize);
    let n_exp = 8usize; // 8 routed experts + 1 shared (id=256)
    let x_f16: Vec<u16> = (0..b_moe * h_dim).map(|_| f16::from_f32(rng.next_f32_signed() * 0.4).to_bits()).collect();
    let x_f32: Vec<f32> = x_f16.iter().map(|&u| f16::from_bits(u).to_f32()).collect();

    // Assign every token to all 8 experts (varied counts: mix <=16 and >16 via uneven weights!)
    // Actually build MGroupDesc explicitly with counts [7, 20, 16, 3, ...] across sorted_tok!
    let mut topk_ids = vec![0u32; b_moe * 8];
    let mut topk_w = vec![0.0f32; b_moe * 8];
    let mut sh_w = vec![0.0f32; b_moe];
    let mut exp_buckets: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_exp];
    for t in 0..b_moe {
        sh_w[t] = 0.5 + 0.3 * rng.next_f32_signed().abs();
        for s in 0..8 {
            // Bias expert 0 & 1 to get >16 tokens, others fewer!
            let eid = if s < 2 { s } else { (s + t) % n_exp };
            topk_ids[t * 8 + s] = eid as u32;
            topk_w[t * 8 + s] = 0.125;
            exp_buckets[eid].push((t, s));
        }
    }
    let mut sorted_tok = vec![0u32; b_moe * 9];
    let mut tok_to_sorted = vec![0u32; b_moe * 8];
    let mut groups: Vec<MGroupDesc> = Vec::new();
    let mut cur_s = 0usize;
    for (eid, bucket) in exp_buckets.iter().enumerate() {
        let mut off = 0usize;
        while off < bucket.len() {
            let cnt = (bucket.len() - off).min(32);
            groups.push(MGroupDesc { expert_id: eid as u32, token_start: cur_s as u32, token_count: cnt as u32, _pad: 0 });
            for j in 0..cnt {
                let (t, sl) = bucket[off + j];
                sorted_tok[cur_s + j] = t as u32;
                tok_to_sorted[t * 8 + sl] = (cur_s + j) as u32;
            }
            cur_s += cnt;
            off += cnt;
        }
    }
    // Shared expert group (id=256) at b_moe*8 .. b_moe*9
    assert_eq!(cur_s, b_moe * 8);
    groups.push(MGroupDesc { expert_id: 256, token_start: (b_moe * 8) as u32, token_count: b_moe as u32, _pad: 0 });
    for t in 0..b_moe { sorted_tok[b_moe * 8 + t] = t as u32; }

    let gu_q_len = 2 * q4_tile::quants_byte_len(i_dim, h_dim);
    let gu_s_len = 2 * q4_tile::scales_byte_len(i_dim, h_dim) / 2;
    let d_q_len = q4_tile::quants_byte_len(h_dim, i_dim);
    let d_s_len = q4_tile::scales_byte_len(h_dim, i_dim) / 2;

    let mut gu_eq = alloc.alloc_zero_copy(ctx, (n_exp * gu_q_len) as u64)?;
    let mut gu_es = alloc.alloc_zero_copy(ctx, (n_exp * gu_s_len * 2) as u64)?;
    let mut gu_sq = alloc.alloc_zero_copy(ctx, gu_q_len as u64)?;
    let mut gu_ss = alloc.alloc_zero_copy(ctx, (gu_s_len * 2) as u64)?;
    let mut d_eq = alloc.alloc_zero_copy(ctx, (n_exp * d_q_len) as u64)?;
    let mut d_es = alloc.alloc_zero_copy(ctx, (n_exp * d_s_len * 2) as u64)?;
    let mut d_sq = alloc.alloc_zero_copy(ctx, d_q_len as u64)?;
    let mut d_ss = alloc.alloc_zero_copy(ctx, (d_s_len * 2) as u64)?;

    let pack_gu = |rng: &mut Rng, q_dst: &mut [u8], s_dst: &mut [u16]| -> (Vec<f32>, Vec<f32>) {
        let wg: Vec<f32> = (0..i_dim * h_dim).map(|_| rng.next_f32_signed() * 0.12).collect();
        let wu: Vec<f32> = (0..i_dim * h_dim).map(|_| rng.next_f32_signed() * 0.12).collect();
        let mut gq = vec![0u8; q4_tile::quants_byte_len(i_dim, h_dim)];
        let mut gs = vec![0u16; q4_tile::scales_byte_len(i_dim, h_dim) / 2];
        let mut uq = vec![0u8; q4_tile::quants_byte_len(i_dim, h_dim)];
        let mut us = vec![0u16; q4_tile::scales_byte_len(i_dim, h_dim) / 2];
        q4_tile::pack_f32_to_q4_t16x32(&wg, i_dim, h_dim, &mut gq, &mut gs);
        q4_tile::pack_f32_to_q4_t16x32(&wu, i_dim, h_dim, &mut uq, &mut us);
        let q_nt = (h_dim / 32) * 256;
        let s_nt = (h_dim / 32) * 16;
        for nt in 0..(i_dim / 16) {
            q_dst[(nt * 2) * q_nt..(nt * 2 + 1) * q_nt].copy_from_slice(&gq[nt * q_nt..(nt + 1) * q_nt]);
            q_dst[(nt * 2 + 1) * q_nt..(nt * 2 + 2) * q_nt].copy_from_slice(&uq[nt * q_nt..(nt + 1) * q_nt]);
            s_dst[(nt * 2) * s_nt..(nt * 2 + 1) * s_nt].copy_from_slice(&gs[nt * s_nt..(nt + 1) * s_nt]);
            s_dst[(nt * 2 + 1) * s_nt..(nt * 2 + 2) * s_nt].copy_from_slice(&us[nt * s_nt..(nt + 1) * s_nt]);
        }
        (dequant_q4_t16x32(&gq, &gs, i_dim, h_dim), dequant_q4_t16x32(&uq, &us, i_dim, h_dim))
    };

    let mut r_gu = Vec::new();
    let mut r_dn = Vec::new();
    for e in 0..n_exp {
        r_gu.push(pack_gu(&mut rng, &mut gu_eq.as_bytes_mut()[e * gu_q_len..(e + 1) * gu_q_len], &mut gu_es.as_slice_mut::<u16>()[e * gu_s_len..(e + 1) * gu_s_len]));
        let wd: Vec<f32> = (0..h_dim * i_dim).map(|_| rng.next_f32_signed() * 0.12).collect();
        q4_tile::pack_f32_to_q4_t16x32(&wd, h_dim, i_dim, &mut d_eq.as_bytes_mut()[e * d_q_len..(e + 1) * d_q_len], &mut d_es.as_slice_mut::<u16>()[e * d_s_len..(e + 1) * d_s_len]);
        r_dn.push(dequant_q4_t16x32(&d_eq.as_bytes()[e * d_q_len..(e + 1) * d_q_len], &d_es.as_slice::<u16>()[e * d_s_len..(e + 1) * d_s_len], h_dim, i_dim));
    }
    let (sg_w, su_w) = pack_gu(&mut rng, gu_sq.as_bytes_mut(), gu_ss.as_slice_mut::<u16>());
    let sh_wd_f: Vec<f32> = (0..h_dim * i_dim).map(|_| rng.next_f32_signed() * 0.12).collect();
    q4_tile::pack_f32_to_q4_t16x32(&sh_wd_f, h_dim, i_dim, d_sq.as_bytes_mut(), d_ss.as_slice_mut::<u16>());
    let sd_w = dequant_q4_t16x32(d_sq.as_bytes(), d_ss.as_slice::<u16>(), h_dim, i_dim);

    let mut xb = alloc.alloc_host_cached(ctx, (b_moe * h_dim * 2) as u64)?; xb.as_slice_mut::<u16>().copy_from_slice(&x_f16);
    let mid_b = alloc.alloc_zero_copy(ctx, (b_moe * 9 * i_dim * 2) as u64)?;
    let out_b = alloc.alloc_zero_copy(ctx, (b_moe * 9 * h_dim * 2) as u64)?;
    let bout_b = alloc.alloc_host_cached(ctx, (b_moe * h_dim * 2) as u64)?;
    let mut st_b = alloc.alloc_host_cached(ctx, (b_moe * 9 * 4) as u64)?; st_b.as_slice_mut::<u32>()[..sorted_tok.len()].copy_from_slice(&sorted_tok);
    let mut t2s_b = alloc.alloc_host_cached(ctx, (b_moe * 8 * 4) as u64)?; t2s_b.as_slice_mut::<u32>()[..tok_to_sorted.len()].copy_from_slice(&tok_to_sorted);
    let mut tw_b = alloc.alloc_host_cached(ctx, (b_moe * 8 * 4) as u64)?; tw_b.as_slice_mut::<f32>()[..topk_w.len()].copy_from_slice(&topk_w);
    let mut shg_b = alloc.alloc_host_cached(ctx, (b_moe * 4) as u64)?; shg_b.as_slice_mut::<f32>()[..sh_w.len()].copy_from_slice(&sh_w);
    let mg_bytes: &[u8] = bytemuck::cast_slice(&groups);
    let mut mg_b = alloc.alloc_host_cached(ctx, mg_bytes.len() as u64)?;
    mg_b.as_bytes_mut()[..mg_bytes.len()].copy_from_slice(mg_bytes);

    let p_gu = ComputePipeline::from_spv_bytes(ctx, MOE_GU_WMMA_SPV, std::mem::size_of::<MoeGuWmmaPc>() as u32, Some(32))?;
    let p_dn = ComputePipeline::from_spv_bytes(ctx, MOE_DOWN_WMMA_SPV, std::mem::size_of::<MoeDownWmmaPc>() as u32, Some(32))?;
    let p_cb = ComputePipeline::from_spv_bytes(ctx, MOE_COMBINE_SPV, std::mem::size_of::<MoeCombinePc>() as u32, Some(32))?;

    prof.record_and_run_timed(ctx, |dev, cb| unsafe {
        let pc_gu = MoeGuWmmaPc { gu_eq: gu_eq.bda, gu_es: gu_es.bda, gu_sq: gu_sq.bda, gu_ss: gu_ss.bda, x: xb.bda, mid: mid_b.bda, stok: st_b.bda, mg: mg_b.bda, b: b_moe as u32, n: i_dim as u32, k: h_dim as u32, _p: 0 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_gu.pipeline);
        dev.cmd_push_constants(cb, p_gu.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc_gu));
        dev.cmd_dispatch(cb, groups.len() as u32, (i_dim / 64) as u32, 1);
        GpuProfiler::insert_compute_barrier(dev, cb);

        let pc_dn = MoeDownWmmaPc { d_eq: d_eq.bda, d_es: d_es.bda, d_sq: d_sq.bda, d_ss: d_ss.bda, mid: mid_b.bda, out: out_b.bda, mg: mg_b.bda, n: h_dim as u32, k: i_dim as u32 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_dn.pipeline);
        dev.cmd_push_constants(cb, p_dn.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc_dn));
        dev.cmd_dispatch(cb, groups.len() as u32, (h_dim / 64) as u32, 1);
        GpuProfiler::insert_compute_barrier(dev, cb);

        let pc_cb = MoeCombinePc { sout: out_b.bda, t2s: t2s_b.bda, tw: tw_b.bda, shg: shg_b.bda, bout: bout_b.bda, b: b_moe as u32, _p: 0 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_cb.pipeline);
        dev.cmd_push_constants(cb, p_cb.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc_cb));
        dev.cmd_dispatch(cb, 1, b_moe as u32, 1);
    })?;

    // CPU reference for first 4 tokens (verifies routed + shared + FP16 combine!)
    let mut bout_ref = vec![0.0f32; 4 * h_dim];
    for t in 0..4 {
        let xt = &x_f32[t * h_dim..(t + 1) * h_dim];
        // Shared
        let mid_s: Vec<f32> = (0..i_dim).map(|r| {
            let g: f32 = (0..h_dim).map(|c| sg_w[r * h_dim + c] * xt[c]).sum();
            let u: f32 = (0..h_dim).map(|c| su_w[r * h_dim + c] * xt[c]).sum();
            silu(g) * u
        }).collect();
        for r in 0..h_dim {
            let d: f32 = (0..i_dim).map(|c| sd_w[r * i_dim + c] * mid_s[c]).sum();
            bout_ref[t * h_dim + r] += sh_w[t] * d;
        }
        for sl in 0..8 {
            let e = topk_ids[t * 8 + sl] as usize;
            let (wg, wu, wd) = (&r_gu[e].0, &r_gu[e].1, &r_dn[e]);
            let mid: Vec<f32> = (0..i_dim).map(|r| {
                let g: f32 = (0..h_dim).map(|c| wg[r * h_dim + c] * xt[c]).sum();
                let u: f32 = (0..h_dim).map(|c| wu[r * h_dim + c] * xt[c]).sum();
                silu(g) * u
            }).collect();
            for r in 0..h_dim {
                let d: f32 = (0..i_dim).map(|c| wd[r * i_dim + c] * mid[c]).sum();
                bout_ref[t * h_dim + r] += topk_w[t * 8 + sl] * d;
            }
        }
    }
    let bout_gpu: Vec<f32> = bout_b.as_slice::<u16>()[..4 * h_dim].iter().map(|&u| f16::from_bits(u).to_f32()).collect();
    let (emw, cmw) = max_err(&bout_ref, &bout_gpu);
    check("Path B Grouped MoE WMMA (256t GU + SplitK Down)", emw < 1.5e-2 && cmw > 0.9999,
          &format!("max_err={emw:.2e} cos={cmw:.6}"))?;

    for b in [gu_eq, gu_es, gu_sq, gu_ss, d_eq, d_es, d_sq, d_ss, xb, mid_b, out_b, bout_b, st_b, t2s_b, tw_b, shg_b, mg_b] { b.destroy(&ctx.device); }
    for p in [p_gu, p_dn, p_cb] { p.destroy(&ctx.device); }
    Ok(())
}

/// 4. WY Chunkwise Parallel DeltaNet WMMA (T=47 partial chunk & T=64 full chunks, BF16-RTN & INT8-SR!)
fn verify_wy_deltanet_wmma(ctx: &VkContext, alloc: &UmaAllocator, prof: &GpuProfiler) -> Result<()> {
    let mut rng = Rng::new(0x4444_5555);
    let p_prep = ComputePipeline::from_spv_bytes(ctx, DN_WY_PREP_SPV, std::mem::size_of::<DnWyPrepPc>() as u32, Some(32))?;
    let p_roll_bf16 = ComputePipeline::from_spv_with_spec(ctx, DN_WY_ROLL_SPV, std::mem::size_of::<DnWyRollPc>() as u32, Some(32), Some(2))?;
    let p_roll_i8 = ComputePipeline::from_spv_with_spec(ctx, DN_WY_ROLL_SPV, std::mem::size_of::<DnWyRollPc>() as u32, Some(32), Some(4))?;

    for &(t_len, mode, label) in &[(47usize, 2u32, "T=47 BF16-RTN (partial chunk)"), (64usize, 4u32, "T=64 INT8-SR (2 chunks)")] {
        let nc = (t_len + 31) / 32;
        let mut conv_out = vec![0.0f32; t_len * 8192];
        let mut gate = vec![0.0f32; t_len * 64];
        for t in 0..t_len {
            // Normalize Q & K heads (L2=1.0), realistic V, realistic alpha in [0.85, 0.99], beta in [0.05, 0.5]
            for h in 0..32 {
                let off = t * 8192 + h * 128;
                let mut ss = 0.0f32;
                for i in 0..128 {
                    let v = rng.next_f32_signed();
                    conv_out[off + i] = v;
                    ss += v * v;
                }
                let inv = 1.0 / ss.sqrt();
                for i in 0..128 { conv_out[off + i] *= inv; }
            }
            for h in 0..32 {
                let voff = t * 8192 + 4096 + h * 128;
                for i in 0..128 { conv_out[voff + i] = rng.next_f32_signed() * 0.4; }
                gate[t * 64 + h * 2] = 0.85 + 0.14 * rng.next_f32_signed().abs();
                gate[t * 64 + h * 2 + 1] = 0.05 + 0.45 * rng.next_f32_signed().abs();
            }
        }

        // Initial non-zero state S_0 for head 0..31 (stored in mode format!)
        let mut s_cpu = vec![0.0f32; 32 * 128 * 128];
        for v in &mut s_cpu { *v = rng.next_f32_signed() * 0.25; }

        let st_bytes = if mode == 4 { 540_672u64 } else { 1_048_576u64 };
        let mut st_buf = alloc.alloc_host_cached(ctx, st_bytes)?;
        if mode == 2 {
            let dst = st_buf.as_slice_mut::<u16>();
            for (i, v) in s_cpu.iter_mut().enumerate() {
                let u = v.to_bits();
                let bf = ((u.wrapping_add(0x7FFF).wrapping_add((u >> 16) & 1)) >> 16) as u16;
                dst[i] = bf;
                *v = f32::from_bits((bf as u32) << 16);
            }
        } else {
            let (q_sl, sc_sl) = st_buf.as_bytes_mut().split_at_mut(524_288);
            let sc_f32: &mut [f32] = bytemuck::cast_slice_mut(sc_sl);
            for row in 0..(32 * 128) {
                let r_sl = &mut s_cpu[row * 128..(row + 1) * 128];
                let amax = r_sl.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                let sc = amax / 127.0;
                let inv = if amax > 1e-30 { 127.0 / amax } else { 0.0 };
                sc_f32[row] = sc;
                for c in 0..128 {
                    let q = (r_sl[c] * inv).round().clamp(-127.0, 127.0) as i8;
                    q_sl[row * 128 + c] = q as u8;
                    r_sl[c] = (q as f32) * sc;
                }
            }
        }

        let mut co_b = alloc.alloc_host_cached(ctx, (t_len * 8192 * 4) as u64)?; co_b.as_slice_mut::<f32>()[..conv_out.len()].copy_from_slice(&conv_out);
        let mut gt_b = alloc.alloc_host_cached(ctx, (t_len * 64 * 4) as u64)?; gt_b.as_slice_mut::<f32>()[..gate.len()].copy_from_slice(&gate);
        let mat_sz = (32 * nc * 32 * 128 * 2) as u64;
        let m_sz = (32 * nc * 32 * 32 * 2) as u64;
        let w_b = alloc.alloc_zero_copy(ctx, mat_sz)?;
        let u_b = alloc.alloc_zero_copy(ctx, mat_sz)?;
        let qt_b = alloc.alloc_zero_copy(ctx, mat_sz)?;
        let kt_b = alloc.alloc_zero_copy(ctx, mat_sz)?;
        let m_b = alloc.alloc_zero_copy(ctx, m_sz)?;
        let dec_b = alloc.alloc_zero_copy(ctx, (32 * nc * 4) as u64)?;
        let out_b = alloc.alloc_host_cached(ctx, (t_len * 4096 * 4) as u64)?;

        let p_roll = if mode == 4 { &p_roll_i8 } else { &p_roll_bf16 };
        prof.record_and_run_timed(ctx, |dev, cb| unsafe {
            let p0 = DnWyPrepPc { conv_out: co_b.bda, gate: gt_b.bda, w: w_b.bda, u: u_b.bda, qt: qt_b.bda, kt: kt_b.bda, m: m_b.bda, dec: dec_b.bda, t: t_len as u32, nc: nc as u32 };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_prep.pipeline);
            dev.cmd_push_constants(cb, p_prep.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p0));
            dev.cmd_dispatch(cb, 32, nc as u32, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            let p1 = DnWyRollPc { st: st_buf.bda, w: w_b.bda, u: u_b.bda, qt: qt_b.bda, kt: kt_b.bda, m: m_b.bda, dec: dec_b.bda, raw_out: out_b.bda, slot: 0, t: t_len as u32, nc: nc as u32, seed: 12345 };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_roll.pipeline);
            dev.cmd_push_constants(cb, p_roll.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p1));
            dev.cmd_dispatch(cb, 32, 4, 1);
        })?;

        // Exact sequential CPU FP32 DeltaNet ground truth across all 32 heads!
        let mut out_ref = vec![0.0f32; t_len * 4096];
        let q_scale = 1.0f32 / 128.0f32.sqrt();
        for t in 0..t_len {
            for h in 0..32 {
                let qk_h = h & 15;
                let q = &conv_out[t * 8192 + qk_h * 128..t * 8192 + (qk_h + 1) * 128];
                let k = &conv_out[t * 8192 + 2048 + qk_h * 128..t * 8192 + 2048 + (qk_h + 1) * 128];
                let v = &conv_out[t * 8192 + 4096 + h * 128..t * 8192 + 4096 + (h + 1) * 128];
                let alpha = gate[t * 64 + h * 2];
                let beta = gate[t * 64 + h * 2 + 1];
                let sh = &mut s_cpu[h * 128 * 128..(h + 1) * 128 * 128];
                for j in 0..128 {
                    let row = &mut sh[j * 128..(j + 1) * 128];
                    let mut sk = 0.0f32;
                    for i in 0..128 { row[i] *= alpha; sk += row[i] * k[i]; }
                    let d = beta * (v[j] - sk);
                    let mut sq = 0.0f32;
                    for i in 0..128 { row[i] += d * k[i]; sq += row[i] * q[i]; }
                    out_ref[t * 4096 + h * 128 + j] = sq * q_scale;
                }
            }
        }
        let (eo, co) = max_err(&out_ref, out_b.as_slice::<f32>());

        // Unpack final GPU state S_T and compare with CPU S_T
        let mut st_gpu = vec![0.0f32; 32 * 128 * 128];
        if mode == 2 {
            for (i, &bf) in st_buf.as_slice::<u16>().iter().enumerate() {
                st_gpu[i] = f32::from_bits((bf as u32) << 16);
            }
        } else {
            let (q_sl, sc_sl) = st_buf.as_bytes().split_at(524_288);
            let sc_f32: &[f32] = bytemuck::cast_slice(sc_sl);
            for row in 0..(32 * 128) {
                let sc = sc_f32[row];
                for c in 0..128 {
                    st_gpu[row * 128 + c] = (q_sl[row * 128 + c] as i8 as f32) * sc;
                }
            }
        }
        let (es, cs) = max_err(&s_cpu, &st_gpu);
        check(&format!("WY DeltaNet WMMA {label}"),
              eo < 5e-3 && co > 0.9999 && cs > 0.9995,
              &format!("out_err={eo:.2e} out_cos={co:.6} state_err={es:.2e} state_cos={cs:.6}"))?;

        for b in [st_buf, co_b, gt_b, w_b, u_b, qt_b, kt_b, m_b, dec_b, out_b] { b.destroy(&ctx.device); }
    }
    p_prep.destroy(&ctx.device);
    p_roll_bf16.destroy(&ctx.device);
    p_roll_i8.destroy(&ctx.device);
    Ok(())
}

/// 5. FlashAttention-2 WMMA Paged Causal 8:1 GQA Prefill (non-zero start_pos, scrambled KV pages, rescale!)
fn verify_qsa_prefill_wmma(ctx: &VkContext, alloc: &UmaAllocator, prof: &GpuProfiler) -> Result<()> {
    let mut rng = Rng::new(0x5555_6666);
    let p_fa2 = ComputePipeline::from_spv_bytes(ctx, QSA_PREFILL_WMMA_SPV, std::mem::size_of::<QsaPrefillWmmaPc>() as u32, Some(32))?;

    for &(start_pos, t_len, kv_int8) in &[
        (0usize, 37usize, false),
        (23usize, 41usize, false),
        (19usize, 35usize, true),
    ] {
        let total_len = start_pos + t_len;
        let num_pages = (total_len + 15) / 16;
        let max_pages = num_pages + 4;
        // Scramble physical page IDs to prove block_table indirection works!
        let mut phys_map: Vec<u32> = (0..max_pages as u32).rev().collect();
        phys_map.truncate(num_pages);

        let mut bt_b = alloc.alloc_host_cached(ctx, (max_pages * 4) as u64)?;
        bt_b.as_slice_mut::<u32>()[..num_pages].copy_from_slice(&phys_map);

        let page_bytes = if kv_int8 { 8320usize } else { 16384usize };
        let mut kc_b = alloc.alloc_host_cached(ctx, (max_pages * page_bytes) as u64)?;
        let mut vc_b = alloc.alloc_host_cached(ctx, (max_pages * page_bytes) as u64)?;
        kc_b.as_bytes_mut().fill(0);
        vc_b.as_bytes_mut().fill(0);
        let mut k_ref = vec![0.0f32; total_len * 2 * 256];
        let mut v_ref = vec![0.0f32; total_len * 2 * 256];
        for pos in 0..total_len {
            let phys = phys_map[pos / 16] as usize;
            let off_p = pos % 16;
            for hk in 0..2 {
                let scale = if pos > 16 { 1.4 } else { 0.4 };
                let kv: Vec<f32> = (0..256).map(|_| rng.next_f32_signed() * scale).collect();
                let vv: Vec<f32> = (0..256).map(|_| rng.next_f32_signed() * 0.6).collect();
                if kv_int8 {
                    let kamax = kv.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                    let vamax = vv.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                    let kinv = if kamax > 1e-12 { 1.0 / kamax } else { 0.0 };
                    let vinv = if vamax > 1e-12 { 1.0 / vamax } else { 0.0 };
                    let d_base = phys * 8320 + (off_p * 2 + hk) * 256;
                    let s_off = phys * 8320 + 8192 + (off_p * 2 + hk) * 4;
                    kc_b.as_bytes_mut()[s_off..s_off + 4].copy_from_slice(&kamax.to_le_bytes());
                    vc_b.as_bytes_mut()[s_off..s_off + 4].copy_from_slice(&vamax.to_le_bytes());
                    for d in 0..256 {
                        let qk = (kv[d] * kinv * 127.0).round().clamp(-127.0, 127.0) as i8;
                        let qv = (vv[d] * vinv * 127.0).round().clamp(-127.0, 127.0) as i8;
                        kc_b.as_bytes_mut()[d_base + d] = qk as u8;
                        vc_b.as_bytes_mut()[d_base + d] = qv as u8;
                        k_ref[(pos * 2 + hk) * 256 + d] = (qk as f32 / 127.0) * kamax;
                        v_ref[(pos * 2 + hk) * 256 + d] = (qv as f32 / 127.0) * vamax;
                    }
                } else {
                    for d in 0..256 {
                        let kf = f16::from_f32(kv[d]);
                        let vf = f16::from_f32(vv[d]);
                        let p_idx = ((phys * 16 + off_p) * 2 + hk) * 256 + d;
                        kc_b.as_slice_mut::<u16>()[p_idx] = kf.to_bits();
                        vc_b.as_slice_mut::<u16>()[p_idx] = vf.to_bits();
                        k_ref[(pos * 2 + hk) * 256 + d] = kf.to_f32();
                        v_ref[(pos * 2 + hk) * 256 + d] = vf.to_f32();
                    }
                }
            }
        }

        let q_f32: Vec<f32> = (0..t_len * 4096).map(|_| rng.next_f32_signed() * 0.5).collect();
        let gate_f16: Vec<u16> = (0..t_len * 4096).map(|_| f16::from_f32(rng.next_f32_signed() * 1.5).to_bits()).collect();
        let mut qb = alloc.alloc_host_cached(ctx, (t_len * 4096 * 4) as u64)?; qb.as_slice_mut::<f32>().copy_from_slice(&q_f32);
        let mut gb = alloc.alloc_host_cached(ctx, (t_len * 4096 * 2) as u64)?; gb.as_slice_mut::<u16>().copy_from_slice(&gate_f16);
        let ob = alloc.alloc_host_cached(ctx, (t_len * 4096 * 2) as u64)?;

        prof.record_and_run_timed(ctx, |dev, cb| unsafe {
            let pc = QsaPrefillWmmaPc {
                q_in: qb.bda, kc: kc_b.bda, vc: vc_b.bda, gate: gb.bda, out: ob.bda, bt: bt_b.bda,
                slot: 0, start_pos: start_pos as u32, t: t_len as u32,
                max_pages: (max_pages as u32) | ((kv_int8 as u32) << 31),
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_fa2.pipeline);
            dev.cmd_push_constants(cb, p_fa2.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc));
            dev.cmd_dispatch(cb, 16, ((t_len + 15) / 16) as u32, 1);
        })?;

        // Exact CPU FP32 causal GQA reference across ALL tokens, heads, dims
        let mut out_ref = vec![0.0f32; t_len * 4096];
        for t in 0..t_len {
            let qpos = start_pos + t;
            for hq in 0..16 {
                let hkv = hq >> 3;
                let qh = &q_f32[t * 4096 + hq * 256..t * 4096 + (hq + 1) * 256];
                let mut scores = vec![0.0f32; qpos + 1];
                let mut smax = f32::NEG_INFINITY;
                for kv_p in 0..=qpos {
                    let kh = &k_ref[(kv_p * 2 + hkv) * 256..(kv_p * 2 + hkv + 1) * 256];
                    let sc: f32 = qh.iter().zip(kh.iter()).map(|(a, b)| a * b).sum::<f32>() * 0.0625;
                    scores[kv_p] = sc;
                    smax = smax.max(sc);
                }
                let mut ssum = 0.0f32;
                for s in &mut scores { *s = (*s - smax).exp(); ssum += *s; }
                let inv = 1.0 / ssum;
                for d in 0..256 {
                    let mut acc = 0.0f32;
                    for kv_p in 0..=qpos {
                        acc += scores[kv_p] * v_ref[(kv_p * 2 + hkv) * 256 + d];
                    }
                    let g = f16::from_bits(gate_f16[t * 4096 + hq * 256 + d]).to_f32();
                    out_ref[t * 4096 + hq * 256 + d] = (acc * inv) * sigmoid(g);
                }
            }
        }
        let out_gpu: Vec<f32> = ob.as_slice::<u16>().iter().map(|&u| f16::from_bits(u).to_f32()).collect();
        let (ef, cf) = max_err(&out_ref, &out_gpu);
        let kv_lbl = if kv_int8 { "INT8" } else { "FP16" };
        check(&format!("qsa_prefill_wmma FA2 ({kv_lbl}, start={start_pos}, T={t_len})"),
              ef < 3e-3 && cf > 0.99999,
              &format!("max_err={ef:.2e} cos={cf:.6}"))?;

        for b in [bt_b, kc_b, vc_b, qb, gb, ob] { b.destroy(&ctx.device); }
    }
    p_fa2.destroy(&ctx.device);
    Ok(())
}

/// 6. Speculative kernels: q4_gemv_m (incl. shortlist!), q8_gemv_m (2x unrolled), hc_spec_m, moe_spec_m (0..3)
fn verify_spec_gemv_hc_moe(ctx: &VkContext, alloc: &UmaAllocator, prof: &GpuProfiler) -> Result<()> {
    let mut rng = Rng::new(0x6666_7777);
    let (m, full_n, short_n, k) = (5usize, 512usize, 128usize, 512usize);
    let wf: Vec<f32> = (0..full_n * k).map(|_| rng.next_f32_signed() * 0.25).collect();
    let xf: Vec<f32> = (0..m * k).map(|_| rng.next_f32_signed() * 0.5).collect();

    let mut q4q = alloc.alloc_zero_copy(ctx, q4_tile::quants_byte_len(full_n, k) as u64)?;
    let mut q4s = alloc.alloc_zero_copy(ctx, q4_tile::scales_byte_len(full_n, k) as u64)?;
    q4_tile::pack_f32_to_q4_t16x32(&wf, full_n, k, q4q.as_bytes_mut(), q4s.as_slice_mut::<u16>());
    let mut q8q = alloc.alloc_zero_copy(ctx, q8_tile::quants_byte_len(full_n, k) as u64)?;
    let mut q8s = alloc.alloc_zero_copy(ctx, q8_tile::scales_byte_len(full_n, k) as u64)?;
    q8_tile::pack_f32_to_q8_t16x32(&wf, full_n, k, q8q.as_bytes_mut(), q8s.as_slice_mut::<u16>());

    let mut xb = alloc.alloc_host_cached(ctx, (m * k * 4) as u64)?; xb.as_slice_mut::<f32>().copy_from_slice(&xf);
    let yb4 = alloc.alloc_host_cached(ctx, (m * full_n * 4) as u64)?;
    let yb8 = alloc.alloc_host_cached(ctx, (m * full_n * 4) as u64)?;
    let pval = alloc.alloc_zero_copy(ctx, (m * (short_n / 16) * 4) as u64)?;
    let pidx = alloc.alloc_zero_copy(ctx, (m * (short_n / 16) * 4) as u64)?;
    let oids = alloc.alloc_host_cached(ctx, (m * 4) as u64)?;

    let p4m = ComputePipeline::from_spv_with_specs(ctx, Q4_GEMV_M_SPV, std::mem::size_of::<GemvMPc>() as u32, Some(32), &[(0, 128), (1, m as u32)])?;
    let p8m = ComputePipeline::from_spv_with_specs(ctx, Q8_GEMV_M_SPV, std::mem::size_of::<GemvMPc>() as u32, Some(32), &[(0, 128), (1, m as u32)])?;
    let pam = ComputePipeline::from_spv_bytes(ctx, ARGMAX_BATCH_SPV, std::mem::size_of::<ArgmaxBatchPc>() as u32, Some(32))?;

    prof.record_and_run_timed(ctx, |dev, cb| unsafe {
        let pc4 = GemvMPc { q: q4q.bda, s: q4s.bda, x: xb.bda, y: yb4.bda, aux: 0, m: m as u32, n: full_n as u32, k: k as u32, epilogue: 0 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p4m.pipeline);
        dev.cmd_push_constants(cb, p4m.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc4));
        dev.cmd_dispatch(cb, (full_n / 16) as u32, 1, 1);

        // Shortlist argmax over ONLY first `short_n = 128` rows of the `full_n = 512` weight matrix!
        let pc_sh = GemvMPc { q: q4q.bda, s: q4s.bda, x: xb.bda, y: pval.bda, aux: pidx.bda, m: m as u32, n: short_n as u32, k: k as u32, epilogue: 1 };
        dev.cmd_push_constants(cb, p4m.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc_sh));
        dev.cmd_dispatch(cb, (short_n / 16) as u32, 1, 1);

        let pc8 = GemvMPc { q: q8q.bda, s: q8s.bda, x: xb.bda, y: yb8.bda, aux: 0, m: m as u32, n: full_n as u32, k: k as u32, epilogue: 0 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p8m.pipeline);
        dev.cmd_push_constants(cb, p8m.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc8));
        dev.cmd_dispatch(cb, (full_n / 16) as u32, 1, 1);
        GpuProfiler::insert_compute_barrier(dev, cb);

        let pa = ArgmaxBatchPc { pval: pval.bda, pidx: pidx.bda, out_ids: oids.bda, num_blocks: (short_n / 16) as u32, _pad: 0 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pam.pipeline);
        dev.cmd_push_constants(cb, pam.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pa));
        dev.cmd_dispatch(cb, m as u32, 1, 1);
    })?;

    let w4c = dequant_q4_t16x32(q4q.as_bytes(), q4s.as_slice::<u16>(), full_n, k);
    let w8c = dequant_q8_t16x32(q8q.as_bytes(), q8s.as_slice::<u16>(), full_n, k);
    let mut y4r = vec![0.0f32; m * full_n];
    let mut y8r = vec![0.0f32; m * full_n];
    let mut sh_ids_ref = vec![0u32; m];
    for t in 0..m {
        let mut bv = f32::NEG_INFINITY; let mut bj = 0u32;
        for r in 0..full_n {
            let v4: f32 = (0..k).map(|c| w4c[r * k + c] * xf[t * k + c]).sum();
            let v8: f32 = (0..k).map(|c| w8c[r * k + c] * xf[t * k + c]).sum();
            y4r[t * full_n + r] = v4;
            y8r[t * full_n + r] = v8;
            if r < short_n && v4 > bv { bv = v4; bj = r as u32; }
        }
        sh_ids_ref[t] = bj;
    }
    let (e4, _) = max_err(&y4r, yb4.as_slice::<f32>());
    let (e8, _) = max_err(&y8r, yb8.as_slice::<f32>());
    let sh_ok = &oids.as_slice::<u32>()[..m] == sh_ids_ref.as_slice();
    check("q4_gemv_m (incl. shortlist) + q8_gemv_m 2x (M=5)", e4 < 1e-4 && e8 < 1e-4 && sh_ok,
          &format!("q4_err={e4:.2e} q8_err={e8:.2e} shortlist_ids_exact={sh_ok}"))?;

    for b in [q4q, q4s, q8q, q8s, xb, yb4, yb8, pval, pidx, oids] { b.destroy(&ctx.device); }
    for p in [p4m, p8m, pam] { p.destroy(&ctx.device); }

    // Test hc_spec_m (MODE_SPEC 1 & 2, M=3)
    let m3 = 3usize;
    let xn: Vec<f32> = (0..m3 * 8192).map(|_| rng.next_f32_signed() * 0.5).collect();
    let wd: Vec<f32> = (0..260 * 8192).map(|_| rng.next_f32_signed() * 0.1).collect();
    let wu: Vec<f32> = (0..8192 * 256).map(|_| rng.next_f32_signed() * 0.1).collect();
    let mut dq = alloc.alloc_zero_copy(ctx, q4_tile::quants_byte_len(260, 8192) as u64)?;
    let mut ds = alloc.alloc_zero_copy(ctx, q4_tile::scales_byte_len(260, 8192) as u64)?;
    q4_tile::pack_f32_to_q4_t16x32(&wd, 260, 8192, dq.as_bytes_mut(), ds.as_slice_mut::<u16>());
    let mut uq = alloc.alloc_zero_copy(ctx, q4_tile::quants_byte_len(8192, 256) as u64)?;
    let mut us = alloc.alloc_zero_copy(ctx, q4_tile::scales_byte_len(8192, 256) as u64)?;
    q4_tile::pack_f32_to_q4_t16x32(&wu, 8192, 256, uq.as_bytes_mut(), us.as_slice_mut::<u16>());
    let mut xn_b = alloc.alloc_host_cached(ctx, (m3 * 8192 * 4) as u64)?; xn_b.as_slice_mut::<f32>().copy_from_slice(&xn);
    let part_b = alloc.alloc_zero_copy(ctx, (m3 * 260 * 8 * 4) as u64)?;
    let cur_b = alloc.alloc_host_cached(ctx, (m3 * 2048 * 4) as u64)?;
    let inj_b = alloc.alloc_host_cached(ctx, (m3 * 4 * 4) as u64)?;
    let ph1 = ComputePipeline::from_spv_with_spec(ctx, HC_SPEC_M_SPV, std::mem::size_of::<HcSpecMPc>() as u32, Some(32), Some(1))?;
    let ph2 = ComputePipeline::from_spv_with_spec(ctx, HC_SPEC_M_SPV, std::mem::size_of::<HcSpecMPc>() as u32, Some(32), Some(2))?;

    prof.record_and_run_timed(ctx, |dev, cb| unsafe {
        let pc1 = HcSpecMPc { a: dq.bda, b: ds.bda, c: xn_b.bda, d: part_b.bda, e: 0, f: 0, mode: 1, n: 260, k: 8192, _p: 0 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, ph1.pipeline);
        dev.cmd_push_constants(cb, ph1.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc1));
        dev.cmd_dispatch(cb, m3 as u32, (260 + 15) / 16, 8);
        GpuProfiler::insert_compute_barrier(dev, cb);

        let pc2 = HcSpecMPc { a: uq.bda, b: us.bda, c: part_b.bda, d: xn_b.bda, e: cur_b.bda, f: inj_b.bda, mode: 2, n: 260, k: 256, _p: 0 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, ph2.pipeline);
        dev.cmd_push_constants(cb, ph2.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc2));
        dev.cmd_dispatch(cb, m3 as u32, 128, 1);
    })?;

    let wdq = dequant_q4_t16x32(dq.as_bytes(), ds.as_slice::<u16>(), 260, 8192);
    let wuq = dequant_q4_t16x32(uq.as_bytes(), us.as_slice::<u16>(), 8192, 256);
    let mut cur_ref = vec![0.0f32; m3 * 2048];
    let mut inj_ref = vec![0.0f32; m3 * 4];
    for t in 0..m3 {
        let xnt = &xn[t * 8192..(t + 1) * 8192];
        let lo: Vec<f32> = (0..256).map(|r| silu((0..8192).map(|c| wdq[r * 8192 + c] * xnt[c]).sum::<f32>() * 0.25)).collect();
        for i in 0..4 {
            inj_ref[t * 4 + i] = (0..8192).map(|c| wdq[(256 + i) * 8192 + c] * xnt[c]).sum::<f32>() * 0.25;
        }
        for d in 0..2048 {
            let mut s = 0.0f32;
            for c in 0..4 {
                let row = c * 2048 + d;
                let g: f32 = (0..256).map(|l| wuq[row * 256 + l] * lo[l]).sum();
                s += sigmoid(g) * xnt[row];
            }
            cur_ref[t * 2048 + d] = s * 0.25;
        }
    }
    let (ec, cc) = max_err(&cur_ref, &cur_b.as_slice::<f32>()[..m3 * 2048]);
    let (ei, _) = max_err(&inj_ref, &inj_b.as_slice::<f32>()[..m3 * 4]);
    check("hc_spec_m (MODE_SPEC 1 & 2, M=3, 0x64006400)", ec < 2e-4 && ei < 2e-4,
          &format!("cur_err={ec:.2e} cos={cc:.6} inj_err={ei:.2e}"))?;
    for b in [dq, ds, uq, us, xn_b, part_b, cur_b, inj_b] { b.destroy(&ctx.device); }
    ph1.destroy(&ctx.device);
    ph2.destroy(&ctx.device);

    // Test moe_spec_m (ALL 4 MODE_SPEC 0..3, M=3: tests 257-WG 128t router, dedup, cnt==1 & cnt>=2 GU, hoisted Down!)
    let (h_dim, i_dim) = (2048usize, 512usize);
    let x_moe: Vec<f32> = (0..m3 * h_dim).map(|_| rng.next_f32_signed() * 0.4).collect();
    // Create 256-expert router where ONLY experts 0..15 have positive scores -> fits 16 experts cleanly in <25 MiB BAR!
    let mut w_router_f16 = vec![0u16; 256 * h_dim];
    for e in 0..16 {
        for c in 0..h_dim {
            w_router_f16[e * h_dim + c] = f16::from_f32(rng.next_f32_signed() * 0.15 + if c == 0 { 1.0 } else { 0.0 }).to_bits();
        }
    }
    // Force experts 16..255 to strongly negative logits via negative weight on x[0] = +1.0!
    let mut x_moe = x_moe;
    for t in 0..m3 { x_moe[t * h_dim] = 2.0; }
    for e in 16..256 {
        w_router_f16[e * h_dim] = f16::from_f32(-10.0).to_bits();
    }
    let w_sh_gate_f16: Vec<u16> = (0..h_dim).map(|_| f16::from_f32(rng.next_f32_signed() * 0.1).to_bits()).collect();

    let n_exp = 16usize;
    let gu_q_len = 2 * q4_tile::quants_byte_len(i_dim, h_dim);
    let gu_s_len = 2 * q4_tile::scales_byte_len(i_dim, h_dim) / 2;
    let d_q_len = q4_tile::quants_byte_len(h_dim, i_dim);
    let d_s_len = q4_tile::scales_byte_len(h_dim, i_dim) / 2;
    let mut gu_eq = alloc.alloc_zero_copy(ctx, (n_exp * gu_q_len) as u64)?;
    let mut gu_es = alloc.alloc_zero_copy(ctx, (n_exp * gu_s_len * 2) as u64)?;
    let mut gu_sq = alloc.alloc_zero_copy(ctx, gu_q_len as u64)?;
    let mut gu_ss = alloc.alloc_zero_copy(ctx, (gu_s_len * 2) as u64)?;
    let mut d_eq = alloc.alloc_zero_copy(ctx, (n_exp * d_q_len) as u64)?;
    let mut d_es = alloc.alloc_zero_copy(ctx, (n_exp * d_s_len * 2) as u64)?;
    let mut d_sq = alloc.alloc_zero_copy(ctx, d_q_len as u64)?;
    let mut d_ss = alloc.alloc_zero_copy(ctx, (d_s_len * 2) as u64)?;

    let pack_gu = |rng: &mut Rng, q_dst: &mut [u8], s_dst: &mut [u16]| -> (Vec<f32>, Vec<f32>) {
        let wg: Vec<f32> = (0..i_dim * h_dim).map(|_| rng.next_f32_signed() * 0.1).collect();
        let wu: Vec<f32> = (0..i_dim * h_dim).map(|_| rng.next_f32_signed() * 0.1).collect();
        let mut gq = vec![0u8; q4_tile::quants_byte_len(i_dim, h_dim)];
        let mut gs = vec![0u16; q4_tile::scales_byte_len(i_dim, h_dim) / 2];
        let mut uq = vec![0u8; q4_tile::quants_byte_len(i_dim, h_dim)];
        let mut us = vec![0u16; q4_tile::scales_byte_len(i_dim, h_dim) / 2];
        q4_tile::pack_f32_to_q4_t16x32(&wg, i_dim, h_dim, &mut gq, &mut gs);
        q4_tile::pack_f32_to_q4_t16x32(&wu, i_dim, h_dim, &mut uq, &mut us);
        let q_nt = (h_dim / 32) * 256;
        let s_nt = (h_dim / 32) * 16;
        for nt in 0..(i_dim / 16) {
            q_dst[(nt * 2) * q_nt..(nt * 2 + 1) * q_nt].copy_from_slice(&gq[nt * q_nt..(nt + 1) * q_nt]);
            q_dst[(nt * 2 + 1) * q_nt..(nt * 2 + 2) * q_nt].copy_from_slice(&uq[nt * q_nt..(nt + 1) * q_nt]);
            s_dst[(nt * 2) * s_nt..(nt * 2 + 1) * s_nt].copy_from_slice(&gs[nt * s_nt..(nt + 1) * s_nt]);
            s_dst[(nt * 2 + 1) * s_nt..(nt * 2 + 2) * s_nt].copy_from_slice(&us[nt * s_nt..(nt + 1) * s_nt]);
        }
        (dequant_q4_t16x32(&gq, &gs, i_dim, h_dim), dequant_q4_t16x32(&uq, &us, i_dim, h_dim))
    };

    let mut r_gu = Vec::new();
    let mut r_dn = Vec::new();
    for e in 0..n_exp {
        r_gu.push(pack_gu(&mut rng, &mut gu_eq.as_bytes_mut()[e * gu_q_len..(e + 1) * gu_q_len], &mut gu_es.as_slice_mut::<u16>()[e * gu_s_len..(e + 1) * gu_s_len]));
        let wd: Vec<f32> = (0..h_dim * i_dim).map(|_| rng.next_f32_signed() * 0.1).collect();
        q4_tile::pack_f32_to_q4_t16x32(&wd, h_dim, i_dim, &mut d_eq.as_bytes_mut()[e * d_q_len..(e + 1) * d_q_len], &mut d_es.as_slice_mut::<u16>()[e * d_s_len..(e + 1) * d_s_len]);
        r_dn.push(dequant_q4_t16x32(&d_eq.as_bytes()[e * d_q_len..(e + 1) * d_q_len], &d_es.as_slice::<u16>()[e * d_s_len..(e + 1) * d_s_len], h_dim, i_dim));
    }
    let (sg_w, su_w) = pack_gu(&mut rng, gu_sq.as_bytes_mut(), gu_ss.as_slice_mut::<u16>());
    let sh_wd_f: Vec<f32> = (0..h_dim * i_dim).map(|_| rng.next_f32_signed() * 0.1).collect();
    q4_tile::pack_f32_to_q4_t16x32(&sh_wd_f, h_dim, i_dim, d_sq.as_bytes_mut(), d_ss.as_slice_mut::<u16>());
    let sd_w = dequant_q4_t16x32(d_sq.as_bytes(), d_ss.as_slice::<u16>(), h_dim, i_dim);

    let mut wr_b = alloc.alloc_host_cached(ctx, (256 * h_dim * 2) as u64)?; wr_b.as_slice_mut::<u16>().copy_from_slice(&w_router_f16);
    let mut wsh_b = alloc.alloc_host_cached(ctx, (h_dim * 2) as u64)?; wsh_b.as_slice_mut::<u16>().copy_from_slice(&w_sh_gate_f16);
    let mut xm_b = alloc.alloc_host_cached(ctx, (m3 * h_dim * 4) as u64)?; xm_b.as_slice_mut::<f32>().copy_from_slice(&x_moe);
    let rl_b = alloc.alloc_host_cached(ctx, (m3 * 257 * 4) as u64)?;
    let ow_b = alloc.alloc_host_cached(ctx, (m3 * 9 * 4) as u64)?;
    let ue_b = alloc.alloc_host_cached(ctx, 64 * 16)?;
    let ind_b = alloc.alloc_zero_copy(ctx, 24)?;
    let mid_b = alloc.alloc_zero_copy(ctx, (m3 * 9 * i_dim * 4) as u64)?;
    let out_b = alloc.alloc_host_cached(ctx, (m3 * h_dim * 4) as u64)?;

    let pm0 = ComputePipeline::from_spv_with_specs(ctx, MOE_SPEC_M_SPV, std::mem::size_of::<MoeSpecMPc>() as u32, Some(32), &[(0, 0), (1, m3 as u32), (2, 128)])?;
    let pm1 = ComputePipeline::from_spv_with_specs(ctx, MOE_SPEC_M_SPV, std::mem::size_of::<MoeSpecMPc>() as u32, Some(32), &[(0, 1), (1, m3 as u32), (2, 256)])?;
    let pm2 = ComputePipeline::from_spv_with_specs(ctx, MOE_SPEC_M_SPV, std::mem::size_of::<MoeSpecMPc>() as u32, Some(32), &[(0, 2), (1, m3 as u32), (2, 256)])?;
    let pm3 = ComputePipeline::from_spv_with_specs(ctx, MOE_SPEC_M_SPV, std::mem::size_of::<MoeSpecMPc>() as u32, Some(32), &[(0, 3), (1, m3 as u32), (2, 256)])?;

    prof.record_and_run_timed(ctx, |dev, cb| unsafe {
        let p0 = MoeSpecMPc { a: wr_b.bda, b: wsh_b.bda, c: xm_b.bda, d: rl_b.bda, e: 0, f: 0, g: 0, h: 0, mode: 0, m: m3 as u32 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pm0.pipeline);
        dev.cmd_push_constants(cb, pm0.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p0));
        dev.cmd_dispatch(cb, 257, 1, 1);
        GpuProfiler::insert_compute_barrier(dev, cb);

        let p1 = MoeSpecMPc { a: rl_b.bda, b: ow_b.bda, c: ue_b.bda, d: ind_b.bda, e: 0, f: 0, g: 0, h: 0, mode: 1, m: m3 as u32 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pm1.pipeline);
        dev.cmd_push_constants(cb, pm1.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p1));
        dev.cmd_dispatch(cb, 1, 1, 1);
        GpuProfiler::insert_compute_to_indirect_barrier(dev, cb);

        let p2 = MoeSpecMPc { a: gu_eq.bda, b: gu_es.bda, c: gu_sq.bda, d: gu_ss.bda, e: xm_b.bda, f: mid_b.bda, g: ue_b.bda, h: 0, mode: 2, m: m3 as u32 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pm2.pipeline);
        dev.cmd_push_constants(cb, pm2.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p2));
        dev.cmd_dispatch_indirect(cb, ind_b.buffer, 0);
        GpuProfiler::insert_compute_barrier(dev, cb);

        let p3 = MoeSpecMPc { a: d_eq.bda, b: d_es.bda, c: d_sq.bda, d: d_ss.bda, e: mid_b.bda, f: out_b.bda, g: ue_b.bda, h: ow_b.bda, mode: 3, m: m3 as u32 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pm3.pipeline);
        dev.cmd_push_constants(cb, pm3.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p3));
        dev.cmd_dispatch(cb, 128, 1, 1);
    })?;

    // Exact CPU reference for full router -> softmax top-8 -> MoE GU + Down + Sum!
    let mut out_ref = vec![0.0f32; m3 * h_dim];
    for t in 0..m3 {
        let xt = &x_moe[t * h_dim..(t + 1) * h_dim];
        let mut logits = [0.0f32; 256];
        for e in 0..256 {
            logits[e] = (0..h_dim).map(|c| f16::from_bits(w_router_f16[e * h_dim + c]).to_f32() * xt[c]).sum();
        }
        let sh_logit: f32 = (0..h_dim).map(|c| f16::from_bits(w_sh_gate_f16[c]).to_f32() * xt[c]).sum();
        let lmax = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &v)| (i, (v - lmax).exp())).collect();
        let psum: f32 = probs.iter().map(|x| x.1).sum();
        for p in &mut probs { p.1 /= psum; }
        probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top8 = &probs[..8];
        let tsum: f32 = top8.iter().map(|x| x.1).sum();

        // Shared
        let sh_w = sigmoid(sh_logit);
        let mid_s: Vec<f32> = (0..i_dim).map(|r| {
            let g: f32 = (0..h_dim).map(|c| sg_w[r * h_dim + c] * xt[c]).sum();
            let u: f32 = (0..h_dim).map(|c| su_w[r * h_dim + c] * xt[c]).sum();
            silu(g) * u
        }).collect();
        for r in 0..h_dim {
            let d: f32 = (0..i_dim).map(|c| sd_w[r * i_dim + c] * mid_s[c]).sum();
            out_ref[t * h_dim + r] += sh_w * d;
        }
        for &(eid, p) in top8 {
            let w = p / tsum;
            let (wg, wu, wd) = (&r_gu[eid].0, &r_gu[eid].1, &r_dn[eid]);
            let mid: Vec<f32> = (0..i_dim).map(|r| {
                let g: f32 = (0..h_dim).map(|c| wg[r * h_dim + c] * xt[c]).sum();
                let u: f32 = (0..h_dim).map(|c| wu[r * h_dim + c] * xt[c]).sum();
                silu(g) * u
            }).collect();
            for r in 0..h_dim {
                let d: f32 = (0..i_dim).map(|c| wd[r * i_dim + c] * mid[c]).sum();
                out_ref[t * h_dim + r] += w * d;
            }
        }
    }
    let (ems, cms) = max_err(&out_ref, out_b.as_slice::<f32>());
    check("moe_spec_m (257-WG router + dedup + 2xGU + hoistDn)", ems < 5e-4,
          &format!("max_err={ems:.2e} cos={cms:.6} unique_exps={}", ue_b.as_slice::<u32>()[63 * 4]))?;

    for b in [gu_eq, gu_es, gu_sq, gu_ss, d_eq, d_es, d_sq, d_ss, wr_b, wsh_b, xm_b, rl_b, ow_b, ue_b, ind_b, mid_b, out_b] { b.destroy(&ctx.device); }
    for p in [pm0, pm1, pm2, pm3] { p.destroy(&ctx.device); }
    Ok(())
}

/// 7. Bit-Exact Path A vs Speculative DeltaNet + Unified Packed Conv1D Parity (BF16-SR & INT8-SR) + Dynamic meta_bda QSA!
fn verify_bit_exact_path_a_vs_spec(ctx: &VkContext, alloc: &UmaAllocator, prof: &GpuProfiler) -> Result<()> {
    let mut rng = Rng::new(0x7777_8888);
    let m = 4usize;
    let pos0 = 29u32;
    let salt = 7u32.wrapping_mul(0x9E37_79B9);
    let eps = 1e-6f32;

    let qkvz: Vec<f32> = (0..m * 12352).map(|_| rng.next_f32_signed() * 0.5).collect();
    let conv_w: Vec<f32> = (0..8192 * 4).map(|_| rng.next_f32_signed() * 0.25).collect();
    let dt_bias: Vec<f32> = (0..32).map(|_| rng.next_f32_signed() * 0.5).collect();
    let ssm_a: Vec<f32> = (0..32).map(|_| -0.1 - 0.2 * rng.next_f32_signed().abs()).collect();
    let ssm_norm: Vec<f32> = (0..128).map(|_| 0.8 + 0.4 * rng.next_f32_signed().abs()).collect();
    let init_conv: Vec<u32> = (0..8192 * 2).map(|i| {
        let a = f16::from_f32(rng.next_f32_signed() * 0.3).to_bits() as u32;
        let b = if i % 2 == 0 { f16::from_f32(rng.next_f32_signed() * 0.3).to_bits() as u32 } else { 0 };
        a | (b << 16)
    }).collect();

    let mut qkvz_b = alloc.alloc_host_cached(ctx, (m * 12352 * 4) as u64)?; qkvz_b.as_slice_mut::<f32>().copy_from_slice(&qkvz);
    let mut cw_b = alloc.alloc_host_cached(ctx, (8192 * 4 * 4) as u64)?; cw_b.as_slice_mut::<f32>().copy_from_slice(&conv_w);
    let mut dtb_b = alloc.alloc_host_cached(ctx, 32 * 4)?; dtb_b.as_slice_mut::<f32>()[..32].copy_from_slice(&dt_bias);
    let mut ssma_b = alloc.alloc_host_cached(ctx, 32 * 4)?; ssma_b.as_slice_mut::<f32>()[..32].copy_from_slice(&ssm_a);
    let mut norm_b = alloc.alloc_host_cached(ctx, 128 * 4)?; norm_b.as_slice_mut::<f32>()[..128].copy_from_slice(&ssm_norm);

    let p_pre_a = ComputePipeline::from_spv_bytes(ctx, DN_PRE_FUSED_SPV, std::mem::size_of::<DnPreFusedPc>() as u32, Some(32))?;
    let p_spec_m6 = ComputePipeline::from_spv_with_specs(ctx, SPEC_OPS_SPV, std::mem::size_of::<SpecOpsPc>() as u32, Some(32), &[(0, 6), (1, 128)])?;

    for &(dn_mode, label) in &[(3u32, "BF16-SR"), (4u32, "INT8-SR")] {
        let st_bytes = if dn_mode == 4 { 540_672u64 } else { 1_048_576u64 };
        let mut st_a = alloc.alloc_host_cached(ctx, st_bytes)?;
        let mut st_s_src = alloc.alloc_host_cached(ctx, st_bytes)?;
        let st_s_dst = alloc.alloc_host_cached(ctx, st_bytes)?;
        // Seed identical initial states
        if dn_mode == 3 {
            let init_bf: Vec<u16> = (0..32 * 128 * 128).map(|_| {
                let u = (rng.next_f32_signed() * 0.25).to_bits();
                (u >> 16) as u16
            }).collect();
            st_a.as_slice_mut::<u16>().copy_from_slice(&init_bf);
            st_s_src.as_slice_mut::<u16>().copy_from_slice(&init_bf);
        } else {
            let mut init_raw = vec![0u8; st_bytes as usize];
            for b in &mut init_raw[..524_288] { *b = (rng.next_u32() & 0x7F) as u8; }
            let sc_sl: &mut [f32] = bytemuck::cast_slice_mut(&mut init_raw[524_288..]);
            for sc in sc_sl { *sc = 0.002 + 0.003 * rng.next_f32_signed().abs(); }
            st_a.as_bytes_mut().copy_from_slice(&init_raw);
            st_s_src.as_bytes_mut().copy_from_slice(&init_raw);
        }

        let mut hist_a = alloc.alloc_host_cached(ctx, 8192 * 8)?; hist_a.as_slice_mut::<u32>().copy_from_slice(&init_conv);
        let mut hist_s_src = alloc.alloc_host_cached(ctx, 8192 * 8)?; hist_s_src.as_slice_mut::<u32>().copy_from_slice(&init_conv);
        let hist_s_dst = alloc.alloc_host_cached(ctx, 8192 * 8)?;

        let co_a = alloc.alloc_zero_copy(ctx, 8192 * 4)?;
        let g_a = alloc.alloc_zero_copy(ctx, 64 * 4)?;
        let out_a = alloc.alloc_host_cached(ctx, (m * 4096 * 4) as u64)?;
        let mut meta_a = alloc.alloc_host_cached(ctx, 16)?;

        let co_s = alloc.alloc_zero_copy(ctx, (5 * 8192 + 5 * 64) * 4)?;
        let out_s = alloc.alloc_host_cached(ctx, (m * 4096 * 4) as u64)?;
        let mut meta_s = alloc.alloc_host_cached(ctx, 16)?;
        meta_s.as_slice_mut::<u32>()[0] = pos0;

        let p_step_a = ComputePipeline::from_spv_with_spec(ctx, DN_STEP_FUSED_SPV, std::mem::size_of::<DnStepFusedPc>() as u32, Some(32), Some(dn_mode))?;
        let p_spec_dn = ComputePipeline::from_spv_with_spec(ctx, DN_SPEC_M_SPV, std::mem::size_of::<DnSpecMPc>() as u32, Some(32), Some(dn_mode))?;

        // Run M sequential Path A steps!
        for t in 0..m {
            meta_a.as_slice_mut::<u32>()[0] = pos0 + t as u32;
            meta_a.as_slice_mut::<u32>()[1] = (pos0 + t as u32) + 1;
            let qkvz_t = qkvz_b.bda + (t * 12352 * 4) as u64;
            let out_t = out_a.bda + (t * 4096 * 4) as u64;
            prof.record_and_run_timed(ctx, |dev, cb| unsafe {
                let pp = DnPreFusedPc { qkvz: qkvz_t, cw: cw_b.bda, hist: hist_a.bda, out: co_a.bda, dtb: dtb_b.bda, ssma: ssma_b.bda, gout: g_a.bda, eps, _p: 0 };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_pre_a.pipeline);
                dev.cmd_push_constants(cb, p_pre_a.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pp));
                dev.cmd_dispatch(cb, 64, 1, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);

                let ps = DnStepFusedPc { st: st_a.bda, conv: co_a.bda, gate: g_a.bda, z: qkvz_t + 8192 * 4, norm: norm_b.bda, out: out_t, meta: meta_a.bda, mode: dn_mode, salt, eps, _p: 0 };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_step_a.pipeline);
                dev.cmd_push_constants(cb, p_step_a.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&ps));
                dev.cmd_dispatch(cb, 32, 1, 1);
            })?;
        }

        // Run ONE shot Speculative M=4 with dynamic `meta_bda`!
        prof.record_and_run_timed(ctx, |dev, cb| unsafe {
            let p6 = SpecOpsPc { a: qkvz_b.bda, b: cw_b.bda, c: hist_s_src.bda, d: hist_s_dst.bda, e: co_s.bda, f: dtb_b.bda, g: ssma_b.bda, meta: 0, mode: 6, m: m as u32, pos0: 0, aux0: 0, aux1: 0, eps, freq: 0.0, _p: 0 };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_spec_m6.pipeline);
            dev.cmd_push_constants(cb, p_spec_m6.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p6));
            dev.cmd_dispatch(cb, 64, 1, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            let pd = DnSpecMPc { s_src: st_s_src.bda, s_dst: st_s_dst.bda, conv: co_s.bda, qkvz: qkvz_b.bda, norm: norm_b.bda, out: out_s.bda, meta: meta_s.bda, m: m as u32, pos0: 99999, mode: dn_mode, salt, eps, _p: 0 };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_spec_dn.pipeline);
            dev.cmd_push_constants(cb, p_spec_dn.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pd));
            dev.cmd_dispatch(cb, 32, 1, 1);
        })?;

        let conv_diff = hist_a.as_bytes()[..8192 * 8].iter().zip(hist_s_dst.as_bytes()[..8192 * 8].iter()).filter(|(a, b)| a != b).count();
        let st_diff = st_a.as_bytes()[..st_bytes as usize].iter().zip(st_s_dst.as_bytes()[..st_bytes as usize].iter()).filter(|(a, b)| a != b).count();
        let out_diff = out_a.as_bytes()[..m * 4096 * 4].iter().zip(out_s.as_bytes()[..m * 4096 * 4].iter()).filter(|(a, b)| a != b).count();
        let (e_out, _) = max_err(&out_a.as_slice::<f32>()[..m * 4096], &out_s.as_slice::<f32>()[..m * 4096]);
        check(&format!("BIT-EXACT Path A vs Spec DeltaNet+Conv ({label})"),
              conv_diff == 0 && st_diff == 0 && out_diff == 0,
              &format!("conv_diff={conv_diff}B state_diff={st_diff}B out_diff={out_diff}B max_err={e_out:.2e}"))?;

        for b in [st_a, st_s_src, st_s_dst, hist_a, hist_s_src, hist_s_dst, co_a, g_a, out_a, meta_a, co_s, out_s, meta_s] { b.destroy(&ctx.device); }
        p_step_a.destroy(&ctx.device);
        p_spec_dn.destroy(&ctx.device);
    }

    for b in [qkvz_b, cw_b, dtb_b, ssma_b, norm_b] { b.destroy(&ctx.device); }
    p_pre_a.destroy(&ctx.device);
    p_spec_m6.destroy(&ctx.device);

    // Also verify Spec QSA Mode 9 (32t) + Mode 10 (256t) reading dynamic `meta_bda`!
    let pos0_qsa = 17u32;
    let m_q = 3usize;
    let qkv_raw: Vec<f32> = (0..m_q * 9216).map(|_| rng.next_f32_signed() * 0.4).collect();
    let qn: Vec<f32> = (0..256).map(|_| 0.8 + 0.3 * rng.next_f32_signed().abs()).collect();
    let kn: Vec<f32> = (0..256).map(|_| 0.8 + 0.3 * rng.next_f32_signed().abs()).collect();

    let mut qkv_b = alloc.alloc_host_cached(ctx, (m_q * 9216 * 4) as u64)?; qkv_b.as_slice_mut::<f32>()[..qkv_raw.len()].copy_from_slice(&qkv_raw);
    let mut qn_b = alloc.alloc_host_cached(ctx, 256 * 4)?; qn_b.as_slice_mut::<f32>()[..256].copy_from_slice(&qn);
    let mut kn_b = alloc.alloc_host_cached(ctx, 256 * 4)?; kn_b.as_slice_mut::<f32>()[..256].copy_from_slice(&kn);
    let qout_b = alloc.alloc_zero_copy(ctx, (m_q * 4096 * 4) as u64)?;
    let gate_b = alloc.alloc_zero_copy(ctx, (m_q * 4096 * 4) as u64)?;
    let attn_b = alloc.alloc_host_cached(ctx, (m_q * 4096 * 4) as u64)?;
    let mut kc_b = alloc.alloc_host_cached(ctx, (64 * 2 * 256 * 2) as u64)?;
    let mut vc_b = alloc.alloc_host_cached(ctx, (64 * 2 * 256 * 2) as u64)?;
    for p in 0..pos0_qsa as usize {
        for i in 0..512 {
            kc_b.as_slice_mut::<u16>()[p * 512 + i] = f16::from_f32(rng.next_f32_signed() * 0.5).to_bits();
            vc_b.as_slice_mut::<u16>()[p * 512 + i] = f16::from_f32(rng.next_f32_signed() * 0.5).to_bits();
        }
    }
    let mut meta_b = alloc.alloc_host_cached(ctx, 16)?;
    meta_b.as_slice_mut::<u32>()[0] = pos0_qsa;

    let p_m9 = ComputePipeline::from_spv_with_specs(ctx, SPEC_OPS_SPV, std::mem::size_of::<SpecOpsPc>() as u32, Some(32), &[(0, 9), (1, 32)])?;
    let p_m10 = ComputePipeline::from_spv_with_specs(ctx, SPEC_OPS_SPV, std::mem::size_of::<SpecOpsPc>() as u32, Some(32), &[(0, 10), (1, 256)])?;
    let freq_base = 10_000_000.0f32;

    prof.record_and_run_timed(ctx, |dev, cb| unsafe {
        let p9 = SpecOpsPc { a: qkv_b.bda, b: qn_b.bda, c: kn_b.bda, d: qout_b.bda, e: gate_b.bda, f: kc_b.bda, g: vc_b.bda, meta: meta_b.bda, mode: 9, m: m_q as u32, pos0: 99999, aux0: 0, aux1: 0, eps, freq: freq_base, _p: 0 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_m9.pipeline);
        dev.cmd_push_constants(cb, p_m9.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p9));
        dev.cmd_dispatch(cb, 18, m_q as u32, 1);
        GpuProfiler::insert_compute_barrier(dev, cb);

        let p10 = SpecOpsPc { a: qout_b.bda, b: kc_b.bda, c: vc_b.bda, d: gate_b.bda, e: attn_b.bda, f: 0, g: 0, meta: meta_b.bda, mode: 10, m: m_q as u32, pos0: 99999, aux0: 0, aux1: 0, eps, freq: freq_base, _p: 0 };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_m10.pipeline);
        dev.cmd_push_constants(cb, p_m10.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p10));
        dev.cmd_dispatch(cb, 16, m_q as u32, 1);
    })?;

    // Exact CPU reference for Mode 9 (RoPE + KV write) + Mode 10 (Causal Attention * sigmoid(gate))
    let mut k_cpu: Vec<f32> = kc_b.as_slice::<u16>().iter().map(|&u| f16::from_bits(u).to_f32()).collect();
    let mut v_cpu: Vec<f32> = vc_b.as_slice::<u16>().iter().map(|&u| f16::from_bits(u).to_f32()).collect();
    let mut attn_ref = vec![0.0f32; m_q * 4096];
    let mut q_rot = vec![0.0f32; m_q * 4096];
    for t in 0..m_q {
        let pos = pos0_qsa as usize + t;
        for hk in 0..2 {
            let src = &qkv_raw[t * 9216 + 8192 + hk * 256..t * 9216 + 8192 + (hk + 1) * 256];
            let ss: f32 = src.iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss / 256.0 + eps).sqrt();
            let mut y: Vec<f32> = (0..256).map(|d| src[d] * inv * kn[d]).collect();
            for l in 0..32 {
                let theta = (pos as f32) * freq_base.powf(-((2 * l) as f32) / 64.0);
                let (a, b) = (y[l], y[l + 32]);
                y[l] = a * theta.cos() - b * theta.sin();
                y[l + 32] = a * theta.sin() + b * theta.cos();
            }
            for d in 0..256 {
                k_cpu[(pos * 2 + hk) * 256 + d] = f16::from_f32(y[d]).to_f32();
                v_cpu[(pos * 2 + hk) * 256 + d] = f16::from_f32(qkv_raw[t * 9216 + 8704 + hk * 256 + d]).to_f32();
            }
        }
        for hq in 0..16 {
            let src = &qkv_raw[t * 9216 + hq * 512..t * 9216 + hq * 512 + 256];
            let gate = &qkv_raw[t * 9216 + hq * 512 + 256..t * 9216 + (hq + 1) * 512];
            let ss: f32 = src.iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss / 256.0 + eps).sqrt();
            let mut y: Vec<f32> = (0..256).map(|d| src[d] * inv * qn[d]).collect();
            for l in 0..32 {
                let theta = (pos as f32) * freq_base.powf(-((2 * l) as f32) / 64.0);
                let (a, b) = (y[l], y[l + 32]);
                y[l] = a * theta.cos() - b * theta.sin();
                y[l + 32] = a * theta.sin() + b * theta.cos();
            }
            q_rot[t * 4096 + hq * 256..t * 4096 + (hq + 1) * 256].copy_from_slice(&y);
            let hkv = hq >> 3;
            let mut sc = vec![0.0f32; pos + 1];
            let mut smax = f32::NEG_INFINITY;
            for p in 0..=pos {
                let kh = &k_cpu[(p * 2 + hkv) * 256..(p * 2 + hkv + 1) * 256];
                let s: f32 = y.iter().zip(kh.iter()).map(|(a, b)| a * b).sum::<f32>() * 0.0625;
                sc[p] = s; smax = smax.max(s);
            }
            let mut ssum = 0.0f32;
            for s in &mut sc { *s = (*s - smax).exp(); ssum += *s; }
            for d in 0..256 {
                let mut acc = 0.0f32;
                for p in 0..=pos { acc += sc[p] * v_cpu[(p * 2 + hkv) * 256 + d]; }
                attn_ref[t * 4096 + hq * 256 + d] = (acc / ssum) * sigmoid(gate[d]);
            }
        }
    }
    let (eq, cq) = max_err(&attn_ref, attn_b.as_slice::<f32>());
    check("spec_ops Mode 9 (32t) + Mode 10 (dynamic meta_bda)", eq < 5e-4,
          &format!("max_err={eq:.2e} cos={cq:.6}"))?;

    for b in [qkv_b, qn_b, kn_b, qout_b, gate_b, attn_b, kc_b, vc_b, meta_b] { b.destroy(&ctx.device); }
    p_m9.destroy(&ctx.device);
    p_m10.destroy(&ctx.device);
    Ok(())
}

/// 8. Phase 4C + Max+ 395 Fused Kernels:
///    - Path B Batched M=2 `deltanet_spec_batch` vs 2x `deltanet_step_batch` (0B BIT-EXACT for BF16-SR & INT8-SR!)
///    - Path B `qsa_batch` INT8 KV + FP16 `qsa_qkv`/`gate`
///    - Path A `spec_ops` Mode 9/10 INT8 KV + 1-Submit Modes 12/13/14/15 (GPU Accept, Q8_32 Emb, Cond Copy)
///    - Path B `hc_batch` Mode 5 (`blk.40` MTP Pre)
fn verify_phase4c_fused_kernels(ctx: &VkContext, alloc: &UmaAllocator, prof: &GpuProfiler) -> Result<()> {
    let mut rng = Rng::new(0x8888_9999);
    let eps = 1e-6f32;
    let freq_base = 10_000_000.0f32;

    // 8A. BIT-EXACT Path B Batched M=2 Speculative DeltaNet (deltanet_pre_batch + deltanet_spec_batch)
    //     vs 2 sequential M=1 (deltanet_pre_batch + deltanet_step_batch) across B=2 sequences, BF16-SR & INT8-SR!
    let n_seq = 2usize;
    let salt = 11u32.wrapping_mul(0x9E37_79B9);
    let qkvz_f16: Vec<u16> = (0..n_seq * 2 * 12352).map(|_| f16::from_f32(rng.next_f32_signed() * 0.5).to_bits()).collect();
    let cw_f32: Vec<f32> = (0..8192 * 4).map(|_| rng.next_f32_signed() * 0.25).collect();
    let dtb_f32: Vec<f32> = (0..32).map(|_| rng.next_f32_signed() * 0.4).collect();
    let ssma_f32: Vec<f32> = (0..32).map(|_| -0.1 - 0.2 * rng.next_f32_signed().abs()).collect();
    let norm_f32: Vec<f32> = (0..128).map(|_| 0.8 + 0.4 * rng.next_f32_signed().abs()).collect();
    let init_conv: Vec<u32> = (0..n_seq * 8192 * 2).map(|i| {
        let a = f16::from_f32(rng.next_f32_signed() * 0.3).to_bits() as u32;
        let b = if i % 2 == 0 { f16::from_f32(rng.next_f32_signed() * 0.3).to_bits() as u32 } else { 0 };
        a | (b << 16)
    }).collect();

    let mut qkvz_b = alloc.alloc_host_cached(ctx, (qkvz_f16.len() * 2) as u64)?;
    qkvz_b.as_slice_mut::<u16>().copy_from_slice(&qkvz_f16);
    let mut cw_b = alloc.alloc_host_cached(ctx, (cw_f32.len() * 4) as u64)?;
    cw_b.as_slice_mut::<f32>().copy_from_slice(&cw_f32);
    let mut dtb_b = alloc.alloc_host_cached(ctx, 32 * 4)?;
    dtb_b.as_slice_mut::<f32>()[..32].copy_from_slice(&dtb_f32);
    let mut ssma_b = alloc.alloc_host_cached(ctx, 32 * 4)?;
    ssma_b.as_slice_mut::<f32>()[..32].copy_from_slice(&ssma_f32);
    let mut norm_b = alloc.alloc_host_cached(ctx, 128 * 4)?;
    norm_b.as_slice_mut::<f32>()[..128].copy_from_slice(&norm_f32);

    let p_pre = ComputePipeline::from_spv_bytes(ctx, DN_PRE_BATCH_SPV, std::mem::size_of::<DnPreBatchPc>() as u32, Some(32))?;
    for &(dn_mode, label) in &[(3u32, "BF16-SR"), (4u32, "INT8-SR")] {
        let stride = if dn_mode == 4 { 540_672usize } else { 1_048_576usize };
        let mut init_st = vec![0u8; n_seq * stride];
        if dn_mode == 3 {
            let u16s: &mut [u16] = bytemuck::cast_slice_mut(&mut init_st);
            for v in u16s { *v = ((rng.next_f32_signed() * 0.25).to_bits() >> 16) as u16; }
        } else {
            for s in 0..n_seq {
                let sl = &mut init_st[s * stride..(s + 1) * stride];
                for b in &mut sl[..524_288] { *b = (rng.next_u32() & 0x7F) as u8; }
                let sc: &mut [f32] = bytemuck::cast_slice_mut(&mut sl[524_288..]);
                for v in sc { *v = 0.002 + 0.003 * rng.next_f32_signed().abs(); }
            }
        }

        let mut st_ref = alloc.alloc_host_cached(ctx, (n_seq * stride) as u64)?;
        st_ref.as_bytes_mut().copy_from_slice(&init_st);
        let mut st_spec = alloc.alloc_host_cached(ctx, (n_seq * stride) as u64)?;
        st_spec.as_bytes_mut().copy_from_slice(&init_st);
        let st_opt = alloc.alloc_host_cached(ctx, (n_seq * stride) as u64)?;

        let mut hist_ref = alloc.alloc_host_cached(ctx, (n_seq * 8192 * 8) as u64)?;
        hist_ref.as_slice_mut::<u32>().copy_from_slice(&init_conv);
        let mut hist_spec = alloc.alloc_host_cached(ctx, (n_seq * 8192 * 8) as u64)?;
        hist_spec.as_slice_mut::<u32>().copy_from_slice(&init_conv);
        let hist_opt = alloc.alloc_host_cached(ctx, (n_seq * 8192 * 8) as u64)?;

        let co_b = alloc.alloc_zero_copy(ctx, (n_seq * 2 * 8192 * 4) as u64)?;
        let gt_b = alloc.alloc_zero_copy(ctx, (n_seq * 2 * 64 * 4) as u64)?;
        let out_ref_b = alloc.alloc_host_cached(ctx, (n_seq * 2 * 4096 * 2) as u64)?;
        let out_spec_b = alloc.alloc_host_cached(ctx, (n_seq * 2 * 4096 * 2) as u64)?;
        let mut slots_b = alloc.alloc_host_cached(ctx, (n_seq * 2 * 4) as u64)?;
        let mut pos_b = alloc.alloc_host_cached(ctx, (n_seq * 2 * 4) as u64)?;

        // Reorder qkvz for step-by-step M=1 reference: step0=[seq0_t0, seq1_t0], step1=[seq0_t1, seq1_t1]
        let mut qkvz_s0 = alloc.alloc_host_cached(ctx, (n_seq * 12352 * 2) as u64)?;
        let mut qkvz_s1 = alloc.alloc_host_cached(ctx, (n_seq * 12352 * 2) as u64)?;
        for s in 0..n_seq {
            qkvz_s0.as_slice_mut::<u16>()[s * 12352..(s + 1) * 12352]
                .copy_from_slice(&qkvz_f16[(s * 2) * 12352..(s * 2 + 1) * 12352]);
            qkvz_s1.as_slice_mut::<u16>()[s * 12352..(s + 1) * 12352]
                .copy_from_slice(&qkvz_f16[(s * 2 + 1) * 12352..(s * 2 + 2) * 12352]);
        }

        let p_step = ComputePipeline::from_spv_with_spec(ctx, DN_STEP_BATCH_SPV, std::mem::size_of::<DnStepBatchPc>() as u32, Some(32), Some(dn_mode))?;
        let p_spec = ComputePipeline::from_spv_with_spec(ctx, DN_SPEC_BATCH_SPV, std::mem::size_of::<DnSpecBatchPc>() as u32, Some(32), Some(dn_mode))?;

        let pos0 = [13u32, 27u32];
        // Reference: 2 sequential M=1 steps
        let mut ref_st1 = vec![0u8; n_seq * stride];
        let mut ref_cv1 = vec![0u8; n_seq * 8192 * 8];
        let mut ref_out0 = vec![0u16; n_seq * 4096];
        for step in 0..2usize {
            slots_b.as_slice_mut::<u32>()[0] = 0;
            slots_b.as_slice_mut::<u32>()[1] = 1;
            pos_b.as_slice_mut::<u32>()[0] = pos0[0] + step as u32;
            pos_b.as_slice_mut::<u32>()[1] = pos0[1] + step as u32;
            let qbda = if step == 0 { qkvz_s0.bda } else { qkvz_s1.bda };
            prof.record_and_run_timed(ctx, |dev, cb| unsafe {
                let pp = DnPreBatchPc { qkvz: qbda, cw: cw_b.bda, hist: hist_ref.bda, out: co_b.bda, dtb: dtb_b.bda, ssma: ssma_b.bda, gout: gt_b.bda, slots: slots_b.bda, conv_opt: 0, eps, _p: 0 };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_pre.pipeline);
                dev.cmd_push_constants(cb, p_pre.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pp));
                dev.cmd_dispatch(cb, 64, n_seq as u32, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);

                let ps = DnStepBatchPc { st: st_ref.bda, conv: co_b.bda, gate: gt_b.bda, qkvz: qbda, norm: norm_b.bda, out: out_ref_b.bda, slots: slots_b.bda, pos: pos_b.bda, mode: dn_mode, salt, eps, _p: 0 };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_step.pipeline);
                dev.cmd_push_constants(cb, p_step.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&ps));
                dev.cmd_dispatch(cb, 32, n_seq as u32, 1);
            })?;
            if step == 0 {
                ref_st1.copy_from_slice(st_ref.as_bytes());
                ref_cv1.copy_from_slice(hist_ref.as_bytes());
                ref_out0.copy_from_slice(&out_ref_b.as_slice::<u16>()[..n_seq * 4096]);
            }
        }
        let ref_out1: Vec<u16> = out_ref_b.as_slice::<u16>()[..n_seq * 4096].to_vec();

        // Batched M=2 Speculative in ONE pass!
        slots_b.as_slice_mut::<u32>()[..4].copy_from_slice(&[0, 0, 1, 1]);
        pos_b.as_slice_mut::<u32>()[..4].copy_from_slice(&[pos0[0], pos0[0] + 1, pos0[1], pos0[1] + 1]);
        prof.record_and_run_timed(ctx, |dev, cb| unsafe {
            let pp = DnPreBatchPc { qkvz: qkvz_b.bda, cw: cw_b.bda, hist: hist_spec.bda, out: co_b.bda, dtb: dtb_b.bda, ssma: ssma_b.bda, gout: gt_b.bda, slots: slots_b.bda, conv_opt: hist_opt.bda, eps, _p: 0 };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_pre.pipeline);
            dev.cmd_push_constants(cb, p_pre.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pp));
            dev.cmd_dispatch(cb, 64, n_seq as u32, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            let ps = DnSpecBatchPc { st: st_spec.bda, st_opt: st_opt.bda, conv: co_b.bda, gate: gt_b.bda, qkvz: qkvz_b.bda, norm: norm_b.bda, out: out_spec_b.bda, slots: slots_b.bda, pos: pos_b.bda, mode: dn_mode, salt, eps, _p: 0 };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_spec.pipeline);
            dev.cmd_push_constants(cb, p_spec.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&ps));
            dev.cmd_dispatch(cb, 32, n_seq as u32, 1);
        })?;

        let s1_diff = ref_st1.iter().zip(st_spec.as_bytes().iter()).filter(|(a, b)| a != b).count();
        let s2_diff = st_ref.as_bytes().iter().zip(st_opt.as_bytes().iter()).filter(|(a, b)| a != b).count();
        let c1_diff = ref_cv1.iter().zip(hist_spec.as_bytes().iter()).filter(|(a, b)| a != b).count();
        let c2_diff = hist_ref.as_bytes().iter().zip(hist_opt.as_bytes().iter()).filter(|(a, b)| a != b).count();
        let mut o_diff = 0usize;
        let spec_out = out_spec_b.as_slice::<u16>();
        for s in 0..n_seq {
            o_diff += ref_out0[s * 4096..(s + 1) * 4096].iter().zip(spec_out[(s * 2) * 4096..(s * 2 + 1) * 4096].iter()).filter(|(a, b)| a != b).count();
            o_diff += ref_out1[s * 4096..(s + 1) * 4096].iter().zip(spec_out[(s * 2 + 1) * 4096..(s * 2 + 2) * 4096].iter()).filter(|(a, b)| a != b).count();
        }
        check(&format!("BIT-EXACT Path B deltanet_spec_batch M=2 ({label})"),
              s1_diff == 0 && s2_diff == 0 && c1_diff == 0 && c2_diff == 0 && o_diff == 0,
              &format!("S1={s1_diff}B S2={s2_diff}B C1={c1_diff}B C2={c2_diff}B Out={o_diff}e"))?;

        for b in [st_ref, st_spec, st_opt, hist_ref, hist_spec, hist_opt, co_b, gt_b, out_ref_b, out_spec_b, slots_b, pos_b, qkvz_s0, qkvz_s1] { b.destroy(&ctx.device); }
        p_step.destroy(&ctx.device);
        p_spec.destroy(&ctx.device);
    }
    for b in [qkvz_b, cw_b, dtb_b, ssma_b, norm_b] { b.destroy(&ctx.device); }
    p_pre.destroy(&ctx.device);

    // 8B. Path B qsa_batch (Mode 0 + Mode 1) with FP16 qsa_qkv + FP16 gate + INT8 KV!
    {
        let pos_t = 19usize;
        let max_pages = 4usize;
        let phys_map = [3u32, 1u32];
        let mut bt_b = alloc.alloc_host_cached(ctx, (max_pages * 4) as u64)?;
        bt_b.as_slice_mut::<u32>()[0] = phys_map[0];
        bt_b.as_slice_mut::<u32>()[1] = phys_map[1];

        let mut kc_b = alloc.alloc_host_cached(ctx, (max_pages * 8320) as u64)?; kc_b.as_bytes_mut().fill(0);
        let mut vc_b = alloc.alloc_host_cached(ctx, (max_pages * 8320) as u64)?; vc_b.as_bytes_mut().fill(0);
        let mut k_cpu = vec![0.0f32; (pos_t + 1) * 512];
        let mut v_cpu = vec![0.0f32; (pos_t + 1) * 512];
        for p in 0..pos_t {
            let phys = phys_map[p / 16] as usize;
            let off_p = p % 16;
            for hk in 0..2 {
                let kv: Vec<f32> = (0..256).map(|_| rng.next_f32_signed() * 0.7).collect();
                let vv: Vec<f32> = (0..256).map(|_| rng.next_f32_signed() * 0.6).collect();
                let km = kv.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                let vm = vv.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                let d_base = phys * 8320 + (off_p * 2 + hk) * 256;
                let s_off = phys * 8320 + 8192 + (off_p * 2 + hk) * 4;
                kc_b.as_bytes_mut()[s_off..s_off + 4].copy_from_slice(&km.to_le_bytes());
                vc_b.as_bytes_mut()[s_off..s_off + 4].copy_from_slice(&vm.to_le_bytes());
                for d in 0..256 {
                    let qk = (kv[d] / km * 127.0).round().clamp(-127.0, 127.0) as i8;
                    let qv = (vv[d] / vm * 127.0).round().clamp(-127.0, 127.0) as i8;
                    kc_b.as_bytes_mut()[d_base + d] = qk as u8;
                    vc_b.as_bytes_mut()[d_base + d] = qv as u8;
                    k_cpu[(p * 2 + hk) * 256 + d] = (qk as f32 / 127.0) * km;
                    v_cpu[(p * 2 + hk) * 256 + d] = (qv as f32 / 127.0) * vm;
                }
            }
        }
        let qkv_f16: Vec<u16> = (0..9216).map(|_| f16::from_f32(rng.next_f32_signed() * 0.5).to_bits()).collect();
        let qkv_f32: Vec<f32> = qkv_f16.iter().map(|&u| f16::from_bits(u).to_f32()).collect();
        let qn: Vec<f32> = (0..256).map(|_| 0.8 + 0.3 * rng.next_f32_signed().abs()).collect();
        let kn: Vec<f32> = (0..256).map(|_| 0.8 + 0.3 * rng.next_f32_signed().abs()).collect();
        let mut qkv_b = alloc.alloc_host_cached(ctx, 9216 * 2)?; qkv_b.as_slice_mut::<u16>().copy_from_slice(&qkv_f16);
        let mut qn_b = alloc.alloc_host_cached(ctx, 256 * 4)?; qn_b.as_slice_mut::<f32>().copy_from_slice(&qn);
        let mut kn_b = alloc.alloc_host_cached(ctx, 256 * 4)?; kn_b.as_slice_mut::<f32>().copy_from_slice(&kn);
        let qout_b = alloc.alloc_zero_copy(ctx, 4096 * 4)?;
        let gate_b = alloc.alloc_zero_copy(ctx, 4096 * 2)?;
        let out_b = alloc.alloc_host_cached(ctx, 4096 * 2)?;
        let mut sl_b = alloc.alloc_host_cached(ctx, 4)?; sl_b.as_slice_mut::<u32>()[0] = 0;
        let mut ps_b = alloc.alloc_host_cached(ctx, 4)?; ps_b.as_slice_mut::<u32>()[0] = pos_t as u32;

        let p_qsa = ComputePipeline::from_spv_bytes(ctx, QSA_BATCH_SPV, std::mem::size_of::<QsaBatchPc>() as u32, Some(32))?;
        let packed_mp = (max_pages as u32) | (1u32 << 31);
        prof.record_and_run_timed(ctx, |dev, cb| unsafe {
            let p0 = QsaBatchPc { qkv: qkv_b.bda, qn: qn_b.bda, kn: kn_b.bda, qout: qout_b.bda, gate: gate_b.bda, kc: kc_b.bda, vc: vc_b.bda, bt: bt_b.bda, slots: sl_b.bda, pos: ps_b.bda, mode: 0, mp: packed_mp, eps, freq: freq_base };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_qsa.pipeline);
            dev.cmd_push_constants(cb, p_qsa.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p0));
            dev.cmd_dispatch(cb, 18, 1, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            let p1 = QsaBatchPc { qkv: qout_b.bda, qn: kc_b.bda, kn: vc_b.bda, qout: gate_b.bda, gate: out_b.bda, kc: 0, vc: 0, bt: bt_b.bda, slots: sl_b.bda, pos: ps_b.bda, mode: 1, mp: packed_mp, eps, freq: freq_base };
            dev.cmd_push_constants(cb, p_qsa.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p1));
            dev.cmd_dispatch(cb, 16, 1, 1);
        })?;

        // CPU reference (including INT8 quantization of pos_t K/V)
        for hk in 0..2 {
            let src = &qkv_f32[8192 + hk * 256..8192 + (hk + 1) * 256];
            let inv = 1.0 / (src.iter().map(|v| v * v).sum::<f32>() / 256.0 + eps).sqrt();
            let mut y: Vec<f32> = (0..256).map(|d| src[d] * inv * kn[d]).collect();
            for l in 0..32 {
                let th = (pos_t as f32) * freq_base.powf(-((2 * l) as f32) / 64.0);
                let (a, b) = (y[l], y[l + 32]);
                y[l] = a * th.cos() - b * th.sin();
                y[l + 32] = a * th.sin() + b * th.cos();
            }
            let km = y.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let vv = &qkv_f32[8704 + hk * 256..8704 + (hk + 1) * 256];
            let vm = vv.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            for d in 0..256 {
                let qk = (y[d] / km * 127.0).round().clamp(-127.0, 127.0) as i8;
                let qv = (vv[d] / vm * 127.0).round().clamp(-127.0, 127.0) as i8;
                k_cpu[(pos_t * 2 + hk) * 256 + d] = (qk as f32 / 127.0) * km;
                v_cpu[(pos_t * 2 + hk) * 256 + d] = (qv as f32 / 127.0) * vm;
            }
        }
        let mut out_ref = vec![0.0f32; 4096];
        for hq in 0..16 {
            let src = &qkv_f32[hq * 512..hq * 512 + 256];
            let gate = &qkv_f32[hq * 512 + 256..(hq + 1) * 512];
            let inv = 1.0 / (src.iter().map(|v| v * v).sum::<f32>() / 256.0 + eps).sqrt();
            let mut y: Vec<f32> = (0..256).map(|d| src[d] * inv * qn[d]).collect();
            for l in 0..32 {
                let th = (pos_t as f32) * freq_base.powf(-((2 * l) as f32) / 64.0);
                let (a, b) = (y[l], y[l + 32]);
                y[l] = a * th.cos() - b * th.sin();
                y[l + 32] = a * th.sin() + b * th.cos();
            }
            let hkv = hq >> 3;
            let mut sc = vec![0.0f32; pos_t + 1];
            let mut smax = f32::NEG_INFINITY;
            for p in 0..=pos_t {
                let kh = &k_cpu[(p * 2 + hkv) * 256..(p * 2 + hkv + 1) * 256];
                let s = y.iter().zip(kh.iter()).map(|(a, b)| a * b).sum::<f32>() * 0.0625;
                sc[p] = s; smax = smax.max(s);
            }
            let mut ssum = 0.0f32;
            for s in &mut sc { *s = (*s - smax).exp(); ssum += *s; }
            for d in 0..256 {
                let mut acc = 0.0f32;
                for p in 0..=pos_t { acc += sc[p] * v_cpu[(p * 2 + hkv) * 256 + d]; }
                out_ref[hq * 256 + d] = (acc / ssum) * sigmoid(gate[d]);
            }
        }
        let out_gpu: Vec<f32> = out_b.as_slice::<u16>().iter().map(|&u| f16::from_bits(u).to_f32()).collect();
        let (eqb, cqb) = max_err(&out_ref, &out_gpu);
        check("qsa_batch (FP16 qkv/gate + INT8 KV + fast exp2)", eqb < 2e-3 && cqb > 0.99999,
              &format!("max_err={eqb:.2e} cos={cqb:.6}"))?;
        for b in [bt_b, kc_b, vc_b, qkv_b, qn_b, kn_b, qout_b, gate_b, out_b, sl_b, ps_b] { b.destroy(&ctx.device); }
        p_qsa.destroy(&ctx.device);
    }

    // 8C. spec_ops Mode 9/10 INT8 KV + 1-Submit Modes 12/13/14/15 + hc_batch Mode 5!
    {
        // Test spec_ops Modes 12, 13, 14, 15 (both accept n_acc=2 and reject n_acc=1!)
        let p_m12 = ComputePipeline::from_spv_with_specs(ctx, SPEC_OPS_SPV, std::mem::size_of::<SpecOpsPc>() as u32, Some(32), &[(0, 12), (1, 256)])?;
        let p_m13 = ComputePipeline::from_spv_with_specs(ctx, SPEC_OPS_SPV, std::mem::size_of::<SpecOpsPc>() as u32, Some(32), &[(0, 13), (1, 256)])?;
        let p_m14 = ComputePipeline::from_spv_with_specs(ctx, SPEC_OPS_SPV, std::mem::size_of::<SpecOpsPc>() as u32, Some(32), &[(0, 14), (1, 256)])?;
        let p_m15 = ComputePipeline::from_spv_with_specs(ctx, SPEC_OPS_SPV, std::mem::size_of::<SpecOpsPc>() as u32, Some(32), &[(0, 15), (1, 256)])?;

        let vocab_t = 16usize;
        let mut eq_b = alloc.alloc_host_cached(ctx, (vocab_t * 2048) as u64)?;
        let mut es_b = alloc.alloc_host_cached(ctx, (vocab_t * 64 * 2) as u64)?;
        for r in 0..vocab_t {
            for b in 0..64 {
                es_b.as_slice_mut::<u16>()[r * 64 + b] = f16::from_f32(0.01 + 0.005 * (b as f32)).to_bits();
                for j in 0..32 {
                    eq_b.as_bytes_mut()[r * 2048 + b * 32 + j] = (((r * 7 + b * 3 + j) as i32 % 200) - 100) as i8 as u8;
                }
            }
        }
        let mut out_ids = alloc.alloc_host_cached(ctx, 16)?;
        let mut meta_b = alloc.alloc_host_cached(ctx, 64)?;
        let emb_out = alloc.alloc_host_cached(ctx, 2 * 2048 * 4)?;
        let mut copy_src = alloc.alloc_host_cached(ctx, 4096)?;
        for (i, w) in copy_src.as_slice_mut::<u32>().iter_mut().enumerate() { *w = 0xCAFE_0000 + i as u32; }
        let mut copy_dst = alloc.alloc_host_cached(ctx, 4096)?;
        let mut res_hc = alloc.alloc_host_cached(ctx, 2 * 8192 * 4)?;
        for i in 0..8192 {
            res_hc.as_slice_mut::<f32>()[i] = 1.0 + i as f32 * 0.001;
            res_hc.as_slice_mut::<f32>()[8192 + i] = -2.0 - i as f32 * 0.001;
        }
        let mtp_h = alloc.alloc_host_cached(ctx, 8192 * 4)?;

        // Case 1: Full Accept (p0 == d1 == 5, p1 == 9 -> n_acc=2, run_mtp=1, Mode 14 copies, Mode 15 selects row 1!)
        out_ids.as_slice_mut::<u32>()[0] = 5;
        out_ids.as_slice_mut::<u32>()[1] = 9;
        meta_b.as_slice_mut::<u32>()[..5].copy_from_slice(&[10, 5, 1, 2, 3]);
        copy_dst.as_bytes_mut().fill(0);
        prof.record_and_run_timed(ctx, |dev, cb| unsafe {
            let p12 = SpecOpsPc { a: out_ids.bda, b: 0, c: 0, d: 0, e: 0, f: 0, g: 0, meta: meta_b.bda, mode: 12, m: 2, pos0: 0, aux0: 0, aux1: 0, eps, freq: 0.0, _p: 0 };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_m12.pipeline);
            dev.cmd_push_constants(cb, p_m12.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p12));
            dev.cmd_dispatch(cb, 1, 1, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            let p13 = SpecOpsPc { a: eq_b.bda, b: es_b.bda, c: emb_out.bda, d: 0, e: 0, f: 0, g: 0, meta: meta_b.bda, mode: 13, m: 2, pos0: 0, aux0: 0, aux1: 0, eps, freq: 0.0, _p: 0 };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_m13.pipeline);
            dev.cmd_push_constants(cb, p_m13.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p13));
            dev.cmd_dispatch(cb, 8, 2, 1);

            let p14 = SpecOpsPc { a: copy_src.bda, b: copy_dst.bda, c: 0, d: 0, e: 0, f: 0, g: 0, meta: meta_b.bda, mode: 14, m: 2, pos0: 0, aux0: 4096 / 16, aux1: 0, eps, freq: 0.0, _p: 0 };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_m14.pipeline);
            dev.cmd_push_constants(cb, p_m14.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p14));
            dev.cmd_dispatch(cb, 512, 1, 1);

            let p15 = SpecOpsPc { a: res_hc.bda, b: mtp_h.bda, c: 0, d: 0, e: 0, f: 0, g: 0, meta: meta_b.bda, mode: 15, m: 2, pos0: 0, aux0: 0, aux1: 0, eps, freq: 0.0, _p: 0 };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_m15.pipeline);
            dev.cmd_push_constants(cb, p_m15.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p15));
            dev.cmd_dispatch(cb, 32, 1, 1);
        })?;
        let m_acc = &meta_b.as_slice::<u32>()[5..9];
        let mut emb_ref = vec![0.0f32; 2 * 2048];
        for (slot, &tid) in [5usize, 9usize].iter().enumerate() {
            for d in 0..2048 {
                let sc = f16::from_bits(es_b.as_slice::<u16>()[tid * 64 + (d >> 5)]).to_f32();
                let q = eq_b.as_bytes()[tid * 2048 + d] as i8 as f32;
                emb_ref[slot * 2048 + d] = q * sc;
            }
        }
        let (ee, _) = max_err(&emb_ref, emb_out.as_slice::<f32>());
        let acc_ok = m_acc == [2, 5, 9, 1]
            && copy_dst.as_bytes() == copy_src.as_bytes()
            && mtp_h.as_slice::<f32>() == &res_hc.as_slice::<f32>()[8192..16384]
            && ee < 1e-6;

        // Case 2: Reject (p0 = 7 != d1 = 5 -> n_acc=1, run_mtp=1, Mode 14 skips copy, Mode 15 selects row 0!)
        out_ids.as_slice_mut::<u32>()[0] = 7;
        out_ids.as_slice_mut::<u32>()[1] = 11;
        copy_dst.as_bytes_mut().fill(0);
        prof.record_and_run_timed(ctx, |dev, cb| unsafe {
            let p12 = SpecOpsPc { a: out_ids.bda, b: 0, c: 0, d: 0, e: 0, f: 0, g: 0, meta: meta_b.bda, mode: 12, m: 2, pos0: 0, aux0: 0, aux1: 0, eps, freq: 0.0, _p: 0 };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_m12.pipeline);
            dev.cmd_push_constants(cb, p_m12.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p12));
            dev.cmd_dispatch(cb, 1, 1, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            let p14 = SpecOpsPc { a: copy_src.bda, b: copy_dst.bda, c: 0, d: 0, e: 0, f: 0, g: 0, meta: meta_b.bda, mode: 14, m: 2, pos0: 0, aux0: 4096 / 16, aux1: 0, eps, freq: 0.0, _p: 0 };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_m14.pipeline);
            dev.cmd_push_constants(cb, p_m14.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p14));
            dev.cmd_dispatch(cb, 512, 1, 1);

            let p15 = SpecOpsPc { a: res_hc.bda, b: mtp_h.bda, c: 0, d: 0, e: 0, f: 0, g: 0, meta: meta_b.bda, mode: 15, m: 2, pos0: 0, aux0: 0, aux1: 0, eps, freq: 0.0, _p: 0 };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_m15.pipeline);
            dev.cmd_push_constants(cb, p_m15.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p15));
            dev.cmd_dispatch(cb, 32, 1, 1);
        })?;
        let m_rej = &meta_b.as_slice::<u32>()[5..9];
        let rej_ok = m_rej == [1, 7, 11, 1]
            && copy_dst.as_bytes().iter().all(|&b| b == 0)
            && mtp_h.as_slice::<f32>() == &res_hc.as_slice::<f32>()[0..8192];

        check("spec_ops Modes 12/13/14/15 (1-Submit GPU Accept+Q8Emb+Copy)", acc_ok && rej_ok,
              &format!("acc_ok={acc_ok} rej_ok={rej_ok} emb_err={ee:.2e}"))?;

        for b in [eq_b, es_b, out_ids, meta_b, emb_out, copy_src, copy_dst, res_hc, mtp_h] { b.destroy(&ctx.device); }
        for p in [p_m12, p_m13, p_m14, p_m15] { p.destroy(&ctx.device); }

        // Test hc_batch Mode 5 (blk.40 MTP Pre -> eh_in_f16)
        let b_m5 = 3usize;
        let emb5: Vec<f32> = (0..b_m5 * 2048).map(|_| rng.next_f32_signed()).collect();
        let h5: Vec<f32> = (0..b_m5 * 8192).map(|_| rng.next_f32_signed()).collect();
        let ew5: Vec<f32> = (0..2048).map(|_| 0.7 + 0.5 * rng.next_f32_signed().abs()).collect();
        let hw5: Vec<f32> = (0..8192).map(|_| 0.7 + 0.5 * rng.next_f32_signed().abs()).collect();
        let mut eb = alloc.alloc_host_cached(ctx, (emb5.len() * 4) as u64)?; eb.as_slice_mut::<f32>().copy_from_slice(&emb5);
        let mut hb = alloc.alloc_host_cached(ctx, (h5.len() * 4) as u64)?; hb.as_slice_mut::<f32>().copy_from_slice(&h5);
        let mut ewb = alloc.alloc_host_cached(ctx, (ew5.len() * 4) as u64)?; ewb.as_slice_mut::<f32>().copy_from_slice(&ew5);
        let mut hwb = alloc.alloc_host_cached(ctx, (hw5.len() * 4) as u64)?; hwb.as_slice_mut::<f32>().copy_from_slice(&hw5);
        let ob = alloc.alloc_host_cached(ctx, (b_m5 * 4 * 4096 * 2) as u64)?;
        let p_hcb = ComputePipeline::from_spv_bytes(ctx, HC_BATCH_SPV, std::mem::size_of::<HcBatchPc>() as u32, Some(32))?;
        prof.record_and_run_timed(ctx, |dev, cb| unsafe {
            let p5 = HcBatchPc { a: eb.bda, b: hb.bda, c: ewb.bda, d: hwb.bda, e: ob.bda, mode: 5, n: 2048, eps, _p: 0 };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_hcb.pipeline);
            dev.cmd_push_constants(cb, p_hcb.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p5));
            dev.cmd_dispatch(cb, 4, b_m5 as u32, 1);
        })?;
        let mut ref5 = vec![0.0f32; b_m5 * 4 * 4096];
        for t in 0..b_m5 {
            let es = &emb5[t * 2048..(t + 1) * 2048];
            let inve = 1.0 / (es.iter().map(|v| v * v).sum::<f32>() / 2048.0 + eps).sqrt();
            for c in 0..4 {
                let hs = &h5[t * 8192 + c * 2048..t * 8192 + (c + 1) * 2048];
                let invh = 1.0 / (hs.iter().map(|v| v * v).sum::<f32>() / 2048.0 + eps).sqrt();
                let base = (t * 4 + c) * 4096;
                for d in 0..2048 {
                    ref5[base + d] = es[d] * inve * ew5[d];
                    ref5[base + 2048 + d] = hs[d] * invh * hw5[c * 2048 + d];
                }
            }
        }
        let gpu5: Vec<f32> = ob.as_slice::<u16>().iter().map(|&u| f16::from_bits(u).to_f32()).collect();
        let (e5, c5) = max_err(&ref5, &gpu5);
        check("hc_batch Mode 5 (blk.40 MTP Pre -> eh_in_f16)", e5 < 3e-3 && c5 > 0.99999,
              &format!("max_err={e5:.2e} cos={c5:.6}"))?;
        for b in [eb, hb, ewb, hwb, ob] { b.destroy(&ctx.device); }
        p_hcb.destroy(&ctx.device);
    }
    Ok(())
}

pub fn run(ctx: &VkContext, alloc: &UmaAllocator, prof: &GpuProfiler) -> Result<()> {
    println!("\n================================================================================");
    println!("  strix-vk Live GPU Numerical Verification Suite (All Optimized Kernels)");
    println!("================================================================================");
    verify_gemv_and_fused_argmax(ctx, alloc, prof)?;
    verify_path_a_hc_and_moe(ctx, alloc, prof)?;
    verify_path_b_wmma_and_moe(ctx, alloc, prof)?;
    verify_wy_deltanet_wmma(ctx, alloc, prof)?;
    verify_qsa_prefill_wmma(ctx, alloc, prof)?;
    verify_spec_gemv_hc_moe(ctx, alloc, prof)?;
    verify_bit_exact_path_a_vs_spec(ctx, alloc, prof)?;
    verify_phase4c_fused_kernels(ctx, alloc, prof)?;
    println!("================================================================================");
    println!("  ALL KERNEL VERIFICATION CHECKS PASSED 100%!");
    println!("================================================================================\n");
    Ok(())
}

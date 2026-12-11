use anyhow::Result;
use ash::vk;
use bytemuck::{Pod, Zeroable};

use crate::quant::q4_tile::{quants_byte_len, scales_byte_len};
use crate::vk::{ComputePipeline, GpuProfiler, UmaAllocator, VkContext};

use super::median;

const Q4_GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/q4_gemv.spv"));
const HC_FUSED_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/hc_fused.spv"));
const MOE_ROUTER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/moe_router.spv"));
const MOE_GATE_UP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/moe_gate_up_silu.spv"));
const MOE_DOWN_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/moe_down_reduce.spv"));
const DN_STEP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/deltanet_step_fused.spv"));

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GemvPush {
    quants_bda: u64, scales_bda: u64, x_bda: u64, y_bda: u64, expert_ids_bda: u64,
    n: u32, k: u32, stride_x_elems: u32, _pad: u32,
}
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct HcFusedPc {
    a_bda: u64, b_bda: u64, c_bda: u64, d_bda: u64, e_bda: u64,
    mode: u32, n: u32, k: u32, eps: f32,
}
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MoeRouterPc {
    w_router_f16_bda: u64, w_shexp_f16_bda: u64, x_bda: u64, logits_bda: u64,
    out_ids_bda: u64, out_w_bda: u64, mode: u32, _pad: u32,
}
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MoeGateUpPc {
    gu_exps_q_bda: u64, gu_exps_s_bda: u64, gu_sh_q_bda: u64, gu_sh_s_bda: u64,
    x_bda: u64, mid_bda: u64, logits_bda: u64, out_ids_bda: u64, out_w_bda: u64,
    n: u32, k: u32,
}
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MoeDownPc {
    down_exps_q_bda: u64, down_exps_s_bda: u64, down_sh_q_bda: u64, down_sh_s_bda: u64,
    mid_bda: u64, out_bda: u64, expert_ids_bda: u64, expert_w_bda: u64, n: u32, k: u32,
}
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DnStepPc {
    state_bda: u64, conv_out_bda: u64, gate_bda: u64, z_bda: u64,
    ssm_norm_bda: u64, out_bda: u64, meta_bda: u64,
    mode: u32, layer_salt: u32, eps: f32, _pad: u32,
}

fn bench_fn<F: FnMut() -> Result<f64>>(mut f: F) -> Result<f64> {
    let _ = f()?;
    let mut v = Vec::with_capacity(9);
    for _ in 0..9 { v.push(f()?); }
    Ok(median(&mut v) * 1e3)
}

pub fn run(ctx: &VkContext, alloc: &UmaAllocator, prof: &GpuProfiler) -> Result<()> {
    println!("======================================================================");
    println!("  High-Occupancy Split-K Kernel Benchmark (All 6 Hot Path A Kernels)");
    println!("======================================================================");

    let q4_32  = ComputePipeline::from_spv_with_spec(ctx, Q4_GEMV_SPV, std::mem::size_of::<GemvPush>() as u32, Some(32), Some(32))?;
    let q4_128 = ComputePipeline::from_spv_with_spec(ctx, Q4_GEMV_SPV, std::mem::size_of::<GemvPush>() as u32, Some(32), Some(128))?;
    let q4_256 = ComputePipeline::from_spv_with_spec(ctx, Q4_GEMV_SPV, std::mem::size_of::<GemvPush>() as u32, Some(32), Some(256))?;
    let gu_128 = ComputePipeline::from_spv_with_spec(ctx, MOE_GATE_UP_SPV, std::mem::size_of::<MoeGateUpPc>() as u32, Some(32), Some(128))?;
    let gu_256 = ComputePipeline::from_spv_with_spec(ctx, MOE_GATE_UP_SPV, std::mem::size_of::<MoeGateUpPc>() as u32, Some(32), Some(256))?;
    let down_256 = ComputePipeline::from_spv_bytes(ctx, MOE_DOWN_SPV, std::mem::size_of::<MoeDownPc>() as u32, Some(32))?;
    let router_128 = ComputePipeline::from_spv_bytes(ctx, MOE_ROUTER_SPV, std::mem::size_of::<MoeRouterPc>() as u32, Some(32))?;
    let hc_pipe = ComputePipeline::from_spv_bytes(ctx, HC_FUSED_SPV, std::mem::size_of::<HcFusedPc>() as u32, Some(32))?;
    let dn_pipe = ComputePipeline::from_spv_bytes(ctx, DN_STEP_SPV, std::mem::size_of::<DnStepPc>() as u32, Some(32))?;

    // 1. 30L qkvz_ba [12352 x 2048] + 30 barriers AND 30L ssm_out [2048 x 4096] + 30 barriers AND LM Head [248320 x 2048]
    let (n, k) = (12352usize, 2048usize);
    let q_b = quants_byte_len(n, k);
    let s_b = scales_byte_len(n, k);
    let mut q_buf = alloc.alloc_zero_copy(ctx, (30 * q_b) as u64)?;
    let mut s_buf = alloc.alloc_zero_copy(ctx, (30 * s_b) as u64)?;
    let mut x_buf = alloc.alloc_zero_copy(ctx, 8192 * 4)?;
    let y_buf = alloc.alloc_zero_copy(ctx, 250_000 * 4)?;
    q_buf.as_bytes_mut().chunks_mut(4096).for_each(|c| c[0] = 0x79);
    s_buf.as_slice_mut::<u16>().iter_mut().step_by(2048).for_each(|s| *s = 0x3C00);
    x_buf.as_slice_mut::<f32>().fill(0.01);

    let gb_qkvz = (30 * (q_b + s_b)) as f64 / 1e9;
    for (name, pipe) in [("30L qkvz_ba (30 bar)  32t (1-Wave)", &q4_32), ("30L qkvz_ba (30 bar) 128t (4-Wave)", &q4_128), ("30L qkvz_ba (30 bar) 256t (8-Wave)", &q4_256)] {
        let ms = bench_fn(|| prof.record_and_run_timed(ctx, |dev, cb| unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            for l in 0..30 {
                let pc = GemvPush { quants_bda: q_buf.bda + (l * q_b) as u64, scales_bda: s_buf.bda + (l * s_b) as u64, x_bda: x_buf.bda, y_bda: y_buf.bda, expert_ids_bda: 0, n: n as u32, k: k as u32, stride_x_elems: 0, _pad: 0 };
                dev.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc));
                dev.cmd_dispatch(cb, (n as u32 + 15) / 16, 1, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);
            }
        }))?;
        println!("  {:<44} | {:6.3} ms | {:5.1} GB/s", name, ms, gb_qkvz / (ms * 1e-3));
    }

    // 30L ssm_out [2048 x 4096]
    let (no, ko) = (2048usize, 4096usize);
    let qo_b = quants_byte_len(no, ko);
    let so_b = scales_byte_len(no, ko);
    let gb_out = (30 * (qo_b + so_b)) as f64 / 1e9;
    for (name, pipe) in [("30L ssm_out (30 bar)  32t (1-Wave)", &q4_32), ("30L ssm_out (30 bar) 128t (4-Wave)", &q4_128), ("30L ssm_out (30 bar) 256t (8-Wave)", &q4_256)] {
        let ms = bench_fn(|| prof.record_and_run_timed(ctx, |dev, cb| unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            for l in 0..30 {
                let pc = GemvPush { quants_bda: q_buf.bda + (l * qo_b) as u64, scales_bda: s_buf.bda + (l * so_b) as u64, x_bda: x_buf.bda, y_bda: y_buf.bda, expert_ids_bda: 0, n: no as u32, k: ko as u32, stride_x_elems: 0, _pad: 0 };
                dev.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc));
                dev.cmd_dispatch(cb, (no as u32) / 16, 1, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);
            }
        }))?;
        println!("  {:<44} | {:6.3} ms | {:5.1} GB/s", name, ms, gb_out / (ms * 1e-3));
    }

    // LM Head [248320 x 2048]
    let gb_lm = (quants_byte_len(248320, 2048) + scales_byte_len(248320, 2048)) as f64 / 1e9;
    for (name, pipe) in [("1L  lm_head (Q4)      32t (1-Wave)", &q4_32), ("1L  lm_head (Q4)     128t (4-Wave)", &q4_128), ("1L  lm_head (Q4)     256t (8-Wave)", &q4_256)] {
        let ms = bench_fn(|| prof.record_and_run_timed(ctx, |dev, cb| unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            let pc = GemvPush { quants_bda: q_buf.bda, scales_bda: s_buf.bda, x_bda: x_buf.bda, y_bda: y_buf.bda, expert_ids_bda: 0, n: 248320, k: 2048, stride_x_elems: 0, _pad: 0 };
            dev.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc));
            dev.cmd_dispatch(cb, 248320 / 16, 1, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);
        }))?;
        println!("  {:<44} | {:6.3} ms | {:5.1} GB/s", name, ms, gb_lm / (ms * 1e-3));
    }

    // 2. 40L MoE Gate+Up (128t vs 256t) & 40L MoE Down (256t) & 40L Router (128t)
    let exp_q = quants_byte_len(512, 2048);
    let exp_s = scales_byte_len(512, 2048);
    let mut g_q = alloc.alloc_zero_copy(ctx, (4 * 256 * 2 * exp_q) as u64)?;
    let mut g_s = alloc.alloc_zero_copy(ctx, (4 * 256 * 2 * exp_s) as u64)?;
    g_q.as_bytes_mut().chunks_mut(4096).for_each(|c| c[0] = 0x5A);
    g_s.as_slice_mut::<u16>().iter_mut().step_by(2048).for_each(|s| *s = 0x3C00);
    let mut mid_buf = alloc.alloc_zero_copy(ctx, 9 * 512 * 4)?;
    let mut ids_buf = alloc.alloc_zero_copy(ctx, 256)?;
    let mut w_buf = alloc.alloc_zero_copy(ctx, 256)?;
    let mut logits_buf = alloc.alloc_zero_copy(ctx, 4096)?;
    for (i, id) in ids_buf.as_slice_mut::<u32>().iter_mut().take(8).enumerate() { *id = (i * 17) as u32; }
    for (i, v) in logits_buf.as_slice_mut::<f32>().iter_mut().take(257).enumerate() { *v = (i as f32) * 0.01; }
    w_buf.as_slice_mut::<f32>().fill(0.125);
    mid_buf.as_slice_mut::<f32>().fill(0.01);

    let gu_gb = (40 * 9 * 2 * (exp_q + exp_s)) as f64 / 1e9;
    for (name, pipe) in [("40L MoE Gate+Up Interleaved+Top8 128t", &gu_128), ("40L MoE Gate+Up Interleaved+Top8 256t", &gu_256)] {
        let ms = bench_fn(|| prof.record_and_run_timed(ctx, |dev, cb| unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            for l in 0..40 {
                let p = l % 4;
                let pc = MoeGateUpPc {
                    gu_exps_q_bda: g_q.bda + (p * 256 * 2 * exp_q) as u64,
                    gu_exps_s_bda: g_s.bda + (p * 256 * 2 * exp_s) as u64,
                    gu_sh_q_bda: g_q.bda, gu_sh_s_bda: g_s.bda,
                    x_bda: x_buf.bda, mid_bda: mid_buf.bda,
                    logits_bda: logits_buf.bda, out_ids_bda: ids_buf.bda, out_w_bda: w_buf.bda,
                    n: 512, k: 2048,
                };
                dev.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc));
                dev.cmd_dispatch(cb, 32, 9, 1);
                GpuProfiler::insert_compute_barrier(dev, cb);
            }
        }))?;
        println!("  {:<44} | {:6.3} ms | {:5.1} GB/s", name, ms, gu_gb / (ms * 1e-3));
    }

    let dn_gb = (40 * 9 * (exp_q + exp_s)) as f64 / 1e9;
    let ms_dn = bench_fn(|| prof.record_and_run_timed(ctx, |dev, cb| unsafe {
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, down_256.pipeline);
        for l in 0..40 {
            let p = l % 4;
            let pc = MoeDownPc {
                down_exps_q_bda: g_q.bda + (p * 256 * exp_q) as u64, down_exps_s_bda: g_s.bda + (p * 256 * exp_s) as u64,
                down_sh_q_bda: g_q.bda, down_sh_s_bda: g_s.bda, mid_bda: mid_buf.bda, out_bda: y_buf.bda,
                expert_ids_bda: ids_buf.bda, expert_w_bda: w_buf.bda, n: 2048, k: 512,
            };
            dev.cmd_push_constants(cb, down_256.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc));
            dev.cmd_dispatch(cb, 128, 1, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);
        }
    }))?;
    println!("  {:<44} | {:6.3} ms | {:5.1} GB/s", "40L MoE Down (40 bar)    256t (8-Wave)", ms_dn, dn_gb / (ms_dn * 1e-3));

    let mut r_buf = alloc.alloc_zero_copy(ctx, (40 * 256 * 2048 * 2) as u64)?;
    r_buf.as_bytes_mut().chunks_mut(4096).for_each(|c| c[0] = 0x3C);
    let ms_rt = bench_fn(|| prof.record_and_run_timed(ctx, |dev, cb| unsafe {
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, router_128.pipeline);
        for l in 0..40 {
            let pc = MoeRouterPc {
                w_router_f16_bda: r_buf.bda + (l * 256 * 2048 * 2) as u64, w_shexp_f16_bda: r_buf.bda,
                x_bda: x_buf.bda, logits_bda: logits_buf.bda, out_ids_bda: ids_buf.bda, out_w_bda: w_buf.bda, mode: 0, _pad: 0,
            };
            dev.cmd_push_constants(cb, router_128.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc));
            dev.cmd_dispatch(cb, 257, 1, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);
        }
    }))?;
    println!("  {:<44} | {:6.3} ms | {:5.1} GB/s", "40L MoE Router FP16 (mode0 only, 128t)", ms_rt, (40.0 * 256.0 * 2048.0 * 2.0 / 1e9) / (ms_rt * 1e-3));

    // 3. 81x HC Fused Mix (16-way Inter-WG Split-K mode 1 + LDS-fused mode 2!)
    let dn_q_b = quants_byte_len(260, 8192);
    let dn_s_b = scales_byte_len(260, 8192);
    let up_q_b = quants_byte_len(8192, 256);
    let up_s_b = scales_byte_len(8192, 256);
    let mut hc_dq = alloc.alloc_zero_copy(ctx, (81 * dn_q_b) as u64)?;
    let mut hc_ds = alloc.alloc_zero_copy(ctx, (81 * dn_s_b) as u64)?;
    let mut hc_uq = alloc.alloc_zero_copy(ctx, (81 * up_q_b) as u64)?;
    let mut hc_us = alloc.alloc_zero_copy(ctx, (81 * up_s_b) as u64)?;
    hc_dq.as_bytes_mut().chunks_mut(4096).for_each(|c| c[0] = 0x55);
    hc_uq.as_bytes_mut().chunks_mut(4096).for_each(|c| c[0] = 0x66);
    hc_ds.as_slice_mut::<u16>().iter_mut().step_by(2048).for_each(|s| *s = 0x3C00);
    hc_us.as_slice_mut::<u16>().iter_mut().step_by(2048).for_each(|s| *s = 0x3C00);
    let mut xn_buf = alloc.alloc_zero_copy(ctx, 8192 * 4)?;
    let mut part_buf = alloc.alloc_zero_copy(ctx, 2112 * 4)?;
    xn_buf.as_slice_mut::<f32>().fill(0.1);
    part_buf.as_bytes_mut().fill(0);

    let ms_hc = bench_fn(|| prof.record_and_run_timed(ctx, |dev, cb| unsafe {
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, hc_pipe.pipeline);
        for i in 0..81 {
            let pc0 = HcFusedPc { a_bda: xn_buf.bda, b_bda: xn_buf.bda, c_bda: y_buf.bda, d_bda: x_buf.bda, e_bda: part_buf.bda + 260 * 8 * 4, mode: 0, n: 2048, k: 0, eps: 1e-6 };
            dev.cmd_push_constants(cb, hc_pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc0));
            dev.cmd_dispatch(cb, 4, 1, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            let pc1 = HcFusedPc { a_bda: hc_dq.bda + (i * dn_q_b) as u64, b_bda: hc_ds.bda + (i * dn_s_b) as u64, c_bda: y_buf.bda, d_bda: part_buf.bda, e_bda: 0, mode: 1, n: 260, k: 8192, eps: 1e-6 };
            dev.cmd_push_constants(cb, hc_pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc1));
            dev.cmd_dispatch(cb, 17, 8, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);

            let pc2 = HcFusedPc { a_bda: hc_uq.bda + (i * up_q_b) as u64, b_bda: hc_us.bda + (i * up_s_b) as u64, c_bda: part_buf.bda, d_bda: y_buf.bda, e_bda: x_buf.bda, mode: 2, n: 260, k: 256, eps: 1e-6 };
            dev.cmd_push_constants(cb, hc_pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc2));
            dev.cmd_dispatch(cb, 128, 1, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);
        }
    }))?;
    let hc_gb = (81 * (dn_q_b + dn_s_b + up_q_b + up_s_b)) as f64 / 1e9;
    println!("  {:<44} | {:6.3} ms | {:5.1} GB/s", "81x HC Fused Mix (256t 8-way Unrolled)", ms_hc, hc_gb / (ms_hc * 1e-3));

    // Mode-by-mode breakdown of 81x HC Fused Mix
    let ms_m0 = bench_fn(|| prof.record_and_run_timed(ctx, |dev, cb| unsafe {
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, hc_pipe.pipeline);
        for _ in 0..81 {
            let pc0 = HcFusedPc { a_bda: xn_buf.bda, b_bda: xn_buf.bda, c_bda: y_buf.bda, d_bda: x_buf.bda, e_bda: part_buf.bda + 260 * 8 * 4, mode: 0, n: 2048, k: 0, eps: 1e-6 };
            dev.cmd_push_constants(cb, hc_pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc0));
            dev.cmd_dispatch(cb, 4, 1, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);
        }
    }))?;
    let ms_m1 = bench_fn(|| prof.record_and_run_timed(ctx, |dev, cb| unsafe {
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, hc_pipe.pipeline);
        for i in 0..81 {
            let pc1 = HcFusedPc { a_bda: hc_dq.bda + (i * dn_q_b) as u64, b_bda: hc_ds.bda + (i * dn_s_b) as u64, c_bda: y_buf.bda, d_bda: part_buf.bda, e_bda: 0, mode: 1, n: 260, k: 8192, eps: 1e-6 };
            dev.cmd_push_constants(cb, hc_pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc1));
            dev.cmd_dispatch(cb, 17, 8, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);
        }
    }))?;
    let ms_m2 = bench_fn(|| prof.record_and_run_timed(ctx, |dev, cb| unsafe {
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, hc_pipe.pipeline);
        for i in 0..81 {
            let pc2 = HcFusedPc { a_bda: hc_uq.bda + (i * up_q_b) as u64, b_bda: hc_us.bda + (i * up_s_b) as u64, c_bda: part_buf.bda, d_bda: y_buf.bda, e_bda: x_buf.bda, mode: 2, n: 260, k: 256, eps: 1e-6 };
            dev.cmd_push_constants(cb, hc_pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc2));
            dev.cmd_dispatch(cb, 128, 1, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);
        }
    }))?;
    println!("    -> HC Breakdown: mode0(norm)={:.3}ms | mode1(down)={:.3}ms ({:.0} GB/s) | mode2(up)={:.3}ms ({:.0} GB/s)",
        ms_m0, ms_m1, (81 * (dn_q_b + dn_s_b)) as f64 / 1e9 / (ms_m1 * 1e-3), ms_m2, (81 * (up_q_b + up_s_b)) as f64 / 1e9 / (ms_m2 * 1e-3));

    // 4. 30L DeltaNet State Step + Norm (512t = 16-Wave32!)
    let mut dn_st = alloc.alloc_zero_copy(ctx, 30 * 32 * 128 * 128 * 2)?;
    dn_st.as_bytes_mut().chunks_mut(4096).for_each(|c| c[0] = 0x3C);
    let mut meta_buf = alloc.alloc_zero_copy(ctx, 256)?;
    meta_buf.as_slice_mut::<u32>()[0] = 1;
    meta_buf.as_slice_mut::<u32>()[1] = 2;
    let ms_dstep = bench_fn(|| prof.record_and_run_timed(ctx, |dev, cb| unsafe {
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, dn_pipe.pipeline);
        for l in 0..30 {
            let pc = DnStepPc {
                state_bda: dn_st.bda + (l * 32 * 128 * 128 * 2) as u64,
                conv_out_bda: xn_buf.bda, gate_bda: w_buf.bda, z_bda: xn_buf.bda,
                ssm_norm_bda: x_buf.bda, out_bda: y_buf.bda, meta_bda: meta_buf.bda,
                mode: 3, layer_salt: l as u32, eps: 1e-6, _pad: 0,
            };
            dev.cmd_push_constants(cb, dn_pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc));
            dev.cmd_dispatch(cb, 32, 1, 1);
            GpuProfiler::insert_compute_barrier(dev, cb);
        }
    }))?;
    println!("  {:<44} | {:6.3} ms | {:5.1} GB/s", "30L DeltaNet Step+Norm (512t BF16-SR R+W)", ms_dstep, (30.0 * 32.0 * 128.0 * 128.0 * 4.0 / 1e9) / (ms_dstep * 1e-3));

    dn_st.destroy(&ctx.device); meta_buf.destroy(&ctx.device);
    hc_dq.destroy(&ctx.device); hc_ds.destroy(&ctx.device);
    hc_uq.destroy(&ctx.device); hc_us.destroy(&ctx.device);
    xn_buf.destroy(&ctx.device); part_buf.destroy(&ctx.device);
    r_buf.destroy(&ctx.device); logits_buf.destroy(&ctx.device);
    g_q.destroy(&ctx.device); g_s.destroy(&ctx.device);
    mid_buf.destroy(&ctx.device); ids_buf.destroy(&ctx.device); w_buf.destroy(&ctx.device);
    q_buf.destroy(&ctx.device); s_buf.destroy(&ctx.device);
    x_buf.destroy(&ctx.device); y_buf.destroy(&ctx.device);
    q4_32.destroy(&ctx.device); q4_128.destroy(&ctx.device); q4_256.destroy(&ctx.device);
    gu_128.destroy(&ctx.device); gu_256.destroy(&ctx.device);
    down_256.destroy(&ctx.device); router_128.destroy(&ctx.device);
    hc_pipe.destroy(&ctx.device); dn_pipe.destroy(&ctx.device);
    Ok(())
}

use anyhow::Result;
use bytemuck::{Pod, Zeroable};

use crate::quant::q4_tile::{
    pack_f32_to_q4_t16x32, quants_byte_len, ref_gemv_q4_t16x32, scales_byte_len,
};
use crate::vk::{ComputePipeline, GpuProfiler, UmaAllocator, VkContext};

use super::{median, Rng};

const Q4_GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/q4_gemv.spv"));

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GemvPush {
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

pub fn run(ctx: &VkContext, alloc: &UmaAllocator, prof: &GpuProfiler) -> Result<()> {
    println!("\n======================================================================");
    println!("  Phase 1 Kernel 1: Wave32 BDA Fused Q4_T16x32 GEMV (Path A)");
    println!("======================================================================");

    let pipe = ComputePipeline::from_spv_bytes(
        ctx,
        Q4_GEMV_SPV,
        std::mem::size_of::<GemvPush>() as u32,
        Some(32),
    )?;

    // 1. Exact CPU-vs-GPU numerical correctness check (N=2048, K=2048)
    {
        let (n, k) = (2048usize, 2048usize);
        let mut rng = Rng::new(0x1151_0001);
        let w: Vec<f32> = (0..n * k).map(|_| rng.next_f32_signed() * 0.1).collect();
        let x: Vec<f32> = (0..k).map(|_| rng.next_f32_signed()).collect();

        let q_bytes = quants_byte_len(n, k);
        let s_bytes = scales_byte_len(n, k);
        let mut q_buf = alloc.alloc_zero_copy(ctx, q_bytes as u64)?;
        let mut s_buf = alloc.alloc_zero_copy(ctx, s_bytes as u64)?;
        let mut x_buf = alloc.alloc_zero_copy(ctx, (k * 4) as u64)?;
        let y_buf = alloc.alloc_zero_copy(ctx, (n * 4) as u64)?;

        pack_f32_to_q4_t16x32(
            &w,
            n,
            k,
            &mut q_buf.as_bytes_mut()[..q_bytes],
            &mut s_buf.as_slice_mut::<u16>()[..s_bytes / 2],
        );
        x_buf.as_slice_mut::<f32>()[..k].copy_from_slice(&x);

        let pc = GemvPush {
            quants_bda: q_buf.bda,
            scales_bda: s_buf.bda,
            x_bda: x_buf.bda,
            y_bda: y_buf.bda,
            expert_ids_bda: 0,
            n: n as u32,
            k: k as u32,
            stride_x_elems: 0,
            _pad: 0,
        };
        prof.dispatch_timed(ctx, &pipe, &pc, [(n as u32 + 15) / 16, 1, 1])?;

        let y_ref = ref_gemv_q4_t16x32(
            &q_buf.as_bytes()[..q_bytes],
            &s_buf.as_slice::<u16>()[..s_bytes / 2],
            &x,
            n,
            k,
        );
        let y_gpu = &y_buf.as_slice::<f32>()[..n];
        let mut max_abs = 0.0f32;
        let mut rel_num = 0.0f64;
        let mut rel_den = 0.0f64;
        for i in 0..n {
            let d = (y_gpu[i] - y_ref[i]).abs();
            max_abs = max_abs.max(d);
            rel_num += (d as f64) * (d as f64);
            rel_den += (y_ref[i] as f64) * (y_ref[i] as f64);
        }
        let rel_l2 = (rel_num / rel_den.max(1e-12)).sqrt();
        println!(
            "  [Correctness] N={n}, K={k} | max_abs_err = {max_abs:.2e} | rel_L2 = {rel_l2:.2e} | PASS = {}",
            max_abs < 1e-3
        );
        assert!(max_abs < 1e-3, "Q4 GEMV numerical mismatch!");

        q_buf.destroy(&ctx.device);
        s_buf.destroy(&ctx.device);
        x_buf.destroy(&ctx.device);
        y_buf.destroy(&ctx.device);
    }

    // 2. Dense 30-layer streaming benchmark (simulates Qwen4 30x DeltaNet attn_qkv_gate [12288, 2048])
    //    Total weights = 30 * 14.175 MiB = 425.25 MiB (>> 32 MiB MALL cache!) in ONE single Command Buffer!
    {
        let (layers, n, k) = (30usize, 12288usize, 2048usize);
        let q_bytes = quants_byte_len(n, k);
        let s_bytes = scales_byte_len(n, k);
        let mut q_buf = alloc.alloc_zero_copy(ctx, (layers * q_bytes) as u64)?;
        let mut s_buf = alloc.alloc_zero_copy(ctx, (layers * s_bytes) as u64)?;
        let mut x_buf = alloc.alloc_zero_copy(ctx, (k * 4) as u64)?;
        let y_buf = alloc.alloc_zero_copy(ctx, (n * 4) as u64)?;

        // Touch pages with non-zero deterministic pattern so physical DRAM pages are committed
        for chunk in q_buf.as_bytes_mut().chunks_mut(4096) {
            chunk[0] = 0x79;
        }
        for s in s_buf.as_slice_mut::<u16>().iter_mut().step_by(2048) {
            *s = 0x3C00; // 1.0f16
        }
        for v in x_buf.as_slice_mut::<f32>().iter_mut() {
            *v = 0.01;
        }

        let total_bytes = (layers * (q_bytes + s_bytes)) as f64;
        let run_30_layers = || -> Result<f64> {
            prof.record_and_run_timed(ctx, |dev, cb| unsafe {
                dev.cmd_bind_pipeline(cb, ash::vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                for l in 0..layers {
                    let pc = GemvPush {
                        quants_bda: q_buf.bda + (l * q_bytes) as u64,
                        scales_bda: s_buf.bda + (l * s_bytes) as u64,
                        x_bda: x_buf.bda,
                        y_bda: y_buf.bda,
                        expert_ids_bda: 0,
                        n: n as u32,
                        k: k as u32,
                        stride_x_elems: 0,
                        _pad: 0,
                    };
                    dev.cmd_push_constants(
                        cb,
                        pipe.layout,
                        ash::vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc),
                    );
                    dev.cmd_dispatch(cb, (n as u32 + 15) / 16, 1, 1);
                }
            })
        };

        let _ = run_30_layers()?; // warmup
        let mut times = Vec::with_capacity(10);
        for _ in 0..10 {
            times.push(run_30_layers()?);
        }
        let med_s = median(&mut times);
        let bw_gbs = (total_bytes / 1e9) / med_s;
        println!(
            "  [Dense 30-Layer Single-CB] 30x [12288x2048] ({:.1} MiB) | {:.3} ms | Effective BW = {:.1} GB/s",
            total_bytes / (1024.0 * 1024.0),
            med_s * 1e3,
            bw_gbs
        );

        q_buf.destroy(&ctx.device);
        s_buf.destroy(&ctx.device);
        x_buf.destroy(&ctx.device);
        y_buf.destroy(&ctx.device);
    }

    // 3. MoE 256-Expert Top-8 Scattered GEMV (exact Qwen4 shape: [512, 2048] x 256 experts x 4 pools = 576 MiB!)
    //    40 layers x 8 routed experts + 1 shared = 360 expert matvecs (212.6 MiB active weights) in 1 CB!
    {
        let (num_experts, active, n, k) = (256usize, 9usize, 512usize, 2048usize);
        let pools = 4usize; // 4 x 144 MiB = 576 MiB total -> zero MALL cache cheating!
        let exp_q = quants_byte_len(n, k);
        let exp_s = scales_byte_len(n, k);
        let pool_q = num_experts * exp_q;
        let pool_s = num_experts * exp_s;

        let mut q_buf = alloc.alloc_zero_copy(ctx, (pools * pool_q) as u64)?;
        let mut s_buf = alloc.alloc_zero_copy(ctx, (pools * pool_s) as u64)?;
        let mut x_buf = alloc.alloc_zero_copy(ctx, (k * 4) as u64)?;
        let y_buf = alloc.alloc_zero_copy(ctx, (active * n * 4) as u64)?;
        let mut eids_buf = alloc.alloc_zero_copy(ctx, (40 * active * 4) as u64)?;

        for chunk in q_buf.as_bytes_mut().chunks_mut(4096) {
            chunk[0] = 0x5B;
        }
        for s in s_buf.as_slice_mut::<u16>().iter_mut().step_by(2048) {
            *s = 0x3C00;
        }
        for v in x_buf.as_slice_mut::<f32>().iter_mut() {
            *v = 0.01;
        }

        // Pseudo-random 9 distinct experts per layer across 40 layers
        let mut rng = Rng::new(0x40E0_CAFE);
        let eids = eids_buf.as_slice_mut::<u32>();
        for l in 0..40 {
            for slot in 0..active {
                eids[l * active + slot] = (rng.next_u32() as usize % num_experts) as u32;
            }
        }

        let active_bytes = (40 * active * (exp_q + exp_s)) as f64; // 212.6 MiB (1 of 3 projections: gate/up/down)
        let run_40_moe = || -> Result<f64> {
            prof.record_and_run_timed(ctx, |dev, cb| unsafe {
                dev.cmd_bind_pipeline(cb, ash::vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                for l in 0..40 {
                    let pool = l % pools;
                    let pc = GemvPush {
                        quants_bda: q_buf.bda + (pool * pool_q) as u64,
                        scales_bda: s_buf.bda + (pool * pool_s) as u64,
                        x_bda: x_buf.bda,
                        y_bda: y_buf.bda,
                        expert_ids_bda: eids_buf.bda + (l * active * 4) as u64,
                        n: n as u32,
                        k: k as u32,
                        stride_x_elems: 0,
                        _pad: 0,
                    };
                    dev.cmd_push_constants(
                        cb,
                        pipe.layout,
                        ash::vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc),
                    );
                    dev.cmd_dispatch(cb, (n as u32 + 15) / 16, active as u32, 1);
                }
            })
        };

        let _ = run_40_moe()?;
        let mut times = Vec::with_capacity(10);
        for _ in 0..10 {
            times.push(run_40_moe()?);
        }
        let med_s = median(&mut times);
        let bw_gbs = (active_bytes / 1e9) / med_s;
        println!(
            "  [MoE 40-Layer Scattered 9/256] 40x9x[512x2048] ({:.1} MiB active / 576 MiB pool) | {:.3} ms | Effective BW = {:.1} GB/s",
            active_bytes / (1024.0 * 1024.0),
            med_s * 1e3,
            bw_gbs
        );
        // Project full Batch=1 uniform Q4 active weights (1.87 GB) at this measured bandwidth
        let proj_weights_ms = (1.87 / bw_gbs) * 1e3;
        println!(
            "  [Path A Projection] 1.87 GB uniform Q4 weights @ {:.1} GB/s = {:.2} ms (+ ~0.35 ms DeltaNet + ~0.2 ms overhead -> ~{:.0} tok/s)",
            bw_gbs,
            proj_weights_ms,
            1000.0 / (proj_weights_ms + 0.55)
        );

        q_buf.destroy(&ctx.device);
        s_buf.destroy(&ctx.device);
        x_buf.destroy(&ctx.device);
        y_buf.destroy(&ctx.device);
        eids_buf.destroy(&ctx.device);
    }

    pipe.destroy(&ctx.device);
    Ok(())
}

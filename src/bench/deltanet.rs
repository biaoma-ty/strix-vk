use anyhow::Result;
use bytemuck::{Pod, Zeroable};

use crate::model::path_b::deltanet_layer_stride;
use crate::vk::{ComputePipeline, GpuProfiler, UmaAllocator, VkContext};

use super::{median, Rng};

const DELTANET_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/deltanet_step.spv"));

// Exact Qwen4-35B-A3B Gated DeltaNet geometry
const V_HEADS: usize = 32;
const QK_HEADS: usize = 16;
const HEAD_DIM: usize = 128;
const DELTANET_LAYERS: usize = 30;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DeltaNetPush {
    state_bda: u64,
    q_bda: u64,
    k_bda: u64,
    v_bda: u64,
    gate_bda: u64,
    out_bda: u64,
    mode: u32,
    step_seed: u32,
}

fn cosine_and_rel_l2(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
    let (mut dot, mut na, mut nb, mut diff2, mut bias_sum) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (x as f64, y as f64);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        let d = yf - xf;
        diff2 += d * d;
        bias_sum += d;
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
    let rel = (diff2 / na.max(1e-12)).sqrt();
    let mean_bias = bias_sum / (a.len() as f64);
    (cos, rel, mean_bias)
}

pub fn run(ctx: &VkContext, alloc: &UmaAllocator, prof: &GpuProfiler) -> Result<()> {
    println!("\n======================================================================");
    println!("  Phase 1 Kernel 3: Gated DeltaNet (32V/16QK/d=128, 30 Layers)");
    println!("  FP32 vs FP16-RTN vs BF16-RTN vs BF16-SR vs INT8-SR (1.94x smaller!)");
    println!("======================================================================");

    let pipe = ComputePipeline::from_spv_bytes(
        ctx,
        DELTANET_SPV,
        std::mem::size_of::<DeltaNetPush>() as u32,
        Some(32),
    )?;

    // -------------------------------------------------------------------------
    // PART A: 2,048-Step Long-Horizon Drift Audit (Normal + High-Retention Lost-in-Rounding Regime!)
    // -------------------------------------------------------------------------
    for &(regime_name, alpha_lo, alpha_hi, beta_lo, beta_hi) in &[
        ("Normal Decay   (alpha=0.950..0.997, beta=0.08..0.12)", 0.950f32, 0.997f32, 0.08f32, 0.12f32),
        ("High-Retention (alpha=0.996..0.999, beta=0.01..0.02)", 0.996f32, 0.999f32, 0.01f32, 0.02f32),
    ] {
        println!("\n  --- Part A: 2,048-Step Drift Audit [{regime_name}] ---");
        let total_steps = 2048usize;
        let checkpoints = [64usize, 256, 512, 1024, 2048];

        let mut rng = Rng::new(0xD317_A4E7);
        let q_stride = QK_HEADS * HEAD_DIM;
        let v_stride = V_HEADS * HEAD_DIM;
        let g_stride = V_HEADS * 2;

        let mut q_all = alloc.alloc_host_cached(ctx, (total_steps * q_stride * 4) as u64)?;
        let mut k_all = alloc.alloc_host_cached(ctx, (total_steps * q_stride * 4) as u64)?;
        let mut v_all = alloc.alloc_host_cached(ctx, (total_steps * v_stride * 4) as u64)?;
        let mut g_all = alloc.alloc_host_cached(ctx, (total_steps * g_stride * 4) as u64)?;

        let q_sl = q_all.as_slice_mut::<f32>();
        let k_sl = k_all.as_slice_mut::<f32>();
        let v_sl = v_all.as_slice_mut::<f32>();
        let g_sl = g_all.as_slice_mut::<f32>();

        for step in 0..total_steps {
            for h in 0..QK_HEADS {
                let base = step * q_stride + h * HEAD_DIM;
                let (mut nq, mut nk) = (0.0f32, 0.0f32);
                for d in 0..HEAD_DIM {
                    let qv = rng.next_f32_signed() + 0.05;
                    let kv = rng.next_f32_signed() + 0.05;
                    q_sl[base + d] = qv;
                    k_sl[base + d] = kv;
                    nq += qv * qv;
                    nk += kv * kv;
                }
                let inv_q = 1.0 / nq.sqrt().max(1e-6);
                let inv_k = 1.0 / nk.sqrt().max(1e-6);
                for d in 0..HEAD_DIM {
                    q_sl[base + d] *= inv_q;
                    k_sl[base + d] *= inv_k;
                }
            }
            for h in 0..V_HEADS {
                let base = step * v_stride + h * HEAD_DIM;
                for d in 0..HEAD_DIM {
                    v_sl[base + d] = rng.next_f32_signed() * 0.5 + 0.02;
                }
                let frac = (h as f32) / (V_HEADS as f32);
                let alpha = alpha_lo + (alpha_hi - alpha_lo) * frac;
                let beta = beta_lo + (beta_hi - beta_lo) * rng.next_f32_signed().abs();
                g_sl[step * g_stride + h * 2] = alpha;
                g_sl[step * g_stride + h * 2 + 1] = beta;
            }
        }

        // Allocate 5 zero-initialized states (FP32, FP16, BF16-RTN, BF16-SR, INT8-SR) + 5 cached output buffers
        let mut s_f32 = alloc.alloc_zero_copy(ctx, deltanet_layer_stride(0) as u64)?;
        let mut s_f16 = alloc.alloc_zero_copy(ctx, deltanet_layer_stride(1) as u64)?;
        let mut s_bf16_rtn = alloc.alloc_zero_copy(ctx, deltanet_layer_stride(2) as u64)?;
        let mut s_bf16_sr = alloc.alloc_zero_copy(ctx, deltanet_layer_stride(3) as u64)?;
        let mut s_int8_sr = alloc.alloc_zero_copy(ctx, deltanet_layer_stride(4) as u64)?;
        s_f32.as_bytes_mut().fill(0);
        s_f16.as_bytes_mut().fill(0);
        s_bf16_rtn.as_bytes_mut().fill(0);
        s_bf16_sr.as_bytes_mut().fill(0);
        s_int8_sr.as_bytes_mut().fill(0);

        let o_f32 = alloc.alloc_host_cached(ctx, (v_stride * 4) as u64)?;
        let o_f16 = alloc.alloc_host_cached(ctx, (v_stride * 4) as u64)?;
        let o_bf16_rtn = alloc.alloc_host_cached(ctx, (v_stride * 4) as u64)?;
        let o_bf16_sr = alloc.alloc_host_cached(ctx, (v_stride * 4) as u64)?;
        let o_int8_sr = alloc.alloc_host_cached(ctx, (v_stride * 4) as u64)?;

        println!(
            "  {:>5} | {:>19} | {:>19} | {:>19} | {:>19}",
            "Step", "FP16-RTN (Cos/Rel)", "BF16-RTN (Cos/Rel)", "BF16-SR (Cos/Rel)", "INT8-SR (Cos/Rel)"
        );
        println!("  {}", "-".repeat(94));

        let mut prev_cp = 0usize;
        for &cp in &checkpoints {
            let modes = [
                (0u32, s_f32.bda, o_f32.bda),
                (1u32, s_f16.bda, o_f16.bda),
                (2u32, s_bf16_rtn.bda, o_bf16_rtn.bda),
                (3u32, s_bf16_sr.bda, o_bf16_sr.bda),
                (4u32, s_int8_sr.bda, o_int8_sr.bda),
            ];
            for &(mode, sbda, obda) in &modes {
                prof.record_and_run_timed(ctx, |dev, cb| unsafe {
                    dev.cmd_bind_pipeline(cb, ash::vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                    for step in prev_cp..cp {
                        let pc = DeltaNetPush {
                            state_bda: sbda,
                            q_bda: q_all.bda + (step * q_stride * 4) as u64,
                            k_bda: k_all.bda + (step * q_stride * 4) as u64,
                            v_bda: v_all.bda + (step * v_stride * 4) as u64,
                            gate_bda: g_all.bda + (step * g_stride * 4) as u64,
                            out_bda: obda,
                            mode,
                            step_seed: step as u32 + 1,
                        };
                        dev.cmd_push_constants(
                            cb,
                            pipe.layout,
                            ash::vk::ShaderStageFlags::COMPUTE,
                            0,
                            bytemuck::bytes_of(&pc),
                        );
                        dev.cmd_dispatch(cb, (V_HEADS * 2) as u32, 1, 1);
                        GpuProfiler::insert_compute_barrier(dev, cb);
                    }
                })?;
            }
            prev_cp = cp;

            let ref_o = &o_f32.as_slice::<f32>()[..v_stride];
            let (c16, r16, _) = cosine_and_rel_l2(ref_o, &o_f16.as_slice::<f32>()[..v_stride]);
            let (cb, rb, _) = cosine_and_rel_l2(ref_o, &o_bf16_rtn.as_slice::<f32>()[..v_stride]);
            let (csr, rsr, _) = cosine_and_rel_l2(ref_o, &o_bf16_sr.as_slice::<f32>()[..v_stride]);
            let (ci8, ri8, _) = cosine_and_rel_l2(ref_o, &o_int8_sr.as_slice::<f32>()[..v_stride]);
            println!(
                "  {:>5} | {:>8.5} / {:>7.2}% | {:>8.5} / {:>7.2}% | {:>8.5} / {:>7.2}% | {:>8.5} / {:>7.2}%",
                cp,
                c16,
                r16 * 100.0,
                cb,
                rb * 100.0,
                csr,
                rsr * 100.0,
                ci8,
                ri8 * 100.0
            );
        }

        q_all.destroy(&ctx.device);
        k_all.destroy(&ctx.device);
        v_all.destroy(&ctx.device);
        g_all.destroy(&ctx.device);
        s_f32.destroy(&ctx.device);
        s_f16.destroy(&ctx.device);
        s_bf16_rtn.destroy(&ctx.device);
        s_bf16_sr.destroy(&ctx.device);
        s_int8_sr.destroy(&ctx.device);
        o_f32.destroy(&ctx.device);
        o_f16.destroy(&ctx.device);
        o_bf16_rtn.destroy(&ctx.device);
        o_bf16_sr.destroy(&ctx.device);
        o_int8_sr.destroy(&ctx.device);
    }

    // -------------------------------------------------------------------------
    // PART B: Bandwidth & 30-Layer Latency Scaling (Batch = 1, 128, 256, 512)
    // -------------------------------------------------------------------------
    {
        println!("\n  --- Part B: 30-Layer Gated DeltaNet Latency & Effective R+W Bandwidth ---");
        println!(
            "  {:>6} | {:>9} | {:>10} | {:>10} | {:>11} | {:>11}",
            "Batch", "Mode", "1-Layer ms", "30-Lyr ms", "Eff R+W GB/s", "30L State GiB"
        );
        println!("  {}", "-".repeat(74));

        let max_b = 512usize;
        let q_buf = alloc.alloc_host_cached(ctx, (max_b * QK_HEADS * HEAD_DIM * 4) as u64)?;
        let k_buf = alloc.alloc_host_cached(ctx, (max_b * QK_HEADS * HEAD_DIM * 4) as u64)?;
        let v_buf = alloc.alloc_host_cached(ctx, (max_b * V_HEADS * HEAD_DIM * 4) as u64)?;
        let mut g_buf = alloc.alloc_host_cached(ctx, (max_b * V_HEADS * 2 * 4) as u64)?;
        let o_buf = alloc.alloc_host_cached(ctx, (max_b * V_HEADS * HEAD_DIM * 4) as u64)?;
        for chunk in g_buf.as_slice_mut::<f32>().chunks_exact_mut(2) {
            chunk[0] = 0.98;
            chunk[1] = 0.1;
        }

        for &(mode, name) in &[
            (0u32, "FP32"),
            (1u32, "FP16-RTN"),
            (3u32, "BF16-SR"),
            (4u32, "INT8-SR"),
        ] {
            let slot_bytes = deltanet_layer_stride(mode);
            for &batch in &[1usize, 128, 256, 512] {
                let layer_bytes = batch * slot_bytes;
                let sim_layers = if batch == 1 { DELTANET_LAYERS } else { 1 };
                let alloc_bytes = (sim_layers * layer_bytes) as u64;
                if alloc_bytes > alloc.max_single_alloc() {
                    println!(
                        "  {:>6} | {:>9} | (exceeds single-buf limit)",
                        batch, name
                    );
                    continue;
                }
                let mut s_buf = match alloc.alloc_zero_copy(ctx, alloc_bytes) {
                    Ok(b) => b,
                    Err(_) => {
                        println!(
                            "  {:>6} | {:>9} | (skipped: {:.1} MiB > device BAR heap)",
                            batch,
                            name,
                            alloc_bytes as f64 / (1024.0 * 1024.0)
                        );
                        continue;
                    }
                };
                for chunk in s_buf.as_bytes_mut().chunks_mut(4096) {
                    chunk[0] = 0x3C;
                }

                let run_once = || -> Result<f64> {
                    prof.record_and_run_timed(ctx, |dev, cb| unsafe {
                        dev.cmd_bind_pipeline(cb, ash::vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                        for l in 0..sim_layers {
                            let pc = DeltaNetPush {
                                state_bda: s_buf.bda + (l * layer_bytes) as u64,
                                q_bda: q_buf.bda,
                                k_bda: k_buf.bda,
                                v_bda: v_buf.bda,
                                gate_bda: g_buf.bda,
                                out_bda: o_buf.bda,
                                mode,
                                step_seed: l as u32 + 1,
                            };
                            dev.cmd_push_constants(
                                cb,
                                pipe.layout,
                                ash::vk::ShaderStageFlags::COMPUTE,
                                0,
                                bytemuck::bytes_of(&pc),
                            );
                            dev.cmd_dispatch(cb, (V_HEADS * 2) as u32, batch as u32, 1);
                        }
                    })
                };

                let _ = run_once()?;
                let mut times = Vec::with_capacity(8);
                for _ in 0..8 {
                    times.push(run_once()?);
                }
                let med_s = median(&mut times);
                let per_layer_s = med_s / (sim_layers as f64);
                let total_30l_s = per_layer_s * (DELTANET_LAYERS as f64);
                let rw_bytes = (sim_layers * layer_bytes * 2) as f64;
                let bw_gbs = (rw_bytes / 1e9) / med_s;
                let state_30l_gib = (batch * DELTANET_LAYERS * slot_bytes) as f64
                    / (1024.0 * 1024.0 * 1024.0);

                println!(
                    "  {:>6} | {:>9} | {:>10.3} | {:>10.2} | {:>12.1} | {:>11.2}",
                    batch,
                    name,
                    per_layer_s * 1e3,
                    total_30l_s * 1e3,
                    bw_gbs,
                    state_30l_gib
                );

                s_buf.destroy(&ctx.device);
            }
        }

        q_buf.destroy(&ctx.device);
        k_buf.destroy(&ctx.device);
        v_buf.destroy(&ctx.device);
        g_buf.destroy(&ctx.device);
        o_buf.destroy(&ctx.device);
    }

    pipe.destroy(&ctx.device);
    Ok(())
}

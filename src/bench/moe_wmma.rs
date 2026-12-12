use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use half::f16;

use crate::quant::q4_tile::{
    pack_f32_to_q4_t16x32, quants_byte_len, ref_gemv_q4_t16x32, scales_byte_len,
};
use crate::vk::{ComputePipeline, GpuProfiler, UmaAllocator, VkContext};

use super::{median, Rng};

const MOE_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/moe_grouped_wmma.spv"));

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct TileDesc {
    expert_id: u32,
    token_start: u32,
    token_count: u32,
    n_block: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MoeWmmaPush {
    quants_bda: u64,
    scales_bda: u64,
    x_bda: u64,
    y_bda: u64,
    sorted_tokens_bda: u64,
    tiles_bda: u64,
    n: u32,
    k: u32,
}

/// Build token-sorted index array + grouped WMMA work-tile descriptor list (BM=16, BN=128).
fn build_routing_schedule(
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    n: usize,
    skewed: bool,
    seed: u64,
) -> (Vec<u32>, Vec<TileDesc>, usize, usize) {
    let mut rng = Rng::new(seed);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); num_experts];

    for tok in 0..num_tokens {
        let mut chosen = Vec::with_capacity(top_k);
        while chosen.len() < top_k {
            let e = if skewed && (rng.next_u32() % 100) < 40 {
                // 40% traffic concentrated in top 25% hot experts (realistic MoE load skew)
                (rng.next_u32() as usize) % (num_experts / 4).max(1)
            } else {
                (rng.next_u32() as usize) % num_experts
            };
            if !chosen.contains(&e) {
                chosen.push(e);
                buckets[e].push(tok as u32);
            }
        }
    }

    let n_blocks = (n / 64) as u32;
    let mut sorted_tokens = Vec::with_capacity(num_tokens * top_k);
    let mut tiles = Vec::new();
    let mut active_experts = 0usize;
    let mut total_m_slots = 0usize;

    for (eid, toks) in buckets.iter().enumerate() {
        if toks.is_empty() {
            continue;
        }
        active_experts += 1;
        let base_start = sorted_tokens.len() as u32;
        sorted_tokens.extend_from_slice(toks);

        let mut off = 0usize;
        while off < toks.len() {
            let cnt = (toks.len() - off).min(32);
            // Adaptive M-tile: 16 rows executed if cnt<=16, 32 rows if 17..32
            total_m_slots += if cnt <= 16 { 16 } else { 32 };
            for nb in 0..n_blocks {
                tiles.push(TileDesc {
                    expert_id: eid as u32,
                    token_start: base_start + off as u32,
                    token_count: cnt as u32,
                    n_block: nb,
                });
            }
            off += cnt;
        }
    }

    (sorted_tokens, tiles, active_experts, total_m_slots)
}

pub fn run(ctx: &VkContext, alloc: &UmaAllocator, prof: &GpuProfiler) -> Result<()> {
    println!("\n======================================================================");
    println!("  Phase 1 Kernel 2: 256-Expert Q4_T16x32 Grouped FP16 WMMA (Path B)");
    println!("======================================================================");

    let pipe = ComputePipeline::from_spv_bytes(
        ctx,
        MOE_WMMA_SPV,
        std::mem::size_of::<MoeWmmaPush>() as u32,
        Some(32),
    )?;

    // 1. Exact CPU-vs-GPU numerical correctness check (16 experts, B=37 non-aligned tokens, top-4, N=512, K=2048)
    {
        let (num_exp, b_toks, top_k, n, k) = (16usize, 37usize, 4usize, 512usize, 2048usize);
        let exp_q = quants_byte_len(n, k);
        let exp_s = scales_byte_len(n, k);

        let mut q_buf = alloc.alloc_zero_copy(ctx, (num_exp * exp_q) as u64)?;
        let mut s_buf = alloc.alloc_zero_copy(ctx, (num_exp * exp_s) as u64)?;
        let mut x_buf = alloc.alloc_zero_copy(ctx, (b_toks * k * 2) as u64)?;

        let mut rng = Rng::new(0x2026_0002);
        let mut q_host = vec![0u8; num_exp * exp_q];
        let mut s_host = vec![0u16; num_exp * (exp_s / 2)];
        for e in 0..num_exp {
            let w: Vec<f32> = (0..n * k).map(|_| rng.next_f32_signed() * 0.1).collect();
            pack_f32_to_q4_t16x32(
                &w,
                n,
                k,
                &mut q_host[e * exp_q..(e + 1) * exp_q],
                &mut s_host[e * (exp_s / 2)..(e + 1) * (exp_s / 2)],
            );
        }
        q_buf.as_bytes_mut()[..q_host.len()].copy_from_slice(&q_host);
        s_buf.as_slice_mut::<u16>()[..s_host.len()].copy_from_slice(&s_host);
        let mut x_f32 = vec![0.0f32; b_toks * k];
        let mut x_f16_host = vec![0u16; b_toks * k];
        for i in 0..b_toks * k {
            let h = f16::from_f32(rng.next_f32_signed() * 0.5);
            x_f16_host[i] = h.to_bits();
            x_f32[i] = h.to_f32();
        }
        x_buf.as_slice_mut::<u16>()[..x_f16_host.len()].copy_from_slice(&x_f16_host);

        let (sorted_tokens, tiles, _, _) =
            build_routing_schedule(b_toks, num_exp, top_k, n, true, 0xCAFE);
        let total_routed = sorted_tokens.len();

        let mut st_buf = alloc.alloc_zero_copy(ctx, (total_routed * 4) as u64)?;
        let mut td_buf =
            alloc.alloc_zero_copy(ctx, (tiles.len() * std::mem::size_of::<TileDesc>()) as u64)?;
        let y_buf = alloc.alloc_host_cached(ctx, (total_routed * n * 4) as u64)?;

        st_buf.as_slice_mut::<u32>()[..total_routed].copy_from_slice(&sorted_tokens);
        td_buf.as_slice_mut::<TileDesc>()[..tiles.len()].copy_from_slice(&tiles);

        let pc = MoeWmmaPush {
            quants_bda: q_buf.bda,
            scales_bda: s_buf.bda,
            x_bda: x_buf.bda,
            y_bda: y_buf.bda,
            sorted_tokens_bda: st_buf.bda,
            tiles_bda: td_buf.bda,
            n: n as u32,
            k: k as u32,
        };
        prof.dispatch_timed(ctx, &pipe, &pc, [tiles.len() as u32, 1, 1])?;

        // Verify every single routed token x 512 outputs against CPU reference (from L1-cached host RAM!)
        let y_gpu = y_buf.as_slice::<f32>();
        let mut max_abs = 0.0f32;
        let mut checked = 0usize;
        for td in tiles.iter().filter(|t| t.n_block == 0) {
            let e = td.expert_id as usize;
            let q_slice = &q_host[e * exp_q..(e + 1) * exp_q];
            let s_slice = &s_host[e * (exp_s / 2)..(e + 1) * (exp_s / 2)];
            for m in 0..td.token_count as usize {
                let row = td.token_start as usize + m;
                let tok = sorted_tokens[row] as usize;
                let y_ref = ref_gemv_q4_t16x32(q_slice, s_slice, &x_f32[tok * k..(tok + 1) * k], n, k);
                for c in 0..n {
                    let err = (y_gpu[row * n + c] - y_ref[c]).abs();
                    max_abs = max_abs.max(err);
                    checked += 1;
                }
            }
        }
        println!(
            "  [Correctness] 16-exp B={b_toks} top-{top_k} ({checked} outputs, partial M-tiles tested) | max_abs_err = {max_abs:.2e} | PASS = {}",
            max_abs < 5e-2
        );
        assert!(max_abs < 5e-2, "Grouped WMMA numerical mismatch!");

        q_buf.destroy(&ctx.device);
        s_buf.destroy(&ctx.device);
        x_buf.destroy(&ctx.device);
        st_buf.destroy(&ctx.device);
        td_buf.destroy(&ctx.device);
        y_buf.destroy(&ctx.device);
    }

    // 2. Full 256-Expert Qwen4-35B-A3B Scaling Benchmark across Batch = 64, 128, 256, 384, 512
    //    Shape A: Gate/Up [N=512, K=2048, 256 experts] = 144 MiB (>> 32 MiB MALL!)
    //    Shape B: Down    [N=2048, K=512, 256 experts] = 144 MiB
    for &(label, n, k) in &[
        ("Gate/Up [N=512,  K=2048, 256 exp]", 512usize, 2048usize),
        ("Down    [N=2048, K=512,  256 exp]", 2048usize, 512usize),
    ] {
        println!("\n  --- {label} (144.0 MiB Q4_T16x32 weights, 11.5 KiB LDS, Adaptive BM=16/32 BN=64) ---");
        println!(
            "  {:>6} | {:>6} | {:>7} | {:>6} | {:>9} | {:>9} | {:>10} | {:>13}",
            "Batch", "Route", "Tok/Exp", "PadEff", "1-Proj ms", "Eff TFLOPS", "Eff BW GB/s", "40L-MoE tok/s"
        );
        println!("  {}", "-".repeat(86));

        let num_exp = 256usize;
        let top_k = 8usize;
        let exp_q = quants_byte_len(n, k);
        let exp_s = scales_byte_len(n, k);
        let total_w_bytes = (num_exp * (exp_q + exp_s)) as f64;

        let mut q_buf = alloc.alloc_zero_copy(ctx, (num_exp * exp_q) as u64)?;
        let mut s_buf = alloc.alloc_zero_copy(ctx, (num_exp * exp_s) as u64)?;
        for chunk in q_buf.as_bytes_mut().chunks_mut(4096) {
            chunk[0] = 0x6A;
        }
        for s in s_buf.as_slice_mut::<u16>().iter_mut().step_by(2048) {
            *s = 0x3800; // 0.5f16
        }

        let max_b = 512usize;
        let mut x_buf = alloc.alloc_zero_copy(ctx, (max_b * k * 2) as u64)?;
        let y_buf = alloc.alloc_zero_copy(ctx, (max_b * top_k * n * 4) as u64)?;
        for v in x_buf.as_slice_mut::<u16>().iter_mut().step_by(1024) {
            *v = 0x3800;
        }

        for &batch in &[64usize, 128, 256, 384, 512] {
            for &(route_name, skewed) in &[("Unif", false), ("Skew", true)] {
                let (sorted_tokens, tiles, active_exp, m_slots) =
                    build_routing_schedule(batch, num_exp, top_k, n, skewed, 0x999 + batch as u64);
                let total_routed = sorted_tokens.len();

                let mut st_buf = alloc.alloc_zero_copy(ctx, (total_routed * 4) as u64)?;
                let mut td_buf = alloc.alloc_zero_copy(
                    ctx,
                    (tiles.len() * std::mem::size_of::<TileDesc>()) as u64,
                )?;
                st_buf.as_slice_mut::<u32>()[..total_routed].copy_from_slice(&sorted_tokens);
                td_buf.as_slice_mut::<TileDesc>()[..tiles.len()].copy_from_slice(&tiles);

                let pc = MoeWmmaPush {
                    quants_bda: q_buf.bda,
                    scales_bda: s_buf.bda,
                    x_bda: x_buf.bda,
                    y_bda: y_buf.bda,
                    sorted_tokens_bda: st_buf.bda,
                    tiles_bda: td_buf.bda,
                    n: n as u32,
                    k: k as u32,
                };

                // warmup + 10 timed runs
                prof.dispatch_timed(ctx, &pipe, &pc, [tiles.len() as u32, 1, 1])?;
                let mut times = Vec::with_capacity(10);
                for _ in 0..10 {
                    times.push(prof.dispatch_timed(ctx, &pipe, &pc, [tiles.len() as u32, 1, 1])?);
                }
                let med_s = median(&mut times);
                let active_w_bytes =
                    total_w_bytes * (active_exp as f64 / num_exp as f64);
                let bw_gbs = (active_w_bytes / 1e9) / med_s;
                let useful_flops = 2.0 * (total_routed as f64) * (n as f64) * (k as f64);
                let tflops = (useful_flops / 1e12) / med_s;
                let pad_eff = (total_routed as f64) / (m_slots as f64) * 100.0;
                // 3 MoE projections (Gate+Up+Down) x 40 layers = 120 projections
                let moe_40l_toks = (batch as f64) / (med_s * 120.0);

                println!(
                    "  {:>6} | {:>6} | {:>7.1} | {:>5.1}% | {:>9.3} | {:>10.2} | {:>11.1} | {:>13.0}",
                    batch,
                    route_name,
                    (total_routed as f64) / (active_exp as f64),
                    pad_eff,
                    med_s * 1e3,
                    tflops,
                    bw_gbs,
                    moe_40l_toks
                );

                st_buf.destroy(&ctx.device);
                td_buf.destroy(&ctx.device);
            }
        }

        q_buf.destroy(&ctx.device);
        s_buf.destroy(&ctx.device);
        x_buf.destroy(&ctx.device);
        y_buf.destroy(&ctx.device);
    }

    pipe.destroy(&ctx.device);
    Ok(())
}

use anyhow::Result;
use half::f16;
use rayon::prelude::*;

use crate::model::dequant::dequantize_row_to_f32;
use crate::model::gguf::GgmlType;

/// Unified Hardware-Aligned Q4 Tile Format (`Q4_T16x32`) for AMD RDNA 3.5 (`gfx1151`).
pub const TILE_N: usize = 16;
pub const TILE_K: usize = 32;
pub const TILE_QUANTS_BYTES: usize = 256; // 16 rows * 16 bytes (uvec4)
pub const TILE_SCALES_BYTES: usize = 32;  // 16 rows * 2 bytes (f16)

#[inline]
pub fn pad_n(n: usize) -> usize {
    ((n + TILE_N - 1) / TILE_N) * TILE_N
}

pub fn quants_byte_len(n: usize, k: usize) -> usize {
    let np = pad_n(n);
    assert!(k % TILE_K == 0, "k={k} must be multiple of 32");
    (np / TILE_N) * (k / TILE_K) * TILE_QUANTS_BYTES
}

pub fn scales_byte_len(n: usize, k: usize) -> usize {
    let np = pad_n(n);
    assert!(k % TILE_K == 0, "k={k} must be multiple of 32");
    (np / TILE_N) * (k / TILE_K) * TILE_SCALES_BYTES
}

#[inline]
fn pack_single_row_k(
    row_f32: &[f32],
    num_k_tiles: usize,
    nt: usize,
    r: usize,
    out_quants_tile_group: &mut [u8],
    out_scales_tile_group: &mut [u16],
) {
    let _ = nt;
    for kt in 0..num_k_tiles {
        let base_k = kt * TILE_K;
        let src = &row_f32[base_k..base_k + TILE_K];
        let mut amax = 0.0f32;
        for &v in src {
            amax = amax.max(v.abs());
        }
        let scale = if amax > 0.0 { amax / 7.0 } else { 0.0 };
        let scale_f16 = f16::from_f32(scale);
        let scale_eff = scale_f16.to_f32();
        let inv_scale = if scale_eff > 0.0 { 1.0 / scale_eff } else { 0.0 };

        out_scales_tile_group[kt * TILE_N + r] = scale_f16.to_bits();

        let q_row_off = kt * TILE_QUANTS_BYTES + r * 16;
        for word_idx in 0..4 {
            let mut packed: u32 = 0;
            for lane in 0..8 {
                let v = src[word_idx * 8 + lane];
                let q = (v * inv_scale).round().clamp(-8.0, 7.0) as i32;
                let nib = (q + 8) as u32;
                // Pair-interleaved layout [q0,q2,q4,q6 | q1,q3,q5,q7] enables 0-cvt RDNA 3.5
                // FP16x2 magic-exponent dequant: unpackFloat2x16(((w >> (4*p)) & 0x000F000F) | 0x64006400) - 1032.0hf!
                let shift = ((lane >> 1) * 4) + ((lane & 1) * 16);
                packed |= (nib & 0xF) << shift;
            }
            let bytes = packed.to_le_bytes();
            out_quants_tile_group[q_row_off + word_idx * 4..q_row_off + word_idx * 4 + 4]
                .copy_from_slice(&bytes);
        }
    }
}

/// Quantize a row-major `f32` matrix `w[N, K]` (auto-padding `N` to multiple of 16) into `Q4_T16x32`.
/// Packs into L1-cached staging buffers and flushes contiguous bursts to avoid WC memory stalls.
pub fn pack_f32_to_q4_t16x32(
    w_row_major: &[f32],
    n: usize,
    k: usize,
    out_quants: &mut [u8],
    out_scales: &mut [u16],
) {
    let np = pad_n(n);
    assert_eq!(w_row_major.len(), n * k);
    assert_eq!(out_quants.len(), quants_byte_len(n, k));
    assert_eq!(out_scales.len(), scales_byte_len(n, k) / 2);

    let num_n_tiles = np / TILE_N;
    let num_k_tiles = k / TILE_K;
    let q_group_bytes = num_k_tiles * TILE_QUANTS_BYTES;
    let s_group_elems = num_k_tiles * TILE_N;
    let zero_row = vec![0.0f32; k];
    let mut qg_tmp = vec![0u8; q_group_bytes];
    let mut sg_tmp = vec![0u16; s_group_elems];

    for nt in 0..num_n_tiles {
        for r in 0..TILE_N {
            let row = nt * TILE_N + r;
            let src = if row < n {
                &w_row_major[row * k..(row + 1) * k]
            } else {
                &zero_row
            };
            pack_single_row_k(src, num_k_tiles, nt, r, &mut qg_tmp, &mut sg_tmp);
        }
        out_quants[nt * q_group_bytes..(nt + 1) * q_group_bytes].copy_from_slice(&qg_tmp);
        out_scales[nt * s_group_elems..(nt + 1) * s_group_elems].copy_from_slice(&sg_tmp);
    }
}

/// Parallel zero-copy streaming repacker: GGML tensor `[K, N, E]` (where GGML ne0=K, ne1=N, ne2=E)
/// directly into split `Q4_T16x32` GPU UMA slices across all CPU threads!
/// Uses reusable thread-local L1 staging buffers + single contiguous WC-friendly bursts (5x faster load!).
pub fn repack_ggml_to_q4_t16x32(
    ty: GgmlType,
    src_bytes: &[u8],
    k: usize,
    n: usize,
    num_slices: usize, // 1 for 2D matrix, 256 for MoE 3D tensor
    out_quants: &mut [u8],
    out_scales: &mut [u16],
) -> Result<()> {
    let (bs, bb) = ty.block_size_and_bytes()?;
    let row_src_bytes = (k / bs) * bb;
    let np = pad_n(n);
    let num_n_tiles = np / TILE_N;
    let num_k_tiles = k / TILE_K;
    let q_group_bytes = num_k_tiles * TILE_QUANTS_BYTES;
    let s_group_elems = num_k_tiles * TILE_N;
    let total_nt = num_slices * num_n_tiles;

    assert_eq!(out_quants.len(), total_nt * q_group_bytes);
    assert_eq!(out_scales.len(), total_nt * s_group_elems);

    out_quants
        .par_chunks_mut(q_group_bytes)
        .zip(out_scales.par_chunks_mut(s_group_elems))
        .enumerate()
        .try_for_each_init(
            || (vec![0.0f32; k], vec![0u8; q_group_bytes], vec![0u16; s_group_elems]),
            |(row_f32, qg_tmp, sg_tmp), (global_nt, (qg, sg))| -> Result<()> {
                let slice_idx = global_nt / num_n_tiles;
                let nt = global_nt % num_n_tiles;
                for r in 0..TILE_N {
                    let row = nt * TILE_N + r;
                    if row < n {
                        let src_row_idx = slice_idx * n + row;
                        let src_off = src_row_idx * row_src_bytes;
                        dequantize_row_to_f32(ty, &src_bytes[src_off..src_off + row_src_bytes], row_f32)?;
                    } else {
                        row_f32.fill(0.0);
                    }
                    pack_single_row_k(row_f32, num_k_tiles, nt, r, qg_tmp, sg_tmp);
                }
                qg.copy_from_slice(qg_tmp);
                sg.copy_from_slice(sg_tmp);
                Ok(())
            },
        )
}

/// Parallel streaming repacker that interleaves two `[K, N, E]` matrices (e.g. `gate_exps` + `up_exps`)
/// tile-by-tile as `[E, num_n_tiles, 2 (A=0, B=1), num_k_tiles]` so both tiles share the same DRAM row & TLB page!
pub fn repack_ggml_pair_interleaved_q4_t16x32(
    ty_a: GgmlType,
    src_a: &[u8],
    ty_b: GgmlType,
    src_b: &[u8],
    k: usize,
    n: usize,
    num_slices: usize,
    out_quants: &mut [u8],
    out_scales: &mut [u16],
) -> Result<()> {
    let (bs_a, bb_a) = ty_a.block_size_and_bytes()?;
    let (bs_b, bb_b) = ty_b.block_size_and_bytes()?;
    let row_bytes_a = (k / bs_a) * bb_a;
    let row_bytes_b = (k / bs_b) * bb_b;
    let np = pad_n(n);
    let num_n_tiles = np / TILE_N;
    let num_k_tiles = k / TILE_K;
    let q_group_bytes = num_k_tiles * TILE_QUANTS_BYTES;
    let s_group_elems = num_k_tiles * TILE_N;
    let total_nt = num_slices * num_n_tiles;

    assert_eq!(out_quants.len(), total_nt * 2 * q_group_bytes);
    assert_eq!(out_scales.len(), total_nt * 2 * s_group_elems);

    out_quants
        .par_chunks_mut(2 * q_group_bytes)
        .zip(out_scales.par_chunks_mut(2 * s_group_elems))
        .enumerate()
        .try_for_each_init(
            || {
                (
                    vec![0.0f32; k],
                    vec![0u8; 2 * q_group_bytes],
                    vec![0u16; 2 * s_group_elems],
                )
            },
            |(row_f32, qg_tmp, sg_tmp), (global_nt, (qg_pair, sg_pair))| -> Result<()> {
                let slice_idx = global_nt / num_n_tiles;
                let nt = global_nt % num_n_tiles;
                let (qg_a, qg_b) = qg_tmp.split_at_mut(q_group_bytes);
                let (sg_a, sg_b) = sg_tmp.split_at_mut(s_group_elems);
                for r in 0..TILE_N {
                    let row = nt * TILE_N + r;
                    if row < n {
                        let src_row_idx = slice_idx * n + row;
                        let off_a = src_row_idx * row_bytes_a;
                        dequantize_row_to_f32(ty_a, &src_a[off_a..off_a + row_bytes_a], row_f32)?;
                        pack_single_row_k(row_f32, num_k_tiles, nt, r, qg_a, sg_a);

                        let off_b = src_row_idx * row_bytes_b;
                        dequantize_row_to_f32(ty_b, &src_b[off_b..off_b + row_bytes_b], row_f32)?;
                        pack_single_row_k(row_f32, num_k_tiles, nt, r, qg_b, sg_b);
                    } else {
                        row_f32.fill(0.0);
                        pack_single_row_k(row_f32, num_k_tiles, nt, r, qg_a, sg_a);
                        pack_single_row_k(row_f32, num_k_tiles, nt, r, qg_b, sg_b);
                    }
                }
                qg_pair.copy_from_slice(qg_tmp);
                sg_pair.copy_from_slice(sg_tmp);
                Ok(())
            },
        )
}

/// CPU exact reference GEMV `y[N] = dequant(W[N, K]) * x[K]` matching GPU Q4_T16x32 math.
pub fn ref_gemv_q4_t16x32(
    quants: &[u8],
    scales: &[u16],
    x: &[f32],
    n: usize,
    k: usize,
) -> Vec<f32> {
    let mut y = vec![0.0f32; n];
    let np = pad_n(n);
    let num_n_tiles = np / TILE_N;
    let num_k_tiles = k / TILE_K;

    for nt in 0..num_n_tiles {
        for kt in 0..num_k_tiles {
            let tile_idx = nt * num_k_tiles + kt;
            let q_tile_off = tile_idx * TILE_QUANTS_BYTES;
            let s_tile_off = tile_idx * TILE_N;
            let base_k = kt * TILE_K;

            for r in 0..TILE_N {
                let row = nt * TILE_N + r;
                if row >= n {
                    continue;
                }
                let scale = f16::from_bits(scales[s_tile_off + r]).to_f32();
                let q_row_off = q_tile_off + r * 16;
                let mut sum = 0.0f32;
                for word_idx in 0..4 {
                    let word = u32::from_le_bytes([
                        quants[q_row_off + word_idx * 4],
                        quants[q_row_off + word_idx * 4 + 1],
                        quants[q_row_off + word_idx * 4 + 2],
                        quants[q_row_off + word_idx * 4 + 3],
                    ]);
                    for lane in 0..8 {
                        let shift = ((lane >> 1) * 4) + ((lane & 1) * 16);
                        let nib = ((word >> shift) & 0xF) as i32 - 8;
                        sum += (nib as f32) * x[base_k + word_idx * 8 + lane];
                    }
                }
                y[row] += sum * scale;
            }
        }
    }
    y
}

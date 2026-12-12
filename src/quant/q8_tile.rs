use anyhow::Result;
use half::f16;
use rayon::prelude::*;

use crate::model::dequant::dequantize_row_to_f32;
use crate::model::gguf::GgmlType;

/// Hardware-aligned Q8 Tile Format (`Q8_T16x32`) sharing the exact same `16 x 32` macro-tile
/// geometry as `Q4_T16x32` (8.50 bpp: 512B i8 quants + 32B f16 scales per tile).
/// Used optionally for sensitive tensors (e.g. `output.weight` / `Q6_K` layers) to compare
/// logit accuracy vs uniform Q4.
pub const TILE_N: usize = 16;
pub const TILE_K: usize = 32;
pub const TILE_QUANTS_BYTES: usize = 512; // 16 rows * 32 bytes (2 uvec4s per row)
pub const TILE_SCALES_BYTES: usize = 32;  // 16 rows * 2 bytes (f16)

pub fn pad_n(n: usize) -> usize {
    ((n + TILE_N - 1) / TILE_N) * TILE_N
}

pub fn quants_byte_len(n: usize, k: usize) -> usize {
    let np = pad_n(n);
    assert!(k % TILE_K == 0);
    (np / TILE_N) * (k / TILE_K) * TILE_QUANTS_BYTES
}

pub fn scales_byte_len(n: usize, k: usize) -> usize {
    let np = pad_n(n);
    assert!(k % TILE_K == 0);
    (np / TILE_N) * (k / TILE_K) * TILE_SCALES_BYTES
}

/// Pack a row-major `f32` matrix `[N, K]` (auto-padding `N` up to a multiple of 16) into `Q8_T16x32`.
#[allow(dead_code)]
pub fn pack_f32_to_q8_t16x32(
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

    for nt in 0..num_n_tiles {
        for kt in 0..num_k_tiles {
            let tile_idx = nt * num_k_tiles + kt;
            let q_tile_off = tile_idx * TILE_QUANTS_BYTES;
            let s_tile_off = tile_idx * TILE_N;

            for r in 0..TILE_N {
                let row = nt * TILE_N + r;
                if row >= n {
                    out_scales[s_tile_off + r] = 0;
                    out_quants[q_tile_off + r * 32..q_tile_off + (r + 1) * 32].fill(0);
                    continue;
                }
                let base_k = kt * TILE_K;
                let src = &w_row_major[row * k + base_k..row * k + base_k + TILE_K];

                let mut amax = 0.0f32;
                for &v in src {
                    amax = amax.max(v.abs());
                }
                let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                let scale_f16 = f16::from_f32(scale);
                let scale_eff = scale_f16.to_f32();
                let inv_scale = if scale_eff > 0.0 { 1.0 / scale_eff } else { 0.0 };
                out_scales[s_tile_off + r] = scale_f16.to_bits();

                let dst = &mut out_quants[q_tile_off + r * 32..q_tile_off + (r + 1) * 32];
                for i in 0..32 {
                    let q = (src[i] * inv_scale).round().clamp(-127.0, 127.0) as i8;
                    dst[i] = q as u8;
                }
            }
        }
    }
}

/// Parallel streaming repacker: GGML tensor `[K, N, E]` -> `Q8_T16x32` GPU UMA slices.
#[allow(dead_code)]
pub fn repack_ggml_to_q8_t16x32(
    ty: GgmlType,
    src_bytes: &[u8],
    k: usize,
    n: usize,
    num_slices: usize,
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
                    for kt in 0..num_k_tiles {
                        let src = &row_f32[kt * TILE_K..(kt + 1) * TILE_K];
                        let mut amax = 0.0f32;
                        for &v in src {
                            amax = amax.max(v.abs());
                        }
                        let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                        let scale_f16 = f16::from_f32(scale);
                        let scale_eff = scale_f16.to_f32();
                        let inv_scale = if scale_eff > 0.0 { 1.0 / scale_eff } else { 0.0 };
                        sg_tmp[kt * TILE_N + r] = scale_f16.to_bits();
                        let dst = &mut qg_tmp[kt * TILE_QUANTS_BYTES + r * 32..kt * TILE_QUANTS_BYTES + (r + 1) * 32];
                        for i in 0..32 {
                            dst[i] = ((src[i] * inv_scale).round().clamp(-127.0, 127.0) as i8) as u8;
                        }
                    }
                }
                qg.copy_from_slice(qg_tmp);
                sg.copy_from_slice(sg_tmp);
                Ok(())
            },
        )
}

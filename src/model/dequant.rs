use anyhow::{anyhow, Result};
use half::f16;

use super::gguf::GgmlType;

#[inline]
fn read_f16(b: &[u8]) -> f32 {
    f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32()
}

#[inline]
fn read_bf16(b: &[u8]) -> f32 {
    let bits = u16::from_le_bytes([b[0], b[1]]);
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantize a contiguous slice of GGML tensor blocks into `out` (`f32`).
pub fn dequantize_row_to_f32(ty: GgmlType, src: &[u8], out: &mut [f32]) -> Result<()> {
    let n = out.len();
    match ty {
        GgmlType::F32 => {
            for (i, c) in src.chunks_exact(4).take(n).enumerate() {
                out[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        GgmlType::F16 => {
            for (i, c) in src.chunks_exact(2).take(n).enumerate() {
                out[i] = read_f16(c);
            }
        }
        GgmlType::BF16 => {
            for (i, c) in src.chunks_exact(2).take(n).enumerate() {
                out[i] = read_bf16(c);
            }
        }
        GgmlType::Q4_0 => {
            debug_assert!(n % 32 == 0);
            for (bi, blk) in src.chunks_exact(18).take(n / 32).enumerate() {
                let d = read_f16(&blk[0..2]);
                let qs = &blk[2..18];
                let dst = &mut out[bi * 32..(bi + 1) * 32];
                for j in 0..16 {
                    let b = qs[j];
                    dst[j] = ((b & 0xF) as i32 - 8) as f32 * d;
                    dst[j + 16] = ((b >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q5_0 => {
            debug_assert!(n % 32 == 0);
            for (bi, blk) in src.chunks_exact(22).take(n / 32).enumerate() {
                let d = read_f16(&blk[0..2]);
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let qs = &blk[6..22];
                let dst = &mut out[bi * 32..(bi + 1) * 32];
                for j in 0..16 {
                    let b = qs[j];
                    let xh_0 = ((qh >> j) & 1) << 4;
                    let xh_1 = ((qh >> (j + 16)) & 1) << 4;
                    let x0 = ((b & 0xF) as u32 | xh_0) as i32 - 16;
                    let x1 = ((b >> 4) as u32 | xh_1) as i32 - 16;
                    dst[j] = x0 as f32 * d;
                    dst[j + 16] = x1 as f32 * d;
                }
            }
        }
        GgmlType::Q8_0 => {
            debug_assert!(n % 32 == 0);
            for (bi, blk) in src.chunks_exact(34).take(n / 32).enumerate() {
                let d = read_f16(&blk[0..2]);
                let qs = &blk[2..34];
                let dst = &mut out[bi * 32..(bi + 1) * 32];
                for j in 0..32 {
                    dst[j] = (qs[j] as i8) as f32 * d;
                }
            }
        }
        GgmlType::Q4K => {
            debug_assert!(n % 256 == 0);
            for (bi, blk) in src.chunks_exact(144).take(n / 256).enumerate() {
                let d = read_f16(&blk[0..2]);
                let dmin = read_f16(&blk[2..4]);
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let dst = &mut out[bi * 256..(bi + 1) * 256];

                for c in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(2 * c, scales);
                    let (sc2, m2) = get_scale_min_k4(2 * c + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let q = &qs[c * 32..(c + 1) * 32];
                    let base = c * 64;
                    for l in 0..32 {
                        dst[base + l] = d1 * ((q[l] & 0xF) as f32) - min1;
                        dst[base + 32 + l] = d2 * ((q[l] >> 4) as f32) - min2;
                    }
                }
            }
        }
        GgmlType::Q6K => {
            debug_assert!(n % 256 == 0);
            for (bi, blk) in src.chunks_exact(210).take(n / 256).enumerate() {
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = read_f16(&blk[208..210]);
                let dst = &mut out[bi * 256..(bi + 1) * 256];

                for half_idx in 0..2 {
                    let ql = &ql_all[half_idx * 64..(half_idx + 1) * 64];
                    let qh = &qh_all[half_idx * 32..(half_idx + 1) * 32];
                    let sc = &sc_all[half_idx * 8..(half_idx + 1) * 8];
                    let y = &mut dst[half_idx * 128..(half_idx + 1) * 128];

                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[l] & 0xF) as i32) | ((((qh[l] >> 0) & 3) as i32) << 4)) - 32;
                        let q2 = (((ql[l + 32] & 0xF) as i32) | ((((qh[l] >> 2) & 3) as i32) << 4)) - 32;
                        let q3 = (((ql[l] >> 4) as i32) | ((((qh[l] >> 4) & 3) as i32) << 4)) - 32;
                        let q4 = (((ql[l + 32] >> 4) as i32) | ((((qh[l] >> 6) & 3) as i32) << 4)) - 32;
                        y[l] = d * ((sc[is] as i8) as f32) * (q1 as f32);
                        y[l + 32] = d * ((sc[is + 2] as i8) as f32) * (q2 as f32);
                        y[l + 64] = d * ((sc[is + 4] as i8) as f32) * (q3 as f32);
                        y[l + 96] = d * ((sc[is + 6] as i8) as f32) * (q4 as f32);
                    }
                }
            }
        }
        other => return Err(anyhow!("Dequantizer not implemented for {:?}", other)),
    }
    Ok(())
}
